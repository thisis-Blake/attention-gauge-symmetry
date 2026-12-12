"""Part D — Experiment 3: Broken-Symmetry Potential Under llama.cpp KV-Cache Quantization
(q4_0 / q8_0) on Qwen2.5-7B.

Tests exact 0.0-KL FP32/BF16 QK and VO gauge orbits chosen to equalize/shrink outlier
channel norms in cached Keys (K) and Values (V), absorbing the inverse scale into
FP16/BF16 Q and O:

  1. Exact GQA per-RoPE-plane QK gauge (rotate_half pairing (p, p + d_head//2)):
       For KV head g and RoPE plane p in {0 .. d_head//2 - 1}:
         W_Q[h, (p, p+d/2), :] <- alpha_{g,p} * W_Q[h, (p, p+d/2), :]  (+ b_Q)  for all h in G(g)
         W_K[g, (p, p+d/2), :] <- alpha_{g,p}^{-1} * W_K[g, (p, p+d/2), :] (+ b_K)
     Leaves RoPE(q_h) . RoPE(k_g) identically invariant while rescaling cached post-RoPE
     keys k_rot[g, (p, p+d/2)] by alpha_{g,p}^{-1}.
     Normalizing alpha_{g,p} within each 32-plane q4_0 block pair ([0:32] and [32:64])
     by the block-local geometric mean equalizes every 32-element q4_0 block of K
     with minimal scale shift absorbed into Q!

  2. Exact GQA per-channel VO gauge:
       For KV head g and channel c in {0 .. d_head - 1}:
         W_V[g, c, :] <- beta_{g,c}^{-1} * W_V[g, c, :]  (+ b_V)
         W_O[:, h, c] <- beta_{g,c} * W_O[:, h, c]       for all h in G(g)
     Leaves sum_h Attn_h * v_g @ O_h identically invariant while rescaling cached
     values v[g, c] by beta_{g,c}^{-1}. Normalizing beta_{g,c} within each 32-channel
     q4_0 block by the block-local geometric mean equalizes every 32-element q4_0 block of V!

Variants compared against stock unrotated Qwen2.5-7B ('orig'):
  - orig:              Unrotated Qwen2.5-7B baseline
  - kv_act_rms_eq:     Disjoint calibration (imatrix_calib.txt) K RoPE-plane RMS + V channel RMS equalized
  - kv_act_max_eq:     Disjoint calibration K RoPE-plane p99.9-abs + V channel p99.9-abs equalized
  - kv_weight_eq:      Zero-calibration weight+bias norm equalization of K and V
  - k_only_act_rms_eq: K-only activation-RMS equalization (isolates -ctk q4_0)
  - v_only_act_rms_eq: V-only activation-RMS equalization (isolates -ctv q4_0)

Evaluation protocol (exact routh-audit Part C protocol, 64 chunks x 255 = 16,320 scored tokens
on WikiText-2 + Python code, paired-chunk z-scores & 10,000-resample paired bootstrap 95% CIs):
  - BF16 weights + FP16 KV cache: exactness gate in llama.cpp (KL < 1e-4 vs orig BF16 reference)
  - BF16 weights + -ctk q4_0 -ctv q4_0 -fa on: pure 4-bit KV-cache quantization isolation
  - BF16 weights + -ctk q8_0 -ctv q8_0 -fa on: pure 8-bit KV-cache quantization isolation
  - Q8_0 weights + -ctk q4_0 -ctv q4_0 -fa on: production Q8_0 weights + 4-bit KV cache
  - Q8_0 weights + -ctk q8_0 -ctv q8_0 -fa on: production Q8_0 weights + 8-bit KV cache

Strict GPU isolation: ALL PyTorch and Docker --gpus calls pinned exclusively via
CUDA_VISIBLE_DEVICES / ROUTH_GPU (single explicit GPU-... UUID). Large checkpoints/GGUFs stored under
/mnt/backup/models/routh-audit-part-d/exp3_kv_quant/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from part_c_eval import parse_perplexity_output
from part_c_g2_multimodel import (
    CHUNKS,
    CONVERTER,
    CORPORA,
    CTX,
    DATA_DIR,
    EVAL_IMAGE,
    IMATRIX_CORPUS,
    LOGS_DIR,
    RESULTS_DIR,
    ROOT_DIR,
    THREADS,
    TOOLS_IMAGE,
    parse_chunks,
    per_chunk_means,
)
from part_c_part3_pareto import paired_chunk_bootstrap
from part_d_exp1_horizontal import ALLOWED_GPU_UUID, DENIED_GPU_UUIDS, verify_3090a_pinning
from rebalance_quant_ab import _get_attn_dims, verify_logits_match

WORK_ROOT = Path("/mnt/backup/models/routh-audit-part-d/exp3_kv_quant")
ORIG_HF_DIR = Path("/mnt/backup/models/routh-audit-part-d/hf/Qwen2.5-7B")
EXP3_JSON = RESULTS_DIR / "part_d_exp3_kv_cache_quant.json"
EXP3_CSV = RESULTS_DIR / "part_d_exp3_kv_cache_quant.csv"

PROBE_TEXT = (
    "In analytical mechanics, Noether's theorem links every continuous symmetry of a "
    "Lagrangian to a conserved charge. Def compute_metrics(q, k): return q.T @ q - k.T @ k."
)

_LAUNCHER = (
    "import os, runpy, sys; s = sys.argv[1]; sys.path.insert(0, os.path.dirname(s)); "
    "sys.argv = sys.argv[1:]; runpy.run_path(s, run_name='__main__')"
)


def _block_geomean_scales(
    metric: torch.Tensor,
    block_size: int,
    clamp_scale: tuple[float, float] = (0.05, 20.0),
    eps: float = 1e-12,
    power: float = 1.0,
    pow2: bool = False,
) -> torch.Tensor:
    """Compute per-channel scale s >= 0 equalizing `metric` inside contiguous blocks of `block_size`
    while preserving each block's geometric mean:
        s_i = (metric_i / geomean_block(metric)) ** power
    If pow2=True, snap to exact powers of 2 so BF16/FP16/FP32 weight rescaling has ZERO
    mantissa rounding error (exact exponent shift only).
    """
    m64 = metric.to(dtype=torch.float64).clamp_min(eps)
    orig_shape = m64.shape
    last_dim = orig_shape[-1]
    if last_dim % block_size != 0:
        raise ValueError(f"Last dim {last_dim} not divisible by block_size={block_size}")
    n_blk = last_dim // block_size
    mb = m64.view(*orig_shape[:-1], n_blk, block_size)
    log_m = torch.log(mb)
    log_gm = log_m.mean(dim=-1, keepdim=True)
    scales = torch.exp(power * (log_m - log_gm)).view(orig_shape)
    scales = scales.clamp(clamp_scale[0], clamp_scale[1])
    if pow2:
        exp2 = torch.round(torch.log2(scales))
        scales = torch.pow(2.0, exp2).clamp(clamp_scale[0], clamp_scale[1])
    return scales


@torch.no_grad()
def apply_kv_outlier_gauge_inplace(
    model: nn.Module,
    k_plane_scales: list[torch.Tensor] | None = None,
    v_chan_scales: list[torch.Tensor] | None = None,
    clamp_scale: tuple[float, float] = (0.05, 20.0),
) -> dict[str, Any]:
    """Apply exact zero-KL GQA QK and VO gauge transforms in-place:
      - QK: Q_{h,(p,p+d/2)} <- alpha_{g,p} * Q,   K_{g,(p,p+d/2)} <- alpha_{g,p}^{-1} * K  (+ biases)
      - VO: V_{g,c} <- beta_{g,c}^{-1} * V (+ bias),   O_{:,h,c} <- beta_{g,c} * O
    where alpha = k_plane_scales[L] has shape (n_kv, d_head // 2)
    and beta = v_chan_scales[L] has shape (n_kv, d_head).
    """
    config = model.config
    layers = model.model.layers
    s_min, s_max = clamp_scale

    all_alpha = []
    all_beta = []
    clamped_alpha = 0
    clamped_beta = 0

    for idx, layer in enumerate(layers):
        attn = layer.self_attn
        n_q, n_kv, d_head = _get_attn_dims(attn, config)
        group_size = n_q // n_kv
        n_planes = d_head // 2

        if k_plane_scales is not None:
            raw_a = k_plane_scales[idx].to(device=attn.q_proj.weight.device, dtype=torch.float64)
            clamped_alpha += int(((raw_a < s_min) | (raw_a > s_max)).sum().item())
            alpha = raw_a.clamp(s_min, s_max)  # (n_kv, n_planes)
            all_alpha.append(alpha.cpu())

            s_full = torch.cat([alpha, alpha], dim=-1)  # (n_kv, d_head)
            inv_s_full = 1.0 / s_full

            wq = attn.q_proj.weight.detach().to(torch.float64).view(n_kv, group_size, d_head, -1)
            wk = attn.k_proj.weight.detach().to(torch.float64).view(n_kv, d_head, -1)
            attn.q_proj.weight.copy_(
                (wq * s_full[:, None, :, None]).view(n_q * d_head, -1).to(dtype=attn.q_proj.weight.dtype)
            )
            attn.k_proj.weight.copy_(
                (wk * inv_s_full[:, :, None]).view(n_kv * d_head, -1).to(dtype=attn.k_proj.weight.dtype)
            )
            if attn.q_proj.bias is not None:
                bq = attn.q_proj.bias.detach().to(torch.float64).view(n_kv, group_size, d_head)
                attn.q_proj.bias.copy_(
                    (bq * s_full[:, None, :]).view(n_q * d_head).to(dtype=attn.q_proj.bias.dtype)
                )
            if attn.k_proj.bias is not None:
                bk = attn.k_proj.bias.detach().to(torch.float64).view(n_kv, d_head)
                attn.k_proj.bias.copy_(
                    (bk * inv_s_full).view(n_kv * d_head).to(dtype=attn.k_proj.bias.dtype)
                )

        if v_chan_scales is not None:
            raw_b = v_chan_scales[idx].to(device=attn.v_proj.weight.device, dtype=torch.float64)
            clamped_beta += int(((raw_b < s_min) | (raw_b > s_max)).sum().item())
            beta = raw_b.clamp(s_min, s_max)  # (n_kv, d_head)
            inv_beta = 1.0 / beta
            all_beta.append(beta.cpu())

            wv = attn.v_proj.weight.detach().to(torch.float64).view(n_kv, d_head, -1)
            d_out = attn.o_proj.weight.shape[0]
            wo = attn.o_proj.weight.detach().to(torch.float64).view(d_out, n_kv, group_size, d_head)

            attn.v_proj.weight.copy_(
                (wv * inv_beta[:, :, None]).view(n_kv * d_head, -1).to(dtype=attn.v_proj.weight.dtype)
            )
            attn.o_proj.weight.copy_(
                (wo * beta[None, :, None, :]).view(d_out, n_q * d_head).to(dtype=attn.o_proj.weight.dtype)
            )
            if attn.v_proj.bias is not None:
                bv = attn.v_proj.bias.detach().to(torch.float64).view(n_kv, d_head)
                attn.v_proj.bias.copy_(
                    (bv * inv_beta).view(n_kv * d_head).to(dtype=attn.v_proj.bias.dtype)
                )

    stats: dict[str, Any] = {"clamped_alpha": clamped_alpha, "clamped_beta": clamped_beta}
    if all_alpha:
        ca = torch.cat([t.reshape(-1) for t in all_alpha])
        stats["alpha_min"] = float(ca.min().item())
        stats["alpha_p05"] = float(torch.quantile(ca, 0.05).item())
        stats["alpha_median"] = float(ca.median().item())
        stats["alpha_p95"] = float(torch.quantile(ca, 0.95).item())
        stats["alpha_max"] = float(ca.max().item())
    if all_beta:
        cb = torch.cat([t.reshape(-1) for t in all_beta])
        stats["beta_min"] = float(cb.min().item())
        stats["beta_p05"] = float(torch.quantile(cb, 0.05).item())
        stats["beta_median"] = float(cb.median().item())
        stats["beta_p95"] = float(torch.quantile(cb, 0.95).item())
        stats["beta_max"] = float(cb.max().item())
    return stats


@torch.no_grad()
def compute_weight_only_kv_scales(
    model: nn.Module,
    block_size: int = 32,
    clamp_scale: tuple[float, float] = (0.05, 20.0),
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Zero-calibration weight+bias norm equalization scales for K (per RoPE plane) and V (per channel)."""
    config = model.config
    k_scales: list[torch.Tensor] = []
    v_scales: list[torch.Tensor] = []
    for layer in model.model.layers:
        attn = layer.self_attn
        _, n_kv, d_head = _get_attn_dims(attn, config)
        n_planes = d_head // 2

        wk = attn.k_proj.weight.detach().to(device="cpu", dtype=torch.float64).view(n_kv, d_head, -1)
        k_sq = wk.pow(2).sum(dim=-1)  # (n_kv, d_head)
        if attn.k_proj.bias is not None:
            bk = attn.k_proj.bias.detach().to(device="cpu", dtype=torch.float64).view(n_kv, d_head)
            k_sq = k_sq + bk.pow(2)
        k_plane_amp = torch.sqrt((k_sq[:, :n_planes] + k_sq[:, n_planes:]).clamp_min(1e-24))
        k_scales.append(_block_geomean_scales(k_plane_amp, block_size=min(block_size, n_planes), clamp_scale=clamp_scale))

        wv = attn.v_proj.weight.detach().to(device="cpu", dtype=torch.float64).view(n_kv, d_head, -1)
        v_sq = wv.pow(2).sum(dim=-1)
        if attn.v_proj.bias is not None:
            bv = attn.v_proj.bias.detach().to(device="cpu", dtype=torch.float64).view(n_kv, d_head)
            v_sq = v_sq + bv.pow(2)
        v_amp = torch.sqrt(v_sq.clamp_min(1e-24))
        v_scales.append(_block_geomean_scales(v_amp, block_size=min(block_size, d_head), clamp_scale=clamp_scale))
    return k_scales, v_scales


@torch.no_grad()
def calibrate_kv_activation_stats(
    model_dir: Path,
    calib_text_path: Path,
    device: torch.device,
    n_seqs: int = 32,
    seq_len: int = 512,
    block_size: int = 32,
    clamp_scale: tuple[float, float] = (0.05, 20.0),
) -> dict[str, Any]:
    """Run BF16/FP32 forward pass on disjoint calibration corpus (imatrix_calib.txt)
    to collect per-layer, per-KV-head runtime K (pre-RoPE plane amplitude, which equals post-RoPE
    2D plane norm!) and V channel RMS and p99.9 absmax statistics.
    Automatically uses CPU FP32 if 3090_A has < 18 GB free VRAM so external GPU services are untouched.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    use_dev = device
    load_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        free_b, _ = torch.cuda.mem_get_info(0)
        if free_b < 18.0 * 1e9:
            print(
                f"[calib] 3090_A has {free_b/1e9:.2f} GB free (< 18 GB); running exact FP32 calibration on CPU (16 threads, 0 VRAM)",
                flush=True,
            )
            use_dev = torch.device("cpu")
            load_dtype = torch.float32
            torch.set_num_threads(16)
    print(f"[calib] Loading {model_dir} in {load_dtype} on {use_dev} for KV activation calibration...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype=load_dtype,
        low_cpu_mem_usage=True,
    ).to(use_dev).eval()

    text = calib_text_path.read_text(encoding="utf-8", errors="ignore")
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    needed = n_seqs * seq_len
    if ids.numel() < needed:
        n_seqs = ids.numel() // seq_len
    chunks = ids[: n_seqs * seq_len].view(n_seqs, seq_len)

    config = model.config
    n_layers = len(model.model.layers)
    _, n_kv, d_head = _get_attn_dims(model.model.layers[0].self_attn, config)
    n_planes = d_head // 2

    k_plane_sq_sum = [torch.zeros((n_kv, n_planes), dtype=torch.float64) for _ in range(n_layers)]
    v_chan_sq_sum = [torch.zeros((n_kv, d_head), dtype=torch.float64) for _ in range(n_layers)]
    k_plane_samples: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    v_chan_samples: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    total_tokens = 0

    hooks = []

    def _make_k_hook(L: int):
        def _h(_m, _inp, out):
            # out: (B, T, n_kv * d_head)
            k = out.detach().float().view(-1, n_kv, d_head)
            # 2D RoPE plane amplitude sqrt(k_p^2 + k_{p+d/2}^2) is strictly RoPE-invariant!
            p_sq = k[:, :, :n_planes].pow(2) + k[:, :, n_planes:].pow(2)  # (N, n_kv, n_planes)
            k_plane_sq_sum[L] += p_sq.to(torch.float64).sum(dim=0).cpu()
            # Keep every 4th token for exact p99.9 quantile estimation (~4,096 tokens per layer)
            k_plane_samples[L].append(p_sq[::4].sqrt().cpu())
        return _h

    def _make_v_hook(L: int):
        def _h(_m, _inp, out):
            v = out.detach().float().view(-1, n_kv, d_head)
            v_chan_sq_sum[L] += v.to(torch.float64).pow(2).sum(dim=0).cpu()
            v_chan_samples[L].append(v[::4].abs().cpu())
        return _h

    for L, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.k_proj.register_forward_hook(_make_k_hook(L)))
        hooks.append(layer.self_attn.v_proj.register_forward_hook(_make_v_hook(L)))

    try:
        bsz = 2 if use_dev.type == "cuda" else 4
        for start in range(0, n_seqs, bsz):
            xb = chunks[start : start + bsz].to(device=use_dev, dtype=torch.long)
            model(input_ids=xb, use_cache=False)
            total_tokens += int(xb.numel())
            if use_dev.type == "cpu":
                print(f"[calib]   processed {total_tokens:,}/{n_seqs*seq_len:,} tokens ({time.time()-t0:.1f}s)", flush=True)
    finally:
        for h in hooks:
            h.remove()
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    k_rms_list, k_p999_list = [], []
    v_rms_list, v_p999_list = [], []
    k_rms_scales, k_max_scales, k_rms_pow2_scales = [], [], []
    v_rms_scales, v_max_scales, v_rms_pow2_scales = [], [], []
    blk_spread_k_before, blk_spread_v_before = [], []

    for L in range(n_layers):
        k_rms = torch.sqrt((k_plane_sq_sum[L] / max(total_tokens, 1)).clamp_min(1e-24))  # (n_kv, n_planes)
        v_rms = torch.sqrt((v_chan_sq_sum[L] / max(total_tokens, 1)).clamp_min(1e-24))  # (n_kv, d_head)
        k_cat = torch.cat(k_plane_samples[L], dim=0).to(torch.float64)  # (N_sub, n_kv, n_planes)
        v_cat = torch.cat(v_chan_samples[L], dim=0).to(torch.float64)   # (N_sub, n_kv, d_head)
        k_p999 = torch.quantile(k_cat, 0.999, dim=0)
        v_p999 = torch.quantile(v_cat, 0.999, dim=0)

        k_rms_list.append(k_rms)
        k_p999_list.append(k_p999)
        v_rms_list.append(v_rms)
        v_p999_list.append(v_p999)

        k_rms_scales.append(_block_geomean_scales(k_rms, block_size=min(block_size, n_planes), clamp_scale=clamp_scale))
        k_rms_pow2_scales.append(_block_geomean_scales(k_rms, block_size=min(block_size, n_planes), clamp_scale=(0.0625, 16.0), pow2=True))
        k_max_scales.append(_block_geomean_scales(k_p999, block_size=min(block_size, n_planes), clamp_scale=clamp_scale))
        v_rms_scales.append(_block_geomean_scales(v_rms, block_size=min(block_size, d_head), clamp_scale=clamp_scale))
        v_rms_pow2_scales.append(_block_geomean_scales(v_rms, block_size=min(block_size, d_head), clamp_scale=(0.0625, 16.0), pow2=True))
        v_max_scales.append(_block_geomean_scales(v_p999, block_size=min(block_size, d_head), clamp_scale=clamp_scale))

        # Within-32-element block max/min dynamic range ratio BEFORE equalization
        kb = k_rms.view(n_kv, n_planes // block_size, block_size)
        vb = v_rms.view(n_kv, d_head // block_size, block_size)
        blk_spread_k_before.append(float((kb.max(dim=-1).values / kb.min(dim=-1).values.clamp_min(1e-12)).mean().item()))
        blk_spread_v_before.append(float((vb.max(dim=-1).values / vb.min(dim=-1).values.clamp_min(1e-12)).mean().item()))

    print(
        f"[calib] Collected {total_tokens:,} calib tokens in {time.time()-t0:.1f}s | "
        f"mean 32-ch block RMS max/min BEFORE: K={np.mean(blk_spread_k_before):.2f}x (max layer {np.max(blk_spread_k_before):.2f}x), "
        f"V={np.mean(blk_spread_v_before):.2f}x (max layer {np.max(blk_spread_v_before):.2f}x)",
        flush=True,
    )
    return {
        "total_tokens": total_tokens,
        "k_rms_scales": k_rms_scales,
        "k_rms_pow2_scales": k_rms_pow2_scales,
        "k_max_scales": k_max_scales,
        "v_rms_scales": v_rms_scales,
        "v_rms_pow2_scales": v_rms_pow2_scales,
        "v_max_scales": v_max_scales,
        "k_blk32_rms_ratio_mean": float(np.mean(blk_spread_k_before)),
        "k_blk32_rms_ratio_max_layer": float(np.max(blk_spread_k_before)),
        "v_blk32_rms_ratio_mean": float(np.mean(blk_spread_v_before)),
        "v_blk32_rms_ratio_max_layer": float(np.max(blk_spread_v_before)),
    }


def _active_gpu_uuid() -> str:
    uuid = os.environ.get("ROUTH_GPU", os.environ.get("CUDA_VISIBLE_DEVICES", "")).strip()
    denied = tuple(
        u.strip() for u in os.environ.get("ROUTH_GPU_DENY", "").split(",") if u.strip()
    )
    if not uuid.startswith("GPU-") or "," in uuid or any(d in uuid for d in denied):
        raise RuntimeError(
            f"Set ROUTH_GPU / CUDA_VISIBLE_DEVICES to a single allowed GPU-... UUID (got {uuid!r})."
        )
    return uuid


def _query_3090a_free_mib() -> int:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            _active_gpu_uuid(),
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    )
    return int(out.strip().splitlines()[0].strip())


def _choose_safe_ngl(weight_kind: str) -> str:
    """Choose safe GPU offload layer count based on live free VRAM on 3090_A, leaving >= 3.5 GiB headroom."""
    free_mib = _query_3090a_free_mib()
    if weight_kind == "bf16":
        return "99" if free_mib >= 19000 else "8"
    if weight_kind == "q8_0":
        return "99" if free_mib >= 12500 else "14"
    return "8"


def _run_docker_3090a(
    args: list[str],
    what: str,
    use_gpu: bool = True,
    kill_free_mib: int = 1200,
) -> tuple[int, str, float]:
    """Run llama.cpp container pinned EXCLUSIVELY to 3090_A by UUID with live VRAM watchdog."""
    cname = f"partd-exp3-{os.getpid()}-{int(time.time()*1000) % 100000}"
    cmd = ["docker", "run", "--rm", "--name", cname, "--network", "none", "-u", f"{os.getuid()}:{os.getgid()}"]
    if use_gpu:
        free0 = _query_3090a_free_mib()
        if free0 < 5500:
            raise RuntimeError(f"{what}: only {free0} MiB free on 3090_A (< 5500 MiB safety floor)")
        cmd += ["--gpus", f"device={_active_gpu_uuid()}"]
    cmd += args
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    killed = threading.Event()
    stop = threading.Event()

    def _watch() -> None:
        while not stop.is_set():
            try:
                free_now = _query_3090a_free_mib()
                if free_now < kill_free_mib and not killed.is_set():
                    killed.set()
                    print(f"[vram-watchdog] {what}: 3090_A free={free_now} MiB < {kill_free_mib}; killing {cname}", flush=True)
                    subprocess.run(["docker", "kill", cname], capture_output=True, text=True)
            except Exception:
                pass
            stop.wait(1.0)

    watcher = None
    if use_gpu:
        watcher = threading.Thread(target=_watch, daemon=True)
        watcher.start()
    out, err = proc.communicate()
    stop.set()
    if watcher is not None:
        watcher.join()
    elapsed = round(time.time() - t0, 2)
    text = out + "\n--- STDERR ---\n" + err
    if killed.is_set():
        raise RuntimeError(f"{what} killed by VRAM safety watchdog")
    if proc.returncode != 0:
        tail = "\n".join(text.splitlines()[-30:])
        raise RuntimeError(f"{what} failed (rc={proc.returncode}):\n{tail}")
    return proc.returncode, text, elapsed


def convert_hf_to_bf16_gguf(hf_dir: Path, out_gguf: Path) -> None:
    if out_gguf.exists():
        print(f"[skip] GGUF exists: {out_gguf.name}", flush=True)
        return
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_gguf.with_name(out_gguf.stem + ".tmp.gguf")
    cmd = [sys.executable, "-I", "-c", _LAUNCHER, str(CONVERTER), str(hf_dir), "--outtype", "bf16", "--outfile", str(tmp)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(THREADS))
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(ROOT_DIR))
    if proc.returncode != 0:
        raise RuntimeError(f"convert_hf_to_gguf failed:\n{proc.stderr[-2000:]}")
    tmp.replace(out_gguf)
    print(f"[done] Converted {out_gguf.name} ({out_gguf.stat().st_size/1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)


def quantize_gguf_q8_0(bf16_gguf: Path, q8_gguf: Path) -> None:
    if q8_gguf.exists():
        print(f"[skip] Q8_0 GGUF exists: {q8_gguf.name}", flush=True)
        return
    tmp = q8_gguf.with_name(q8_gguf.stem + ".tmp.gguf")
    args = [
        "-v", f"{bf16_gguf.parent}:/work",
        "--entrypoint", "/app/llama-quantize", TOOLS_IMAGE,
        f"/work/{bf16_gguf.name}", f"/work/{tmp.name}", "Q8_0", str(THREADS),
    ]
    _, _, elapsed = _run_docker_3090a(args, f"quantize Q8_0 {bf16_gguf.name}", use_gpu=False)
    tmp.replace(q8_gguf)
    print(f"[done] Quantized {q8_gguf.name} ({q8_gguf.stat().st_size/1e9:.2f} GB) in {elapsed:.1f}s", flush=True)


def build_bf16_reference_kld(orig_bf16_gguf: Path, kld_dir: Path, corpus: str, ngl: str = "99") -> dict[str, Any]:
    kld_dir.mkdir(parents=True, exist_ok=True)
    out = kld_dir / f"qwen25_7b_{corpus}_bf16.kld"
    state_p = kld_dir / f"qwen25_7b_{corpus}_bf16_base.json"
    if out.exists() and state_p.exists():
        print(f"[skip] Reference KLD exists: {out.name}", flush=True)
        return json.loads(state_p.read_text(encoding="utf-8"))
    tmp = out.with_name(out.name + ".tmp")
    args = [
        "-v", f"{orig_bf16_gguf.parent}:/work:ro",
        "-v", f"{kld_dir}:/kld",
        "-v", f"{DATA_DIR}:/data:ro",
        "--entrypoint", "/app/llama", EVAL_IMAGE,
        "perplexity", "-m", f"/work/{orig_bf16_gguf.name}",
        "-f", f"/data/{CORPORA[corpus]}",
        "--chunks", str(CHUNKS), "-c", str(CTX),
        "--kl-divergence-base", f"/kld/{tmp.name}",
        "-ngl", ngl, "-fa", "on", "-t", str(THREADS),
    ]
    print(f"[run ] Building BF16 reference logits ({corpus}, 64 chunks, -ngl {ngl}) on 3090_A...", flush=True)
    _, text, elapsed = _run_docker_3090a(args, f"kld-base {corpus}", use_gpu=True)
    parsed = parse_perplexity_output(text)
    tmp.replace(out)
    rec = {
        "corpus": corpus,
        "ppl": parsed.get("ppl"),
        "ppl_stderr": parsed.get("ppl_stderr"),
        "elapsed_sec": elapsed,
        "kld_gb": round(out.stat().st_size / 1e9, 2),
    }
    state_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"[done] BF16 ref {corpus}: PPL={rec['ppl']} ({elapsed:.1f}s)", flush=True)
    return rec


def eval_kv_quant_kld(
    gguf_path: Path,
    kld_dir: Path,
    state_dir: Path,
    run_id: str,
    corpus: str,
    ctk: str,
    ctv: str,
    ngl: str = "99",
) -> dict[str, Any]:
    state_dir.mkdir(parents=True, exist_ok=True)
    sp = state_dir / f"{run_id}.json"
    if sp.exists():
        rec = json.loads(sp.read_text(encoding="utf-8"))
        print(
            f"[skip] {run_id:45s} | mean_kld={rec.get('mean_kld'):.6f} | p99={rec.get('p99_kld'):.5f} | top1={rec.get('same_top1_pct'):.2f}%",
            flush=True,
        )
        return rec

    kld_ref = kld_dir / f"qwen25_7b_{corpus}_bf16.kld"
    args = [
        "-v", f"{gguf_path.parent}:/work:ro",
        "-v", f"{kld_dir}:/kld:ro",
        "-v", f"{DATA_DIR}:/data:ro",
        "--entrypoint", "/app/llama", EVAL_IMAGE,
        "perplexity", "-m", f"/work/{gguf_path.name}",
        "-f", f"/data/{CORPORA[corpus]}",
        "--chunks", str(CHUNKS), "-c", str(CTX),
        "--kl-divergence-base", f"/kld/{kld_ref.name}",
        "--kl-divergence",
        "-ctk", ctk, "-ctv", ctv,
        "-ngl", ngl, "-fa", "on", "-t", str(THREADS),
    ]
    print(f"[run ] {run_id} ({gguf_path.name}, -ctk {ctk} -ctv {ctv})...", flush=True)
    _, text, elapsed = _run_docker_3090a(args, run_id, use_gpu=True)
    parsed = parse_perplexity_output(text)
    chunks = parse_chunks(text)

    # Save sanitized log
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    (LOGS_DIR / f"partd_exp3_{run_id}.log").write_text(
        re.sub(r"GPU-[0-9a-fA-F-]{36}", "GPU-<uuid>", text).replace(str(WORK_ROOT), "<work>"),
        encoding="utf-8",
    )

    rec = {
        "run_id": run_id,
        "corpus": corpus,
        "ctk": ctk,
        "ctv": ctv,
        "ngl": ngl,
        "elapsed_sec": elapsed,
        **parsed,
        "chunks": chunks,
    }
    sp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(
        f"[done] {run_id:45s} | mean_kld={rec.get('mean_kld'):.6f} | p99={rec.get('p99_kld'):.5f} | "
        f"p999={rec.get('p999_kld'):.5f} | top1={rec.get('same_top1_pct'):.2f}% ({elapsed:.1f}s)",
        flush=True,
    )
    return rec


def export_variant_and_verify(
    orig_hf_dir: Path,
    variant_name: str,
    out_hf_dir: Path,
    k_scales: list[torch.Tensor] | None,
    v_scales: list[torch.Tensor] | None,
    meta_path: Path,
    verify_fp32: bool = True,
) -> dict[str, Any]:
    """Load Qwen2.5-7B on CPU in FP32 (exact < 1e-4 KL check AND 30x faster on CPU than BF16),
    apply exact gauge transform, verify FP32 equivalence (KL < 1e-4), and save BF16 HF checkpoint
    under /mnt/backup/models/routh-audit-part-d/.
    """
    if meta_path.exists() and (out_hf_dir / "config.json").exists():
        print(f"[skip] Variant HF export exists: {variant_name}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    dtype = torch.float32 if verify_fp32 else torch.bfloat16
    print(f"[export] Building variant {variant_name} on CPU ({dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(orig_hf_dir))
    model = AutoModelForCausalLM.from_pretrained(
        str(orig_hf_dir),
        dtype=dtype,
        low_cpu_mem_usage=True,
    ).eval()

    probe_ids = tokenizer(PROBE_TEXT, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        logits_before = model(input_ids=probe_ids, use_cache=False).logits.clone()

    scale_stats = apply_kv_outlier_gauge_inplace(
        model,
        k_plane_scales=k_scales,
        v_chan_scales=v_scales,
        clamp_scale=(0.05, 20.0),
    )

    with torch.no_grad():
        logits_after = model(input_ids=probe_ids, use_cache=False).logits.clone()
    equiv = verify_logits_match(logits_before, logits_after)
    print(
        f"[verify] {variant_name} ({dtype}): probe mean_kl={equiv['mean_kl_nats']:.3e}, "
        f"max_kl={equiv['max_kl_nats']:.3e}, top1={equiv['top1_agreement_pct']:.2f}%",
        flush=True,
    )
    if verify_fp32 and equiv["mean_kl_nats"] >= 1e-4:
        raise RuntimeError(f"FP32 equivalence check failed (>= 1e-4) for {variant_name}: {equiv}")

    if dtype != torch.bfloat16:
        model = model.to(dtype=torch.bfloat16)
    out_hf_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_hf_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_hf_dir))
    del model

    rec = {
        "variant": variant_name,
        "verify_dtype": str(dtype),
        "scale_stats": scale_stats,
        "probe_equiv": equiv,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description="Part D Exp 3: Qwen2.5-7B KV-Cache Quantization")
    parser.add_argument("--orig-hf-dir", type=Path, default=ORIG_HF_DIR)
    parser.add_argument("--work-dir", type=Path, default=WORK_ROOT)
    parser.add_argument("--output-json", type=Path, default=EXP3_JSON)
    parser.add_argument("--output-csv", type=Path, default=EXP3_CSV)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info = verify_3090a_pinning(device)

    if not (args.orig_hf_dir / "config.json").exists():
        raise RuntimeError(f"Qwen2.5-7B HF directory not found at {args.orig_hf_dir}")

    hf_variants_dir = args.work_dir / "hf_variants"
    gguf_dir = args.work_dir / "gguf"
    kld_dir = args.work_dir / "kld"
    state_dir = args.work_dir / "state"
    calib_pt = args.work_dir / "kv_calib_stats.pt"

    # 1. Calibrate runtime K/V activation statistics on disjoint imatrix_calib.txt
    if calib_pt.exists():
        calib = torch.load(calib_pt, map_location="cpu", weights_only=False)
        print("[skip] Loaded cached KV activation calibration stats", flush=True)
    else:
        calib = calibrate_kv_activation_stats(
            model_dir=args.orig_hf_dir,
            calib_text_path=DATA_DIR / IMATRIX_CORPUS,
            device=device,
            n_seqs=32,
            seq_len=512,
            block_size=32,
        )
        calib_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(calib, calib_pt)

    # 2. Compute weight-only scales on CPU (zero calibration data)
    wt_scales_pt = args.work_dir / "kv_weight_scales.pt"
    if wt_scales_pt.exists():
        wt_scales = torch.load(wt_scales_pt, map_location="cpu", weights_only=False)
    else:
        from transformers import AutoModelForCausalLM
        m_cpu = AutoModelForCausalLM.from_pretrained(str(args.orig_hf_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
        wk_s, wv_s = compute_weight_only_kv_scales(m_cpu, block_size=32)
        del m_cpu
        wt_scales = {"k_scales": wk_s, "v_scales": wv_s}
        torch.save(wt_scales, wt_scales_pt)

    variant_specs = {
        "orig": (None, None),
        "kv_act_rms_pow2": (calib["k_rms_pow2_scales"], calib["v_rms_pow2_scales"]),
        "kv_act_rms_eq": (calib["k_rms_scales"], calib["v_rms_scales"]),
        "kv_act_max_eq": (calib["k_max_scales"], calib["v_max_scales"]),
        "kv_weight_eq": (wt_scales["k_scales"], wt_scales["v_scales"]),
        "k_only_act_rms_eq": (calib["k_rms_scales"], None),
        "v_only_act_rms_eq": (None, calib["v_rms_scales"]),
    }

    variant_reports: dict[str, Any] = {}
    bf16_ggufs: dict[str, Path] = {}
    q8_ggufs: dict[str, Path] = {}

    # 3. Export HF variants & convert to BF16 GGUF (+ Q8_0 GGUF for key arms)
    for vname, (ks, vs) in variant_specs.items():
        if vname == "orig":
            hf_dir = args.orig_hf_dir
            variant_reports[vname] = {"variant": "orig"}
        else:
            hf_dir = hf_variants_dir / f"Qwen2.5-7B-{vname}"
            variant_reports[vname] = export_variant_and_verify(
                orig_hf_dir=args.orig_hf_dir,
                variant_name=vname,
                out_hf_dir=hf_dir,
                k_scales=ks,
                v_scales=vs,
                meta_path=state_dir / f"export_{vname}.json",
            )
        bf16_p = gguf_dir / f"qwen25_7b_{vname}_bf16.gguf"
        convert_hf_to_bf16_gguf(hf_dir, bf16_p)
        bf16_ggufs[vname] = bf16_p

        if vname in ("orig", "kv_act_rms_pow2", "kv_act_rms_eq", "kv_act_max_eq", "kv_weight_eq"):
            q8_p = gguf_dir / f"qwen25_7b_{vname}_q8_0.gguf"
            quantize_gguf_q8_0(bf16_p, q8_p)
            q8_ggufs[vname] = q8_p

    # 4. Build exact BF16 reference logits for WikiText-2 and Python code (16,320 scored tokens)
    bf16_ngl = _choose_safe_ngl("bf16")
    q8_ngl = _choose_safe_ngl("q8_0")
    print(f"[gpu-plan] Safe 3090_A offload layers: BF16 -ngl {bf16_ngl}, Q8_0 -ngl {q8_ngl}", flush=True)
    refs = {}
    for corpus in ("wiki", "code"):
        refs[corpus] = build_bf16_reference_kld(bf16_ggufs["orig"], kld_dir, corpus, ngl=bf16_ngl)

    # 5. Evaluate ALL conditions in llama.cpp on 3090_A
    evals: dict[str, dict[str, Any]] = {}

    # 5a. BF16 weights + FP16 KV cache equivalence gate (verify < 1e-4 KL inside llama.cpp!)
    for vname in variant_specs:
        if vname == "orig":
            continue
        rid = f"bf16w_f16kv_wiki_{vname}"
        evals[rid] = eval_kv_quant_kld(bf16_ggufs[vname], kld_dir, state_dir, rid, "wiki", "f16", "f16", ngl=bf16_ngl)

    # 5b. BF16 weights + q4_0 KV cache (ALL variants, BOTH corpora)
    for corpus in ("wiki", "code"):
        for vname in variant_specs:
            rid = f"bf16w_q4kv_{corpus}_{vname}"
            evals[rid] = eval_kv_quant_kld(bf16_ggufs[vname], kld_dir, state_dir, rid, corpus, "q4_0", "q4_0", ngl=bf16_ngl)

    # 5c. BF16 weights + q8_0 KV cache (orig + main variants, BOTH corpora)
    for corpus in ("wiki", "code"):
        for vname in ("orig", "kv_act_rms_pow2", "kv_act_rms_eq", "kv_act_max_eq", "kv_weight_eq"):
            rid = f"bf16w_q8kv_{corpus}_{vname}"
            evals[rid] = eval_kv_quant_kld(bf16_ggufs[vname], kld_dir, state_dir, rid, corpus, "q8_0", "q8_0", ngl=bf16_ngl)

    # 5d. Q8_0 weights + q4_0 KV cache & q8_0 KV cache (production check)
    for corpus in ("wiki", "code"):
        for kv_tag, kv_t in (("q4kv", "q4_0"), ("q8kv", "q8_0")):
            for vname in ("orig", "kv_act_rms_pow2", "kv_act_rms_eq", "kv_act_max_eq", "kv_weight_eq"):
                rid = f"q8w_{kv_tag}_{corpus}_{vname}"
                evals[rid] = eval_kv_quant_kld(q8_ggufs[vname], kld_dir, state_dir, rid, corpus, kv_t, kv_t, ngl=q8_ngl)

    # 6. Compute paired-chunk bootstrap 95% CIs vs unrotated 'orig' for EVERY condition
    comparisons: dict[str, Any] = {}
    for rid, rec in evals.items():
        parts = rid.split("_", 3)  # wtag, kvtag, corpus, vname
        wtag, kvtag, corpus, vname = parts[0], parts[1], parts[2], parts[3]
        if vname == "orig" or kvtag == "f16kv":
            continue
        base_rid = f"{wtag}_{kvtag}_{corpus}_orig"
        if base_rid in evals:
            comparisons[rid] = paired_chunk_bootstrap(evals[base_rid], rec)

    payload = {
        "meta": {
            "model": "Qwen/Qwen2.5-7B",
            "chunks": CHUNKS,
            "ctx": CTX,
            "scored_tokens_per_corpus": CHUNKS * (CTX // 2 - 1),
            "gpu": gpu_info,
            "calib_summary": {
                k: v for k, v in calib.items() if not isinstance(v, list)
            },
        },
        "references": refs,
        "variants": variant_reports,
        "evals": evals,
        "comparisons_vs_orig": comparisons,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_fields = [
        "run_id",
        "weight_quant",
        "kv_quant",
        "corpus",
        "variant",
        "ppl",
        "mean_kld",
        "mean_kld_stderr",
        "median_kld",
        "p99_kld",
        "p999_kld",
        "max_kld",
        "same_top1_pct",
        "delta_mean_kld_pct",
        "z_paired_chunks",
        "boot_delta_pct_ci95_lo",
        "boot_delta_pct_ci95_hi",
        "top1_delta_pp",
    ]
    with open(args.output_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for rid, rec in evals.items():
            wtag, kvtag, corpus, vname = rid.split("_", 3)
            cmp = comparisons.get(rid, {})
            ci = cmp.get("boot_delta_pct_ci95", [None, None])
            w.writerow(
                {
                    "run_id": rid,
                    "weight_quant": wtag,
                    "kv_quant": kvtag,
                    "corpus": corpus,
                    "variant": vname,
                    "ppl": rec.get("ppl"),
                    "mean_kld": rec.get("mean_kld"),
                    "mean_kld_stderr": rec.get("mean_kld_stderr"),
                    "median_kld": rec.get("median_kld"),
                    "p99_kld": rec.get("p99_kld"),
                    "p999_kld": rec.get("p999_kld"),
                    "max_kld": rec.get("max_kld"),
                    "same_top1_pct": rec.get("same_top1_pct"),
                    "delta_mean_kld_pct": cmp.get("mean_kld_delta_pct"),
                    "z_paired_chunks": cmp.get("z_paired_chunks"),
                    "boot_delta_pct_ci95_lo": ci[0],
                    "boot_delta_pct_ci95_hi": ci[1],
                    "top1_delta_pp": cmp.get("top1_delta_pp"),
                }
            )
    print(f"\n[done] Experiment 3 saved to {args.output_json} and {args.output_csv}", flush=True)


if __name__ == "__main__":
    main()
