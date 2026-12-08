"""Exact (zero-loss) SwiGLU and attention weight rebalancing for Hugging Face causal LMs.

Loads a Hugging Face checkpoint on CPU, rescales weights so the model computes the same function,
checks the logits in FP32, and saves the result (BF16) for GGUF conversion and quantization.

SwiGLU rescaling (exact because silu acts only on the gate_proj branch):
    mlp(x) = W_down @ (silu(W_gate @ x) * (W_up @ x + b_up)) + b_down
    For any per-channel s_i > 0 (i = 0 .. d_ff - 1):
        W_up[i, :]   <- s_i * W_up[i, :]       (and b_up[i] <- s_i * b_up[i] if up_proj has a bias)
        W_down[:, i] <- W_down[:, i] / s_i
    gate_proj, its bias and b_down are unchanged.

--swiglu-mode chooses s_i per layer (norms over each channel's weights; geomean over the layer's channels):
    l2            sqrt(||W_down[:, i]||_2 / ||W_up[i, :]||_2)
    linf          sqrt(||W_down[:, i]||_inf / ||W_up[i, :]||_inf)
    down_l2_eq    ||W_down[:, i]||_2 / geomean_j ||W_down[:, j]||_2     (every down_proj column gets the same L2 norm)
    down_linf_eq  ||W_down[:, i]||_inf / geomean_j ||W_down[:, j]||_inf
    none          no SwiGLU rescaling
Scales are computed in float64 and clamped to [0.05, 20] (the report counts clamped channels).

--sort-down-channels permutes the intermediate channels (gate/up rows and down columns together, exact).
--include-attn also applies the exact per-RoPE-plane Q/K and V/O rebalancing of rebalance_quant_ab.py
(--vo-per-channel: one V/O scale per KV-head channel instead of per KV group).

Supported models: decoder-only models whose layers are model.model.layers[i] with mlp.gate_proj,
mlp.up_proj and mlp.down_proj Linear layers and silu gating. Tested on Qwen2ForCausalLM (Qwen2.5-7B)
and LlamaForCausalLM (Llama-3.1-8B); the unit tests in tests/test_rebalance_swiglu.py build small
random models of both architectures.

Example:
    uv run python rebalance_swiglu_ab.py --model-dir ./models/Qwen2.5-7B \
        --output-dir ./models/Qwen2.5-7B-down_l2_eq --swiglu-mode down_l2_eq \
        --report-json ./qwen25_7b_down_l2_eq_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from rebalance_quant_ab import (
    _get_attn_dims,
    audit_hf_attention_imbalance,
    rebalance_hf_attention_inplace,
    verify_logits_match,
)

PROBE_TEXT = (
    "In analytical mechanics, Noether's theorem links every continuous symmetry of a "
    "Lagrangian to a conserved charge. Def compute_metrics(q, k): return q.T @ q - k.T @ k."
)


def _vec_summary(t: torch.Tensor) -> dict[str, float]:
    v = t.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    return {
        "min": float(v.min().item()),
        "p05": float(torch.quantile(v, 0.05).item()),
        "median": float(v.median().item()),
        "mean": float(v.mean().item()),
        "p95": float(torch.quantile(v, 0.95).item()),
        "p99": float(torch.quantile(v, 0.99).item()),
        "max": float(v.max().item()),
    }


@torch.no_grad()
def compute_row_block_metrics(w: torch.Tensor, block_size: int = 32) -> dict[str, float]:
    """Compute within-block dynamic range and simulated affine quant MSE along rows.

    GGUF k-quants pack weights along each row into 256-element super-blocks of
    32-element sub-blocks (Q4_K) or 16-element sub-blocks (Q2_K).
    """
    wf = w.detach().to(device="cpu", dtype=torch.float32)
    rows, cols = wf.shape
    wb = wf.view(rows, cols // block_size, block_size)

    b_max_abs = wb.abs().max(dim=-1).values
    b_rms = torch.sqrt(wb.pow(2).mean(dim=-1) + 1e-24)
    crest = b_max_abs / b_rms

    b_min = wb.min(dim=-1).values
    b_max = wb.max(dim=-1).values
    b_span = b_max - b_min
    span_rms = b_span / b_rms

    # Super-block (256-elem) spread across sub-block spans
    n_sub = 256 // block_size
    sb_span = b_span.view(rows, cols // 256, n_sub)
    sb_ratio = sb_span.max(dim=-1).values / (sb_span.min(dim=-1).values + 1e-12)

    # Simulated 4-bit affine quant (32-elem blocks, 15 levels)
    scale4 = b_span.unsqueeze(-1) / 15.0
    q4 = torch.round((wb - b_min.unsqueeze(-1)) / (scale4 + 1e-24)).clamp(0, 15)
    w_hat4 = b_min.unsqueeze(-1) + q4 * scale4
    denom = float(wf.pow(2).sum().item()) + 1e-24
    sim_q4_rel_mse = float((wb - w_hat4).pow(2).sum().item()) / denom

    # Simulated 2-bit affine quant (16-elem blocks, 3 levels)
    wb16 = wf.view(rows, cols // 16, 16)
    b_min16 = wb16.min(dim=-1, keepdim=True).values
    scale2 = (wb16.max(dim=-1, keepdim=True).values - b_min16) / 3.0
    q2 = torch.round((wb16 - b_min16) / (scale2 + 1e-24)).clamp(0, 3)
    w_hat2 = b_min16 + q2 * scale2
    sim_q2_rel_mse = float((wb16 - w_hat2).pow(2).sum().item()) / denom

    # Column-level norm spread inside each 32-column block
    col_l2 = torch.linalg.vector_norm(wf, ord=2, dim=0).view(cols // block_size, block_size)
    col_linf = wf.abs().max(dim=0).values.view(cols // block_size, block_size)
    col_l2_ratio = col_l2.max(dim=-1).values / (col_l2.min(dim=-1).values + 1e-12)
    col_linf_ratio = col_linf.max(dim=-1).values / (col_linf.min(dim=-1).values + 1e-12)

    return {
        "crest_mean": float(crest.mean().item()),
        "crest_p95": float(torch.quantile(crest.reshape(-1), 0.95).item()),
        "crest_p99": float(torch.quantile(crest.reshape(-1), 0.99).item()),
        "crest_max": float(crest.max().item()),
        "span_rms_mean": float(span_rms.mean().item()),
        "sb256_span_ratio_mean": float(sb_ratio.mean().item()),
        "sb256_span_ratio_p99": float(torch.quantile(sb_ratio.reshape(-1), 0.99).item()),
        "col_l2_blk32_ratio_mean": float(col_l2_ratio.mean().item()),
        "col_l2_blk32_ratio_p99": float(torch.quantile(col_l2_ratio, 0.99).item()),
        "col_l2_blk32_ratio_max": float(col_l2_ratio.max().item()),
        "col_linf_blk32_ratio_mean": float(col_linf_ratio.mean().item()),
        "col_linf_blk32_ratio_p99": float(torch.quantile(col_linf_ratio, 0.99).item()),
        "col_linf_blk32_ratio_max": float(col_linf_ratio.max().item()),
        "sim_q4_rel_mse": sim_q4_rel_mse,
        "sim_q2_rel_mse": sim_q2_rel_mse,
    }


def check_swiglu_structure(model: nn.Module) -> str:
    """Raise ValueError unless the model has the layout this script rescales; return its architecture name."""
    config = getattr(model, "config", None)
    arch = ((getattr(config, "architectures", None) or [None])[0]) or type(model).__name__
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None or len(layers) == 0:
        raise ValueError(f"{arch}: expected decoder layers at model.model.layers")
    act = str(getattr(config, "hidden_act", "silu"))
    if act not in ("silu", "swish"):
        raise ValueError(f"{arch}: expected silu gating (hidden_act='silu'), found {act!r}")
    for idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        missing = [n for n in ("gate_proj", "up_proj", "down_proj") if not isinstance(getattr(mlp, n, None), nn.Linear)]
        if missing:
            raise ValueError(
                f"{arch}: layer {idx} has no SwiGLU MLP with nn.Linear {', '.join(missing)}; "
                "supported layouts are Qwen2/Llama-style mlp.gate_proj, mlp.up_proj and mlp.down_proj"
            )
    return str(arch)


@torch.no_grad()
def audit_hf_swiglu_and_vo(
    model: nn.Module,
    compute_blocks: bool = True,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Audit SwiGLU (up_proj <-> down_proj) and per-channel GQA V/O imbalance across all layers."""
    config = model.config
    layers = model.model.layers

    sw_rho_all = []
    sw_imb_all = []
    sw_abs_log_all = []
    sw_s_l2_all = []
    sw_s_linf_all = []
    sw_up_l2_all = []
    sw_dn_l2_all = []

    vo_rho_all = []
    vo_imb_all = []
    vo_abs_log_all = []
    vo_s_l2_all = []
    vo_s_linf_all = []

    down_blk_per_layer = []
    o_blk_per_layer = []
    per_layer = []
    has_mlp_bias = False

    for idx, layer in enumerate(layers):
        mlp = layer.mlp
        if getattr(mlp.up_proj, "bias", None) is not None or getattr(mlp.down_proj, "bias", None) is not None:
            has_mlp_bias = True

        w_up = mlp.up_proj.weight.detach().to(device="cpu", dtype=torch.float64)      # [d_ff, d_model]
        w_down = mlp.down_proj.weight.detach().to(device="cpu", dtype=torch.float64)  # [d_model, d_ff]

        up_sq = w_up.pow(2).sum(dim=1)
        dn_sq = w_down.pow(2).sum(dim=0)
        up_l2 = torch.sqrt(up_sq.clamp_min(0.0))
        dn_l2 = torch.sqrt(dn_sq.clamp_min(0.0))
        up_linf = w_up.abs().max(dim=1).values
        dn_linf = w_down.abs().max(dim=0).values

        sw_rho = up_l2 / (dn_l2 + eps)
        sw_imb = (up_sq - dn_sq).abs() / (up_sq + dn_sq + eps)
        sw_abs_log = torch.log((up_l2 + eps) / (dn_l2 + eps)).abs()
        sw_s_l2 = torch.sqrt((dn_l2 + eps) / (up_l2 + eps))
        sw_s_linf = torch.sqrt((dn_linf + eps) / (up_linf + eps))

        sw_rho_all.append(sw_rho)
        sw_imb_all.append(sw_imb)
        sw_abs_log_all.append(sw_abs_log)
        sw_s_l2_all.append(sw_s_l2)
        sw_s_linf_all.append(sw_s_linf)
        sw_up_l2_all.append(up_l2)
        sw_dn_l2_all.append(dn_l2)

        # Per-channel GQA V/O
        attn = layer.self_attn
        n_q, n_kv, d_head = _get_attn_dims(attn, config)
        group_size = n_q // n_kv

        w_v = attn.v_proj.weight.detach().to(device="cpu", dtype=torch.float64).view(n_kv, d_head, -1)
        d_out = attn.o_proj.weight.shape[0]
        w_o = attn.o_proj.weight.detach().to(device="cpu", dtype=torch.float64).view(d_out, n_kv, group_size, d_head)

        v_sq = w_v.pow(2).sum(dim=-1)               # (n_kv, d_head)
        o_sq = w_o.pow(2).sum(dim=0).mean(dim=1)    # (n_kv, d_head)
        v_l2 = torch.sqrt(v_sq.clamp_min(0.0))
        o_l2 = torch.sqrt(o_sq.clamp_min(0.0))
        v_linf = w_v.abs().max(dim=-1).values
        o_linf = w_o.abs().amax(dim=(0, 2))

        vo_rho = v_l2 / (o_l2 + eps)
        vo_imb = (v_sq - o_sq).abs() / (v_sq + o_sq + eps)
        vo_abs_log = torch.log((v_l2 + eps) / (o_l2 + eps)).abs()
        vo_s_l2 = torch.sqrt((o_l2 + eps) / (v_l2 + eps))
        vo_s_linf = torch.sqrt((o_linf + eps) / (v_linf + eps))

        vo_rho_all.append(vo_rho.reshape(-1))
        vo_imb_all.append(vo_imb.reshape(-1))
        vo_abs_log_all.append(vo_abs_log.reshape(-1))
        vo_s_l2_all.append(vo_s_l2.reshape(-1))
        vo_s_linf_all.append(vo_s_linf.reshape(-1))

        layer_rec: dict[str, Any] = {
            "layer": idx,
            "swiglu_mean_norm_imb": float(sw_imb.mean().item()),
            "swiglu_p99_norm_imb": float(torch.quantile(sw_imb, 0.99).item()),
            "swiglu_max_norm_imb": float(sw_imb.max().item()),
            "swiglu_max_rho": float(sw_rho.max().item()),
            "swiglu_min_rho": float(sw_rho.min().item()),
            "swiglu_s_l2_min": float(sw_s_l2.min().item()),
            "swiglu_s_l2_max": float(sw_s_l2.max().item()),
            "vo_ch_mean_norm_imb": float(vo_imb.mean().item()),
            "vo_ch_max_norm_imb": float(vo_imb.max().item()),
            "vo_ch_s_l2_min": float(vo_s_l2.min().item()),
            "vo_ch_s_l2_max": float(vo_s_l2.max().item()),
        }

        if compute_blocks:
            d_blk = compute_row_block_metrics(mlp.down_proj.weight, block_size=32)
            o_blk = compute_row_block_metrics(attn.o_proj.weight, block_size=32)
            down_blk_per_layer.append(d_blk)
            o_blk_per_layer.append(o_blk)
            layer_rec["down_proj_blk32"] = d_blk
            layer_rec["o_proj_blk32"] = o_blk

        per_layer.append(layer_rec)

    up_cat = torch.cat(sw_up_l2_all).numpy()
    dn_cat = torch.cat(sw_dn_l2_all).numpy()
    corr_up_down = float(np.corrcoef(up_cat, dn_cat)[0, 1])

    out: dict[str, Any] = {
        "num_layers": len(layers),
        "has_mlp_bias": has_mlp_bias,
        "swiglu": {
            "total_channels": int(up_cat.size),
            "pearson_corr_up_down_l2": corr_up_down,
            "rho_l2": _vec_summary(torch.cat(sw_rho_all)),
            "norm_imb_l2": _vec_summary(torch.cat(sw_imb_all)),
            "abs_log_rho_l2": _vec_summary(torch.cat(sw_abs_log_all)),
            "scale_l2": _vec_summary(torch.cat(sw_s_l2_all)),
            "scale_linf": _vec_summary(torch.cat(sw_s_linf_all)),
            "up_l2_norm": _vec_summary(torch.cat(sw_up_l2_all)),
            "down_l2_norm": _vec_summary(torch.cat(sw_dn_l2_all)),
        },
        "vo_per_channel": {
            "total_kv_channels": int(torch.cat(vo_rho_all).numel()),
            "rho_l2": _vec_summary(torch.cat(vo_rho_all)),
            "norm_imb_l2": _vec_summary(torch.cat(vo_imb_all)),
            "abs_log_rho_l2": _vec_summary(torch.cat(vo_abs_log_all)),
            "scale_l2": _vec_summary(torch.cat(vo_s_l2_all)),
            "scale_linf": _vec_summary(torch.cat(vo_s_linf_all)),
        },
        "attention_summary": audit_hf_attention_imbalance(model, eps=eps),
        "per_layer": per_layer,
    }

    if compute_blocks and down_blk_per_layer:
        blk_keys = list(down_blk_per_layer[0].keys())
        out["down_proj_blk32_mean"] = {
            k: float(np.mean([d[k] for d in down_blk_per_layer])) for k in blk_keys
        }
        out["o_proj_blk32_mean"] = {
            k: float(np.mean([d[k] for d in o_blk_per_layer])) for k in blk_keys
        }

    return out


@torch.no_grad()
def rebalance_hf_swiglu_inplace(
    model: nn.Module,
    mode: str = "l2",
    clamp_scale: tuple[float, float] = (0.05, 20.0),
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Apply exact zero-loss per-channel SwiGLU (up_proj <-> down_proj) rebalancing in-place.

    Args:
        mode:
          - "l2":   s_i = sqrt(||W_down[:, i]||_2 / ||W_up[i, :]||_2)
          - "linf": s_i = sqrt(||W_down[:, i]||_inf / ||W_up[i, :]||_inf)
          - "down_l2_eq": s_i = ||W_down[:, i]||_2 / geom_mean(||W_down||_2)
          - "down_linf_eq": s_i = ||W_down[:, i]||_inf / geom_mean(||W_down||_inf)
          - "none": no-op
    """
    if mode == "none":
        return {"mode": "none"}
    check_swiglu_structure(model)

    s_min, s_max = clamp_scale
    all_scales = []
    num_clamped = 0

    for layer in model.model.layers:
        mlp = layer.mlp
        dtype_up = mlp.up_proj.weight.dtype
        dtype_dn = mlp.down_proj.weight.dtype
        dev_up = mlp.up_proj.weight.device
        dev_dn = mlp.down_proj.weight.device

        w_up = mlp.up_proj.weight.detach().to(torch.float64)      # [d_ff, d_model]
        w_down = mlp.down_proj.weight.detach().to(torch.float64)  # [d_model, d_ff]

        if mode == "l2":
            up_n = torch.sqrt(w_up.pow(2).sum(dim=1).clamp_min(0.0))
            dn_n = torch.sqrt(w_down.pow(2).sum(dim=0).clamp_min(0.0))
            s_raw = torch.sqrt((dn_n + eps) / (up_n + eps))
        elif mode == "linf":
            up_n = w_up.abs().max(dim=1).values
            dn_n = w_down.abs().max(dim=0).values
            s_raw = torch.sqrt((dn_n + eps) / (up_n + eps))
        elif mode == "down_l2_eq":
            dn_n = torch.sqrt(w_down.pow(2).sum(dim=0).clamp_min(0.0))
            gm = torch.exp(torch.log(dn_n + eps).mean())
            s_raw = (dn_n + eps) / gm
        elif mode == "down_linf_eq":
            dn_n = w_down.abs().max(dim=0).values
            gm = torch.exp(torch.log(dn_n + eps).mean())
            s_raw = (dn_n + eps) / gm
        else:
            raise ValueError(f"Unsupported SwiGLU rebalance mode: {mode}")

        s = s_raw.clamp(s_min, s_max)
        num_clamped += int(((s_raw < s_min) | (s_raw > s_max)).sum().item())
        inv_s = 1.0 / s
        all_scales.append(s.cpu())

        w_up_new = w_up * s[:, None]
        w_down_new = w_down * inv_s[None, :]

        mlp.up_proj.weight.copy_(w_up_new.to(device=dev_up, dtype=dtype_up))
        mlp.down_proj.weight.copy_(w_down_new.to(device=dev_dn, dtype=dtype_dn))

        if getattr(mlp.up_proj, "bias", None) is not None:
            b_up = mlp.up_proj.bias.detach().to(torch.float64)
            mlp.up_proj.bias.copy_((b_up * s).to(device=dev_up, dtype=mlp.up_proj.bias.dtype))

    cat_s = torch.cat(all_scales)
    summary = _vec_summary(cat_s)
    summary["mode"] = mode
    summary["num_clamped"] = num_clamped
    return summary


@torch.no_grad()
def permute_hf_swiglu_channels_inplace(
    model: nn.Module,
    sort_by: str = "down_linf",
    descending: bool = True,
) -> dict[str, Any]:
    """Apply exact zero-loss intermediate-channel permutation across SwiGLU projections.

    Permutes rows of gate_proj & up_proj (and their biases if present) and columns of
    down_proj identically in every layer, grouping similar-magnitude columns into the
    same GGUF row sub-blocks (16/32 elements) and super-blocks (256 elements).
    """
    if sort_by == "none":
        return {"sort_by": "none"}
    check_swiglu_structure(model)

    for layer in model.model.layers:
        mlp = layer.mlp
        w_down = mlp.down_proj.weight.detach().to(torch.float64)
        if sort_by == "down_linf":
            key = w_down.abs().max(dim=0).values
        elif sort_by == "down_l2":
            key = w_down.pow(2).sum(dim=0)
        else:
            raise ValueError(f"Unsupported sort_by: {sort_by}")

        perm = torch.argsort(key, descending=descending)
        perm_gate = perm.to(device=mlp.gate_proj.weight.device)
        perm_up = perm.to(device=mlp.up_proj.weight.device)
        perm_dn = perm.to(device=mlp.down_proj.weight.device)

        mlp.gate_proj.weight.copy_(mlp.gate_proj.weight.index_select(0, perm_gate))
        if getattr(mlp.gate_proj, "bias", None) is not None:
            mlp.gate_proj.bias.copy_(mlp.gate_proj.bias.index_select(0, perm_gate))

        mlp.up_proj.weight.copy_(mlp.up_proj.weight.index_select(0, perm_up))
        if getattr(mlp.up_proj, "bias", None) is not None:
            mlp.up_proj.bias.copy_(mlp.up_proj.bias.index_select(0, perm_up))

        mlp.down_proj.weight.copy_(mlp.down_proj.weight.index_select(1, perm_dn))

    return {"sort_by": sort_by, "descending": descending, "num_layers": len(model.model.layers)}


def _sanitize_path(p: Path | None) -> str | None:
    """Path for the report: relative to the working directory when inside it, else the last component only."""
    if p is None:
        return None
    absolute = Path(os.path.abspath(p))
    try:
        return absolute.relative_to(Path(os.path.abspath(Path.cwd()))).as_posix()
    except ValueError:
        return absolute.name


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Exact (zero-loss) SwiGLU and attention weight rebalancing of a Hugging Face causal LM"
    )
    parser.add_argument("--model-dir", type=Path, required=True, help="Input HF model directory")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output rebalanced HF model directory")
    parser.add_argument("--report-json", type=Path, default=None, help="Optional JSON audit report path")
    parser.add_argument(
        "--swiglu-mode",
        choices=["l2", "linf", "down_l2_eq", "down_linf_eq", "none"],
        default="l2",
        help="SwiGLU per-channel scaling mode",
    )
    parser.add_argument(
        "--sort-down-channels",
        choices=["none", "down_linf", "down_l2"],
        default="none",
        help="Zero-loss channel permutation of MLP intermediate channels after scaling",
    )
    parser.add_argument(
        "--include-attn",
        action="store_true",
        help="Also apply per-RoPE-plane QK and V/O gauge rebalancing",
    )
    parser.add_argument(
        "--vo-per-channel",
        action="store_true",
        help="Use per-channel (KV-head x d_head) V/O scaling when --include-attn is set",
    )
    parser.add_argument(
        "--skip-block-audit",
        action="store_true",
        help="Skip per-block dynamic range audit to speed up export",
    )
    parser.add_argument(
        "--no-verify-fp32",
        action="store_true",
        help="Skip FP32 equivalence check (NOT recommended)",
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    verify_fp32 = not args.no_verify_fp32
    dtype = torch.float32 if verify_fp32 else torch.bfloat16
    print(f"[part-c-g2] Loading {args.model_dir.name} on CPU ({dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir))
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir),
        dtype=dtype,
        low_cpu_mem_usage=True,
    ).eval()
    architecture = check_swiglu_structure(model)
    print(f"[part-c-g2] Architecture: {architecture}", flush=True)

    before = audit_hf_swiglu_and_vo(model, compute_blocks=not args.skip_block_audit)
    print(
        f"[audit BEFORE] SwiGLU norm_imb mean={before['swiglu']['norm_imb_l2']['mean']:.4f} "
        f"(med={before['swiglu']['norm_imb_l2']['median']:.4f}, max={before['swiglu']['norm_imb_l2']['max']:.4f}) | "
        f"VO_ch norm_imb mean={before['vo_per_channel']['norm_imb_l2']['mean']:.4f}",
        flush=True,
    )
    if "down_proj_blk32_mean" in before:
        db = before["down_proj_blk32_mean"]
        print(
            f"[blk32 BEFORE] down_proj crest={db['crest_mean']:.4f} p99={db['crest_p99']:.4f} "
            f"col_l2_ratio={db['col_l2_blk32_ratio_mean']:.4f} sim_q4_mse={db['sim_q4_rel_mse']:.6f}",
            flush=True,
        )

    input_ids = tokenizer(PROBE_TEXT, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        logits_before = model(input_ids=input_ids, use_cache=False).logits.clone()

    attn_scale_stats = None
    if args.include_attn:
        attn_scale_stats = rebalance_hf_attention_inplace(
            model,
            rebalance_qk=True,
            rebalance_vo=True,
            vo_per_channel=args.vo_per_channel,
        )
    swiglu_scale_stats = rebalance_hf_swiglu_inplace(model, mode=args.swiglu_mode)
    perm_stats = permute_hf_swiglu_channels_inplace(model, sort_by=args.sort_down_channels, descending=True)

    after = audit_hf_swiglu_and_vo(model, compute_blocks=not args.skip_block_audit)
    print(
        f"[audit AFTER ] SwiGLU norm_imb mean={after['swiglu']['norm_imb_l2']['mean']:.6e} "
        f"| VO_ch norm_imb mean={after['vo_per_channel']['norm_imb_l2']['mean']:.6e}",
        flush=True,
    )
    if "down_proj_blk32_mean" in after:
        da = after["down_proj_blk32_mean"]
        print(
            f"[blk32 AFTER ] down_proj crest={da['crest_mean']:.4f} p99={da['crest_p99']:.4f} "
            f"col_l2_ratio={da['col_l2_blk32_ratio_mean']:.4f} sim_q4_mse={da['sim_q4_rel_mse']:.6f}",
            flush=True,
        )

    with torch.no_grad():
        logits_after = model(input_ids=input_ids, use_cache=False).logits.clone()
    equiv = verify_logits_match(logits_before, logits_after)
    print(f"[verify] {json.dumps(equiv)}", flush=True)

    if verify_fp32:
        if equiv["top1_agreement_pct"] != 100.0:
            raise RuntimeError(f"FP32 equivalence failed: top1={equiv['top1_agreement_pct']}")
        if not equiv["mean_kl_nats"] < 1e-9:
            raise RuntimeError(f"FP32 equivalence failed: mean_kl={equiv['mean_kl_nats']}")
        print("[verify] PASSED mandatory FP32 equivalence check (top1==100.0%, mean_kl<1e-9)", flush=True)

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if dtype != torch.bfloat16:
            model = model.to(dtype=torch.bfloat16)
        print(f"[part-c-g2] Saving rebalanced BF16 model to {args.output_dir.name}...", flush=True)
        model.save_pretrained(str(args.output_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(args.output_dir))

    report = {
        "architecture": architecture,
        "model_type": getattr(model.config, "model_type", None),
        "model_dir": _sanitize_path(args.model_dir),
        "output_dir": _sanitize_path(args.output_dir),
        "swiglu_mode": args.swiglu_mode,
        "sort_down_channels": args.sort_down_channels,
        "include_attn": args.include_attn,
        "vo_per_channel": args.vo_per_channel if args.include_attn else False,
        "verify_dtype": str(dtype),
        "swiglu_scale_stats": swiglu_scale_stats,
        "perm_stats": perm_stats,
        "attn_scale_stats": attn_scale_stats,
        "audit_before": before,
        "audit_after": after,
        "equivalence": equiv,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[part-c-g2] Done in {report['elapsed_sec']}s", flush=True)
    return report


if __name__ == "__main__":
    main()
