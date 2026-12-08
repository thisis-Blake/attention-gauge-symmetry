"""Part C Track 2 (Part 2) — Experiment A: Offline Residual-Stream Orthogonal Rotation (R1, QuaRot-style) +/- down_l2_eq.

Applies an exact (zero-loss) offline orthogonal rotation Q (Q^T Q = I, computed in FP64)
to the residual stream (x -> Q x) of a decoder-only SwiGLU causal LM after folding every
RMSNorm diagonal gain gamma into its immediately following linear projections (resetting
gamma = 1.0):

  1. RMSNorm folding (exact; requires tie_word_embeddings == False):
       - input_layernorm.weight -> q_proj, k_proj, v_proj columns (biases untouched)
       - post_attention_layernorm.weight -> gate_proj, up_proj columns (biases untouched)
       - model.norm.weight -> lm_head columns (bias untouched)
  2. Global residual-stream orthogonal rotation (exact since RMSNorm(Q x; 1) = Q RMSNorm(x; 1)):
       - Writers (left-multiply by Q):
           embed_tokens <- E @ Q^T
           o_proj       <- Q @ W_O   (and b_O <- Q @ b_O if present)
           down_proj    <- Q @ W_down (and b_down <- Q @ b_down if present)
       - Readers (right-multiply by Q^T; biases untouched):
           q_proj, k_proj, v_proj, gate_proj, up_proj, lm_head <- W @ Q^T
  3. Optional SwiGLU down_l2_eq (commutes with Q because ||Q w||_2 = ||w||_2):
       - W_up   <- S @ W_up   (and b_up <- S * b_up if present)
       - W_down <- W_down @ S^{-1}

Orthogonal matrices:
  - d_model = 4096 (Llama-3.1-8B): exact normalized Walsh-Hadamard H_4096 / sqrt(4096).
  - d_model = 3584 (Qwen2.5-7B):   exact normalized global Hadamard (Paley H_28 (x) H_128) / sqrt(3584),
                                   or exact Haar QR random orthogonal matrix (--q-mode qr).

All temporary HF checkpoints, BF16 GGUFs, imatrix files, quantized GGUFs, and per-run state JSONs
are stored under <quant-audit-dir>/track2_part2_linalg/exp_a/. Sanitized logs are written to
results/part_c_logs/p2_*.log.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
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
    IMATRIX_CHUNKS,
    IMATRIX_CORPUS,
    LOGS_DIR,
    MODELS,
    NGL_FULL,
    NGL_HYBRID,
    RESULTS_DIR,
    ROOT_DIR,
    SCORED_PER_CHUNK,
    THREADS,
    TOOLS_IMAGE,
    Gpu,
    Paths,
    _FINAL_PPL_RE,
    _LAUNCHER,
    audit_outputs,
    log,
    parse_chunks,
    run_container,
    write_log,
)
from rebalance_quant_ab import verify_logits_match
from rebalance_swiglu_ab import (
    PROBE_TEXT,
    check_swiglu_structure,
    compute_row_block_metrics,
    rebalance_hf_swiglu_inplace,
)

EXP_A_VARIANTS = ("r1", "r1_down_l2_eq")
EXP_A_QUANTS: list[tuple[str, str, str]] = [
    ("plain", "Q2_K", "q2k"),
    ("plain", "Q3_K_S", "q3ks"),
    ("plain", "Q4_K_M", "q4km"),
    ("imat", "Q2_K", "q2k"),
    ("imat", "Q3_K_S", "q3ks"),
    ("imat", "Q4_K_M", "q4km"),
]


# ---------------------------------------------------------------------------------------------
# Exact Orthogonal Matrices (FP64)
# ---------------------------------------------------------------------------------------------

def sylvester_hadamard(n: int) -> torch.Tensor:
    """Return unnormalized Sylvester Walsh-Hadamard matrix of power-of-2 order n in FP64."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"n={n} is not a power of 2")
    H = torch.tensor([[1.0]], dtype=torch.float64)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H


def paley_hadamard_28() -> torch.Tensor:
    """Return exact unnormalized 28x28 Paley Type I Hadamard matrix over GF(27) in FP64.

    Uses F_3[x] / (x^3 + 2x + 1), which is irreducible over F_3 (q = 27 = 3 mod 4).
    """
    elems = [(a, b, c) for a in range(3) for b in range(3) for c in range(3)]

    def gf_sub(u: tuple[int, int, int], v: tuple[int, int, int]) -> tuple[int, int, int]:
        return ((u[0] - v[0]) % 3, (u[1] - v[1]) % 3, (u[2] - v[2]) % 3)

    def gf_mul(u: tuple[int, int, int], v: tuple[int, int, int]) -> tuple[int, int, int]:
        p = [0] * 5
        for i in range(3):
            for j in range(3):
                p[i + j] = (p[i + j] + u[i] * v[j]) % 3
        # x^3 = x + 2, x^4 = x^2 + 2x mod (x^3 + 2x + 1) over F_3
        p[2] = (p[2] + p[4]) % 3
        p[1] = (p[1] + 2 * p[4]) % 3
        p[1] = (p[1] + p[3]) % 3
        p[0] = (p[0] + 2 * p[3]) % 3
        return (p[0], p[1], p[2])

    squares = {gf_mul(e, e) for e in elems if e != (0, 0, 0)}
    assert len(squares) == 13
    chi = {e: (0 if e == (0, 0, 0) else (1 if e in squares else -1)) for e in elems}

    Q = torch.zeros((27, 27), dtype=torch.float64)
    for i, ei in enumerate(elems):
        for j, ej in enumerate(elems):
            Q[i, j] = float(chi[gf_sub(ei, ej)])

    H28 = torch.ones((28, 28), dtype=torch.float64)
    H28[1:, 0] = -1.0
    H28[1:, 1:] = Q + torch.eye(27, dtype=torch.float64)
    err = float((H28 @ H28.T - 28.0 * torch.eye(28, dtype=torch.float64)).abs().max().item())
    if err > 1e-12:
        raise RuntimeError(f"H28 failed orthogonality check: err={err}")
    return H28


def build_orthogonal_matrix(d_model: int, mode: str = "hadamard", seed: int = 42) -> tuple[torch.Tensor, str]:
    """Construct exact FP64 orthogonal matrix Q (Q^T Q = Q Q^T = I) of shape (d_model, d_model)."""
    if mode == "hadamard":
        if (d_model & (d_model - 1)) == 0:
            Q = sylvester_hadamard(d_model) / math.sqrt(float(d_model))
            desc = f"Walsh-Hadamard H_{d_model} / sqrt({d_model})"
        elif d_model % 28 == 0 and ((d_model // 28) & ((d_model // 28) - 1)) == 0:
            k = d_model // 28
            Q = torch.kron(paley_hadamard_28(), sylvester_hadamard(k)) / math.sqrt(float(d_model))
            desc = f"Paley-Sylvester Hadamard (H_28 (x) H_{k}) / sqrt({d_model})"
        else:
            raise ValueError(f"No built-in exact Hadamard construction for d_model={d_model}; use --q-mode qr")
    elif mode == "qr":
        gen = torch.Generator().manual_seed(seed)
        A = torch.randn((d_model, d_model), generator=gen, dtype=torch.float64)
        Q, R = torch.linalg.qr(A)
        signs = torch.sign(torch.diag(R))
        signs[signs == 0] = 1.0
        Q = Q * signs[None, :]
        desc = f"Haar QR random orthogonal Q_{d_model} (seed={seed})"
    else:
        raise ValueError(f"Unknown q_mode: {mode}")

    eye = torch.eye(d_model, dtype=torch.float64)
    err_l = float((Q.T @ Q - eye).abs().max().item())
    err_r = float((Q @ Q.T - eye).abs().max().item())
    if max(err_l, err_r) > 1e-11:
        raise RuntimeError(f"Orthogonality check failed for {desc}: err_l={err_l}, err_r={err_r}")
    return Q, desc


# ---------------------------------------------------------------------------------------------
# Pre-quantization Diagnostics & Transform
# ---------------------------------------------------------------------------------------------

def _matmul_rows_chunked_fp64(mat: torch.Tensor, rhs: torch.Tensor, chunk_rows: int = 16384) -> torch.Tensor:
    """Compute mat.to(fp64) @ rhs in row chunks to limit peak CPU RAM, returning mat.dtype."""
    out = torch.empty_like(mat)
    n_rows = mat.shape[0]
    for s in range(0, n_rows, chunk_rows):
        e = min(s + chunk_rows, n_rows)
        prod = mat[s:e].to(torch.float64) @ rhs
        out[s:e] = prod.to(dtype=mat.dtype)
    return out


@torch.no_grad()
def fold_rmsnorms_and_rotate_r1_inplace(model: nn.Module, Q: torch.Tensor) -> dict[str, Any]:
    """Fold all RMSNorm gains into following linear weights and apply residual rotation x -> Q x.

    Performs every matrix multiplication in FP64 and writes back to each parameter's dtype.
    """
    check_swiglu_structure(model)
    cfg = model.config
    if getattr(cfg, "tie_word_embeddings", True):
        raise RuntimeError("Refusing R1 rotation: config.tie_word_embeddings is True")
    if model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr():
        raise RuntimeError("Refusing R1 rotation: lm_head and embed_tokens share storage")

    d_model = int(cfg.hidden_size)
    if Q.shape != (d_model, d_model) or Q.dtype != torch.float64:
        raise ValueError(f"Expected FP64 Q of shape ({d_model}, {d_model}), got {Q.shape} {Q.dtype}")
    Qt = Q.T.contiguous()

    # Collect gamma statistics before folding
    gammas: list[torch.Tensor] = []
    for layer in model.model.layers:
        gammas.append(layer.input_layernorm.weight.detach().to(torch.float64))
        gammas.append(layer.post_attention_layernorm.weight.detach().to(torch.float64))
    gammas.append(model.model.norm.weight.detach().to(torch.float64))
    g_all = torch.cat(gammas)
    gamma_stats = {
        "min": float(g_all.min().item()),
        "p05": float(torch.quantile(g_all, 0.05).item()),
        "median": float(g_all.median().item()),
        "mean": float(g_all.mean().item()),
        "p95": float(torch.quantile(g_all, 0.95).item()),
        "max": float(g_all.max().item()),
        "num_negative": int((g_all < 0).sum().item()),
    }

    # 1. Embedding (writer): E <- E @ Q^T  (each row vector e -> Q e)
    emb = model.model.embed_tokens.weight
    emb.copy_(_matmul_rows_chunked_fp64(emb, Qt))

    # 2. Transformer layers
    for layer in model.model.layers:
        attn = layer.self_attn
        mlp = layer.mlp

        # Fold input_layernorm into q, k, v and right-multiply by Q^T
        g_in = layer.input_layernorm.weight.detach().to(torch.float64)
        for proj in (attn.q_proj, attn.k_proj, attn.v_proj):
            w = proj.weight.detach().to(torch.float64)
            w_new = (w * g_in[None, :]) @ Qt
            proj.weight.copy_(w_new.to(dtype=proj.weight.dtype))
            # Reader biases are untouched: W D_g Q^T (Q x) + b = W D_g x + b
        layer.input_layernorm.weight.fill_(1.0)

        # o_proj (writer): W_O <- Q @ W_O, b_O <- Q @ b_O
        w_o = attn.o_proj.weight.detach().to(torch.float64)
        attn.o_proj.weight.copy_((Q @ w_o).to(dtype=attn.o_proj.weight.dtype))
        if getattr(attn.o_proj, "bias", None) is not None:
            b_o = attn.o_proj.bias.detach().to(torch.float64)
            attn.o_proj.bias.copy_((Q @ b_o).to(dtype=attn.o_proj.bias.dtype))

        # Fold post_attention_layernorm into gate, up and right-multiply by Q^T
        g_post = layer.post_attention_layernorm.weight.detach().to(torch.float64)
        for proj in (mlp.gate_proj, mlp.up_proj):
            w = proj.weight.detach().to(torch.float64)
            w_new = (w * g_post[None, :]) @ Qt
            proj.weight.copy_(w_new.to(dtype=proj.weight.dtype))
        layer.post_attention_layernorm.weight.fill_(1.0)

        # down_proj (writer): W_down <- Q @ W_down, b_down <- Q @ b_down
        w_dn = mlp.down_proj.weight.detach().to(torch.float64)
        mlp.down_proj.weight.copy_((Q @ w_dn).to(dtype=mlp.down_proj.weight.dtype))
        if getattr(mlp.down_proj, "bias", None) is not None:
            b_dn = mlp.down_proj.bias.detach().to(torch.float64)
            mlp.down_proj.bias.copy_((Q @ b_dn).to(dtype=mlp.down_proj.bias.dtype))

    # 3. Final RMSNorm -> lm_head (reader): W_lm <- (W_lm * g_final) @ Q^T
    g_final = model.model.norm.weight.detach().to(torch.float64)
    lm_w = model.lm_head.weight
    # Scale rows in chunks then multiply by Qt
    out_lm = torch.empty_like(lm_w)
    chunk_rows = 16384
    for s in range(0, lm_w.shape[0], chunk_rows):
        e = min(s + chunk_rows, lm_w.shape[0])
        prod = (lm_w[s:e].to(torch.float64) * g_final[None, :]) @ Qt
        out_lm[s:e] = prod.to(dtype=lm_w.dtype)
    lm_w.copy_(out_lm)
    model.model.norm.weight.fill_(1.0)

    return {"gamma_before_fold": gamma_stats}


@torch.no_grad()
def audit_projections(model: nn.Module, model_key: str) -> dict[str, Any]:
    """Compute pre/post-transform block metrics across projections and super-weight diagnostics."""
    proj_specs = [
        ("q_proj", lambda ly: ly.self_attn.q_proj.weight),
        ("k_proj", lambda ly: ly.self_attn.k_proj.weight),
        ("v_proj", lambda ly: ly.self_attn.v_proj.weight),
        ("o_proj", lambda ly: ly.self_attn.o_proj.weight),
        ("gate_proj", lambda ly: ly.mlp.gate_proj.weight),
        ("up_proj", lambda ly: ly.mlp.up_proj.weight),
        ("down_proj", lambda ly: ly.mlp.down_proj.weight),
    ]
    keep_keys = (
        "col_l2_blk32_ratio_mean",
        "col_l2_blk32_ratio_p99",
        "col_l2_blk32_ratio_max",
        "col_linf_blk32_ratio_mean",
        "crest_mean",
        "crest_p99",
        "crest_max",
        "sb256_span_ratio_mean",
        "sim_q2_rel_mse",
        "sim_q4_rel_mse",
    )

    proj_means: dict[str, dict[str, float]] = {}
    for pname, getter in proj_specs:
        rows = []
        max_abs_layers = []
        for ly in model.model.layers:
            w = getter(ly)
            rows.append(compute_row_block_metrics(w, block_size=32))
            max_abs_layers.append(float(w.detach().abs().max().item()))
        agg = {k: float(np.mean([r[k] for r in rows])) for k in keep_keys}
        agg["layer_max_abs_mean"] = float(np.mean(max_abs_layers))
        agg["layer_max_abs_max"] = float(np.max(max_abs_layers))
        proj_means[pname] = agg

    down_per_layer_max = [
        float(ly.mlp.down_proj.weight.detach().abs().max().item()) for ly in model.model.layers
    ]
    out: dict[str, Any] = {
        "projections_blk32_mean": proj_means,
        "down_proj_max_abs_per_layer": down_per_layer_max,
    }

    if model_key == "llama31_8b":
        w1 = model.model.layers[1].mlp.down_proj.weight.detach().to(torch.float64)
        out["llama_layer1_super_weight"] = {
            "w_788_2427": float(w1[788, 2427].item()),
            "col_2427_max_abs": float(w1[:, 2427].abs().max().item()),
            "col_2427_l2": float(torch.linalg.vector_norm(w1[:, 2427], ord=2).item()),
            "row_788_max_abs": float(w1[788, :].abs().max().item()),
            "layer1_max_abs": float(w1.abs().max().item()),
            "layer1_median_abs": float(w1.abs().median().item()),
            "col_2427_max_over_layer_med": float(w1[:, 2427].abs().max().item() / (w1.abs().median().item() + 1e-12)),
        }
    return out


@torch.no_grad()
def capture_probe_logits_and_residuals(model: nn.Module, input_ids: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run FP32 forward pass on probe prompt, recording logits and residual-stream stats."""
    res_stats: dict[str, dict[str, float]] = {}
    hooks = []
    probe_layers = sorted({0, 1, len(model.model.layers) // 2, len(model.model.layers) - 1})

    def make_hook(li: int):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            hf = h.detach().to(torch.float64).reshape(-1, h.shape[-1])  # [T, d]
            ch_rms = hf.pow(2).mean(dim=0).sqrt()
            # Excess kurtosis across channels per token, averaged over tokens
            mu = hf.mean(dim=-1, keepdim=True)
            xc = hf - mu
            var = xc.pow(2).mean(dim=-1) + 1e-24
            kurt = (xc.pow(4).mean(dim=-1) / var.pow(2)) - 3.0
            res_stats[f"layer_{li}"] = {
                "max_abs": float(hf.abs().max().item()),
                "rms": float(hf.pow(2).mean().sqrt().item()),
                "ch0_rms": float(ch_rms[0].item()),
                "ch_rms_median": float(ch_rms.median().item()),
                "ch_rms_max": float(ch_rms.max().item()),
                "ch_rms_max_over_median": float((ch_rms.max() / (ch_rms.median() + 1e-12)).item()),
                "excess_kurtosis_mean": float(kurt.mean().item()),
                "excess_kurtosis_max": float(kurt.max().item()),
            }
        return _hook

    for li in probe_layers:
        hooks.append(model.model.layers[li].register_forward_hook(make_hook(li)))
    try:
        logits = model(input_ids=input_ids, use_cache=False).logits.clone()
    finally:
        for hk in hooks:
            hk.remove()
    return logits, res_stats


# ---------------------------------------------------------------------------------------------
# Workspace Paths for Part 2 Experiment A
# ---------------------------------------------------------------------------------------------

class ExpAPaths(Paths):
    def __init__(self, quant_audit_dir: Path) -> None:
        super().__init__(quant_audit_dir)
        self.work_root = self.qa / "track2_part2_linalg"
        self.exp_dir = self.work_root / "exp_a"
        self.state_dir = self.exp_dir / "state"

    def hf_out(self, m: str, v: str) -> Path:
        return self.exp_dir / f"{m}_{v}_hf"

    def bf16(self, m: str, v: str) -> Path:
        return self.exp_dir / f"{m}_{v}_bf16.gguf"

    def imatrix(self, m: str, v: str) -> Path:
        return self.exp_dir / f"{m}_{v}.imatrix.gguf"

    def quant(self, m: str, v: str, mode: str, tag: str) -> Path:
        return self.exp_dir / f"{m}_{v}_{mode}_{tag}.gguf"

    def state(self, name: str) -> Path:
        return self.state_dir / f"{name}.json"


def save_state(paths: ExpAPaths, name: str, record: dict[str, Any]) -> None:
    paths.state_dir.mkdir(parents=True, exist_ok=True)
    tmp = paths.state(name).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    tmp.replace(paths.state(name))


def load_state(paths: ExpAPaths, name: str) -> dict[str, Any] | None:
    p = paths.state(name)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fail(what: str, text: str, log_rel: str) -> None:
    tail = "\n".join(text.splitlines()[-25:])
    log(f"[error] {what} failed; log: {log_rel}\n{tail}")
    raise RuntimeError(f"{what} failed")


# ---------------------------------------------------------------------------------------------
# Pipeline Steps
# ---------------------------------------------------------------------------------------------

def step_transform(paths: ExpAPaths, m: str, variants: list[str], q_mode: str, seed: int) -> None:
    """Load orig HF checkpoint in FP32 once, transform each requested variant, gate in FP32, save BF16."""
    todo = [v for v in variants if not (paths.hf_out(m, v).exists() and load_state(paths, f"transform_{m}_{v}") is not None)]
    if not todo:
        log(f"[skip] transform {m}: all requested variants already built")
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    orig_hf = paths.hf(m, "orig")
    tokenizer = AutoTokenizer.from_pretrained(str(orig_hf))
    input_ids = tokenizer(PROBE_TEXT, return_tensors="pt")["input_ids"]
    n_probe_tokens = int(input_ids.shape[1])

    for v in todo:
        t0 = time.time()
        log(f"[run ] transform {m}/{v}: loading {orig_hf.name} in FP32 (probe={n_probe_tokens} tok)")
        model = AutoModelForCausalLM.from_pretrained(
            str(orig_hf),
            dtype=torch.float32,
            low_cpu_mem_usage=True,
        ).eval()

        d_model = int(model.config.hidden_size)
        Q, q_desc = build_orthogonal_matrix(d_model, mode=q_mode, seed=seed)
        eye = torch.eye(d_model, dtype=torch.float64)
        ortho_err = float((Q.T @ Q - eye).abs().max().item())

        audit_before = audit_projections(model, m)
        logits_before, res_before = capture_probe_logits_and_residuals(model, input_ids)

        fold_info = fold_rmsnorms_and_rotate_r1_inplace(model, Q)
        swiglu_stats = None
        if v == "r1_down_l2_eq":
            swiglu_stats = rebalance_hf_swiglu_inplace(model, mode="down_l2_eq")
        elif v != "r1":
            raise ValueError(f"Unknown variant: {v}")

        audit_after = audit_projections(model, m)
        logits_after, res_after = capture_probe_logits_and_residuals(model, input_ids)
        equiv = verify_logits_match(logits_before, logits_after)

        log(
            f"[gate] {m}/{v}: max|dlogit|={equiv['max_abs_logit_diff']:.3e} "
            f"mean_kl={equiv['mean_kl_nats']:.3e} top1={equiv['top1_agreement_pct']:.2f}%"
        )
        if equiv["max_abs_logit_diff"] >= 1e-3:
            raise RuntimeError(f"FP32 gate FAILED for {m}/{v}: max_abs_logit_diff={equiv['max_abs_logit_diff']}")
        if equiv["mean_kl_nats"] >= 1e-8:
            raise RuntimeError(f"FP32 gate FAILED for {m}/{v}: mean_kl_nats={equiv['mean_kl_nats']}")
        if equiv["top1_agreement_pct"] != 100.0:
            raise RuntimeError(f"FP32 gate FAILED for {m}/{v}: top1={equiv['top1_agreement_pct']}")
        log(f"[pass] {m}/{v}: PASSED mandatory FP32 equivalence gate!")

        if m == "llama31_8b":
            sw_b = audit_before["llama_layer1_super_weight"]
            sw_a = audit_after["llama_layer1_super_weight"]
            log(
                f"[diag] L1 super-weight: W[788,2427]={sw_b['w_788_2427']:.6f} -> {sw_a['w_788_2427']:.6f} | "
                f"col2427 max_abs={sw_b['col_2427_max_abs']:.6f} -> {sw_a['col_2427_max_abs']:.6f} | "
                f"L1 max_abs={sw_b['layer1_max_abs']:.6f} -> {sw_a['layer1_max_abs']:.6f}"
            )
        for pn in ("q_proj", "k_proj", "gate_proj", "up_proj", "down_proj"):
            pb = audit_before["projections_blk32_mean"][pn]
            pa = audit_after["projections_blk32_mean"][pn]
            log(
                f"[diag] {pn:9s}: col_l2_blk32={pb['col_l2_blk32_ratio_mean']:.3f}->{pa['col_l2_blk32_ratio_mean']:.3f} "
                f"crest={pb['crest_mean']:.3f}->{pa['crest_mean']:.3f} "
                f"sim_q2={pb['sim_q2_rel_mse']:.5f}->{pa['sim_q2_rel_mse']:.5f}"
            )

        out_dir = paths.hf_out(m, v)
        tmp_dir = out_dir.with_name(out_dir.name + ".tmp")
        if tmp_dir.exists():
            import shutil
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        model = model.to(dtype=torch.bfloat16)
        log(f"[save] {m}/{v}: saving BF16 HF checkpoint -> {out_dir.name}")
        model.save_pretrained(str(tmp_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(tmp_dir))
        if out_dir.exists():
            import shutil
            shutil.rmtree(out_dir)
        tmp_dir.replace(out_dir)

        rec = {
            "model": m,
            "variant": v,
            "q_mode": q_mode,
            "q_description": q_desc,
            "q_ortho_max_abs_err": ortho_err,
            "tie_word_embeddings": bool(model.config.tie_word_embeddings),
            "probe_tokens": n_probe_tokens,
            "equivalence_fp32": equiv,
            "fold_info": fold_info,
            "swiglu_scale_stats": swiglu_stats,
            "audit_before": audit_before,
            "audit_after": audit_after,
            "residual_probe_before": res_before,
            "residual_probe_after": res_after,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        save_state(paths, f"transform_{m}_{v}", rec)
        log(f"[done] transform {m}/{v} in {rec['elapsed_sec']}s")

        del model, Q, logits_before, logits_after
        gc.collect()


def step_convert(paths: ExpAPaths, m: str, v: str) -> None:
    out = paths.bf16(m, v)
    if out.exists():
        log(f"[skip] convert {out.name} exists")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.gguf")
    what = f"p2 convert {m}/{v}"
    log(f"[run ] {what} -> {out.name}")
    cmd = [
        sys.executable, "-I", "-c", _LAUNCHER, str(CONVERTER),
        str(paths.hf_out(m, v)), "--outtype", "bf16", "--outfile", str(tmp),
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(THREADS))
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(ROOT_DIR))
    text = proc.stdout + "\n--- STDERR ---\n" + proc.stderr
    log_rel = write_log(paths, LOGS_DIR / f"p2_exp_a_{m}_{v}_convert.log", text)
    if proc.returncode != 0 or not tmp.exists():
        fail(what, text, log_rel)
    tmp.replace(out)
    log(f"[done] {what} ({round(time.time() - t0, 1)}s, {out.stat().st_size / 1e9:.2f} GB)")


def step_imatrix(paths: ExpAPaths, gpu: Gpu, m: str, v: str) -> None:
    out = paths.imatrix(m, v)
    run_name = f"p2_exp_a_{m}_{v}_imatrix"
    if out.exists() and load_state(paths, run_name) is not None:
        log(f"[skip] imatrix {out.name} exists")
        return
    tmp = out.with_name(f"{m}_{v}.imatrix.tmp.gguf")
    what = f"p2 imatrix {m}/{v}"
    log(f"[run ] {what} (-ngl {NGL_HYBRID} hybrid, {IMATRIX_CHUNKS} chunks x {CTX})")
    args = [
        "-v", f"{paths.exp_dir}:/work", "-v", f"{DATA_DIR}:/data:ro",
        "--entrypoint", "/app/llama-imatrix", TOOLS_IMAGE,
        "-m", f"/work/{paths.bf16(m, v).name}", "-f", f"/data/{IMATRIX_CORPUS}",
        "-o", f"/work/{tmp.name}", "--output-format", "gguf",
        "--chunks", str(IMATRIX_CHUNKS), "-c", str(CTX),
        "-ngl", NGL_HYBRID, "-fa", "on", "-t", str(THREADS),
    ]
    rc, text, elapsed, peak = run_container(args, what, gpu)
    log_rel = write_log(paths, LOGS_DIR / f"{run_name}.log", text)
    if rc != 0 or not tmp.exists():
        fail(what, text, log_rel)
    tmp.replace(out)
    m_ppl = _FINAL_PPL_RE.search(text)
    record = {
        "run_name": run_name,
        "calib_corpus": f"data/{IMATRIX_CORPUS}",
        "chunks": IMATRIX_CHUNKS,
        "ctx_size": CTX,
        "calib_ppl": float(m_ppl.group(1)) if m_ppl else None,
        "calib_ppl_stderr": float(m_ppl.group(2)) if m_ppl else None,
        "ngl": NGL_HYBRID,
        "elapsed_sec": elapsed,
        "peak_vram_mib": peak,
        "log_file": log_rel,
    }
    save_state(paths, run_name, record)
    log(f"[done] {what} ({elapsed}s) calib PPL={record['calib_ppl']} peak VRAM {peak} MiB")


def step_quantize(paths: ExpAPaths, m: str, v: str, mode: str, qtype: str, tag: str, threads: int) -> None:
    out = paths.quant(m, v, mode, tag)
    run_name = f"p2_exp_a_{m}_{v}_{mode}_{tag}_quantize"
    if out.exists() and load_state(paths, run_name) is not None:
        log(f"[skip] quantize {out.name} exists")
        return
    tmp = out.with_name(out.stem + ".tmp.gguf")
    what = f"p2 quantize {m}/{v}/{mode}/{qtype}"
    log(f"[run ] {what}")
    args = ["-v", f"{paths.exp_dir}:/work", "--entrypoint", "/app/llama-quantize", TOOLS_IMAGE]
    if mode == "imat":
        args += ["--imatrix", f"/work/{paths.imatrix(m, v).name}"]
    args += [f"/work/{paths.bf16(m, v).name}", f"/work/{tmp.name}", qtype, str(threads)]
    rc, text, elapsed, _ = run_container(args, what, None)
    log_rel = write_log(paths, LOGS_DIR / f"{run_name}.log", text)
    if rc != 0 or not tmp.exists():
        fail(what, text, log_rel)
    tmp.replace(out)
    record = {
        "run_name": run_name,
        "type": qtype,
        "imatrix": mode == "imat",
        "size_bytes": out.stat().st_size,
        "disk_gb": round(out.stat().st_size / 1e9, 3),
        "elapsed_sec": elapsed,
        "log_file": log_rel,
    }
    save_state(paths, run_name, record)
    log(f"[done] {what} ({elapsed}s, {record['disk_gb']} GB)")


def step_eval(paths: ExpAPaths, gpu: Gpu, m: str, v: str, label: str, gguf: Path, corpus: str, ngl: str) -> None:
    run_name = f"p2_exp_a_{m}_{corpus}_{v}_{label}"
    if load_state(paths, run_name) is not None:
        log(f"[skip] eval {run_name} recorded")
        return
    if not gguf.exists():
        raise RuntimeError(f"eval {run_name}: {gguf.name} is missing")
    what = f"p2 eval {m}/{corpus}/{v}/{label}"
    log(f"[run ] {what} (-ngl {ngl})")
    args = [
        "-v", f"{paths.exp_dir}:/work:ro",
        "-v", f"{paths.kld_dir}:/kld:ro",
        "-v", f"{DATA_DIR}:/data:ro",
        "--entrypoint", "/app/llama", EVAL_IMAGE,
        "perplexity", "-m", f"/work/{gguf.name}", "-f", f"/data/{CORPORA[corpus]}",
        "--chunks", str(CHUNKS), "-c", str(CTX),
        "--kl-divergence-base", f"/kld/{paths.kld(m, corpus).name}", "--kl-divergence",
        "-ngl", ngl, "-fa", "on", "-t", str(THREADS),
    ]
    rc, text, elapsed, peak = run_container(args, what, gpu)
    log_rel = write_log(paths, LOGS_DIR / f"{run_name}.log", text)
    if rc != 0:
        fail(what, text, log_rel)
    parsed = parse_perplexity_output(text)
    chunks = parse_chunks(text)
    if "mean_kld" not in parsed or len(chunks["cum_mean_kld"]) != CHUNKS:
        fail(f"{what} (parse: {len(chunks['cum_mean_kld'])} chunk rows)", text, log_rel)
    for key in ("vram_breakdown", "vram_model_gb", "vram_kv_gb", "vram_compute_gb", "vram_total_gb", "model_path"):
        parsed.pop(key, None)
    parsed.update({
        "run_name": run_name,
        "model": m,
        "variant": v,
        "label": label,
        "corpus": corpus,
        "corpus_file": f"data/{CORPORA[corpus]}",
        "ngl": ngl,
        "gguf": gguf.name,
        "size_bytes": gguf.stat().st_size,
        "disk_gb": round(gguf.stat().st_size / 1e9, 3),
        "elapsed_sec": elapsed,
        "peak_vram_mib": peak,
        "log_file": log_rel,
        "chunks": chunks,
    })
    save_state(paths, run_name, parsed)
    log(
        f"[done] {what} ({elapsed}s) PPL={parsed.get('ppl')} MeanKLD={parsed.get('mean_kld')} "
        f"MedKLD={parsed.get('median_kld')} p999={parsed.get('p999_kld')} "
        f"Top1={parsed.get('same_top1_pct')} peak VRAM {peak} MiB"
    )


def run_pipeline(
    paths: ExpAPaths,
    gpu: Gpu | None,
    models: list[str],
    variants: list[str],
    steps: set[str],
    q_mode: str,
    seed: int,
    quant_jobs: int,
    quant_threads: int,
) -> None:
    need_gpu = steps & {"imatrix", "eval", "bf16_check"}
    if need_gpu and gpu is None:
        raise SystemExit("GPU steps need ROUTH_GPU")

    if "transform" in steps:
        for m in models:
            step_transform(paths, m, variants, q_mode=q_mode, seed=seed)

    if "convert" in steps:
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(step_convert, paths, m, v) for m in models for v in variants]
            for f in futs:
                f.result()

    if "bf16_check" in steps:
        assert gpu is not None
        for m in models:
            for v in variants:
                step_eval(paths, gpu, m, v, "bf16", paths.bf16(m, v), "wiki", NGL_HYBRID)

    pool = ThreadPoolExecutor(max_workers=quant_jobs)
    qf: dict[tuple[str, str, str, str], Future[None]] = {}

    def submit_mode(m: str, v: str, mode_wanted: str) -> None:
        if "quantize" not in steps:
            return
        for mode, qtype, tag in EXP_A_QUANTS:
            if mode == mode_wanted and (m, v, mode, tag) not in qf:
                qf[(m, v, mode, tag)] = pool.submit(step_quantize, paths, m, v, mode, qtype, tag, quant_threads)

    try:
        # Start plain quantizes immediately while imatrix runs on GPU
        for m in models:
            for v in variants:
                submit_mode(m, v, "plain")

        if "imatrix" in steps:
            assert gpu is not None
            for m in models:
                for v in variants:
                    step_imatrix(paths, gpu, m, v)
                    submit_mode(m, v, "imat")
        else:
            for m in models:
                for v in variants:
                    submit_mode(m, v, "imat")

        if "eval" in steps:
            assert gpu is not None
            for m in models:
                for mode, _qtype, tag in EXP_A_QUANTS:
                    for v in variants:
                        f = qf.get((m, v, mode, tag))
                        if f is not None:
                            f.result()
                        for corpus in CORPORA:
                            step_eval(paths, gpu, m, v, f"{mode}_{tag}", paths.quant(m, v, mode, tag), corpus, NGL_FULL)
        for f in qf.values():
            f.result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment A: Offline R1 Hadamard Rotation +/- down_l2_eq")
    parser.add_argument(
        "--quant-audit-dir",
        type=Path,
        default=Path(os.environ.get("ROUTH_QUANT_AUDIT_DIR", str(ROOT_DIR / "models" / "quant-audit"))),
    )
    parser.add_argument("--models", default="llama31_8b", help="comma-separated keys: llama31_8b,qwen25_7b")
    parser.add_argument("--variants", default="r1,r1_down_l2_eq", help="comma-separated: r1,r1_down_l2_eq")
    parser.add_argument(
        "--steps",
        default="transform,convert,bf16_check,imatrix,quantize,eval",
        help="comma-separated steps",
    )
    parser.add_argument("--q-mode", choices=["hadamard", "qr"], default="hadamard")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quant-jobs", type=int, default=2)
    parser.add_argument("--quant-threads", type=int, default=16)
    parser.add_argument("--min-free-mib", type=int, default=7500)
    parser.add_argument("--kill-free-mib", type=int, default=600)
    parser.add_argument("--max-use-mib", type=int, default=7000)
    parser.add_argument("--wait-max-sec", type=int, default=1200)
    args = parser.parse_args()

    valid_steps = {"transform", "convert", "bf16_check", "imatrix", "quantize", "eval"}
    steps = {s.strip() for s in args.steps.split(",") if s.strip()}
    if steps - valid_steps:
        raise SystemExit(f"unknown steps: {sorted(steps - valid_steps)}")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in MODELS:
            raise SystemExit(f"unknown model: {m}")
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    for v in variants:
        if v not in EXP_A_VARIANTS:
            raise SystemExit(f"unknown variant: {v}")

    paths = ExpAPaths(args.quant_audit_dir)
    gpu_uuid = os.environ.get("ROUTH_GPU")
    gpu = None
    if gpu_uuid:
        deny = [d.strip() for d in os.environ.get("ROUTH_GPU_DENY", "").split(",") if d.strip()]
        gpu = Gpu(gpu_uuid, deny, args.min_free_mib, args.kill_free_mib, args.max_use_mib, args.wait_max_sec)
        log(f"[gpu ] using one {gpu.name}; need {args.min_free_mib} MiB free; max_use={args.max_use_mib} MiB")

    t0 = time.time()
    run_pipeline(paths, gpu, models, variants, steps, args.q_mode, args.seed, args.quant_jobs, args.quant_threads)
    log(f"[time] Experiment A finished in {round((time.time() - t0) / 60, 2)} min")

    # Audit new logs for path/UUID leaks
    p2_logs = sorted(LOGS_DIR.glob("p2_exp_a_*.log"))
    problems = audit_outputs(paths, gpu_uuid, p2_logs)
    if problems:
        for p in problems:
            log(f"[audit] {p}")
        raise SystemExit("Sanitization audit failed on p2_exp_a logs!")
    log(f"[audit] {len(p2_logs)} p2_exp_a logs clean (no private paths or GPU UUIDs)")


if __name__ == "__main__":
    main()
