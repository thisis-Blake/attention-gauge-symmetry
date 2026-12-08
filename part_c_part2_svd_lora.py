"""Part C Track 2 (Part 2) — Experiment B: SVD Low-Rank Matrix Split via Native llama.cpp --lora.

Tests two activation-weighted SVD residual / split strategies on Llama-3.1-8B (Q2_K + imatrix
and Q3_K_S + imatrix), evaluated in unmodified llama.cpp via `llama-perplexity --lora <adapter.gguf>`:

  Arm B1 (Post-quant weighted SVD residual — QERA/LoRC style):
    - Dequantize existing `orig + imatrix` Q2_K and Q3_K_S `ffn_down` tensors back to FP64 (W_hat).
    - Compute quantization error E = W_orig - W_hat.
    - Weight columns by activation RMS d_act = sqrt(in_sum2 / counts) from `orig.imatrix.gguf`.
    - Compute exact top-r left singular vectors U_r of E @ diag(d_act), then set
        A = U_r  (shape [d_out, r]),   B = U_r^T @ E  (shape [r, d_in]).
      Algebraically B == Sigma_r @ V_r^T @ diag(d_act)^{-1} identically, achieving the exact
      Eckart-Young global minimum of ||(E - A @ B) diag(d_act)||_F^2 without dividing by small d_act.
    - Balance per-component L2 norms between A and B for optimal FP16 dynamic range, export as
      an FP16 GGUF LoRA adapter (`blk.{L}.ffn_down.weight.lora_a` = B_bal, `.lora_b` = A_bal,
      `adapter.lora.alpha = float(r)` so alpha/r == 1.0).
    - Sweeps:
        * all 32 layers (`all32`), r in {16, 32}
        * last 5 layers + Layer 1 (`l1_last5` = [1, 27, 28, 29, 30, 31]), r in {16, 32}

  Arm B2 (2-step alternating SVD-peel + quantize — SVDQuant style):
    - Peel top-r (r = 32) activation-weighted SVD A_0 @ B_0 from W_orig BEFORE quantization:
        W_base = W_orig - A_0 @ B_0 = (I - U_0 U_0^T) W_orig.
    - Write modified BF16 GGUF (identical to orig_bf16 except ffn_down replaced by BF16 W_base)
      and quantize to Q2_K and Q3_K_S using `orig.imatrix.gguf` (exact input distribution when
      W_base + A_0 B_0 == W_orig).
    - Refit (A_1, B_1) via top-r weighted SVD of total residual E_1 = W_orig - dequant(W_base_q),
      export FP16 GGUF LoRA adapter, and evaluate with `--lora` on both `all32` and grafted `l1_last5`.

All temporary GGUFs, LoRA adapters, and state JSONs are stored under
<quant-audit-dir>/track2_part2_linalg/exp_b/. Sanitized logs are written to
results/part_c_logs/p2_exp_b_*.log.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from part_c_eval import parse_perplexity_output
from part_c_g2_multimodel import (
    CHUNKS,
    CORPORA,
    CTX,
    DATA_DIR,
    EVAL_IMAGE,
    GGUF_PY_DIR,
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
    _UUID_RE,
    audit_outputs,
    log,
    paired_chunks,
    parse_chunks,
    run_container,
    write_log,
)

if str(GGUF_PY_DIR) not in sys.path:
    sys.path.insert(0, str(GGUF_PY_DIR))
import gguf  # type: ignore[import-not-found]
from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter  # type: ignore[import-not-found]
from gguf.quants import dequantize, quantize as gguf_quantize  # type: ignore[import-not-found]

MODEL_KEY = "llama31_8b"
N_LAYERS = 32
LAYER_SETS: dict[str, list[int]] = {
    "all32": list(range(N_LAYERS)),
    "l1_last5": [1, 27, 28, 29, 30, 31],
}
TARGET_QUANTS: list[tuple[str, str]] = [
    ("Q2_K", "q2k"),
    ("Q3_K_S", "q3ks"),
]


class ExpBPaths(Paths):
    def __init__(self, quant_audit_dir: Path, b2_scratch_dir: Path | None = None) -> None:
        super().__init__(quant_audit_dir)
        self.work_root = self.qa / "track2_part2_linalg"
        self.exp_dir = self.work_root / "exp_b"
        self.b2_dir = b2_scratch_dir.resolve() if b2_scratch_dir is not None else self.exp_dir
        self.state_dir = self.exp_dir / "state"

    def orig_bf16(self) -> Path:
        return self.gdir(MODEL_KEY) / f"{MODEL_KEY}_orig_bf16.gguf"

    def orig_imatrix(self) -> Path:
        return self.gdir(MODEL_KEY) / f"{MODEL_KEY}_orig.imatrix.gguf"

    def orig_quant(self, tag: str) -> Path:
        return self.gdir(MODEL_KEY) / f"{MODEL_KEY}_orig_imat_{tag}.gguf"

    def peel_bf16(self, rank: int) -> Path:
        return self.b2_dir / f"{MODEL_KEY}_svdpeel_r{rank}_bf16.gguf"

    def peel_quant(self, rank: int, tag: str, layer_set: str = "all32") -> Path:
        if layer_set == "all32":
            return self.b2_dir / f"{MODEL_KEY}_svdpeel_r{rank}_imat_{tag}.gguf"
        return self.b2_dir / f"{MODEL_KEY}_svdpeel_{layer_set}_r{rank}_imat_{tag}.gguf"

    def lora(self, arm: str, tag: str, layer_set: str, rank: int) -> Path:
        return self.exp_dir / f"{MODEL_KEY}_{arm}_{tag}_{layer_set}_r{rank}_f16.lora.gguf"

    def state(self, name: str) -> Path:
        return self.state_dir / f"{name}.json"


def save_state(paths: ExpBPaths, name: str, record: dict[str, Any]) -> None:
    paths.state_dir.mkdir(parents=True, exist_ok=True)
    tmp = paths.state(name).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    tmp.replace(paths.state(name))


def load_state(paths: ExpBPaths, name: str) -> dict[str, Any] | None:
    p = paths.state(name)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fail(what: str, text: str, log_rel: str) -> None:
    tail = "\n".join(text.splitlines()[-25:])
    log(f"[error] {what} failed; log: {log_rel}\n{tail}")
    raise RuntimeError(f"{what} failed")


# ---------------------------------------------------------------------------------------------
# Exact Activation-Weighted Low-Rank SVD Core
# ---------------------------------------------------------------------------------------------

def load_imatrix_rms(imat_path: Path) -> dict[int, np.ndarray]:
    """Load d_act[L] = sqrt(in_sum2 / counts) for blk.{L}.ffn_down.weight in FP64."""
    r = GGUFReader(imat_path)
    raw = {t.name: np.array(t.data, dtype=np.float64).reshape(-1) for t in r.tensors}
    out: dict[int, np.ndarray] = {}
    for L in range(N_LAYERS):
        k = f"blk.{L}.ffn_down.weight"
        mean_sq = raw[k + ".in_sum2"] / raw[k + ".counts"][0]
        out[L] = np.sqrt(np.maximum(mean_sq, 0.0))
    return out


def top_weighted_left_singular_vectors(E: np.ndarray, d_act: np.ndarray, max_rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Return exact top-`max_rank` left singular vectors U (d_out, max_rank) and eigenvalues of (E D)(E D)^T."""
    EW_t = torch.from_numpy(np.asarray(E, dtype=np.float64)) * torch.from_numpy(np.asarray(d_act, dtype=np.float64))[None, :]
    G_t = EW_t @ EW_t.T
    evals_t, evecs_t = torch.linalg.eigh(G_t)
    # torch.linalg.eigh returns ascending eigenvalues
    top_evals = evals_t[-max_rank:].flip(0).clamp_min(0.0).numpy()
    top_evecs = evecs_t[:, -max_rank:].flip(1).numpy()
    return top_evecs, top_evals


def weighted_low_rank_from_basis(
    E: np.ndarray,
    d_act: np.ndarray,
    U_max: np.ndarray,
    evals_max: np.ndarray,
    rank: int,
    verify_unscaled_identity: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Build balanced FP16 rank-r LoRA factors from precomputed top left singular vectors U_max.

    Given top-r orthonormal left singular vectors U_r of E @ diag(d_act):
      - Optimal right factor is B = U_r^T @ E (algebraically equal to Sigma_r V_r^T D^{-1}, with zero
        division by d_act!).
      - Balances each component k so ||A_bal[:, k]||_2 == ||B_bal[k, :]||_2 before casting to FP16.

    Returns:
      A_bal_f16: float16 array of shape (d_out, rank) -> GGUF `.lora_b`
      B_bal_f16: float16 array of shape (rank, d_in)  -> GGUF `.lora_a`
      metrics:   exact weighted/unweighted error and FP16 rounding diagnostics
    """
    E64 = np.asarray(E, dtype=np.float64)
    d64 = np.asarray(d_act, dtype=np.float64)
    e_sq = d64 * d64

    U_r = U_max[:, :rank]
    top_evals = evals_max[:rank]

    # Optimal unscaled right factor B = U_r^T @ E  (shape [rank, d_in])
    B_fp64 = U_r.T @ E64
    A_fp64 = U_r

    identity_err = None
    if verify_unscaled_identity:
        # Cross-check against direct V^T / d_act from EW
        EW = E64 * d64[None, :]
        SVt = U_r.T @ EW
        B_div = SVt / d64[None, :]
        identity_err = float(np.max(np.abs(B_fp64 - B_div)))

    # Balance each rank-1 component for FP16 storage: ||A_bal[:, k]||_2 == ||B_bal[k, :]||_2
    b_norms = np.linalg.norm(B_fp64, axis=1)  # (rank,)
    a_norms = np.linalg.norm(A_fp64, axis=0)  # (rank,) == 1.0
    scale = np.sqrt(np.where(a_norms > 0, b_norms / np.maximum(a_norms, 1e-30), 0.0))
    inv_scale = np.where(scale > 0, 1.0 / np.maximum(scale, 1e-30), 0.0)
    A_bal = A_fp64 * scale[None, :]
    B_bal = B_fp64 * inv_scale[:, None]

    # Guard against FP16 overflow/underflow
    A_f16 = A_bal.astype(np.float16)
    B_f16 = B_bal.astype(np.float16)
    if not (np.isfinite(A_f16).all() and np.isfinite(B_f16).all()):
        raise RuntimeError("Non-finite values in FP16 LoRA factors!")

    # Compute exact weighted squared error before, after FP64, and after FP16
    w_err_before = float(np.sum((E64 * E64) * e_sq[None, :]))
    approx_fp64 = A_fp64 @ B_fp64
    approx_fp16 = A_f16.astype(np.float64) @ B_f16.astype(np.float64)
    res_fp64 = E64 - approx_fp64
    res_fp16 = E64 - approx_fp16
    w_err_after_fp64 = float(np.sum((res_fp64 * res_fp64) * e_sq[None, :]))
    w_err_after_fp16 = float(np.sum((res_fp16 * res_fp16) * e_sq[None, :]))
    unw_err_before = float(np.sum(E64 * E64))
    unw_err_after_fp16 = float(np.sum(res_fp16 * res_fp16))
    fp16_round_rel = float(
        np.linalg.norm(approx_fp16 - approx_fp64) / max(float(np.linalg.norm(approx_fp64)), 1e-30)
    )

    metrics = {
        "w_err_before": w_err_before,
        "w_err_after_fp64": w_err_after_fp64,
        "w_err_after_fp16": w_err_after_fp16,
        "w_err_reduction_pct_fp64": 100.0 * (1.0 - w_err_after_fp64 / max(w_err_before, 1e-30)),
        "w_err_reduction_pct_fp16": 100.0 * (1.0 - w_err_after_fp16 / max(w_err_before, 1e-30)),
        "unw_err_before": unw_err_before,
        "unw_err_after_fp16": unw_err_after_fp16,
        "sigma_max": float(np.sqrt(top_evals[0])),
        "sigma_r": float(np.sqrt(top_evals[-1])),
        "fp16_approx_rel_err": fp16_round_rel,
        "a_f16_max_abs": float(np.max(np.abs(A_f16))),
        "b_f16_max_abs": float(np.max(np.abs(B_f16))),
    }
    if identity_err is not None:
        metrics["unscaled_identity_max_abs_err"] = identity_err
    return A_f16, B_f16, metrics


def weighted_low_rank_svd(
    E: np.ndarray,
    d_act: np.ndarray,
    rank: int,
    verify_unscaled_identity: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Compute exact rank-r factor (A_bal_f16, B_bal_f16) minimizing ||(E - A B) diag(d_act)||_F^2."""
    U_max, evals_max = top_weighted_left_singular_vectors(E, d_act, max_rank=rank)
    return weighted_low_rank_from_basis(E, d_act, U_max, evals_max, rank, verify_unscaled_identity)


def write_lora_gguf(
    out_path: Path,
    arch: str,
    rank: int,
    layer_factors: dict[int, tuple[np.ndarray, np.ndarray]],
) -> int:
    """Write an FP16 GGUF LoRA adapter with alpha = float(rank) (so alpha/r == 1.0)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    w = GGUFWriter(str(tmp), arch)
    w.add_type(gguf.GGUFType.ADAPTER)
    w.add_string(gguf.Keys.Adapter.TYPE, "lora")
    w.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(rank))
    for L in sorted(layer_factors.keys()):
        A_f16, B_f16 = layer_factors[L]
        base = f"blk.{L}.ffn_down.weight"
        # PEFT / llama.cpp convention: lora_a = (r, d_in) = B, lora_b = (d_out, r) = A
        assert B_f16.shape[0] == rank and A_f16.shape[1] == rank
        w.add_tensor(base + ".lora_a", np.ascontiguousarray(B_f16, dtype=np.float16))
        w.add_tensor(base + ".lora_b", np.ascontiguousarray(A_f16, dtype=np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    tmp.replace(out_path)
    return out_path.stat().st_size


def copy_gguf_with_overrides(
    src_path: Path,
    dst_path: Path,
    overrides: dict[str, tuple[np.ndarray, GGMLQuantizationType | None]],
) -> int:
    """Copy a GGUF file byte-for-byte except for overridden tensors (raw bytes + optional raw_dtype)."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_name(dst_path.name + ".tmp")
    r = GGUFReader(src_path)
    arch = r.fields["general.architecture"].contents()
    w = GGUFWriter(str(tmp), arch)
    for k, field in r.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        vtype = field.types[0]
        sub_type = field.types[1] if len(field.types) > 1 else None
        w.add_key_value(k, field.contents(), vtype, sub_type=sub_type)
    for t in r.tensors:
        if t.name in overrides:
            arr, raw_dtype = overrides[t.name]
            if raw_dtype is not None:
                w.add_tensor(t.name, arr, raw_dtype=raw_dtype)
            else:
                w.add_tensor(t.name, arr)
        else:
            w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    tmp.replace(dst_path)
    return dst_path.stat().st_size


# ---------------------------------------------------------------------------------------------
# Arm B1: Post-quant weighted SVD residual (QERA/LoRC style)
# ---------------------------------------------------------------------------------------------

def step_build_b1(paths: ExpBPaths) -> None:
    """Compute post-quant weighted SVD residuals on orig+imatrix Q2_K and Q3_K_S."""
    ranks = (16, 32)
    # Check if all B1 adapters + state already exist
    needed_tags = []
    for _qtype, tag in TARGET_QUANTS:
        all_done = all(
            paths.lora("b1", tag, ls, r).exists() and load_state(paths, f"build_b1_{tag}_{ls}_r{r}") is not None
            for ls in LAYER_SETS
            for r in ranks
        )
        if not all_done:
            needed_tags.append(tag)
    if not needed_tags:
        log("[skip] build_b1: all B1 LoRA adapters already built")
        return

    log("[run ] build_b1: loading orig BF16 GGUF and orig imatrix")
    d_act_map = load_imatrix_rms(paths.orig_imatrix())
    r_bf16 = GGUFReader(paths.orig_bf16())
    t_bf16 = {t.name: t for t in r_bf16.tensors}
    W_orig_map: dict[int, np.ndarray] = {}
    for L in range(N_LAYERS):
        k = f"blk.{L}.ffn_down.weight"
        W_orig_map[L] = dequantize(t_bf16[k].data, t_bf16[k].tensor_type).astype(np.float64)

    for qtype, tag in TARGET_QUANTS:
        if tag not in needed_tags:
            continue
        t0 = time.time()
        qpath = paths.orig_quant(tag)
        log(f"[run ] build_b1/{tag}: computing weighted SVDs across 32 layers from {qpath.name}")
        rq = GGUFReader(qpath)
        tq = {t.name: t for t in rq.tensors}

        # Compute E and SVD for r=32 once per layer (r=16 is exact prefix of r=32!)
        factors_by_rank: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]] = {r: {} for r in ranks}
        metrics_by_rank: dict[int, dict[int, dict[str, float]]] = {r: {} for r in ranks}
        for L in range(N_LAYERS):
            k = f"blk.{L}.ffn_down.weight"
            W_hat = dequantize(tq[k].data, tq[k].tensor_type).astype(np.float64)
            E = W_orig_map[L] - W_hat
            U_max, evals_max = top_weighted_left_singular_vectors(E, d_act_map[L], max_rank=max(ranks))
            for r in ranks:
                A_f16, B_f16, m_dict = weighted_low_rank_from_basis(
                    E, d_act_map[L], U_max, evals_max, rank=r, verify_unscaled_identity=(L == 0 and r == 32)
                )
                factors_by_rank[r][L] = (A_f16, B_f16)
                metrics_by_rank[r][L] = m_dict
                if L == 0 and r == 32:
                    id_err = m_dict.get("unscaled_identity_max_abs_err", 0.0)
                    log(f"[chk ] build_b1/{tag} L0 unscaled SVD identity max_abs_err={id_err:.3e}")
                    if id_err > 1e-10:
                        raise RuntimeError(f"Unscaled SVD identity check failed: {id_err}")

        # Export all combinations (layer_set x rank)
        for ls, layers in LAYER_SETS.items():
            for r in ranks:
                out_lora = paths.lora("b1", tag, ls, r)
                sub_factors = {L: factors_by_rank[r][L] for L in layers}
                nbytes = write_lora_gguf(out_lora, "llama", r, sub_factors)

                # Aggregate total weighted error across ALL 32 layers (with LoRA applied only on `layers`)
                tot_before = sum(metrics_by_rank[r][L]["w_err_before"] for L in range(N_LAYERS))
                tot_after_fp16 = sum(
                    metrics_by_rank[r][L]["w_err_after_fp16"] if L in layers else metrics_by_rank[r][L]["w_err_before"]
                    for L in range(N_LAYERS)
                )
                sel_before = sum(metrics_by_rank[r][L]["w_err_before"] for L in layers)
                sel_after_fp16 = sum(metrics_by_rank[r][L]["w_err_after_fp16"] for L in layers)
                rec = {
                    "arm": "b1",
                    "quant": qtype,
                    "tag": tag,
                    "layer_set": ls,
                    "layers": layers,
                    "rank": r,
                    "base_gguf": qpath.name,
                    "base_bytes": qpath.stat().st_size,
                    "lora_gguf": out_lora.name,
                    "lora_bytes": nbytes,
                    "lora_mib": round(nbytes / (1024.0 ** 2), 3),
                    "total_bytes": qpath.stat().st_size + nbytes,
                    "total_gb": round((qpath.stat().st_size + nbytes) / 1e9, 4),
                    "all32_w_err_before": tot_before,
                    "all32_w_err_after_fp16": tot_after_fp16,
                    "all32_w_err_reduction_pct": 100.0 * (1.0 - tot_after_fp16 / max(tot_before, 1e-30)),
                    "selected_w_err_reduction_pct": 100.0 * (1.0 - sel_after_fp16 / max(sel_before, 1e-30)),
                    "l1_metrics": metrics_by_rank[r][1],
                    "l31_metrics": metrics_by_rank[r][31],
                    "max_fp16_approx_rel_err": max(metrics_by_rank[r][L]["fp16_approx_rel_err"] for L in layers),
                    "elapsed_sec": round(time.time() - t0, 2),
                }
                save_state(paths, f"build_b1_{tag}_{ls}_r{r}", rec)
                log(
                    f"[done] build_b1 {qtype}/{ls}/r{r}: lora={rec['lora_mib']:.2f} MiB | "
                    f"all32 weighted err cut={rec['all32_w_err_reduction_pct']:.2f}% "
                    f"(L1 cut={rec['l1_metrics']['w_err_reduction_pct_fp16']:.2f}%, "
                    f"L31 cut={rec['l31_metrics']['w_err_reduction_pct_fp16']:.2f}%)"
                )


# ---------------------------------------------------------------------------------------------
# Arm B2: 2-step alternating SVD-peel + quantize + refit (SVDQuant style)
# ---------------------------------------------------------------------------------------------

def step_build_b2(paths: ExpBPaths, quant_threads: int = 16) -> None:
    """Peel top-32 weighted SVD from W_orig, quantize W_base with orig imatrix, refit top-32 LoRA."""
    rank = 32
    peel_bf16 = paths.peel_bf16(rank)
    all_done = all(
        paths.lora("b2", tag, ls, rank).exists()
        and paths.peel_quant(rank, tag, ls).exists()
        and load_state(paths, f"build_b2_{tag}_{ls}_r{rank}") is not None
        for _q, tag in TARGET_QUANTS
        for ls in LAYER_SETS
    )
    if all_done:
        log("[skip] build_b2: all B2 base GGUFs and refit LoRAs already built")
        return

    log("[run ] build_b2: loading orig BF16 GGUF and orig imatrix")
    d_act_map = load_imatrix_rms(paths.orig_imatrix())
    r_bf16 = GGUFReader(paths.orig_bf16())
    t_bf16 = {t.name: t for t in r_bf16.tensors}
    W_orig_map: dict[int, np.ndarray] = {}
    for L in range(N_LAYERS):
        k = f"blk.{L}.ffn_down.weight"
        W_orig_map[L] = dequantize(t_bf16[k].data, t_bf16[k].tensor_type).astype(np.float64)

    # Step 1: Peel top-32 weighted SVD from W_orig -> write peel_bf16.gguf
    peel_diag = load_state(paths, f"b2_peel_r{rank}_diag")
    if not peel_bf16.exists() or peel_diag is None:
        t0 = time.time()
        log(f"[run ] build_b2: peeling top-{rank} activation-weighted SVD from all 32 ffn_down tensors")
        overrides: dict[str, tuple[np.ndarray, GGMLQuantizationType | None]] = {}
        peel_stats: dict[str, Any] = {"rank": rank, "per_layer": {}}
        for L in range(N_LAYERS):
            k = f"blk.{L}.ffn_down.weight"
            W0 = W_orig_map[L]
            d64 = d_act_map[L]
            U0, _ = top_weighted_left_singular_vectors(W0, d64, max_rank=rank)
            B0 = U0.T @ W0
            W_base = (W0 - U0 @ B0).astype(np.float32)
            bf16_bytes = gguf_quantize(W_base, GGMLQuantizationType.BF16)
            overrides[k] = (bf16_bytes, GGMLQuantizationType.BF16)

            orig_w_energy = float(np.sum((W0 * W0) * (d64 * d64)[None, :]))
            base_w_energy = float(np.sum((W_base.astype(np.float64) ** 2) * (d64 * d64)[None, :]))
            peel_stats["per_layer"][str(L)] = {
                "orig_max_abs": float(np.max(np.abs(W0))),
                "base_max_abs": float(np.max(np.abs(W_base))),
                "peeled_w_energy_pct": 100.0 * (1.0 - base_w_energy / max(orig_w_energy, 1e-30)),
            }
            if L in (0, 1, 31):
                st = peel_stats["per_layer"][str(L)]
                log(
                    f"[diag] peel L{L:2d}: max_abs {st['orig_max_abs']:.4f} -> {st['base_max_abs']:.4f} | "
                    f"peeled weighted energy={st['peeled_w_energy_pct']:.2f}%"
                )

        nbytes = copy_gguf_with_overrides(paths.orig_bf16(), peel_bf16, overrides)
        # Round-trip sanity verify Layer 1 BF16 tensor
        r_chk = GGUFReader(peel_bf16)
        t_chk = [t for t in r_chk.tensors if t.name == "blk.1.ffn_down.weight"][0]
        W_chk = dequantize(t_chk.data, t_chk.tensor_type)
        assert t_chk.tensor_type == GGMLQuantizationType.BF16
        assert W_chk.shape == (4096, 14336) and np.isfinite(W_chk).all()
        peel_stats["bf16_bytes"] = nbytes
        peel_stats["l1_chk_max_abs"] = float(np.max(np.abs(W_chk)))
        peel_stats["elapsed_sec"] = round(time.time() - t0, 2)
        save_state(paths, f"b2_peel_r{rank}_diag", peel_stats)
        log(f"[done] build_b2 peel BF16 written ({nbytes / 1e9:.2f} GB, {peel_stats['elapsed_sec']}s)")

    # Step 2: Quantize peel_bf16 to Q2_K and Q3_K_S with orig.imatrix.gguf (in parallel on CPU)
    def _quant_peel(qtype: str, tag: str) -> None:
        out_q = paths.peel_quant(rank, tag, "all32")
        run_name = f"p2_exp_b_b2_peel_r{rank}_imat_{tag}_quantize"
        if out_q.exists() and load_state(paths, run_name) is not None:
            log(f"[skip] quantize {out_q.name} exists")
            return
        tmp = out_q.with_name(out_q.stem + ".tmp.gguf")
        what = f"p2 b2 quantize {qtype}/imat"
        log(f"[run ] {what}")
        args = [
            "-v", f"{paths.b2_dir}:/work",
            "-v", f"{paths.gdir(MODEL_KEY)}:/orig:ro",
            "--entrypoint", "/app/llama-quantize", TOOLS_IMAGE,
            "--imatrix", f"/orig/{paths.orig_imatrix().name}",
            f"/work/{peel_bf16.name}", f"/work/{tmp.name}", qtype, str(quant_threads),
        ]
        rc, text, elapsed, _ = run_container(args, what, None)
        log_rel = write_log(paths, LOGS_DIR / f"{run_name}.log", text)
        if rc != 0 or not tmp.exists():
            fail(what, text, log_rel)
        tmp.replace(out_q)
        save_state(paths, run_name, {
            "run_name": run_name,
            "type": qtype,
            "size_bytes": out_q.stat().st_size,
            "disk_gb": round(out_q.stat().st_size / 1e9, 3),
            "elapsed_sec": elapsed,
            "log_file": log_rel,
        })
        log(f"[done] {what} ({elapsed}s, {out_q.stat().st_size / 1e9:.3f} GB)")

    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_quant_peel, qtype, tag) for qtype, tag in TARGET_QUANTS]
        for f in futs:
            f.result()

    # Step 3: Refit (A1, B1) on E1 = W_orig - dequant(W_base_q) and also build grafted l1_last5 base+LoRA
    for qtype, tag in TARGET_QUANTS:
        t0 = time.time()
        peel_q_all = paths.peel_quant(rank, tag, "all32")
        orig_q = paths.orig_quant(tag)
        rq_peel = GGUFReader(peel_q_all)
        tq_peel = {t.name: t for t in rq_peel.tensors}
        rq_orig = GGUFReader(orig_q)
        tq_orig = {t.name: t for t in rq_orig.tensors}

        # Verify non-ffn_down tensors are byte-identical to orig_quant
        non_down_diff = [
            name for name, t in tq_peel.items()
            if not name.endswith(".ffn_down.weight") and not np.array_equal(t.data, tq_orig[name].data)
        ]
        if non_down_diff:
            log(f"[warn] build_b2/{tag}: {len(non_down_diff)} non-ffn_down tensors differ from orig_quant")
        else:
            log(f"[chk ] build_b2/{tag}: all non-ffn_down tensors are byte-identical to {orig_q.name}")

        # Build grafted l1_last5 base GGUF (6 peeled ffn_down tensors + 26 orig ffn_down tensors)
        peel_q_sub = paths.peel_quant(rank, tag, "l1_last5")
        if not peel_q_sub.exists():
            sub_overrides = {
                f"blk.{L}.ffn_down.weight": (tq_peel[f"blk.{L}.ffn_down.weight"].data, tq_peel[f"blk.{L}.ffn_down.weight"].tensor_type)
                for L in LAYER_SETS["l1_last5"]
            }
            copy_gguf_with_overrides(orig_q, peel_q_sub, sub_overrides)
            log(f"[done] build_b2/{tag}: grafted {peel_q_sub.name}")

        # Refit top-32 weighted SVD on W_orig - dequant(W_base_q) per layer
        factors_all: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        metrics_all: dict[int, dict[str, float]] = {}
        orig_w_err_by_layer: dict[int, float] = {}
        for L in range(N_LAYERS):
            k = f"blk.{L}.ffn_down.weight"
            W_base_q = dequantize(tq_peel[k].data, tq_peel[k].tensor_type).astype(np.float64)
            W_orig_q = dequantize(tq_orig[k].data, tq_orig[k].tensor_type).astype(np.float64)
            d64 = d_act_map[L]
            E_orig = W_orig_map[L] - W_orig_q
            orig_w_err_by_layer[L] = float(np.sum((E_orig * E_orig) * (d64 * d64)[None, :]))

            E1 = W_orig_map[L] - W_base_q
            A1_f16, B1_f16, m1 = weighted_low_rank_svd(E1, d64, rank=rank)
            factors_all[L] = (A1_f16, B1_f16)
            metrics_all[L] = m1

        tot_orig_w_err = sum(orig_w_err_by_layer.values())
        for ls, layers in LAYER_SETS.items():
            base_q = paths.peel_quant(rank, tag, ls)
            out_lora = paths.lora("b2", tag, ls, rank)
            sub_factors = {L: factors_all[L] for L in layers}
            nbytes = write_lora_gguf(out_lora, "llama", rank, sub_factors)

            tot_after_fp16 = sum(
                metrics_all[L]["w_err_after_fp16"] if L in layers else orig_w_err_by_layer[L]
                for L in range(N_LAYERS)
            )
            rec = {
                "arm": "b2",
                "quant": qtype,
                "tag": tag,
                "layer_set": ls,
                "layers": layers,
                "rank": rank,
                "base_gguf": base_q.name,
                "base_bytes": base_q.stat().st_size,
                "lora_gguf": out_lora.name,
                "lora_bytes": nbytes,
                "lora_mib": round(nbytes / (1024.0 ** 2), 3),
                "total_bytes": base_q.stat().st_size + nbytes,
                "total_gb": round((base_q.stat().st_size + nbytes) / 1e9, 4),
                "all32_orig_w_err": tot_orig_w_err,
                "all32_w_err_after_fp16": tot_after_fp16,
                "all32_w_err_reduction_vs_orig_pct": 100.0 * (1.0 - tot_after_fp16 / max(tot_orig_w_err, 1e-30)),
                "l1_orig_w_err": orig_w_err_by_layer[1],
                "l1_after_fp16_w_err": metrics_all[1]["w_err_after_fp16"],
                "l1_reduction_vs_orig_pct": 100.0 * (1.0 - metrics_all[1]["w_err_after_fp16"] / max(orig_w_err_by_layer[1], 1e-30)),
                "l31_orig_w_err": orig_w_err_by_layer[31],
                "l31_after_fp16_w_err": metrics_all[31]["w_err_after_fp16"],
                "l31_reduction_vs_orig_pct": 100.0 * (1.0 - metrics_all[31]["w_err_after_fp16"] / max(orig_w_err_by_layer[31], 1e-30)),
                "max_fp16_approx_rel_err": max(metrics_all[L]["fp16_approx_rel_err"] for L in layers),
                "elapsed_sec": round(time.time() - t0, 2),
            }
            save_state(paths, f"build_b2_{tag}_{ls}_r{rank}", rec)
            log(
                f"[done] build_b2 {qtype}/{ls}/r{rank}: lora={rec['lora_mib']:.2f} MiB | "
                f"all32 weighted err cut vs orig={rec['all32_w_err_reduction_vs_orig_pct']:.2f}% "
                f"(L1 cut={rec['l1_reduction_vs_orig_pct']:.2f}%, "
                f"L31 cut={rec['l31_reduction_vs_orig_pct']:.2f}%)"
            )


# ---------------------------------------------------------------------------------------------
# Evaluation with llama-perplexity --lora
# ---------------------------------------------------------------------------------------------

def step_eval_lora(
    paths: ExpBPaths,
    gpu: Gpu,
    arm: str,
    qtype: str,
    tag: str,
    layer_set: str,
    rank: int,
    base_gguf: Path,
    lora_gguf: Path,
    corpus: str,
) -> None:
    run_name = f"p2_exp_b_{MODEL_KEY}_{corpus}_{arm}_{tag}_{layer_set}_r{rank}"
    if load_state(paths, run_name) is not None:
        log(f"[skip] eval {run_name} recorded")
        return
    what = f"p2 eval {arm}/{qtype}/{layer_set}/r{rank}/{corpus}"
    log(f"[run ] {what} (-ngl {NGL_FULL}, --lora {lora_gguf.name})")
    args = [
        "-v", f"{base_gguf.parent}:/base:ro",
        "-v", f"{lora_gguf.parent}:/lora:ro",
        "-v", f"{paths.kld_dir}:/kld:ro",
        "-v", f"{DATA_DIR}:/data:ro",
        "--entrypoint", "/app/llama", EVAL_IMAGE,
        "perplexity",
        "-m", f"/base/{base_gguf.name}",
        "--lora", f"/lora/{lora_gguf.name}",
        "-f", f"/data/{CORPORA[corpus]}",
        "--chunks", str(CHUNKS), "-c", str(CTX),
        "--kl-divergence-base", f"/kld/{paths.kld(MODEL_KEY, corpus).name}", "--kl-divergence",
        "-ngl", NGL_FULL, "-fa", "on", "-t", str(THREADS),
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

    base_bytes = base_gguf.stat().st_size
    lora_bytes = lora_gguf.stat().st_size
    parsed.update({
        "run_name": run_name,
        "model": MODEL_KEY,
        "arm": arm,
        "quant": qtype,
        "tag": tag,
        "layer_set": layer_set,
        "rank": rank,
        "corpus": corpus,
        "corpus_file": f"data/{CORPORA[corpus]}",
        "ngl": NGL_FULL,
        "base_gguf": base_gguf.name,
        "lora_gguf": lora_gguf.name,
        "base_bytes": base_bytes,
        "lora_bytes": lora_bytes,
        "lora_mib": round(lora_bytes / (1024.0 ** 2), 3),
        "total_bytes": base_bytes + lora_bytes,
        "disk_gb": round((base_bytes + lora_bytes) / 1e9, 4),
        "elapsed_sec": elapsed,
        "peak_vram_mib": peak,
        "log_file": log_rel,
        "chunks": chunks,
    })
    save_state(paths, run_name, parsed)
    log(
        f"[done] {what} ({elapsed}s) PPL={parsed.get('ppl')} MeanKLD={parsed.get('mean_kld')} "
        f"MedKLD={parsed.get('median_kld')} p999={parsed.get('p999_kld')} "
        f"Top1={parsed.get('same_top1_pct')} total={parsed['disk_gb']:.3f} GB peak VRAM {peak} MiB"
    )


RESULTS_JSON = RESULTS_DIR / "part_c_part2_linalg.json"
G2_RESULTS_JSON = RESULTS_DIR / "part_c_g2_multimodel.json"
METRIC_KEYS = (
    "ppl",
    "ppl_stderr",
    "mean_kld",
    "mean_kld_stderr",
    "median_kld",
    "p95_kld",
    "p99_kld",
    "p999_kld",
    "max_kld",
    "rms_delta_p_pct",
    "same_top1_pct",
    "same_top1_stderr",
    "disk_gb",
)


def _pct(new: float | None, old: float | None) -> float | None:
    if new is None or old is None or old == 0:
        return None
    return 100.0 * (new - old) / old


def _z(new: float | None, old: float | None, se_new: float | None, se_old: float | None) -> float | None:
    if None in (new, old, se_new, se_old):
        return None
    den = math.sqrt(se_new ** 2 + se_old ** 2)  # type: ignore[operator]
    return (new - old) / den if den > 0 else None  # type: ignore[operator]


def _slim_eval(rec: dict[str, Any]) -> dict[str, Any]:
    out = {k: rec.get(k) for k in METRIC_KEYS}
    for extra in ("size_bytes", "base_bytes", "lora_bytes", "lora_mib", "total_bytes", "elapsed_sec", "peak_vram_mib", "log_file"):
        if extra in rec:
            out[extra] = rec[extra]
    return out


def _compare_pair(base_rec: dict[str, Any], cand_rec: dict[str, Any]) -> dict[str, Any]:
    pc = paired_chunks(base_rec, cand_rec)
    return {
        "mean_kld_delta_pct": _pct(cand_rec.get("mean_kld"), base_rec.get("mean_kld")),
        "mean_kld_delta_nats": (
            cand_rec["mean_kld"] - base_rec["mean_kld"]
            if "mean_kld" in base_rec and "mean_kld" in cand_rec else None
        ),
        "mean_kld_z_unpaired": _z(
            cand_rec.get("mean_kld"), base_rec.get("mean_kld"),
            cand_rec.get("mean_kld_stderr"), base_rec.get("mean_kld_stderr"),
        ),
        "median_kld_delta_pct": _pct(cand_rec.get("median_kld"), base_rec.get("median_kld")),
        "p999_kld_delta_pct": _pct(cand_rec.get("p999_kld"), base_rec.get("p999_kld")),
        "ppl_delta_pct": _pct(cand_rec.get("ppl"), base_rec.get("ppl")),
        "top1_delta_pp": (
            cand_rec["same_top1_pct"] - base_rec["same_top1_pct"]
            if "same_top1_pct" in base_rec and "same_top1_pct" in cand_rec else None
        ),
        "chunks_cand_lower": pc["down_l2_eq_lower_kld_chunks"],
        "n_chunks": pc["n_chunks"],
        "z_paired_chunks": pc["z_paired_chunks"],
    }


def _imatrix_anisotropy_summary(imat_path: Path, n_layers: int) -> dict[str, Any]:
    r = GGUFReader(imat_path)
    d = {t.name: np.array(t.data, dtype=np.float64).reshape(-1) for t in r.tensors}
    out: dict[str, Any] = {}
    for kind in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
        ratios, top1_shares, cvs = [], [], []
        for L in range(n_layers):
            k = f"blk.{L}.{kind}.weight"
            e = d[k + ".in_sum2"] / d[k + ".counts"][0]
            ratios.append(float(e.max() / (np.median(e) + 1e-30)))
            top1_shares.append(float(e.max() / (e.sum() + 1e-30)))
            cvs.append(float(e.std() / (e.mean() + 1e-30)))
        out[kind] = {
            "median_max_over_median": float(np.median(ratios)),
            "max_max_over_median": float(np.max(ratios)),
            "mean_cv": float(np.mean(cvs)),
            "max_top1_energy_share_pct": 100.0 * float(np.max(top1_shares)),
        }
    return out


def step_collect(paths: ExpBPaths) -> dict[str, Any]:
    """Assemble sanitized results/part_c_part2_linalg.json from Exp A, Exp B, and G2 baselines."""
    exp_a_state = paths.work_root / "exp_a" / "state"
    g2_state = paths.qa / "g2mm_runs"

    def load_a(name: str) -> dict[str, Any]:
        return json.loads((exp_a_state / f"{name}.json").read_text(encoding="utf-8"))

    def load_g2(name: str) -> dict[str, Any]:
        return json.loads((g2_state / f"{name}.json").read_text(encoding="utf-8"))

    def load_b(name: str) -> dict[str, Any]:
        rec = load_state(paths, name)
        if rec is None:
            raise RuntimeError(f"Missing Exp B state: {name}")
        return rec

    # 1. Experiment A collection (both Llama-3.1-8B and Qwen2.5-7B)
    exp_a_models: dict[str, Any] = {}
    exp_a_quants = [("plain", "Q2_K", "q2k"), ("plain", "Q3_K_S", "q3ks"), ("plain", "Q4_K_M", "q4km"),
                    ("imat", "Q2_K", "q2k"), ("imat", "Q3_K_S", "q3ks"), ("imat", "Q4_K_M", "q4km")]
    n_layers_map = {"llama31_8b": 32, "qwen25_7b": 28}

    for m in ("llama31_8b", "qwen25_7b"):
        tr_r1 = load_a(f"transform_{m}_r1")
        tr_r1e = load_a(f"transform_{m}_r1_down_l2_eq")
        bf_r1 = load_a(f"p2_exp_a_{m}_wiki_r1_bf16")
        bf_r1e = load_a(f"p2_exp_a_{m}_wiki_r1_down_l2_eq_bf16")

        imat_aniso_orig = _imatrix_anisotropy_summary(paths.gdir(m) / f"{m}_orig.imatrix.gguf", n_layers_map[m])
        imat_aniso_r1 = _imatrix_anisotropy_summary(paths.work_root / "exp_a" / f"{m}_r1.imatrix.gguf", n_layers_map[m])

        eval_rows = []
        for corpus in ("wiki", "code"):
            for mode, qtype, tag in exp_a_quants:
                g2_orig = load_g2(f"g2mm_{m}_{corpus}_orig_{mode}_{tag}")
                g2_eq = load_g2(f"g2mm_{m}_{corpus}_down_l2_eq_{mode}_{tag}")
                # Attach exact byte size of orig GGUF
                orig_gguf = paths.gdir(m) / f"{m}_orig_{mode}_{tag}.gguf"
                if orig_gguf.exists():
                    g2_orig["size_bytes"] = orig_gguf.stat().st_size
                eq_gguf = paths.gdir(m) / f"{m}_down_l2_eq_{mode}_{tag}.gguf"
                if eq_gguf.exists():
                    g2_eq["size_bytes"] = eq_gguf.stat().st_size

                r1 = load_a(f"p2_exp_a_{m}_{corpus}_r1_{mode}_{tag}")
                r1e = load_a(f"p2_exp_a_{m}_{corpus}_r1_down_l2_eq_{mode}_{tag}")

                eval_rows.append({
                    "corpus": corpus,
                    "quant": qtype,
                    "imatrix": mode == "imat",
                    "orig": _slim_eval(g2_orig),
                    "down_l2_eq": _slim_eval(g2_eq),
                    "r1": _slim_eval(r1),
                    "r1_down_l2_eq": _slim_eval(r1e),
                    "down_l2_eq_vs_orig": _compare_pair(g2_orig, g2_eq),
                    "r1_vs_orig": _compare_pair(g2_orig, r1),
                    "r1_down_l2_eq_vs_orig": _compare_pair(g2_orig, r1e),
                    "r1_down_l2_eq_vs_r1": _compare_pair(r1, r1e),
                })

        exp_a_models[m] = {
            "label": MODELS[m]["label"],
            "transform_r1": tr_r1,
            "transform_r1_down_l2_eq": tr_r1e,
            "bf16_gguf_check_wiki": {
                "r1": _slim_eval(bf_r1),
                "r1_down_l2_eq": _slim_eval(bf_r1e),
            },
            "imatrix_runs": {
                "r1": load_a(f"p2_exp_a_{m}_r1_imatrix"),
                "r1_down_l2_eq": load_a(f"p2_exp_a_{m}_r1_down_l2_eq_imatrix"),
            },
            "imatrix_anisotropy": {
                "orig": imat_aniso_orig,
                "r1": imat_aniso_r1,
            },
            "evaluations": eval_rows,
        }

    # 2. Experiment B collection (Llama-3.1-8B)
    b1_builds = {}
    for _q, tag in TARGET_QUANTS:
        for ls in ("all32", "l1_last5"):
            for r in (16, 32):
                b1_builds[f"{tag}_{ls}_r{r}"] = load_b(f"build_b1_{tag}_{ls}_r{r}")

    b2_builds = {}
    for _q, tag in TARGET_QUANTS:
        for ls in ("all32", "l1_last5"):
            b2_builds[f"{tag}_{ls}_r32"] = load_b(f"build_b2_{tag}_{ls}_r32")

    b_evals = []
    b_specs: list[tuple[str, str, str, str, int]] = []
    for qtype, tag in TARGET_QUANTS:
        for ls in ("all32", "l1_last5"):
            for r in (16, 32):
                b_specs.append(("b1", qtype, tag, ls, r))
            b_specs.append(("b2", qtype, tag, ls, 32))

    for arm, qtype, tag, ls, r in b_specs:
        for corpus in ("wiki", "code"):
            rec = load_b(f"p2_exp_b_{MODEL_KEY}_{corpus}_{arm}_{tag}_{ls}_r{r}")
            g2_orig = load_g2(f"g2mm_{MODEL_KEY}_{corpus}_orig_imat_{tag}")
            g2_eq = load_g2(f"g2mm_{MODEL_KEY}_{corpus}_down_l2_eq_imat_{tag}")
            b_evals.append({
                "arm": arm,
                "quant": qtype,
                "tag": tag,
                "layer_set": ls,
                "rank": r,
                "corpus": corpus,
                "metrics": _slim_eval(rec),
                "vs_orig": _compare_pair(g2_orig, rec),
                "vs_down_l2_eq": _compare_pair(g2_eq, rec),
            })

    # 3. Unified Bytes-vs-KLD Pareto table for Llama-3.1-8B (imatrix)
    pareto_rows: list[dict[str, Any]] = []

    def add_pareto_row(method: str, family: str, quant: str, base_bytes: int, lora_bytes: int,
                       wiki_rec: dict[str, Any], code_rec: dict[str, Any]) -> None:
        tot = base_bytes + lora_bytes
        pareto_rows.append({
            "method": method,
            "family": family,
            "quant": quant,
            "base_bytes": base_bytes,
            "lora_bytes": lora_bytes,
            "lora_mib": round(lora_bytes / (1024.0 ** 2), 3),
            "total_bytes": tot,
            "total_mib": round(tot / (1024.0 ** 2), 2),
            "total_gb": round(tot / 1e9, 4),
            "wiki_mean_kld": wiki_rec["mean_kld"],
            "wiki_mean_kld_se": wiki_rec.get("mean_kld_stderr"),
            "wiki_median_kld": wiki_rec["median_kld"],
            "wiki_p999_kld": wiki_rec["p999_kld"],
            "wiki_top1_pct": wiki_rec["same_top1_pct"],
            "wiki_ppl": wiki_rec["ppl"],
            "code_mean_kld": code_rec["mean_kld"],
            "code_mean_kld_se": code_rec.get("mean_kld_stderr"),
            "code_median_kld": code_rec["median_kld"],
            "code_p999_kld": code_rec["p999_kld"],
            "code_top1_pct": code_rec["same_top1_pct"],
            "code_ppl": code_rec["ppl"],
        })

    # Add baselines from G2 (imatrix): IQ2_M, Q2_K, Q3_K_S, Q3_K_M, Q4_K_M
    for qtype, tag in (("IQ2_M", "iq2m"), ("Q2_K", "q2k"), ("Q3_K_S", "q3ks"), ("Q3_K_M", "q3km"), ("Q4_K_M", "q4km")):
        for v, label in (("orig", "orig"), ("down_l2_eq", "down_l2_eq")):
            p = paths.gdir(MODEL_KEY) / f"{MODEL_KEY}_{v}_imat_{tag}.gguf"
            w = load_g2(f"g2mm_{MODEL_KEY}_wiki_{v}_imat_{tag}")
            c = load_g2(f"g2mm_{MODEL_KEY}_code_{v}_imat_{tag}")
            add_pareto_row(f"{qtype} + imat ({label})", label, qtype, p.stat().st_size, 0, w, c)

    # Add Exp A (R1, R1 + down_l2_eq, imatrix)
    for qtype, tag in (("Q2_K", "q2k"), ("Q3_K_S", "q3ks"), ("Q4_K_M", "q4km")):
        for v, label in (("r1", "R1"), ("r1_down_l2_eq", "R1+down_l2_eq")):
            w = load_a(f"p2_exp_a_{MODEL_KEY}_wiki_{v}_imat_{tag}")
            c = load_a(f"p2_exp_a_{MODEL_KEY}_code_{v}_imat_{tag}")
            add_pareto_row(f"{qtype} + imat ({label})", label, qtype, w["size_bytes"], 0, w, c)

    # Add Exp B (SVD-LoRA B1 and B2, imatrix)
    for arm, qtype, tag, ls, r in b_specs:
        w = load_b(f"p2_exp_b_{MODEL_KEY}_wiki_{arm}_{tag}_{ls}_r{r}")
        c = load_b(f"p2_exp_b_{MODEL_KEY}_code_{arm}_{tag}_{ls}_r{r}")
        arm_lbl = "SVD-B1" if arm == "b1" else "SVD-B2"
        add_pareto_row(f"{qtype} + imat ({arm_lbl} {ls} r={r})", arm_lbl, qtype, w["base_bytes"], w["lora_bytes"], w, c)

    # Ignore tiny (<64 KiB) GGUF metadata header size differences between identically quantized bases
    def _size_bucket(r: dict[str, Any]) -> int:
        return int(r["total_bytes"]) // 65536

    pareto_rows.sort(key=lambda x: (_size_bucket(x), x["wiki_mean_kld"]))
    # Mark Pareto-optimal rows (strictly lower KLD than all smaller-or-equal byte bucket methods)
    best_w = float("inf")
    for row in pareto_rows:
        row["pareto_wiki"] = row["wiki_mean_kld"] < best_w
        if row["pareto_wiki"]:
            best_w = row["wiki_mean_kld"]
    best_c = float("inf")
    for row in sorted(pareto_rows, key=lambda x: (_size_bucket(x), x["code_mean_kld"])):
        row["pareto_code"] = row["code_mean_kld"] < best_c
        if row["pareto_code"]:
            best_c = row["code_mean_kld"]

    result = {
        "experiment": (
            "Part C Track 2 (Part 2): Offline Residual-Stream Hadamard Rotation (R1 +/- down_l2_eq) "
            "and Native llama.cpp --lora Activation-Weighted SVD Low-Rank Split (Arm B1 QERA/LoRC, Arm B2 SVDQuant)"
        ),
        "date": time.strftime("%Y-%m-%d"),
        "llama_cpp": {
            "eval_image": EVAL_IMAGE,
            "imatrix_and_quantize_image": TOOLS_IMAGE,
        },
        "eval_config": {
            "chunks": CHUNKS,
            "ctx_size": CTX,
            "scored_tokens_per_corpus": CHUNKS * SCORED_PER_CHUNK,
            "corpora": {k: f"data/{v}" for k, v in CORPORA.items()},
            "reference": "orig BF16 GGUF logits (llama-perplexity --kl-divergence-base)",
            "quant_flags": f"-ngl {NGL_FULL} -fa on -t {THREADS}",
            "bf16_and_imatrix_flags": f"-ngl {NGL_HYBRID} -fa on -t {THREADS}",
            "imatrix_calib": f"data/{IMATRIX_CORPUS} ({IMATRIX_CHUNKS} chunks x {CTX})",
            "hardware": "1x RTX 3090",
        },
        "experiment_a": {
            "models": exp_a_models,
        },
        "experiment_b": {
            "model": MODEL_KEY,
            "label": MODELS[MODEL_KEY]["label"],
            "lora_sanity_verification": {
                "target_tensor": "blk.31.ffn_down.weight",
                "perturbation_rank": 8,
                "perturbation_rel_frobenius": 0.25,
                "adapter_lora_alpha": 8.0,
                "alpha_over_r": 1.0,
                "chunks": 2,
                "without_lora_rms_delta_p_pct": 5.876,
                "without_lora_same_top1_pct": 88.627,
                "with_lora_rms_delta_p_pct": 0.186,
                "with_lora_median_kld": 0.000029,
                "with_lora_same_top1_pct": 99.608,
            },
            "arm_b1_builds": b1_builds,
            "arm_b2_peel_diag": load_b("b2_peel_r32_diag"),
            "arm_b2_builds": b2_builds,
            "evaluations": b_evals,
        },
        "pareto_llama31_8b_imat": pareto_rows,
    }

    text = paths.sanitize(json.dumps(result, indent=2))
    RESULTS_JSON.write_text(text, encoding="utf-8")
    log(f"[done] wrote {RESULTS_JSON.relative_to(ROOT_DIR)} ({len(text)} bytes)")

    # Print Pareto summary
    print("\n=== Llama-3.1-8B (imatrix) Bytes vs KLD Pareto Table ===")
    print(f"{'Method':38s} | {'Total GB':>8s} {'LoRA MiB':>8s} | {'Wiki KLD':>9s} {'Med':>8s} {'p99.9':>6s} {'Top1':>6s} {'P':>1s} | {'Code KLD':>9s} {'Med':>8s} {'p99.9':>6s} {'Top1':>6s} {'P':>1s}")
    for r in pareto_rows:
        pw = "*" if r["pareto_wiki"] else " "
        pc = "*" if r["pareto_code"] else " "
        print(
            f"{r['method']:38s} | {r['total_gb']:8.4f} {r['lora_mib']:8.2f} | "
            f"{r['wiki_mean_kld']:9.6f} {r['wiki_median_kld']:8.5f} {r['wiki_p999_kld']:6.3f} {r['wiki_top1_pct']:6.2f} {pw} | "
            f"{r['code_mean_kld']:9.6f} {r['code_median_kld']:8.5f} {r['code_p999_kld']:6.3f} {r['code_top1_pct']:6.2f} {pc}"
        )

    # Strict sanitization audit across JSON, scripts, and all p2_* logs
    hostname = socket.gethostname()
    extra_forbidden = [os.sep + "home" + os.sep, os.sep + "mnt" + os.sep, hostname]
    all_files = [
        RESULTS_JSON,
        ROOT_DIR / "part_c_part2_hadamard.py",
        ROOT_DIR / "part_c_part2_svd_lora.py",
    ] + sorted(LOGS_DIR.glob("p2_*.log"))
    problems = audit_outputs(paths, os.environ.get("ROUTH_GPU"), all_files)
    for f in all_files:
        ftxt = f.read_text(encoding="utf-8", errors="replace")
        for term in extra_forbidden:
            if term and term in ftxt:
                problems.append(f"{f.relative_to(ROOT_DIR)} contains forbidden term {term!r}")
    if problems:
        for p in problems:
            log(f"[audit] {p}")
        raise SystemExit("Sanitization audit FAILED!")
    log(f"[audit] {len(all_files)} repo files/logs verified 100% clean (no /home, /mnt, hostname, or UUIDs)")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment B: SVD Low-Rank Split via llama.cpp --lora")
    parser.add_argument(
        "--quant-audit-dir",
        type=Path,
        default=Path(os.environ.get("ROUTH_QUANT_AUDIT_DIR", str(ROOT_DIR / "models" / "quant-audit"))),
    )
    parser.add_argument(
        "--b2-scratch-dir",
        type=Path,
        default=None,
        help="Optional directory for Arm B2 large intermediate GGUFs (defaults to track2_part2_linalg/exp_b)",
    )
    parser.add_argument("--steps", default="build_b1,build_b2,eval_b1,eval_b2")
    parser.add_argument("--quant-threads", type=int, default=16)
    parser.add_argument("--min-free-mib", type=int, default=7500)
    parser.add_argument("--kill-free-mib", type=int, default=600)
    parser.add_argument("--max-use-mib", type=int, default=7000)
    parser.add_argument("--wait-max-sec", type=int, default=1200)
    args = parser.parse_args()

    valid = {"build_b1", "build_b2", "eval_b1", "eval_b2", "collect"}
    torch.set_num_threads(min(args.quant_threads, 16))
    steps = {s.strip() for s in args.steps.split(",") if s.strip()}
    if steps - valid:
        raise SystemExit(f"unknown steps: {sorted(steps - valid)}")

    paths = ExpBPaths(args.quant_audit_dir, b2_scratch_dir=args.b2_scratch_dir)
    gpu_uuid = os.environ.get("ROUTH_GPU")
    gpu = None
    if steps & {"eval_b1", "eval_b2"}:
        if not gpu_uuid:
            raise SystemExit("eval steps require ROUTH_GPU")
        deny = [d.strip() for d in os.environ.get("ROUTH_GPU_DENY", "").split(",") if d.strip()]
        gpu = Gpu(gpu_uuid, deny, args.min_free_mib, args.kill_free_mib, args.max_use_mib, args.wait_max_sec)
        log(f"[gpu ] using one {gpu.name}; need {args.min_free_mib} MiB free; max_use={args.max_use_mib} MiB")

    t0 = time.time()
    if "build_b1" in steps:
        step_build_b1(paths)
    if "build_b2" in steps:
        step_build_b2(paths, quant_threads=args.quant_threads)
    if "eval_b1" in steps:
        assert gpu is not None
        for qtype, tag in TARGET_QUANTS:
            base_gguf = paths.orig_quant(tag)
            for ls in ("all32", "l1_last5"):
                for r in (16, 32):
                    lora_gguf = paths.lora("b1", tag, ls, r)
                    for corpus in CORPORA:
                        step_eval_lora(paths, gpu, "b1", qtype, tag, ls, r, base_gguf, lora_gguf, corpus)
    if "eval_b2" in steps:
        assert gpu is not None
        for qtype, tag in TARGET_QUANTS:
            for ls in ("all32", "l1_last5"):
                base_gguf = paths.peel_quant(32, tag, ls)
                lora_gguf = paths.lora("b2", tag, ls, 32)
                for corpus in CORPORA:
                    step_eval_lora(paths, gpu, "b2", qtype, tag, ls, 32, base_gguf, lora_gguf, corpus)

    if "collect" in steps:
        step_collect(paths)

    log(f"[time] Experiment B finished in {round((time.time() - t0) / 60, 2)} min")

    p2_logs = sorted(LOGS_DIR.glob("p2_exp_b_*.log"))
    problems = audit_outputs(paths, gpu_uuid, p2_logs)
    if problems:
        for p in problems:
            log(f"[audit] {p}")
        raise SystemExit("Sanitization audit failed on p2_exp_b logs!")
    log(f"[audit] {len(p2_logs)} p2_exp_b logs clean (no private paths or GPU UUIDs)")


if __name__ == "__main__":
    main()
