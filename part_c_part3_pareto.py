"""Part C Track 2 (Part 3) — Pareto Proof: Same-Tensor Control, Math Ablations,
IQ3_S / Q4_K_M Frontier vs. Equal-Byte Native Mixes, and Real Throughput Benchmarks.

Implements three stages on top of our verified Arm B1 MKL eigensolver and GGUF LoRA writer:

  Part 1 (Llama-3.1-8B, Q3_K_S + imatrix):
    - Same-tensor control: blk.31.ffn_down ALONE, rank-16 Hessian-weighted SVD-LoRA (+0.56 MiB)
      vs. G3's +21.88 MiB blk.31.ffn_down=q6_K bump.
    - Math ablations on l1_last5 ([1, 27, 28, 29, 30, 31], r=16, +3.38 MiB) vs. Arm B1:
        * unweighted_svd_r16: standard unweighted SVD of E (no diag(d) weighting)
        * sparse_col16: top-16 highest weighted-error input columns stored verbatim as rank-16 LoRA
        * tikhonov_ridge_r16: ridge-damped B = (U^T E) * d^2 / (d^2 + lambda), lambda = 0.01 * med(d^2)

  Part 2 (Llama-3.1-8B & Qwen2.5-7B, IQ3_S + imatrix & Q4_K_M + imatrix):
    - Quantize orig BF16 + orig.imatrix.gguf to IQ3_S and IQ3_M (reusing existing Q4_K_M / Q3_K_M).
    - Rank all ffn_down layers by diagonal-Hessian proxy ||E * diag(d)||_F^2; automatically select
      the top-6 highest-error layers per (model, quant).
    - Build & evaluate Arm B1 Hessian-weighted SVD-LoRA (top6 r=16 and all_layers r=16).
    - Build & evaluate equal-byte native controls:
        * Greedy --tensor-type promotions on the highest-error ffn_down layers (top-1 and ~+18-22 MiB).
        * Native llama-quantize --target-size (global multi-tensor DP allocator) matched to the exact
          byte budget of IQ3_S + all_layers r=16 and Q4_K_M + all_layers r=16.
    - Compute paired-chunk z-scores AND 10,000-resample paired chunk bootstrap 95% CIs on Delta Mean KLD.

  Part 3 (Llama-3.1-8B, IQ3_S & Q4_K_M):
    - Real pp512 and tg128 tok/s benchmarks (5 timed runs each) on Full GPU (-ngl 99 -fa on -t 16)
      and CPU (-ngl 0 -fa on -t 16) via llama-completion --perf (plus llama-bench base cross-check)
      for Base, Base + top6 r=16 LoRA, and Base + all32 r=16 LoRA.

All temp GGUFs, LoRA adapters, and per-run state JSONs live under
<quant-audit-dir>/track2_part3_pareto/. Sanitized logs live in results/part_c_logs/p3_*.log,
and sanitized results JSON in results/part_c_part3_pareto.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import socket
import statistics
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
    RESULTS_DIR,
    ROOT_DIR,
    SCORED_PER_CHUNK,
    THREADS,
    TOOLS_IMAGE,
    Gpu,
    Paths,
    audit_outputs,
    log,
    parse_chunks,
    per_chunk_means,
    run_container,
    write_log,
)
from part_c_part2_svd_lora import (
    METRIC_KEYS,
    _pct,
    _z,
    top_weighted_left_singular_vectors,
    weighted_low_rank_from_basis,
    write_lora_gguf,
)

if str(GGUF_PY_DIR) not in sys.path:
    sys.path.insert(0, str(GGUF_PY_DIR))
from gguf import GGUFReader  # type: ignore[import-not-found]
from gguf.quants import dequantize  # type: ignore[import-not-found]

RESULTS_JSON = RESULTS_DIR / "part_c_part3_pareto.json"
G3_RESULTS_JSON = RESULTS_DIR / "part_c_g3_layer_ablation.json"
PART2_RESULTS_JSON = RESULTS_DIR / "part_c_part2_linalg.json"

N_LAYERS_MAP = {"llama31_8b": 32, "qwen25_7b": 28}
L1_LAST5 = [1, 27, 28, 29, 30, 31]

_PROMPT_EVAL_RE = re.compile(
    r"prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*tokens\s*\([^,]+,\s*([0-9.]+)\s*tokens per second\)"
)
_GEN_EVAL_RE = re.compile(
    r"(?<!prompt )\beval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*runs\s*\([^,]+,\s*([0-9.]+)\s*tokens per second\)"
)
_BENCH_ROW_RE = re.compile(
    r"\|\s*(pp\d+|tg\d+)\s*\|\s*([0-9.]+)\s*(?:±|\+/-)\s*([0-9.]+)\s*\|"
)


class Part3Paths(Paths):
    def __init__(self, quant_audit_dir: Path) -> None:
        super().__init__(quant_audit_dir)
        self.p3_dir = self.qa / "track2_part3_pareto"
        self.part1_dir = self.p3_dir / "part1"
        self.part2_dir = self.p3_dir / "part2"
        self.part3_dir = self.p3_dir / "part3"
        self.state_dir = self.p3_dir / "state"

    def orig_bf16(self, m: str) -> Path:
        return self.gdir(m) / f"{m}_orig_bf16.gguf"

    def orig_imatrix(self, m: str) -> Path:
        return self.gdir(m) / f"{m}_orig.imatrix.gguf"

    def orig_quant(self, m: str, tag: str) -> Path:
        if tag in ("iq3s", "iq3m"):
            return self.part2_dir / f"{m}_orig_imat_{tag}.gguf"
        return self.gdir(m) / f"{m}_orig_imat_{tag}.gguf"

    def native_quant(self, m: str, base_tag: str, ctrl_key: str) -> Path:
        return self.part2_dir / f"{m}_{base_tag}_{ctrl_key}.gguf"

    def target_state(self, m: str) -> Path:
        return self.part2_dir / f"{m}_target_size.state"

    def p1_lora(self, arm: str) -> Path:
        return self.part1_dir / f"llama31_8b_p1_q3ks_{arm}_f16.lora.gguf"

    def p2_lora(self, m: str, qtag: str, subset: str, rank: int = 16) -> Path:
        return self.part2_dir / f"{m}_p2_{qtag}_{subset}_r{rank}_f16.lora.gguf"

    def bench_prompt(self) -> Path:
        return self.p3_dir / "bench_prompt_512.txt"

    def state(self, name: str) -> Path:
        return self.state_dir / f"{name}.json"


def save_state(paths: Part3Paths, name: str, record: dict[str, Any]) -> None:
    paths.state_dir.mkdir(parents=True, exist_ok=True)
    tmp = paths.state(name).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    tmp.replace(paths.state(name))


def load_state(paths: Part3Paths, name: str) -> dict[str, Any] | None:
    p = paths.state(name)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fail(what: str, text: str, log_rel: str) -> None:
    tail = "\n".join(text.splitlines()[-25:])
    log(f"[error] {what} failed; log: {log_rel}\n{tail}")
    raise RuntimeError(f"{what} failed")


# ---------------------------------------------------------------------------------------------
# Statistical Helpers: Paired-Chunk z-score + 10,000-Resample Paired Bootstrap 95% CI
# ---------------------------------------------------------------------------------------------

def paired_chunk_bootstrap(
    base_rec: dict[str, Any],
    cand_rec: dict[str, Any],
    n_boot: int = 10000,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Compute paired-chunk z-score and 10,000-resample bootstrap 95% CIs on Delta Mean KLD."""
    ka = np.asarray(per_chunk_means(base_rec["chunks"]["cum_mean_kld"]), dtype=np.float64)
    kb = np.asarray(per_chunk_means(cand_rec["chunks"]["cum_mean_kld"]), dtype=np.float64)
    d = kb - ka
    n = len(d)
    md = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    z_pair = float(md / (sd / math.sqrt(n))) if sd > 0 else None

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_a = ka[idx].mean(axis=1)
    boot_b = kb[idx].mean(axis=1)
    boot_d = boot_b - boot_a
    boot_pct = 100.0 * boot_d / np.maximum(boot_a, 1e-30)

    ci_nats = [float(np.quantile(boot_d, 0.025)), float(np.quantile(boot_d, 0.975))]
    ci_pct = [float(np.quantile(boot_pct, 0.025)), float(np.quantile(boot_pct, 0.975))]

    return {
        "mean_kld_delta_nats": float(cand_rec["mean_kld"] - base_rec["mean_kld"]),
        "mean_kld_delta_pct": _pct(cand_rec["mean_kld"], base_rec["mean_kld"]),
        "mean_kld_z_unpaired": _z(
            cand_rec.get("mean_kld"), base_rec.get("mean_kld"),
            cand_rec.get("mean_kld_stderr"), base_rec.get("mean_kld_stderr"),
        ),
        "median_kld_delta_pct": _pct(cand_rec.get("median_kld"), base_rec.get("median_kld")),
        "p999_kld_delta_pct": _pct(cand_rec.get("p999_kld"), base_rec.get("p999_kld")),
        "ppl_delta_pct": _pct(cand_rec.get("ppl"), base_rec.get("ppl")),
        "top1_delta_pp": float(cand_rec["same_top1_pct"] - base_rec["same_top1_pct"]),
        "n_chunks": n,
        "chunks_cand_lower": int(np.sum(d < 0)),
        "z_paired_chunks": z_pair,
        "boot_n": n_boot,
        "boot_delta_nats_ci95": ci_nats,
        "boot_delta_pct_ci95": ci_pct,
        "ci95_excludes_zero": bool(ci_nats[1] < 0.0 or ci_nats[0] > 0.0),
    }


def load_imatrix_rms_for_model(imat_path: Path, n_layers: int) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """Load d_act[L] = sqrt(in_sum2 / counts) for blk.{L}.ffn_down.weight and distribution stats."""
    r = GGUFReader(imat_path)
    raw = {t.name: np.array(t.data, dtype=np.float64).reshape(-1) for t in r.tensors}
    out: dict[int, np.ndarray] = {}
    all_d = []
    per_layer_min = []
    zeros = 0
    for L in range(n_layers):
        k = f"blk.{L}.ffn_down.weight"
        mean_sq = raw[k + ".in_sum2"] / raw[k + ".counts"][0]
        d = np.sqrt(np.maximum(mean_sq, 0.0))
        out[L] = d
        all_d.append(d)
        per_layer_min.append((float(d.min()), L))
        zeros += int((d == 0.0).sum())
    cat = np.concatenate(all_d)
    min_val, min_layer = min(per_layer_min, key=lambda x: x[0])
    stats = {
        "n_layers": n_layers,
        "total_channels": int(cat.size),
        "zeros": zeros,
        "min_d": float(min_val),
        "min_d_layer": int(min_layer),
        "p01_d": float(np.quantile(cat, 0.01)),
        "p05_d": float(np.quantile(cat, 0.05)),
        "median_d": float(np.median(cat)),
        "p95_d": float(np.quantile(cat, 0.95)),
        "max_d": float(cat.max()),
        "max_over_min": float(cat.max() / max(min_val, 1e-30)),
    }
    return out, stats


def _balance_and_quantize_fp16(
    A_fp64: np.ndarray,
    B_fp64: np.ndarray,
    E64: np.ndarray,
    d64: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Balance per-rank L2 norms between A (d_out, r) and B (r, d_in), cast to FP16, and score."""
    e_sq = d64 * d64
    b_norms = np.linalg.norm(B_fp64, axis=1)
    a_norms = np.linalg.norm(A_fp64, axis=0)
    scale = np.sqrt(np.where(a_norms > 0, b_norms / np.maximum(a_norms, 1e-30), 0.0))
    inv_scale = np.where(scale > 0, 1.0 / np.maximum(scale, 1e-30), 0.0)
    A_bal = A_fp64 * scale[None, :]
    B_bal = B_fp64 * inv_scale[:, None]

    A_f16 = A_bal.astype(np.float16)
    B_f16 = B_bal.astype(np.float16)
    if not (np.isfinite(A_f16).all() and np.isfinite(B_f16).all()):
        raise RuntimeError("Non-finite values in FP16 LoRA factors!")

    approx_fp64 = A_fp64 @ B_fp64
    approx_fp16 = A_f16.astype(np.float64) @ B_f16.astype(np.float64)
    w_before = float(np.sum((E64 * E64) * e_sq[None, :]))
    w_after_fp64 = float(np.sum(((E64 - approx_fp64) ** 2) * e_sq[None, :]))
    w_after_fp16 = float(np.sum(((E64 - approx_fp16) ** 2) * e_sq[None, :]))
    unw_before = float(np.sum(E64 * E64))
    unw_after_fp16 = float(np.sum((E64 - approx_fp16) ** 2))
    fp16_rel = float(np.linalg.norm(approx_fp16 - approx_fp64) / max(float(np.linalg.norm(approx_fp64)), 1e-30))
    return A_f16, B_f16, {
        "w_err_before": w_before,
        "w_err_after_fp64": w_after_fp64,
        "w_err_after_fp16": w_after_fp16,
        "w_err_reduction_pct_fp64": 100.0 * (1.0 - w_after_fp64 / max(w_before, 1e-30)),
        "w_err_reduction_pct_fp16": 100.0 * (1.0 - w_after_fp16 / max(w_before, 1e-30)),
        "unw_err_reduction_pct_fp16": 100.0 * (1.0 - unw_after_fp16 / max(unw_before, 1e-30)),
        "fp16_approx_rel_err": fp16_rel,
    }


def eval_gguf(
    paths: Part3Paths,
    gpu: Gpu,
    run_name: str,
    m: str,
    base_gguf: Path,
    corpus: str,
    lora_gguf: Path | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run llama-perplexity --kl-divergence on GPU 0 (resumable) and return saved state record."""
    prior = load_state(paths, run_name)
    if prior is not None:
        log(f"[skip] eval {run_name} recorded")
        return prior
    if not base_gguf.exists():
        raise RuntimeError(f"Missing base GGUF: {base_gguf}")
    if lora_gguf is not None and not lora_gguf.exists():
        raise RuntimeError(f"Missing LoRA GGUF: {lora_gguf}")

    what = f"p3 eval {run_name}"
    log(f"[run ] {what} (-ngl {NGL_FULL}" + (f", --lora {lora_gguf.name})" if lora_gguf else ")"))
    args = [
        "-v", f"{base_gguf.parent}:/base:ro",
        "-v", f"{paths.kld_dir}:/kld:ro",
        "-v", f"{DATA_DIR}:/data:ro",
    ]
    if lora_gguf is not None:
        args += ["-v", f"{lora_gguf.parent}:/lora:ro"]
    args += [
        "--entrypoint", "/app/llama", EVAL_IMAGE,
        "perplexity", "-m", f"/base/{base_gguf.name}",
    ]
    if lora_gguf is not None:
        args += ["--lora", f"/lora/{lora_gguf.name}"]
    args += [
        "-f", f"/data/{CORPORA[corpus]}",
        "--chunks", str(CHUNKS), "-c", str(CTX),
        "--kl-divergence-base", f"/kld/{paths.kld(m, corpus).name}", "--kl-divergence",
        "-ngl", NGL_FULL, "-fa", "on", "-t", str(THREADS),
    ]
    rc, text, elapsed, peak = run_container(args, what, gpu)
    log_rel = write_log(paths, LOGS_DIR / f"{run_name}.log", text)
    if rc != 0:
        fail(what, text, log_rel)
    parsed = parse_perplexity_output(text)
    chunks = parse_chunks(text)
    if "mean_kld" not in parsed or len(chunks["cum_mean_kld"]) != CHUNKS:
        fail(f"{what} (parse: {len(chunks['cum_mean_kld'])} chunks)", text, log_rel)
    for k in ("vram_breakdown", "vram_model_gb", "vram_kv_gb", "vram_compute_gb", "vram_total_gb", "model_path"):
        parsed.pop(k, None)

    base_bytes = base_gguf.stat().st_size
    lora_bytes = lora_gguf.stat().st_size if lora_gguf is not None else 0
    parsed.update({
        "run_name": run_name,
        "model": m,
        "corpus": corpus,
        "corpus_file": f"data/{CORPORA[corpus]}",
        "ngl": NGL_FULL,
        "base_gguf": base_gguf.name,
        "lora_gguf": lora_gguf.name if lora_gguf is not None else None,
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
    if meta:
        parsed.update(meta)
    save_state(paths, run_name, parsed)
    log(
        f"[done] {what} ({elapsed}s) PPL={parsed['ppl']:.4f} MeanKLD={parsed['mean_kld']:.6f} "
        f"MedKLD={parsed['median_kld']:.6f} p999={parsed['p999_kld']:.4f} Top1={parsed['same_top1_pct']:.3f} "
        f"total={parsed['disk_gb']:.4f} GB peak VRAM {peak} MiB"
    )
    return parsed


# ---------------------------------------------------------------------------------------------
# Part 1 — Same-Tensor Control & Math Ablations (Llama-3.1-8B, Q3_K_S + imatrix)
# ---------------------------------------------------------------------------------------------

def step_part1(paths: Part3Paths, gpu: Gpu) -> None:
    """Build & evaluate blk.31-only control and 3 math ablations on Llama-3.1-8B Q3_K_S + imatrix."""
    m = "llama31_8b"
    arms = ("blk31_only_r16", "l1_last5_unweighted_r16", "l1_last5_sparse_col16", "l1_last5_tikhonov_r16")
    base_q = paths.orig_quant(m, "q3ks")

    need_build = any(
        not paths.p1_lora(a).exists() or load_state(paths, f"p1_build_{a}") is None
        for a in arms
    ) or load_state(paths, "p1_imatrix_d_stats") is None

    if need_build:
        log("[run ] part1: loading Llama-3.1-8B orig BF16, orig Q3_K_S+imat, and orig imatrix")
        d_map, d_stats = load_imatrix_rms_for_model(paths.orig_imatrix(m), N_LAYERS_MAP[m])
        save_state(paths, "p1_imatrix_d_stats", d_stats)
        log(
            f"[diag] Llama imatrix d_j: min={d_stats['min_d']:.4e} (L{d_stats['min_d_layer']}), "
            f"p01={d_stats['p01_d']:.4e}, med={d_stats['median_d']:.4e}, max={d_stats['max_d']:.4e}, zeros={d_stats['zeros']}"
        )

        r_bf = GGUFReader(paths.orig_bf16(m))
        t_bf = {t.name: t for t in r_bf.tensors}
        r_q = GGUFReader(base_q)
        t_q = {t.name: t for t in r_q.tensors}

        # Precompute E = W_orig - W_hat for L1_LAST5 (includes L31!)
        E_map: dict[int, np.ndarray] = {}
        for L in L1_LAST5:
            k = f"blk.{L}.ffn_down.weight"
            W0 = dequantize(t_bf[k].data, t_bf[k].tensor_type).astype(np.float64)
            Wh = dequantize(t_q[k].data, t_q[k].tensor_type).astype(np.float64)
            E_map[L] = W0 - Wh

        rank = 16
        # 1. blk31_only_r16 (+0.56 MiB): Hessian-weighted rank-16 SVD on blk.31.ffn_down ALONE
        U31, ev31 = top_weighted_left_singular_vectors(E_map[31], d_map[31], max_rank=rank)
        A31, B31, m31 = weighted_low_rank_from_basis(E_map[31], d_map[31], U31, ev31, rank=rank)
        nb = write_lora_gguf(paths.p1_lora("blk31_only_r16"), "llama", rank, {31: (A31, B31)})
        save_state(paths, "p1_build_blk31_only_r16", {
            "arm": "blk31_only_r16", "layers": [31], "rank": rank,
            "lora_bytes": nb, "lora_mib": round(nb / (1024.0 ** 2), 4),
            "l31_metrics": m31,
        })
        log(f"[done] part1 blk31_only_r16: {nb / 1048576:.3f} MiB | L31 weighted MSE cut={m31['w_err_reduction_pct_fp16']:.2f}%")

        # 2. l1_last5_unweighted_r16 (+3.38 MiB): unweighted SVD (d = ones)
        f_unw: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        m_unw: dict[str, Any] = {}
        for L in L1_LAST5:
            E = E_map[L]
            U_u, _ = top_weighted_left_singular_vectors(E, np.ones(E.shape[1], dtype=np.float64), max_rank=rank)
            A_f16, B_f16, md = _balance_and_quantize_fp16(U_u, U_u.T @ E, E, d_map[L])
            f_unw[L] = (A_f16, B_f16)
            m_unw[str(L)] = md
        nb = write_lora_gguf(paths.p1_lora("l1_last5_unweighted_r16"), "llama", rank, f_unw)
        sel_b = sum(m_unw[str(L)]["w_err_before"] for L in L1_LAST5)
        sel_a = sum(m_unw[str(L)]["w_err_after_fp16"] for L in L1_LAST5)
        save_state(paths, "p1_build_l1_last5_unweighted_r16", {
            "arm": "l1_last5_unweighted_r16", "layers": L1_LAST5, "rank": rank,
            "lora_bytes": nb, "lora_mib": round(nb / (1024.0 ** 2), 4),
            "selected_w_err_reduction_pct": 100.0 * (1.0 - sel_a / max(sel_b, 1e-30)),
            "per_layer": m_unw,
        })
        log(
            f"[done] part1 l1_last5_unweighted_r16: {nb / 1048576:.3f} MiB | "
            f"selected weighted MSE cut={100.0 * (1.0 - sel_a / sel_b):.2f}% "
            f"(L1={m_unw['1']['w_err_reduction_pct_fp16']:.2f}%, L31={m_unw['31']['w_err_reduction_pct_fp16']:.2f}%)"
        )

        # 3. l1_last5_sparse_col16 (+3.38 MiB): top-16 exact input columns ranked by ||E[:, j]||_2^2 * d_j^2
        f_col: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        m_col: dict[str, Any] = {}
        for L in L1_LAST5:
            E = E_map[L]
            d = d_map[L]
            col_scores = np.sum(E * E, axis=0) * (d * d)
            top_cols = np.argsort(col_scores)[::-1][:rank]
            A_raw = E[:, top_cols].copy()
            B_raw = np.zeros((rank, E.shape[1]), dtype=np.float64)
            for k_i, cj in enumerate(top_cols):
                B_raw[k_i, cj] = 1.0
            A_f16, B_f16, md = _balance_and_quantize_fp16(A_raw, B_raw, E, d)
            md["top_cols"] = [int(x) for x in top_cols[:5]]
            f_col[L] = (A_f16, B_f16)
            m_col[str(L)] = md
        nb = write_lora_gguf(paths.p1_lora("l1_last5_sparse_col16"), "llama", rank, f_col)
        sel_b = sum(m_col[str(L)]["w_err_before"] for L in L1_LAST5)
        sel_a = sum(m_col[str(L)]["w_err_after_fp16"] for L in L1_LAST5)
        save_state(paths, "p1_build_l1_last5_sparse_col16", {
            "arm": "l1_last5_sparse_col16", "layers": L1_LAST5, "rank": rank,
            "lora_bytes": nb, "lora_mib": round(nb / (1024.0 ** 2), 4),
            "selected_w_err_reduction_pct": 100.0 * (1.0 - sel_a / max(sel_b, 1e-30)),
            "per_layer": m_col,
        })
        log(
            f"[done] part1 l1_last5_sparse_col16: {nb / 1048576:.3f} MiB | "
            f"selected weighted MSE cut={100.0 * (1.0 - sel_a / sel_b):.2f}% "
            f"(L1={m_col['1']['w_err_reduction_pct_fp16']:.2f}%, L31={m_col['31']['w_err_reduction_pct_fp16']:.2f}%)"
        )

        # 4. l1_last5_tikhonov_r16 (+3.38 MiB): ridge-damped B = (U_r^T E) * d^2 / (d^2 + lambda), lam = 0.01*med(d^2)
        f_tik: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        m_tik: dict[str, Any] = {}
        for L in L1_LAST5:
            E = E_map[L]
            d = d_map[L]
            d2 = d * d
            lam = 0.01 * float(np.median(d2))
            shrink = d2 / (d2 + lam)
            U_w, _ = top_weighted_left_singular_vectors(E, d, max_rank=rank)
            B_ridge = (U_w.T @ E) * shrink[None, :]
            A_f16, B_f16, md = _balance_and_quantize_fp16(U_w, B_ridge, E, d)
            md["lambda"] = lam
            md["shrink_min"] = float(shrink.min())
            md["shrink_p05"] = float(np.quantile(shrink, 0.05))
            md["shrink_median"] = float(np.median(shrink))
            md["shrink_max"] = float(shrink.max())
            f_tik[L] = (A_f16, B_f16)
            m_tik[str(L)] = md
        nb = write_lora_gguf(paths.p1_lora("l1_last5_tikhonov_r16"), "llama", rank, f_tik)
        sel_b = sum(m_tik[str(L)]["w_err_before"] for L in L1_LAST5)
        sel_a = sum(m_tik[str(L)]["w_err_after_fp16"] for L in L1_LAST5)
        save_state(paths, "p1_build_l1_last5_tikhonov_r16", {
            "arm": "l1_last5_tikhonov_r16", "layers": L1_LAST5, "rank": rank,
            "ridge_formula": "lambda = 0.01 * median(d^2); B_ridge = (U^T E) * d^2 / (d^2 + lambda)",
            "lora_bytes": nb, "lora_mib": round(nb / (1024.0 ** 2), 4),
            "selected_w_err_reduction_pct": 100.0 * (1.0 - sel_a / max(sel_b, 1e-30)),
            "per_layer": m_tik,
        })
        log(
            f"[done] part1 l1_last5_tikhonov_r16: {nb / 1048576:.3f} MiB | "
            f"selected weighted MSE cut={100.0 * (1.0 - sel_a / sel_b):.2f}% "
            f"(L1={m_tik['1']['w_err_reduction_pct_fp16']:.2f}%, L31={m_tik['31']['w_err_reduction_pct_fp16']:.2f}%)"
        )

    # Evaluate all 4 Part 1 adapters on wiki & code
    for arm in arms:
        for corpus in CORPORA:
            eval_gguf(
                paths, gpu,
                run_name=f"p3_p1_{m}_{corpus}_{arm}",
                m=m, base_gguf=base_q, corpus=corpus,
                lora_gguf=paths.p1_lora(arm),
                meta={"part": "part1", "arm": arm, "quant": "Q3_K_S"},
            )


# ---------------------------------------------------------------------------------------------
# Part 2 — Real Frontier Test: IQ3_S + imatrix & Q4_K_M + imatrix (Llama-3.1-8B & Qwen2.5-7B)
# ---------------------------------------------------------------------------------------------

def _quantize_gguf(
    paths: Part3Paths,
    m: str,
    out_path: Path,
    qtype: str,
    log_name: str,
    threads: int,
    extra_args: list[str] | None = None,
    mount_work_dir: Path | None = None,
) -> dict[str, Any]:
    """Run CPU llama-quantize with orig.imatrix.gguf (resumable)."""
    prior = load_state(paths, log_name)
    if out_path.exists() and prior is not None:
        log(f"[skip] quantize {out_path.name} exists")
        return prior
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.gguf")
    work_dir = mount_work_dir or out_path.parent
    what = f"p3 quantize {out_path.name}"
    log(f"[run ] {what}")
    args = [
        "-v", f"{paths.gdir(m)}:/orig:ro",
        "-v", f"{work_dir}:/work",
        "--entrypoint", "/app/llama-quantize", TOOLS_IMAGE,
        "--imatrix", f"/orig/{paths.orig_imatrix(m).name}",
    ]
    if extra_args:
        args += extra_args
    args += [f"/orig/{paths.orig_bf16(m).name}", f"/work/{tmp.name}", qtype, str(threads)]
    rc, text, elapsed, _ = run_container(args, what, None)
    log_rel = write_log(paths, LOGS_DIR / f"{log_name}.log", text)
    if rc != 0 or not tmp.exists():
        fail(what, text, log_rel)
    tmp.replace(out_path)
    rec = {
        "run_name": log_name,
        "model": m,
        "type": qtype,
        "extra_args": extra_args or [],
        "gguf": out_path.name,
        "size_bytes": out_path.stat().st_size,
        "disk_gb": round(out_path.stat().st_size / 1e9, 4),
        "elapsed_sec": elapsed,
        "log_file": log_rel,
    }
    save_state(paths, log_name, rec)
    log(f"[done] {what} ({elapsed}s, {rec['disk_gb']:.4f} GB)")
    return rec


def step_part2_quant(paths: Part3Paths, models: list[str], quant_threads: int) -> None:
    """Quantize orig BF16 + orig.imatrix to IQ3_S and IQ3_M on both models."""
    jobs = [(m, qtype, tag) for m in models for qtype, tag in (("IQ3_S", "iq3s"), ("IQ3_M", "iq3m"))]
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [
            ex.submit(
                _quantize_gguf,
                paths, m, paths.orig_quant(m, tag), qtype,
                f"p3_p2_{m}_orig_imat_{tag}_quantize", quant_threads,
            )
            for m, qtype, tag in jobs
        ]
        for f in futs:
            f.result()


def step_part2_lora(paths: Part3Paths, models: list[str]) -> None:
    """Rank ffn_down layers by diagonal-Hessian MSE on IQ3_S & Q4_K_M and build top6 & all r=16 LoRAs."""
    rank = 16
    for m in models:
        n_layers = N_LAYERS_MAP[m]
        todo_quants = []
        for qtype, qtag in (("IQ3_S", "iq3s"), ("Q4_K_M", "q4km")):
            done = (
                load_state(paths, f"p2_ranking_{m}_{qtag}") is not None
                and paths.p2_lora(m, qtag, "top6", rank).exists()
                and paths.p2_lora(m, qtag, "all", rank).exists()
                and load_state(paths, f"p2_build_{m}_{qtag}_top6_r{rank}") is not None
                and load_state(paths, f"p2_build_{m}_{qtag}_all_r{rank}") is not None
            )
            if not done:
                todo_quants.append((qtype, qtag))
        if not todo_quants:
            log(f"[skip] part2_lora {m}: all IQ3_S & Q4_K_M adapters built")
            continue

        log(f"[run ] part2_lora {m}: loading orig BF16 and orig imatrix")
        d_map, d_stats = load_imatrix_rms_for_model(paths.orig_imatrix(m), n_layers)
        save_state(paths, f"p2_imatrix_d_stats_{m}", d_stats)
        r_bf = GGUFReader(paths.orig_bf16(m))
        arch = r_bf.fields["general.architecture"].contents()
        t_bf = {t.name: t for t in r_bf.tensors}
        W_orig_map = {
            L: dequantize(t_bf[f"blk.{L}.ffn_down.weight"].data, t_bf[f"blk.{L}.ffn_down.weight"].tensor_type).astype(np.float64)
            for L in range(n_layers)
        }

        for qtype, qtag in todo_quants:
            t0 = time.time()
            qpath = paths.orig_quant(m, qtag)
            log(f"[run ] part2_lora {m}/{qtype}: profiling all {n_layers} ffn_down layers & computing r={rank} SVDs")
            rq = GGUFReader(qpath)
            tq = {t.name: t for t in rq.tensors}

            layer_rows = []
            factors_all: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            metrics_all: dict[int, dict[str, float]] = {}

            for L in range(n_layers):
                k = f"blk.{L}.ffn_down.weight"
                t_obj = tq[k]
                Wh = dequantize(t_obj.data, t_obj.tensor_type).astype(np.float64)
                E = W_orig_map[L] - Wh
                U_r, ev_r = top_weighted_left_singular_vectors(E, d_map[L], max_rank=rank)
                A_f16, B_f16, md = weighted_low_rank_from_basis(E, d_map[L], U_r, ev_r, rank=rank)
                factors_all[L] = (A_f16, B_f16)
                metrics_all[L] = md
                layer_rows.append({
                    "layer": L,
                    "tensor_type": t_obj.tensor_type.name,
                    "w_err_before": md["w_err_before"],
                    "w_err_after_fp16": md["w_err_after_fp16"],
                    "w_err_cut_abs": md["w_err_before"] - md["w_err_after_fp16"],
                    "w_err_reduction_pct_fp16": md["w_err_reduction_pct_fp16"],
                    "fp16_approx_rel_err": md["fp16_approx_rel_err"],
                })

            tot_err = sum(r["w_err_before"] for r in layer_rows)
            for r in layer_rows:
                r["error_share_pct"] = 100.0 * r["w_err_before"] / max(tot_err, 1e-30)

            ranked = sorted(layer_rows, key=lambda r: r["w_err_before"], reverse=True)
            top6_layers = [r["layer"] for r in ranked[:6]]
            unprom_q4k_ranked = [r["layer"] for r in ranked if r["tensor_type"] == "Q4_K"]

            ranking_rec = {
                "model": m,
                "arch": arch,
                "quant": qtype,
                "qtag": qtag,
                "n_layers": n_layers,
                "total_w_err_before": tot_err,
                "top6_layers": top6_layers,
                "top6_error_share_pct": sum(r["error_share_pct"] for r in ranked[:6]),
                "unpromoted_q4k_ranked": unprom_q4k_ranked,
                "ranked_layers": ranked,
            }
            save_state(paths, f"p2_ranking_{m}_{qtag}", ranking_rec)
            log(
                f"[diag] {m}/{qtype} top-6 ffn_down layers={top6_layers} "
                f"(types={[r['tensor_type'] for r in ranked[:6]]}, "
                f"share={ranking_rec['top6_error_share_pct']:.1f}% of total ffn_down MSE)"
            )

            for subset, layers in (("top6", top6_layers), ("all", list(range(n_layers)))):
                out_lora = paths.p2_lora(m, qtag, subset, rank)
                nb = write_lora_gguf(out_lora, arch, rank, {L: factors_all[L] for L in layers})
                tot_after = sum(
                    metrics_all[L]["w_err_after_fp16"] if L in layers else metrics_all[L]["w_err_before"]
                    for L in range(n_layers)
                )
                sel_b = sum(metrics_all[L]["w_err_before"] for L in layers)
                sel_a = sum(metrics_all[L]["w_err_after_fp16"] for L in layers)
                build_rec = {
                    "model": m,
                    "quant": qtype,
                    "qtag": qtag,
                    "subset": subset,
                    "layers": layers,
                    "rank": rank,
                    "base_gguf": qpath.name,
                    "base_bytes": qpath.stat().st_size,
                    "lora_gguf": out_lora.name,
                    "lora_bytes": nb,
                    "lora_mib": round(nb / (1024.0 ** 2), 3),
                    "total_bytes": qpath.stat().st_size + nb,
                    "total_gb": round((qpath.stat().st_size + nb) / 1e9, 4),
                    "all_layers_w_err_before": tot_err,
                    "all_layers_w_err_after_fp16": tot_after,
                    "all_layers_w_err_reduction_pct": 100.0 * (1.0 - tot_after / max(tot_err, 1e-30)),
                    "selected_w_err_reduction_pct": 100.0 * (1.0 - sel_a / max(sel_b, 1e-30)),
                    "max_fp16_approx_rel_err": max(metrics_all[L]["fp16_approx_rel_err"] for L in layers),
                    "elapsed_sec": round(time.time() - t0, 2),
                }
                save_state(paths, f"p2_build_{m}_{qtag}_{subset}_r{rank}", build_rec)
                log(
                    f"[done] part2_lora {m}/{qtype}/{subset}/r{rank}: lora={build_rec['lora_mib']:.2f} MiB | "
                    f"all-layer weighted MSE cut={build_rec['all_layers_w_err_reduction_pct']:.2f}%"
                )


def _native_control_specs(paths: Part3Paths, m: str) -> list[dict[str, Any]]:
    """Build deterministic equal-byte native control specifications from Part 2 error rankings."""
    r_iq3s = load_state(paths, f"p2_ranking_{m}_iq3s")
    r_q4km = load_state(paths, f"p2_ranking_{m}_q4km")
    b_iq3s_all = load_state(paths, f"p2_build_{m}_iq3s_all_r16")
    b_q4km_all = load_state(paths, f"p2_build_{m}_q4km_all_r16")
    if None in (r_iq3s, r_q4km, b_iq3s_all, b_q4km_all):
        raise RuntimeError(f"Missing Part 2 ranking/build state for {m}; run part2_lora first")
    assert r_iq3s and r_q4km and b_iq3s_all and b_q4km_all

    iq3s_top = r_iq3s["top6_layers"]
    q4km_unprom = r_q4km["unpromoted_q4k_ranked"]

    specs: list[dict[str, Any]] = []

    # --- IQ3_S equal-byte native controls ---
    # 1. Top-1 ffn_down -> q4_K (+7.44 MiB Llama / +8.60 MiB Qwen)
    L1 = iq3s_top[0]
    specs.append({
        "base_qtype": "IQ3_S", "base_tag": "iq3s", "ctrl_key": "native_top1_q4k",
        "desc": f"IQ3_S + blk.{L1}.ffn_down=q4_K",
        "extra_args": ["--tensor-type", f"blk\\.{L1}\\.ffn_down=q4_K"],
        "promoted_layers": [L1], "promoted_type": "q4_K",
    })

    # 2. Equal-byte (~+18-22 MiB) spread across top-3 (Llama: +22.3 MiB) or top-2 (Qwen: +17.2 MiB) -> q4_K
    k_spread = 3 if m == "llama31_8b" else 2
    ls_spread = iq3s_top[:k_spread]
    t_args_spread: list[str] = []
    for L in ls_spread:
        t_args_spread += ["--tensor-type", f"blk\\.{L}\\.ffn_down=q4_K"]
    specs.append({
        "base_qtype": "IQ3_S", "base_tag": "iq3s", "ctrl_key": f"native_top{k_spread}_q4k",
        "desc": f"IQ3_S + blk.{ls_spread}.ffn_down=q4_K",
        "extra_args": t_args_spread,
        "promoted_layers": ls_spread, "promoted_type": "q4_K",
    })

    # 3. Equal-byte concentrated on #1 layer: q6_K on Llama (+21.88 MiB) / q5_K on Qwen (+16.69 MiB)
    conc_type = "q6_K" if m == "llama31_8b" else "q5_K"
    specs.append({
        "base_qtype": "IQ3_S", "base_tag": "iq3s", "ctrl_key": f"native_top1_{conc_type.lower()}",
        "desc": f"IQ3_S + blk.{L1}.ffn_down={conc_type}",
        "extra_args": ["--tensor-type", f"blk\\.{L1}\\.ffn_down={conc_type}"],
        "promoted_layers": [L1], "promoted_type": conc_type,
    })

    # 4. llama-quantize --target-size matching exact IQ3_S + all_layers r=16 bytes!
    target_mb_iq3s = int(round(b_iq3s_all["total_bytes"] / (1024.0 ** 2)))
    specs.append({
        "base_qtype": "IQ3_S", "base_tag": "iq3s", "ctrl_key": "native_target_size",
        "desc": f"llama-quantize --target-size {target_mb_iq3s}M (global DP matching IQ3_S + all r=16)",
        "extra_args": ["--target-size", f"{target_mb_iq3s}M", "--state-file", f"/work/{paths.target_state(m).name}"],
        "promoted_layers": [], "promoted_type": "target_size_dp",
        "use_target_size": True,
    })

    # --- Q4_K_M equal-byte native controls ---
    # Pin ALL ffn_down layers explicitly to prevent llama-quantize's internal i_ffn_down%3 counter
    # from shifting and silently demoting subsequent Q6_K layers when overriding a Q4_K layer!
    orig_q4km_types = {r["layer"]: r["tensor_type"].lower().replace("q4_k", "q4_K").replace("q5_k", "q5_K").replace("q6_k", "q6_K") for r in r_q4km["ranked_layers"]}

    def _pinned_q4km_args(promotions: dict[int, str]) -> list[str]:
        out_args: list[str] = []
        for L in range(N_LAYERS_MAP[m]):
            t_str = promotions.get(L, orig_q4km_types[L])
            out_args += ["--tensor-type", f"blk\\.{L}\\.ffn_down={t_str}"]
        return out_args

    # 5. Top-1 unpromoted q4_K ffn_down -> q6_K (+14.44 MiB Llama / +16.69 MiB Qwen)
    u1 = q4km_unprom[0]
    specs.append({
        "base_qtype": "Q4_K_M", "base_tag": "q4km", "ctrl_key": "native_unprom_top1_q6k",
        "desc": f"Q4_K_M + blk.{u1}.ffn_down=q6_K (all other ffn_down pinned)",
        "extra_args": _pinned_q4km_args({u1: "q6_K"}),
        "promoted_layers": [u1], "promoted_type": "q6_K",
        "expected_ffn_down_types": {L: ("Q6_K" if L == u1 else orig_q4km_types[L].upper()) for L in range(N_LAYERS_MAP[m])},
    })

    # 6. Top-3 (Llama: +21.00 MiB) / Top-2 (Qwen: +16.19 MiB) unpromoted q4_K ffn_down -> q5_K
    k_q5 = 3 if m == "llama31_8b" else 2
    ls_q5 = q4km_unprom[:k_q5]
    specs.append({
        "base_qtype": "Q4_K_M", "base_tag": "q4km", "ctrl_key": f"native_unprom_top{k_q5}_q5k",
        "desc": f"Q4_K_M + blk.{ls_q5}.ffn_down=q5_K (all other ffn_down pinned)",
        "extra_args": _pinned_q4km_args({L: "q5_K" for L in ls_q5}),
        "promoted_layers": ls_q5, "promoted_type": "q5_K",
        "expected_ffn_down_types": {L: ("Q5_K" if L in ls_q5 else orig_q4km_types[L].upper()) for L in range(N_LAYERS_MAP[m])},
    })

    # 7. Top-2 unpromoted q4_K ffn_down -> q6_K (+28.88 MiB Llama / +33.39 MiB Qwen; upper-bracket check)
    ls_q6 = q4km_unprom[:2]
    specs.append({
        "base_qtype": "Q4_K_M", "base_tag": "q4km", "ctrl_key": "native_unprom_top2_q6k",
        "desc": f"Q4_K_M + blk.{ls_q6}.ffn_down=q6_K (all other ffn_down pinned)",
        "extra_args": _pinned_q4km_args({L: "q6_K" for L in ls_q6}),
        "promoted_layers": ls_q6, "promoted_type": "q6_K",
        "expected_ffn_down_types": {L: ("Q6_K" if L in ls_q6 else orig_q4km_types[L].upper()) for L in range(N_LAYERS_MAP[m])},
    })

    # 8. llama-quantize --target-size matching exact Q4_K_M + all_layers r=16 bytes!
    target_mb_q4km = int(round(b_q4km_all["total_bytes"] / (1024.0 ** 2)))
    specs.append({
        "base_qtype": "Q4_K_M", "base_tag": "q4km", "ctrl_key": "native_target_size",
        "desc": f"llama-quantize --target-size {target_mb_q4km}M (global DP matching Q4_K_M + all r=16)",
        "extra_args": ["--target-size", f"{target_mb_q4km}M", "--state-file", f"/work/{paths.target_state(m).name}"],
        "promoted_layers": [], "promoted_type": "target_size_dp",
        "use_target_size": True,
    })

    return specs


def step_part2_native(paths: Part3Paths, models: list[str], quant_threads: int) -> None:
    """Build greedy equal-byte --tensor-type controls AND --target-size controls for both models."""
    for m in models:
        specs = _native_control_specs(paths, m)
        save_state(paths, f"p2_native_specs_{m}", {"model": m, "specs": specs})
        # Run --tensor-type controls in parallel (2 workers), then --target-size sequentially (shares state file!)
        non_ts = [s for s in specs if not s.get("use_target_size")]
        ts_specs = [s for s in specs if s.get("use_target_size")]

        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = [
                ex.submit(
                    _quantize_gguf,
                    paths, m,
                    paths.native_quant(m, s["base_tag"], s["ctrl_key"]),
                    s["base_qtype"],
                    f"p3_p2_{m}_{s['base_tag']}_{s['ctrl_key']}_quantize",
                    quant_threads,
                    s["extra_args"],
                )
                for s in non_ts
            ]
            for f in futs:
                f.result()

        for s in ts_specs:
            _quantize_gguf(
                paths, m,
                paths.native_quant(m, s["base_tag"], s["ctrl_key"]),
                s["base_qtype"],
                f"p3_p2_{m}_{s['base_tag']}_{s['ctrl_key']}_quantize",
                quant_threads,
                s["extra_args"],
            )


def step_part2_eval(paths: Part3Paths, gpu: Gpu, models: list[str]) -> None:
    """Run all Part 2 GPU evaluations on GPU 0 (IQ3_S, IQ3_M, SVD-LoRAs, and equal-byte native controls)."""
    for m in models:
        # 1. Base IQ3_S and IQ3_M
        for qtype, qtag in (("IQ3_S", "iq3s"), ("IQ3_M", "iq3m")):
            for corpus in CORPORA:
                eval_gguf(
                    paths, gpu,
                    run_name=f"p3_p2_{m}_{corpus}_base_{qtag}",
                    m=m, base_gguf=paths.orig_quant(m, qtag), corpus=corpus,
                    meta={"part": "part2", "kind": "base", "quant": qtype, "qtag": qtag},
                )

        # 2. Arm B1 SVD-LoRAs on IQ3_S and Q4_K_M (top6 r=16 and all r=16)
        for qtype, qtag in (("IQ3_S", "iq3s"), ("Q4_K_M", "q4km")):
            base_q = paths.orig_quant(m, qtag)
            for subset in ("top6", "all"):
                lora_p = paths.p2_lora(m, qtag, subset, 16)
                for corpus in CORPORA:
                    eval_gguf(
                        paths, gpu,
                        run_name=f"p3_p2_{m}_{corpus}_svd_{qtag}_{subset}_r16",
                        m=m, base_gguf=base_q, corpus=corpus, lora_gguf=lora_p,
                        meta={"part": "part2", "kind": "svd_lora", "quant": qtype, "qtag": qtag, "subset": subset, "rank": 16},
                    )

        # 3. Equal-byte native controls
        specs = _native_control_specs(paths, m)
        for s in specs:
            ctrl_gguf = paths.native_quant(m, s["base_tag"], s["ctrl_key"])
            for corpus in CORPORA:
                eval_gguf(
                    paths, gpu,
                    run_name=f"p3_p2_{m}_{corpus}_{s['base_tag']}_{s['ctrl_key']}",
                    m=m, base_gguf=ctrl_gguf, corpus=corpus,
                    meta={
                        "part": "part2", "kind": "native_control",
                        "quant": s["base_qtype"], "qtag": s["base_tag"],
                        "ctrl_key": s["ctrl_key"], "desc": s["desc"],
                    },
                )


# ---------------------------------------------------------------------------------------------
# Part 3 — Real Throughput Benchmarks (pp512 & tg128 tok/s on GPU and CPU)
# ---------------------------------------------------------------------------------------------

def _ensure_512_prompt(paths: Part3Paths) -> Path:
    p = paths.bench_prompt()
    if p.exists():
        return p
    from transformers import AutoTokenizer
    p.parent.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(paths.hf("llama31_8b", "orig")))
    txt = (DATA_DIR / "wikitext2_test.txt").read_text(encoding="utf-8")
    all_ids = tok.encode(txt, add_special_tokens=False)
    k = 511
    prompt = tok.decode(all_ids[:k], skip_special_tokens=True)
    while len(tok.encode(prompt, add_special_tokens=True)) > 512:
        k -= 1
        prompt = tok.decode(all_ids[:k], skip_special_tokens=True)
    while len(tok.encode(prompt, add_special_tokens=True)) < 512:
        k += 1
        prompt = tok.decode(all_ids[:k], skip_special_tokens=True)
    assert len(tok.encode(prompt, add_special_tokens=True)) == 512
    p.write_text(prompt, encoding="utf-8")
    return p


def step_part3_bench(paths: Part3Paths, gpu: Gpu, n_runs: int = 5) -> None:
    """Measure pp512 and tg128 tok/s for Llama-3.1-8B IQ3_S and Q4_K_M on GPU (-ngl 99) and CPU (-ngl 0)."""
    m = "llama31_8b"
    prompt_file = _ensure_512_prompt(paths)

    # 1. Reference llama-bench on base models (GPU and CPU, no LoRA)
    for qtype, qtag in (("IQ3_S", "iq3s"), ("Q4_K_M", "q4km")):
        base_q = paths.orig_quant(m, qtag)
        for device, ngl, use_gpu in (("gpu", "99", True), ("cpu", "0", False)):
            st_name = f"p3_bench_llamabench_{qtag}_{device}"
            if load_state(paths, st_name) is not None:
                log(f"[skip] {st_name} recorded")
                continue
            what = f"p3 llama-bench {qtype}/{device}"
            log(f"[run ] {what}")
            args = [
                "-v", f"{base_q.parent}:/models:ro",
                "--entrypoint", "/app/llama-bench", TOOLS_IMAGE,
                "-m", f"/models/{base_q.name}",
                "-p", "512", "-n", "128", "-r", str(n_runs),
                "-ngl", ngl, "-fa", "1", "-t", str(THREADS),
            ]
            rc, text, elapsed, peak = run_container(args, what, gpu if use_gpu else None)
            log_rel = write_log(paths, LOGS_DIR / f"{st_name}.log", text)
            if rc != 0:
                fail(what, text, log_rel)
            rows = _BENCH_ROW_RE.findall(text)
            parsed = {name: {"mean_tps": float(mu), "sd_tps": float(sd)} for name, mu, sd in rows}
            rec = {
                "tool": "llama-bench", "model": m, "quant": qtype, "qtag": qtag,
                "device": device, "ngl": ngl, "n_runs": n_runs,
                "metrics": parsed, "elapsed_sec": elapsed, "peak_vram_mib": peak, "log_file": log_rel,
            }
            save_state(paths, st_name, rec)
            log(f"[done] {what}: pp512={parsed.get('pp512')} tg128={parsed.get('tg128')}")

    # 2. Apples-to-apples timed llama-completion --perf across Base, top6 r=16, and all32 r=16
    for qtype, qtag in (("IQ3_S", "iq3s"), ("Q4_K_M", "q4km")):
        base_q = paths.orig_quant(m, qtag)
        configs: list[tuple[str, Path | None]] = [
            ("base", None),
            ("top6_r16", paths.p2_lora(m, qtag, "top6", 16)),
            ("all32_r16", paths.p2_lora(m, qtag, "all", 16)),
        ]
        for device, ngl, use_gpu in (("gpu", "99", True), ("cpu", "0", False)):
            for cfg_name, lora_p in configs:
                st_name = f"p3_bench_comp_{qtag}_{device}_{cfg_name}"
                if load_state(paths, st_name) is not None:
                    log(f"[skip] {st_name} recorded")
                    continue
                pp_list: list[float] = []
                tg_list: list[float] = []
                pp_toks_list: list[int] = []
                tg_runs_list: list[int] = []
                peak_max = 0
                all_logs: list[str] = []

                for r_i in range(n_runs):
                    what = f"p3 bench {qtype}/{device}/{cfg_name} run {r_i + 1}/{n_runs}"
                    args = [
                        "-v", f"{base_q.parent}:/models:ro",
                        "-v", f"{prompt_file.parent}:/prompt:ro",
                    ]
                    if lora_p is not None:
                        args += ["-v", f"{lora_p.parent}:/lora:ro"]
                    args += [
                        "--entrypoint", "/app/llama-completion", TOOLS_IMAGE,
                        "-m", f"/models/{base_q.name}",
                    ]
                    if lora_p is not None:
                        args += ["--lora", f"/lora/{lora_p.name}"]
                    args += [
                        "-f", f"/prompt/{prompt_file.name}",
                        "-n", "128", "--ignore-eos", "--no-display-prompt", "--simple-io",
                        "--perf", "-c", "1024", "-s", "42", "--temp", "0",
                        "-ngl", ngl, "-fa", "on", "-t", str(THREADS), "-tb", str(THREADS),
                    ]
                    rc, text, elapsed, peak = run_container(args, what, gpu if use_gpu else None)
                    all_logs.append(f"=== RUN {r_i + 1}/{n_runs} ({elapsed}s) ===\n{text}")
                    if rc != 0:
                        log_rel = write_log(paths, LOGS_DIR / f"{st_name}.log", "\n".join(all_logs))
                        fail(what, text, log_rel)
                    m_pp = _PROMPT_EVAL_RE.search(text)
                    m_tg = _GEN_EVAL_RE.search(text)
                    if not m_pp or not m_tg:
                        log_rel = write_log(paths, LOGS_DIR / f"{st_name}.log", "\n".join(all_logs))
                        fail(f"{what} (parse failed)", text, log_rel)
                    pp_toks_list.append(int(m_pp.group(2)))
                    pp_list.append(float(m_pp.group(3)))
                    tg_runs_list.append(int(m_tg.group(2)))
                    tg_list.append(float(m_tg.group(3)))
                    if peak is not None:
                        peak_max = max(peak_max, peak)

                log_rel = write_log(paths, LOGS_DIR / f"{st_name}.log", "\n".join(all_logs))
                rec = {
                    "tool": "llama-completion --perf",
                    "model": m,
                    "quant": qtype,
                    "qtag": qtag,
                    "device": device,
                    "ngl": ngl,
                    "config": cfg_name,
                    "lora_mib": round(lora_p.stat().st_size / (1024.0 ** 2), 3) if lora_p else 0.0,
                    "n_runs": n_runs,
                    "pp_tokens": pp_toks_list,
                    "tg_runs": tg_runs_list,
                    "pp512_runs_tps": pp_list,
                    "tg128_runs_tps": tg_list,
                    "pp512_mean_tps": float(statistics.mean(pp_list)),
                    "pp512_sd_tps": float(statistics.stdev(pp_list)) if len(pp_list) > 1 else 0.0,
                    "pp512_median_tps": float(statistics.median(pp_list)),
                    "tg128_mean_tps": float(statistics.mean(tg_list)),
                    "tg128_sd_tps": float(statistics.stdev(tg_list)) if len(tg_list) > 1 else 0.0,
                    "tg128_median_tps": float(statistics.median(tg_list)),
                    "peak_vram_mib": peak_max if use_gpu else None,
                    "log_file": log_rel,
                }
                save_state(paths, st_name, rec)
                log(
                    f"[done] {st_name}: pp512={rec['pp512_mean_tps']:.1f}±{rec['pp512_sd_tps']:.1f} "
                    f"(med {rec['pp512_median_tps']:.1f}) tok/s | "
                    f"tg128={rec['tg128_mean_tps']:.2f}±{rec['tg128_sd_tps']:.2f} "
                    f"(med {rec['tg128_median_tps']:.2f}) tok/s"
                )


# ---------------------------------------------------------------------------------------------
# Collection & Strict Sanitization Audit
# ---------------------------------------------------------------------------------------------

def _slim_eval(rec: dict[str, Any]) -> dict[str, Any]:
    out = {k: rec.get(k) for k in METRIC_KEYS}
    for extra in ("base_bytes", "lora_bytes", "lora_mib", "total_bytes", "elapsed_sec", "peak_vram_mib", "log_file"):
        if extra in rec:
            out[extra] = rec[extra]
    return out


def step_collect(paths: Part3Paths, models: list[str]) -> dict[str, Any]:
    """Assemble sanitized results/part_c_part3_pareto.json with bootstrap CIs and Pareto tables."""
    g2_state = paths.qa / "g2mm_runs"
    exp_b_state = paths.qa / "track2_part2_linalg" / "exp_b" / "state"
    g3_json = json.loads(G3_RESULTS_JSON.read_text(encoding="utf-8"))

    def load_g2(name: str) -> dict[str, Any]:
        return json.loads((g2_state / f"{name}.json").read_text(encoding="utf-8"))

    def load_exp_b(name: str) -> dict[str, Any]:
        return json.loads((exp_b_state / f"{name}.json").read_text(encoding="utf-8"))

    def must_load(name: str) -> dict[str, Any]:
        rec = load_state(paths, name)
        if rec is None:
            raise RuntimeError(f"Missing Part 3 state: {name}")
        return rec

    # --- Part 1 summary ---
    p1_arms = ("blk31_only_r16", "l1_last5_unweighted_r16", "l1_last5_sparse_col16", "l1_last5_tikhonov_r16")
    g3_bump31 = {
        r["corpus"]: r
        for r in g3_json["experiment_1_bit_bump"]
        if r.get("model") == "llama31_8b" and r.get("imatrix") is True and r.get("arm_key") == "exp1a_bump31"
    }
    p1_evals = []
    for corpus in ("wiki", "code"):
        orig_q3ks = load_g2(f"g2mm_llama31_8b_{corpus}_orig_imat_q3ks")
        b1_ref = load_exp_b(f"p2_exp_b_llama31_8b_{corpus}_b1_q3ks_l1_last5_r16")
        p1_evals.append({
            "corpus": corpus,
            "arm": "arm_b1_weighted_l1_last5_r16_ref",
            "metrics": _slim_eval(b1_ref),
            "vs_orig": paired_chunk_bootstrap(orig_q3ks, b1_ref),
        })
        for arm in p1_arms:
            rec = must_load(f"p3_p1_llama31_8b_{corpus}_{arm}")
            row = {
                "corpus": corpus,
                "arm": arm,
                "metrics": _slim_eval(rec),
                "vs_orig": paired_chunk_bootstrap(orig_q3ks, rec),
                "vs_arm_b1_l1_last5_r16": paired_chunk_bootstrap(b1_ref, rec),
            }
            p1_evals.append(row)

    part1_summary = {
        "model": "llama31_8b",
        "base_quant": "Q3_K_S + imatrix",
        "imatrix_d_stats": must_load("p1_imatrix_d_stats"),
        "g3_blk31_q6k_bump_reference": {
            c: {
                "size_delta_mib": g3_bump31[c]["size_delta_mib_vs_orig"],
                "mean_kld": g3_bump31[c]["arm"]["mean_kld"],
                "median_kld": g3_bump31[c]["arm"]["median_kld"],
                "p999_kld": g3_bump31[c]["arm"]["p999_kld"],
                "same_top1_pct": g3_bump31[c]["arm"]["same_top1_pct"],
                "ppl": g3_bump31[c]["arm"]["ppl"],
                "delta_pct_vs_orig": g3_bump31[c]["vs_orig"]["mean_kld_delta_pct"],
            }
            for c in ("wiki", "code")
        },
        "builds": {arm: must_load(f"p1_build_{arm}") for arm in p1_arms},
        "evaluations": p1_evals,
    }

    # --- Part 2 summary (per model) ---
    part2_models: dict[str, Any] = {}
    for m in models:
        specs = must_load(f"p2_native_specs_{m}")["specs"]
        m_out: dict[str, Any] = {
            "label": MODELS[m]["label"],
            "imatrix_d_stats": must_load(f"p2_imatrix_d_stats_{m}"),
            "rankings": {
                "iq3s": must_load(f"p2_ranking_{m}_iq3s"),
                "q4km": must_load(f"p2_ranking_{m}_q4km"),
            },
            "lora_builds": {
                f"{qtag}_{sub}_r16": must_load(f"p2_build_{m}_{qtag}_{sub}_r16")
                for qtag in ("iq3s", "q4km") for sub in ("top6", "all")
            },
            "native_specs": specs,
            "comparisons": [],
            "pareto_table": [],
        }

        # Load base records
        base_recs: dict[tuple[str, str], dict[str, Any]] = {}
        for corpus in ("wiki", "code"):
            base_recs[("iq3s", corpus)] = must_load(f"p3_p2_{m}_{corpus}_base_iq3s")
            base_recs[("iq3m", corpus)] = must_load(f"p3_p2_{m}_{corpus}_base_iq3m")
            for qtag in ("q3km", "q4km"):
                rec = load_g2(f"g2mm_{m}_{corpus}_orig_imat_{qtag}")
                p_gguf = paths.orig_quant(m, qtag)
                rec["base_bytes"] = p_gguf.stat().st_size
                rec["lora_bytes"] = 0
                rec["lora_mib"] = 0.0
                rec["total_bytes"] = p_gguf.stat().st_size
                base_recs[(qtag, corpus)] = rec

        # Comparisons for IQ3_S and Q4_K_M
        for qtype, qtag in (("IQ3_S", "iq3s"), ("Q4_K_M", "q4km")):
            q_specs = [s for s in specs if s["base_tag"] == qtag]
            for corpus in ("wiki", "code"):
                b_rec = base_recs[(qtag, corpus)]
                svd_top6 = must_load(f"p3_p2_{m}_{corpus}_svd_{qtag}_top6_r16")
                svd_all = must_load(f"p3_p2_{m}_{corpus}_svd_{qtag}_all_r16")

                comp_block: dict[str, Any] = {
                    "quant": qtype,
                    "qtag": qtag,
                    "corpus": corpus,
                    "base": _slim_eval(b_rec),
                    "svd_top6_r16": {
                        "metrics": _slim_eval(svd_top6),
                        "vs_base": paired_chunk_bootstrap(b_rec, svd_top6),
                    },
                    "svd_all_r16": {
                        "metrics": _slim_eval(svd_all),
                        "vs_base": paired_chunk_bootstrap(b_rec, svd_all),
                    },
                    "native_controls": {},
                }
                if qtag == "iq3s":
                    iq3m_rec = base_recs[("iq3m", corpus)]
                    comp_block["iq3m_reference"] = {
                        "metrics": _slim_eval(iq3m_rec),
                        "vs_iq3s": paired_chunk_bootstrap(b_rec, iq3m_rec),
                        "svd_top6_vs_iq3m": paired_chunk_bootstrap(iq3m_rec, svd_top6),
                        "svd_all_vs_iq3m": paired_chunk_bootstrap(iq3m_rec, svd_all),
                    }
                for s in q_specs:
                    ck = s["ctrl_key"]
                    n_rec = must_load(f"p3_p2_{m}_{corpus}_{qtag}_{ck}")
                    comp_block["native_controls"][ck] = {
                        "desc": s["desc"],
                        "size_delta_mib_vs_base": round((n_rec["total_bytes"] - b_rec["total_bytes"]) / (1024.0 ** 2), 3),
                        "metrics": _slim_eval(n_rec),
                        "vs_base": paired_chunk_bootstrap(b_rec, n_rec),
                        "svd_top6_vs_native": paired_chunk_bootstrap(n_rec, svd_top6),
                        "svd_all_vs_native": paired_chunk_bootstrap(n_rec, svd_all),
                    }
                m_out["comparisons"].append(comp_block)

        # Build clean Pareto table per model
        prows: list[dict[str, Any]] = []

        def add_prow(label: str, family: str, w: dict[str, Any], c: dict[str, Any]) -> None:
            tot = int(w["total_bytes"])
            prows.append({
                "method": label,
                "family": family,
                "base_bytes": int(w["base_bytes"]),
                "lora_bytes": int(w.get("lora_bytes", 0)),
                "lora_mib": round(int(w.get("lora_bytes", 0)) / (1024.0 ** 2), 3),
                "total_bytes": tot,
                "total_mib": round(tot / (1024.0 ** 2), 2),
                "total_gb": round(tot / 1e9, 4),
                "wiki_mean_kld": w["mean_kld"],
                "wiki_median_kld": w["median_kld"],
                "wiki_p999_kld": w["p999_kld"],
                "wiki_top1_pct": w["same_top1_pct"],
                "wiki_ppl": w["ppl"],
                "code_mean_kld": c["mean_kld"],
                "code_median_kld": c["median_kld"],
                "code_p999_kld": c["p999_kld"],
                "code_top1_pct": c["same_top1_pct"],
                "code_ppl": c["ppl"],
            })

        for qtag, qlbl in (("iq3s", "IQ3_S (base)"), ("iq3m", "IQ3_M (base)"), ("q3km", "Q3_K_M (base)"), ("q4km", "Q4_K_M (base)")):
            add_prow(qlbl, "base", base_recs[(qtag, "wiki")], base_recs[(qtag, "code")])
        for qtag, qlbl in (("iq3s", "IQ3_S"), ("q4km", "Q4_K_M")):
            for sub in ("top6", "all"):
                w = must_load(f"p3_p2_{m}_wiki_svd_{qtag}_{sub}_r16")
                c = must_load(f"p3_p2_{m}_code_svd_{qtag}_{sub}_r16")
                add_prow(f"{qlbl} + SVD-B1 ({sub} r=16)", "svd_lora", w, c)
            for s in [sp for sp in specs if sp["base_tag"] == qtag]:
                ck = s["ctrl_key"]
                w = must_load(f"p3_p2_{m}_wiki_{qtag}_{ck}")
                c = must_load(f"p3_p2_{m}_code_{qtag}_{ck}")
                add_prow(f"{qlbl} + {ck}", "native_control", w, c)

        def _sb(r: dict[str, Any]) -> int:
            return int(r["total_bytes"]) // 65536

        prows.sort(key=lambda r: (_sb(r), r["wiki_mean_kld"]))
        bw = float("inf")
        for r in prows:
            r["pareto_wiki"] = r["wiki_mean_kld"] < bw
            if r["pareto_wiki"]:
                bw = r["wiki_mean_kld"]
        bc = float("inf")
        for r in sorted(prows, key=lambda x: (_sb(x), x["code_mean_kld"])):
            r["pareto_code"] = r["code_mean_kld"] < bc
            if r["pareto_code"]:
                bc = r["code_mean_kld"]
        m_out["pareto_table"] = prows
        part2_models[m] = m_out

    # --- Part 3 Throughput summary ---
    part3_bench: dict[str, Any] = {"model": "llama31_8b", "llama_bench_base": {}, "llama_completion_runs": [], "slowdown_summary": []}
    for qtype, qtag in (("IQ3_S", "iq3s"), ("Q4_K_M", "q4km")):
        for device in ("gpu", "cpu"):
            lb = load_state(paths, f"p3_bench_llamabench_{qtag}_{device}")
            if lb is not None:
                part3_bench["llama_bench_base"][f"{qtag}_{device}"] = lb
            base_c = load_state(paths, f"p3_bench_comp_{qtag}_{device}_base")
            if base_c is None:
                continue
            part3_bench["llama_completion_runs"].append(base_c)
            for cfg_name in ("top6_r16", "all32_r16"):
                cand_c = load_state(paths, f"p3_bench_comp_{qtag}_{device}_{cfg_name}")
                if cand_c is None:
                    continue
                part3_bench["llama_completion_runs"].append(cand_c)
                pp_slow_mean = 100.0 * (base_c["pp512_mean_tps"] - cand_c["pp512_mean_tps"]) / base_c["pp512_mean_tps"]
                tg_slow_mean = 100.0 * (base_c["tg128_mean_tps"] - cand_c["tg128_mean_tps"]) / base_c["tg128_mean_tps"]
                pp_slow_med = 100.0 * (base_c["pp512_median_tps"] - cand_c["pp512_median_tps"]) / base_c["pp512_median_tps"]
                tg_slow_med = 100.0 * (base_c["tg128_median_tps"] - cand_c["tg128_median_tps"]) / base_c["tg128_median_tps"]
                part3_bench["slowdown_summary"].append({
                    "quant": qtype, "qtag": qtag, "device": device, "config": cfg_name,
                    "lora_mib": cand_c["lora_mib"],
                    "base_pp512_mean": base_c["pp512_mean_tps"], "cand_pp512_mean": cand_c["pp512_mean_tps"],
                    "pp512_slowdown_mean_pct": pp_slow_mean, "pp512_slowdown_median_pct": pp_slow_med,
                    "base_tg128_mean": base_c["tg128_mean_tps"], "cand_tg128_mean": cand_c["tg128_mean_tps"],
                    "tg128_slowdown_mean_pct": tg_slow_mean, "tg128_slowdown_median_pct": tg_slow_med,
                    "tg128_under_3pct": bool(tg_slow_mean < 3.0),
                    "pp512_under_3pct": bool(pp_slow_mean < 3.0),
                })

    result = {
        "experiment": (
            "Part C Track 2 (Part 3): Pareto Proof — Same-Tensor Control, Math Ablations, "
            "IQ3_S & Q4_K_M Frontier vs. Equal-Byte Native Controls (Llama-3.1-8B & Qwen2.5-7B), "
            "and Real GPU/CPU Throughput Benchmarks"
        ),
        "date": time.strftime("%Y-%m-%d"),
        "llama_cpp": {
            "eval_image": EVAL_IMAGE,
            "tools_image": TOOLS_IMAGE,
        },
        "eval_config": {
            "chunks": CHUNKS,
            "ctx_size": CTX,
            "scored_tokens_per_corpus": CHUNKS * SCORED_PER_CHUNK,
            "corpora": {k: f"data/{v}" for k, v in CORPORA.items()},
            "quant_flags": f"-ngl {NGL_FULL} -fa on -t {THREADS}",
            "imatrix_calib": f"data/{IMATRIX_CORPUS} ({IMATRIX_CHUNKS} chunks x {CTX})",
            "hardware": "1x RTX 3090",
        },
        "part1_ablations": part1_summary,
        "part2_frontier": part2_models,
        "part3_throughput": part3_bench,
    }

    text = paths.sanitize(json.dumps(result, indent=2))
    RESULTS_JSON.write_text(text, encoding="utf-8")
    log(f"[done] wrote {RESULTS_JSON.relative_to(ROOT_DIR)} ({len(text)} bytes)")

    # Strict sanitization audit across JSON, script, and all p3_* logs
    hostname = socket.gethostname()
    extra_forbidden = [os.sep + "home" + os.sep, os.sep + "mnt" + os.sep, hostname]
    all_files = [RESULTS_JSON, ROOT_DIR / "part_c_part3_pareto.py"] + sorted(LOGS_DIR.glob("p3_*.log"))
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
    log(f"[audit] {len(all_files)} repo files/logs verified 100% clean")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 3 Pareto Proof: Ablations, IQ3_S/Q4_K_M Frontier, and Throughput")
    parser.add_argument(
        "--quant-audit-dir",
        type=Path,
        default=Path(os.environ.get("ROUTH_QUANT_AUDIT_DIR", str(ROOT_DIR / "models" / "quant-audit"))),
    )
    parser.add_argument("--models", default="llama31_8b,qwen25_7b")
    parser.add_argument(
        "--steps",
        default="part1,part2_quant,part2_lora,part2_native,part2_eval,part3_bench,collect",
    )
    parser.add_argument("--quant-threads", type=int, default=16)
    parser.add_argument("--bench-runs", type=int, default=5)
    parser.add_argument("--min-free-mib", type=int, default=7500)
    parser.add_argument("--kill-free-mib", type=int, default=600)
    parser.add_argument("--max-use-mib", type=int, default=7000)
    parser.add_argument("--wait-max-sec", type=int, default=1200)
    args = parser.parse_args()

    valid = {"part1", "part2_quant", "part2_lora", "part2_native", "part2_eval", "part3_bench", "collect"}
    steps = {s.strip() for s in args.steps.split(",") if s.strip()}
    if steps - valid:
        raise SystemExit(f"unknown steps: {sorted(steps - valid)}")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in MODELS:
            raise SystemExit(f"unknown model: {m}")

    torch.set_num_threads(min(args.quant_threads, 16))
    paths = Part3Paths(args.quant_audit_dir)

    gpu_uuid = os.environ.get("ROUTH_GPU")
    gpu = None
    if steps & {"part1", "part2_eval", "part3_bench"}:
        if not gpu_uuid:
            raise SystemExit("GPU steps require ROUTH_GPU")
        deny = [d.strip() for d in os.environ.get("ROUTH_GPU_DENY", "").split(",") if d.strip()]
        gpu = Gpu(gpu_uuid, deny, args.min_free_mib, args.kill_free_mib, args.max_use_mib, args.wait_max_sec)
        log(f"[gpu ] using one {gpu.name}; need {args.min_free_mib} MiB free; max_use={args.max_use_mib} MiB")

    t0 = time.time()
    if "part1" in steps:
        assert gpu is not None
        step_part1(paths, gpu)
    if "part2_quant" in steps:
        step_part2_quant(paths, models, args.quant_threads)
    if "part2_lora" in steps:
        step_part2_lora(paths, models)
    if "part2_native" in steps:
        step_part2_native(paths, models, args.quant_threads)
    if "part2_eval" in steps:
        assert gpu is not None
        step_part2_eval(paths, gpu, models)
    if "part3_bench" in steps:
        assert gpu is not None
        step_part3_bench(paths, gpu, n_runs=args.bench_runs)
    if "collect" in steps:
        step_collect(paths, models)

    log(f"[time] Part 3 pipeline finished in {round((time.time() - t0) / 60, 2)} min")


if __name__ == "__main__":
    main()
