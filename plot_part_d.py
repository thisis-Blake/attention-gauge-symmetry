"""Generate publication-quality figures for Part D (Experiments 1, 2, and 3) under results/."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"

EXP1_JSON = RESULTS_DIR / "part_d_exp1_horizontal.json"
EXP2_JSON = RESULTS_DIR / "part_d_exp2_symmetry_cascade.json"
EXP3_JSON = RESULTS_DIR / "part_d_exp3_kv_cache_quant.json"


def _style_ax(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_exp1_observational(data: dict[str, Any], out_path: Path) -> None:
    by_id = {r["run_id"]: r for r in data["runs"]}
    obs_ids = [
        ("obs_gelu_sgd_lr1e-02", "SGD 1e-2 (fp32)", "#1f77b4", "-"),
        ("obs_gelu_adamw_lr3e-04", "AdamW 3e-4", "#d62728", "-"),
        ("obs_gelu_adamw_lr1e-03", "AdamW 1e-3", "#ff7f0e", "--"),
        ("obs_gelu_muon_lr3e-03", "Muon 3e-3", "#2ca02c", "-"),
        ("obs_gelu_muon_lr1e-02", "Muon 1e-2", "#17becf", "--"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)

    # Panel A: Vertical energy fractions (compact O(d) vs non-compact Sym+(d)) & radial cosine
    ax = axes[0]
    labels = [lbl for _, lbl, _, _ in obs_ids]
    x = np.arange(len(obs_ids))
    w = 0.34
    frac_c = [by_id[rid]["summary"]["mean_qk_frac_compact"] * 100.0 for rid, _, _, _ in obs_ids]
    frac_nc = [by_id[rid]["summary"]["mean_qk_frac_nc"] * 100.0 for rid, _, _, _ in obs_ids]
    cos_nc = [by_id[rid]["summary"]["mean_qk_nc_radial_cos"] for rid, _, _, _ in obs_ids]

    ax.bar(x - w / 2, frac_c, w, label="Compact O(d) %", color="#4e79a7", alpha=0.9)
    ax.bar(x + w / 2, frac_nc, w, label="Non-compact Sym+(d) %", color="#e15759", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylabel("Vertical Step Energy (% of ||Δ||²)")
    ax.set_title("A. QK Vertical Split & Outward Imbalance Alignment")
    ax.set_ylim(0, max(frac_nc) * 1.45)
    _style_ax(ax)

    ax2 = ax.twinx()
    ax2.plot(x, cos_nc, color="#111111", marker="D", markersize=6, linewidth=1.6, linestyle=":", label="cos(Δ_nc, ∇Φ)")
    ax2.axhline(0.0, color="#666666", linewidth=0.9, linestyle="-")
    ax2.set_ylabel("Mean Radial Cosine cos(Δ_nc, ∇Φ)", color="#111111")
    ax2.set_ylim(-0.09, 0.10)
    ax2.spines["top"].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8, frameon=True)

    # Panel B: 2D Phase Plane — Cumulative Functional Change vs Normalized C_qk
    ax = axes[1]
    for rid, lbl, col, ls in obs_ids:
        hist = by_id[rid]["history"]
        fx = [h["cum_qk_func_change"] for h in hist if h["step"] > 0]
        cy = [h["C_qk_norm"] for h in hist if h["step"] > 0]
        ax.plot(fx, cy, label=lbl, color=col, linestyle=ls, linewidth=2.0)
        # Mark matched val_loss = 6.30 and 5.20
        for thr, mk in (("6.30", "o"), ("5.20", "*")):
            m = data.get("matched_loss", {}).get(thr, {}).get(rid)
            if m is not None:
                ms = 9 if mk == "*" else 6
                ax.scatter([m["cum_qk_func_change"]], [m["C_qk_norm"]], color=col, marker=mk, s=ms**2, edgecolor="black", zorder=5)
    ax.axhline(0.0314, color="#777777", linestyle=":", linewidth=1.0, label="Init baseline (0.0314)")
    ax.set_xscale("log")
    ax.set_xlabel("Cumulative Functional Change Σ ||Δ(Q Kᵀ)||_F")
    ax.set_ylabel("Normalized QK Imbalance ||C_QK||_F / (||Q||²+||K||²)")
    ax.set_title("B. 2D Phase Plane (○ loss=6.30, ★ loss=5.20)")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    _style_ax(ax)

    # Panel C: Lock-in Timing (steps 0..1500)
    ax = axes[2]
    for rid, lbl, col, ls in obs_ids:
        hist = [h for h in by_id[rid]["history"] if h["step"] <= 1500]
        st = [h["step"] for h in hist]
        ku = [h["mean_excess_kurtosis"] for h in hist]
        ax.plot(st, ku, label=lbl, color=col, linestyle=ls, linewidth=2.0, marker=".", markersize=4)
    ax.set_xlabel("Training Step (High-Res Lock-In Window)")
    ax.set_ylabel("Mean Layer Excess Kurtosis")
    ax.set_title("C. Outlier Lock-In Timing (Steps 0–1,500)")
    ax.set_xlim(0, 1520)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)
    _style_ax(ax)

    fig.suptitle("Experiment 1 (Observational): Exact GL(d_head) Tangent Decomposition on 44.75M ExactSymmetryGPT", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def plot_exp1_causal(data: dict[str, Any], out_path: Path) -> None:
    by_id = {r["run_id"]: r for r in data["runs"]}

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), dpi=180)

    # Panel A: lr = 3e-4 SwiGLU Causal Arms (C_qk vs Mean Kurtosis)
    arms_3e4 = [
        ("swiglu_adamw_base_lr3e-04", "Base\nAdamW"),
        ("swiglu_adamw_horiz_attn_lr3e-04", "Arm A\nHoriz Attn"),
        ("swiglu_adamw_horiz_attn_mlp_lr3e-04", "Arm B\nAttn+MLP"),
        ("swiglu_adamw_full_horiz_lr3e-04", "Arm C\nFull Horiz"),
        ("swiglu_adamw_retract10_lr3e-04", "Arm D\nRetract10"),
        ("swiglu_muon_lr3e-03", "Muon\n3e-3 Ref"),
    ]
    ax = axes[0]
    x = np.arange(len(arms_3e4))
    c_qk = [by_id[rid]["summary"]["final_C_qk_norm"] for rid, _ in arms_3e4]
    kurt = [by_id[rid]["summary"]["final_mean_excess_kurtosis"] for rid, _ in arms_3e4]
    w = 0.36
    b1 = ax.bar(x - w / 2, c_qk, w, color="#4e79a7", label="Final C_QK (norm)")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in arms_3e4], fontsize=8.2)
    ax.set_ylabel("Normalized QK Imbalance C_QK", color="#4e79a7")
    ax.set_ylim(0, 0.092)
    ax.set_title("A. SwiGLU Causal Suite (lr=3e-4, val≈5.14)")
    _style_ax(ax)

    ax2 = ax.twinx()
    cols_k = ["#d62728"] * 5 + ["#2ca02c"]
    b2 = ax2.bar(x + w / 2, kurt, w, color=cols_k, alpha=0.85, label="Final Mean Kurtosis")
    ax2.set_ylabel("Final Mean Excess Kurtosis", color="#d62728")
    ax2.set_ylim(0, 15.5)
    ax2.spines["top"].set_visible(False)
    for i, v in enumerate(kurt):
        ax2.text(x[i] + w / 2 + 0.03, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    for i, v in enumerate(c_qk):
        ax.text(x[i] - w / 2 - 0.03, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, color="#2b5c8f")
    ax.legend([b1, b2], ["Final C_QK (norm)", "Final Mean Kurtosis"], loc="upper right", fontsize=7.8, frameon=True)

    # Panel B: lr = 1e-3 SwiGLU Causal Arms
    arms_1e3 = [
        ("swiglu_adamw_base_lr1e-03", "Base\nAdamW"),
        ("swiglu_adamw_horiz_attn_lr1e-03", "Arm A\nHoriz Attn"),
        ("swiglu_adamw_horiz_attn_mlp_lr1e-03", "Arm B\nAttn+MLP"),
        ("swiglu_adamw_full_horiz_lr1e-03", "Arm C\nFull Horiz"),
        ("swiglu_adamw_retract10_lr1e-03", "Arm D\nRetract10"),
        ("swiglu_muon_lr3e-03", "Muon\n3e-3 Ref"),
    ]
    ax = axes[1]
    x = np.arange(len(arms_1e3))
    c_qk2 = [by_id[rid]["summary"]["final_C_qk_norm"] for rid, _ in arms_1e3]
    kurt2 = [by_id[rid]["summary"]["final_mean_excess_kurtosis"] for rid, _ in arms_1e3]
    b1 = ax.bar(x - w / 2, c_qk2, w, color="#4e79a7", label="Final C_QK (norm)")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in arms_1e3], fontsize=8.2)
    ax.set_ylabel("Normalized QK Imbalance C_QK", color="#4e79a7")
    ax.set_ylim(0, 0.13)
    ax.set_title("B. SwiGLU Causal Suite (lr=1e-3, val≈5.26)")
    _style_ax(ax)

    ax2 = ax.twinx()
    b2 = ax2.bar(x + w / 2, kurt2, w, color=cols_k, alpha=0.85, label="Final Mean Kurtosis")
    ax2.set_ylabel("Final Mean Excess Kurtosis", color="#d62728")
    ax2.set_ylim(0, 68.0)
    ax2.spines["top"].set_visible(False)
    for i, v in enumerate(kurt2):
        ax2.text(x[i] + w / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for i, v in enumerate(c_qk2):
        ax.text(x[i] - w / 2, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2, color="#2b5c8f")

    # Panel C: Matched Validation Loss vs Mean Kurtosis trajectories (SwiGLU lr=3e-4 vs Muon)
    ax = axes[2]
    traj = [
        ("swiglu_adamw_base_lr3e-04", "Base AdamW 3e-4", "#d62728", "-", 2.3),
        ("swiglu_adamw_horiz_attn_lr3e-04", "Arm A (Horiz Attn)", "#ff7f0e", "--", 1.7),
        ("swiglu_adamw_horiz_attn_mlp_lr3e-04", "Arm B (Horiz Attn+MLP)", "#9467bd", "-.", 1.7),
        ("swiglu_adamw_full_horiz_lr3e-04", "Arm C (100% Full Horiz)", "#1f77b4", ":", 2.2),
        ("swiglu_adamw_retract10_lr3e-04", "Arm D (Retract C=0 /10)", "#8c564b", "--", 1.6),
        ("swiglu_muon_lr3e-03", "Muon 3e-3 (Ref)", "#2ca02c", "-", 2.4),
    ]
    for rid, lbl, col, ls, lw in traj:
        hist = [h for h in by_id[rid]["history"] if h["step"] >= 100]
        vl = [h["val_loss"] for h in hist]
        ku = [h["mean_excess_kurtosis"] for h in hist]
        ax.plot(vl, ku, label=lbl, color=col, linestyle=ls, linewidth=lw)
    ax.invert_xaxis()
    ax.set_xlim(7.2, 4.65)
    ax.set_xlabel("Validation Loss (lower is better →)")
    ax.set_ylabel("Mean Layer Excess Kurtosis")
    ax.set_title("C. Kurtosis vs. Loss Trajectory (Overlapping Arms)")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True)
    _style_ax(ax)

    fig.suptitle("Experiment 1 (Causal Falsification): Zeroing Bilinear Gauge Drift Cuts C_QK 72–100% Without Reducing AdamW Kurtosis", fontsize=12.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def plot_exp2_cascade(data: dict[str, Any], out_path: Path) -> None:
    by_id = {r["run_id"]: r for r in data["runs"]}
    stages = ["embed", "L0", "L1", "L2", "L3", "L4", "L5", "final_ln"]
    xs = np.arange(len(stages))

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.4), dpi=180)

    # Panel A: Muon lr=3e-3 Depth Ladder
    ax = axes[0]
    muon_arms = [
        ("muon_rms_learnable", "RMS learn γ + tied AdamW head (4.72)", "#d62728", "-", "o"),
        ("muon_ln_baseline", "LN learn γ,β + tied AdamW head (4.72)", "#ff7f0e", "--", "s"),
        ("muon_rms_frozen", "RMS frozen γ=1 + tied AdamW head (4.76)", "#9467bd", "-.", "^"),
        ("muon_rms_learnable_uniform", "RMS learn γ + tied (Uniform tok, 4.77)", "#8c564b", ":", "v"),
        ("muon_rms_learnable_untied_muonhead", "RMS learn γ + untied Muon head (4.58)", "#1f77b4", "-", "D"),
        ("muon_rms_frozen_untied_muonhead", "RMS frozen γ=1 + untied Muon head (4.58)", "#2ca02c", "-", "*"),
    ]
    for rid, lbl, col, ls, mk in muon_arms:
        if rid not in by_id:
            continue
        st_map = {s["stage"]: s["excess_kurtosis"] for s in by_id[rid]["final"]["stages"]}
        ys = [st_map[s] for s in stages]
        ax.plot(xs, ys, label=lbl, color=col, linestyle=ls, marker=mk, markersize=6, linewidth=2.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(stages, fontsize=8.5)
    ax.set_ylabel("Excess Kurtosis (step 6,000)")
    ax.set_title("A. Muon (3e-3) Depth Profile Across Symmetry Ladder")
    ax.legend(loc="upper left", fontsize=7.3, frameon=True)
    _style_ax(ax)

    # Panel B: fp32 SGD lr=1e-2 Depth Ladder
    ax = axes[1]
    sgd_arms = [
        ("sgd_rms_learnable", "RMS learn γ (gamRatio=2.59×, 6.30)", "#d62728", "-", "o"),
        ("sgd_ln_baseline", "LN learn γ,β (gamRatio=2.41×, 6.29)", "#ff7f0e", "--", "s"),
        ("sgd_rms_frozen", "RMS frozen γ=1 (6.37)", "#2ca02c", "-", "^"),
        ("sgd_ln_frozen", "LN frozen γ=1,β=0 (6.37)", "#17becf", ":", "v"),
        ("sgd_rms_frozen_untied", "RMS frozen γ=1 + untied (6.40)", "#1f77b4", "-.", "D"),
    ]
    for rid, lbl, col, ls, mk in sgd_arms:
        if rid not in by_id:
            continue
        st_map = {s["stage"]: s["excess_kurtosis"] for s in by_id[rid]["final"]["stages"]}
        ys = [st_map[s] for s in stages]
        ax.plot(xs, ys, label=lbl, color=col, linestyle=ls, marker=mk, markersize=6, linewidth=2.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(stages, fontsize=8.5)
    ax.set_ylabel("Excess Kurtosis (step 6,000)")
    ax.set_title("B. Exact fp32 SGD (1e-2) Depth Profile")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    _style_ax(ax)

    # Panel C: Two-Key Proof — Coord Kurtosis vs Haar-Rotated Kurtosis & Zipf top1E
    ax = axes[2]
    key_arms = [
        ("muon_rms_learnable", "Muon\nRMS γ\nZipf"),
        ("muon_rms_frozen", "Muon\nγ=1\nZipf"),
        ("muon_rms_learnable_untied_muonhead", "Muon\nMuonHead\nZipf"),
        ("muon_rms_frozen_untied_muonhead", "Muon\nγ=1+MHead\nZipf"),
        ("muon_rms_learnable_uniform", "Muon\nRMS γ\nUniform"),
        ("sgd_rms_learnable", "SGD\nRMS γ\nZipf"),
        ("sgd_rms_frozen", "SGD\nγ=1\nZipf"),
    ]
    xk = np.arange(len(key_arms))
    k_coord = []
    k_rot = []
    top1e = []
    for rid, _ in key_arms:
        st = {s["stage"]: s for s in by_id[rid]["final"]["stages"]}["final_ln"]
        k_coord.append(st["excess_kurtosis"])
        k_rot.append(st["rotated_excess_kurtosis"])
        top1e.append(st["top1_sv_energy_frac"])
    w = 0.36
    b1 = ax.bar(xk - w / 2, k_coord, w, color="#d62728", alpha=0.88, label="final_ln Coord Kurtosis")
    b2 = ax.bar(xk + w / 2, k_rot, w, color="#4e79a7", alpha=0.88, label="Haar-Rotated Kurtosis (X·R)")
    ax.set_xticks(xk)
    ax.set_xticklabels([l for _, l in key_arms], fontsize=7.4)
    ax.set_ylabel("final_ln Excess Kurtosis")
    ax.set_title("C. Two-Key Proof: Basis Pinning vs. Zipf Rank-1 Energy")
    ax.set_ylim(-1.0, 26.5)
    _style_ax(ax)

    ax2 = ax.twinx()
    l3 = ax2.plot(xk, top1e, color="#111111", marker="o", linewidth=1.8, linestyle="--", label="top-1 SV Energy σ₁²/Σσᵢ²")
    ax2.set_ylabel("top-1 Singular Value Energy Share")
    ax2.set_ylim(0, 0.62)
    ax2.spines["top"].set_visible(False)

    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="upper left", fontsize=7.4, frameon=True)

    fig.suptitle("Experiment 2: Two-Key O(d_model) Symmetry-Breaking Cascade Births the L5 / final_ln Singularity", fontsize=12.2, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def plot_exp3_kv_quant(data: dict[str, Any], out_path: Path) -> None:
    evals = data["evals"]
    cmps = data["comparisons_vs_orig"]

    variants = [
        ("orig", "Orig\n(Stock)"),
        ("kv_act_rms_pow2", "KV RMS\nPow2"),
        ("kv_act_rms_eq", "KV RMS\nEq"),
        ("kv_act_max_eq", "KV p99.9\nEq"),
        ("kv_weight_eq", "KV Wt\nEq"),
        ("k_only_act_rms_eq", "K-only\nRMS"),
        ("v_only_act_rms_eq", "V-only\nRMS"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.3), dpi=180)

    # Panel A: BF16 weights + q4_0 KV cache Mean KLD (Wiki & Code)
    ax = axes[0]
    x = np.arange(len(variants))
    w = 0.36
    wiki_kld = [evals[f"bf16w_q4kv_wiki_{v}"]["mean_kld"] for v, _ in variants]
    code_kld = [evals[f"bf16w_q4kv_code_{v}"]["mean_kld"] for v, _ in variants]
    ax.bar(x - w / 2, wiki_kld, w, color="#4e79a7", label="WikiText-2")
    ax.bar(x + w / 2, code_kld, w, color="#f28e2b", label="Python Code")
    ax.axhline(wiki_kld[0], color="#4e79a7", linestyle=":", linewidth=1.0, alpha=0.8)
    ax.axhline(code_kld[0], color="#f28e2b", linestyle=":", linewidth=1.0, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in variants], fontsize=8.0)
    ax.set_ylabel("Mean KLD vs. BF16 Ref (nats, lower is better)")
    ax.set_title("A. BF16 Weights + q4_0 KV Cache (16,320 tok)")
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)
    _style_ax(ax)

    # Panel B: Delta Mean KLD (%) with 95% Paired Bootstrap CI vs Orig
    ax = axes[1]
    cmp_arms = [
        ("bf16w_q4kv_wiki_kv_act_rms_pow2", "BF16+q4KV Wiki | Pow2"),
        ("bf16w_q4kv_code_kv_act_rms_pow2", "BF16+q4KV Code | Pow2"),
        ("bf16w_q4kv_wiki_kv_act_rms_eq", "BF16+q4KV Wiki | Act RMS"),
        ("bf16w_q4kv_wiki_kv_act_max_eq", "BF16+q4KV Wiki | Act p99.9"),
        ("bf16w_q4kv_wiki_kv_weight_eq", "BF16+q4KV Wiki | Wt-only"),
        ("bf16w_q4kv_wiki_k_only_act_rms_eq", "BF16+q4KV Wiki | K-only"),
        ("bf16w_q4kv_wiki_v_only_act_rms_eq", "BF16+q4KV Wiki | V-only"),
        ("bf16w_f16k_q4v_wiki_v_only_act_rms_eq", "BF16+f16K/q4V Wiki | V-only"),
        ("bf16w_f16k_q4v_code_v_only_act_rms_eq", "BF16+f16K/q4V Code | V-only"),
        ("bf16w_q8k_q4v_wiki_v_only_act_rms_eq", "BF16+q8K/q4V Wiki | V-only"),
        ("bf16w_q8k_q4v_code_v_only_act_rms_eq", "BF16+q8K/q4V Code | V-only"),
        ("q8w_q4kv_wiki_kv_act_rms_pow2", "Q8_0+q4KV Wiki | Pow2"),
    ]
    cmp_arms = [(k, l) for k, l in cmp_arms if k in cmps]
    y = np.arange(len(cmp_arms))
    deltas = [cmps[k]["mean_kld_delta_pct"] for k, _ in cmp_arms]
    lo = [deltas[i] - cmps[k]["boot_delta_pct_ci95"][0] for i, (k, _) in enumerate(cmp_arms)]
    hi = [cmps[k]["boot_delta_pct_ci95"][1] - deltas[i] for i, (k, _) in enumerate(cmp_arms)]
    cols = ["#2ca02c" if d < 0 else "#d62728" for d in deltas]
    ax.barh(y, deltas, xerr=[lo, hi], color=cols, alpha=0.85, capsize=3, height=0.65)
    ax.axvline(0.0, color="#111111", linewidth=1.1)
    ax.set_yticks(y)
    ax.set_yticklabels([l for _, l in cmp_arms], fontsize=7.4)
    ax.invert_yaxis()
    ax.set_xlabel("Δ Mean KLD vs. Unrotated Orig (%, 95% Boot CI)")
    ax.set_title("B. Paired-Chunk ΔKLD vs. Stock Baseline (All > 0 = Worse)")
    _style_ax(ax)

    # Panel C: Mean KLD across KV Quant Regimes (WikiText-2, log scale)
    ax = axes[2]
    regimes = [
        ("bf16w_q4kv_wiki", "BF16\nq4K/q4V"),
        ("bf16w_f16k_q4v_wiki", "BF16\nf16K/q4V"),
        ("bf16w_q8k_q4v_wiki", "BF16\nq8K/q4V"),
        ("bf16w_q8kv_wiki", "BF16\nq8K/q8V"),
        ("q8w_q8kv_wiki", "Q8_0\nq8K/q8V"),
    ]
    xr = np.arange(len(regimes))
    show_v = [
        ("orig", "Orig (Stock)", "#7f7f7f"),
        ("kv_act_rms_pow2", "KV RMS Pow2", "#2ca02c"),
        ("kv_act_max_eq", "KV p99.9 Eq", "#1f77b4"),
        ("v_only_act_rms_eq", "V-only RMS", "#ff7f0e"),
    ]
    bw = 0.19
    for idx_v, (v, lbl, col) in enumerate(show_v):
        xs_v, vals_v = [], []
        for idx_r, (pfx, _) in enumerate(regimes):
            key = f"{pfx}_{v}"
            if key in evals:
                xs_v.append(idx_r + (idx_v - 1.5) * bw)
                vals_v.append(evals[key]["mean_kld"])
        if xs_v:
            ax.bar(xs_v, vals_v, bw, color=col, label=lbl, alpha=0.9)
    ax.set_xticks(xr)
    ax.set_xticklabels([l for _, l in regimes], fontsize=8.0)
    ax.set_yscale("log")
    ax.set_ylabel("Mean KLD vs. BF16 Ref (nats, log scale)")
    ax.set_title("C. Key-Bias Collapse (q4K) vs. Clean Regimes (Wiki)")
    ax.legend(loc="upper right", fontsize=7.6, frameon=True)
    _style_ax(ax)

    fig.suptitle("Experiment 3: Exact Zero-KL QK/VO Gauge Equalization Under llama.cpp KV-Cache Quantization (Qwen2.5-7B)", fontsize=12.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def main() -> None:
    if EXP1_JSON.exists():
        d1 = json.loads(EXP1_JSON.read_text(encoding="utf-8"))
        plot_exp1_observational(d1, RESULTS_DIR / "part_d_exp1_observational.png")
        plot_exp1_causal(d1, RESULTS_DIR / "part_d_exp1_horizontal_adamw.png")
        print("[plot] Generated Exp 1 figures", flush=True)
    if EXP2_JSON.exists():
        d2 = json.loads(EXP2_JSON.read_text(encoding="utf-8"))
        plot_exp2_cascade(d2, RESULTS_DIR / "part_d_exp2_symmetry_cascade.png")
        print("[plot] Generated Exp 2 figure", flush=True)
    if EXP3_JSON.exists():
        d3 = json.loads(EXP3_JSON.read_text(encoding="utf-8"))
        plot_exp3_kv_quant(d3, RESULTS_DIR / "part_d_exp3_kv_cache_quant.png")
        print("[plot] Generated Exp 3 figure", flush=True)


if __name__ == "__main__":
    main()
