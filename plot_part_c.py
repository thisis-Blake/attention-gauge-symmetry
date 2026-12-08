"""Generate Part C summary plots from results/part_c_results.json and
results/part_c_qwen25_7b_rebalance_audit.json.

Produces 2 clean PNGs in results/:
  1. results/part_c_qwen4_quant_ladder.png  (Track 1: Qwen4-35B-A3B BF16 vs Quants)
  2. results/part_c_rebalance_ab.png        (Track 2: Qwen2.5-7B Zero-Loss Gauge-Rebalance A/B)
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"


def plot_track1(data: dict, out_path: Path) -> None:
    t1 = data["track1_qwen4_35b"]
    quants = ["UD-Q6_K_XL", "UD-Q4_K_XL", "UD-Q2_K_XL"]
    bf16_gb = t1["code"]["BF16"]["disk_gb"]
    disk_gb = {q: t1["code"][q]["disk_gb"] for q in quants}

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.1), dpi=160)
    x = np.arange(len(quants))
    w = 0.35

    # Panel A: Mean KLD (bars + ±1 SE error bars)
    ax = axes[0]
    code_kld = [t1["code"][q]["mean_kld"] for q in quants]
    wiki_kld = [t1["wiki"][q]["mean_kld"] for q in quants]
    code_kld_se = [t1["code"][q]["mean_kld_stderr"] for q in quants]
    wiki_kld_se = [t1["wiki"][q]["mean_kld_stderr"] for q in quants]
    b1 = ax.bar(
        x - w / 2,
        code_kld,
        w,
        yerr=code_kld_se,
        capsize=3,
        error_kw={"lw": 1.0, "ecolor": "#111111"},
        color="#1f77b4",
        label="Python Code",
    )
    b2 = ax.bar(
        x + w / 2,
        wiki_kld,
        w,
        yerr=wiki_kld_se,
        capsize=3,
        error_kw={"lw": 1.0, "ecolor": "#111111"},
        color="#ff7f0e",
        label="English Prose (WikiText-2)",
    )
    for rect, val, se in zip(b1, code_kld, code_kld_se):
        ax.text(rect.get_x() + rect.get_width() / 2, val + se + 0.0025, f"{val:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1f77b4")
    for rect, val, se in zip(b2, wiki_kld, wiki_kld_se):
        ax.text(rect.get_x() + rect.get_width() / 2, val + se + 0.0025, f"{val:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#cc5500")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{q}\n({disk_gb[q]:.2f} GB disk)" for q in quants], fontsize=8.5)
    ax.set_ylabel("Mean KL Divergence vs. BF16 (nats)", fontsize=10)
    ax.set_title("A. Mean KLD vs. BF16 (lower = better)", fontsize=10.8, fontweight="bold")
    ax.set_ylim(0, max(wiki_kld) * 1.24)
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax.legend(fontsize=8.3, loc="upper left", framealpha=0.93)

    # Panel B: Same Top-1 Token Agreement (%) starting at 0% with ±1 SE error bars & legend in open headroom
    ax = axes[1]
    code_top1 = [t1["code"][q]["same_top1_pct"] for q in quants]
    wiki_top1 = [t1["wiki"][q]["same_top1_pct"] for q in quants]
    code_top1_se = [t1["code"][q]["same_top1_stderr"] for q in quants]
    wiki_top1_se = [t1["wiki"][q]["same_top1_stderr"] for q in quants]
    b1 = ax.bar(
        x - w / 2,
        code_top1,
        w,
        yerr=code_top1_se,
        capsize=3,
        error_kw={"lw": 1.0, "ecolor": "#111111"},
        color="#1f77b4",
        label="Python Code",
    )
    b2 = ax.bar(
        x + w / 2,
        wiki_top1,
        w,
        yerr=wiki_top1_se,
        capsize=3,
        error_kw={"lw": 1.0, "ecolor": "#111111"},
        color="#ff7f0e",
        label="English Prose (WikiText-2)",
    )
    for rect, val, se in zip(b1, code_top1, code_top1_se):
        ax.text(rect.get_x() + rect.get_width() / 2, val + se + 1.2, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#1f77b4")
    for rect, val, se in zip(b2, wiki_top1, wiki_top1_se):
        ax.text(rect.get_x() + rect.get_width() / 2, val + se + 1.2, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#cc5500")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{q}\n({disk_gb[q]:.2f} GB disk)" for q in quants], fontsize=8.5)
    ax.set_ylabel("Same Top-1 Token Agreement (%)", fontsize=10)
    ax.set_title("B. Top-1 Agreement vs. BF16 (0–100% scale)", fontsize=10.8, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax.legend(fontsize=8.1, ncol=2, loc="upper center", framealpha=0.93)

    # Panel C: p99 Tail KLD
    ax = axes[2]
    code_p99 = [t1["code"][q]["p99_kld"] for q in quants]
    wiki_p99 = [t1["wiki"][q]["p99_kld"] for q in quants]
    b1 = ax.bar(x - w / 2, code_p99, w, color="#1f77b4", alpha=0.88, label="Python Code p99 KLD")
    b2 = ax.bar(x + w / 2, wiki_p99, w, color="#ff7f0e", alpha=0.88, label="English Prose p99 KLD")
    for rect, val in zip(b1, code_p99):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.03, f"{val:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1f77b4")
    for rect, val in zip(b2, wiki_p99):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.03, f"{val:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#cc5500")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{q}\n({disk_gb[q]:.2f} GB disk)" for q in quants], fontsize=8.5)
    ax.set_ylabel("99th Percentile KLD (nats)", fontsize=10)
    ax.set_title("C. Tail Divergence: p99 KLD vs. BF16", fontsize=10.8, fontweight="bold")
    ax.set_ylim(0, max(wiki_p99) * 1.22)
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax.legend(fontsize=8.3, loc="upper left", framealpha=0.93)

    fig.suptitle(
        f"Part C Track 1: Qwen4-35B-A3B Quantization Ladder vs. BF16 ({bf16_gb:.2f} GB disk; 64 × 255 = 16,320 scored tokens)",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_track2(data: dict, audit: dict, out_path: Path) -> None:
    t2 = data["track2_qwen25_7b"]
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.1), dpi=160)

    # Panel A: Gauge imbalance before vs after rebalancing
    ax = axes[0]
    cats = ["Per-RoPE QK\nImbalance", "Per-Group VO\nImbalance"]
    before_vals = [
        audit["audit_before"]["mean_qk_plane_norm_imb"],
        audit["audit_before"]["mean_vo_norm_imb"],
    ]
    after_vals = [
        audit["audit_after"]["mean_qk_plane_norm_imb"],
        audit["audit_after"]["mean_vo_norm_imb"],
    ]
    x = np.arange(len(cats))
    w = 0.34
    ax.bar(x - w / 2, before_vals, w, color="#d62728", label="Original Qwen2.5-7B")
    ax.bar(x + w / 2, after_vals, w, color="#2ca02c", label="Gauge-Rebalanced")
    for i, v in enumerate(before_vals):
        ax.text(i - w / 2, v + 0.005, f"{v:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#d62728")
    for i, v in enumerate(after_vals):
        lbl = f"{v:.1e}" if 0 < v < 1e-4 else f"{v:.6f}"
        ax.text(i + w / 2, v + 0.005, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.5)
    ax.set_ylabel("Mean Normalized Imbalance", fontsize=10)
    ax.set_ylim(0, 0.285)
    ax.set_title("A. Zero-Loss QK/VO Gauge Rebalance", fontsize=10.8, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax.legend(fontsize=8.3, loc="upper left", framealpha=0.93)
    ax.text(
        0.44,
        0.64,
        f"fp32 (41 tok): max |Δlogit| = {audit['equivalence']['max_abs_logit_diff']:.1e}\n"
        f"BF16 GGUF (16.3k tok) KLD:\n"
        f"  {t2['code']['rebal_bf16']['mean_kld']:.5f} (code), {t2['wiki']['rebal_bf16']['mean_kld']:.5f} (wiki)\n"
        f"  Top-1: {t2['code']['rebal_bf16']['same_top1_pct']:.2f}% / {t2['wiki']['rebal_bf16']['same_top1_pct']:.2f}%",
        transform=ax.transAxes,
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f4f9f4", edgecolor="#2ca02c", alpha=0.93),
    )

    # Panel B: Q4_K_M and Q2_K Mean KLD (orig vs rebal) with ±1 SE error bars
    ax = axes[1]
    groups = ["Code\nQ4_K_M", "Wiki\nQ4_K_M", "Code\nQ2_K", "Wiki\nQ2_K"]
    orig_k = [
        t2["code"]["orig_q4km"]["mean_kld"],
        t2["wiki"]["orig_q4km"]["mean_kld"],
        t2["code"]["orig_q2k"]["mean_kld"],
        t2["wiki"]["orig_q2k"]["mean_kld"],
    ]
    orig_k_se = [
        t2["code"]["orig_q4km"]["mean_kld_stderr"],
        t2["wiki"]["orig_q4km"]["mean_kld_stderr"],
        t2["code"]["orig_q2k"]["mean_kld_stderr"],
        t2["wiki"]["orig_q2k"]["mean_kld_stderr"],
    ]
    rebal_k = [
        t2["code"]["rebal_q4km"]["mean_kld"],
        t2["wiki"]["rebal_q4km"]["mean_kld"],
        t2["code"]["rebal_q2k"]["mean_kld"],
        t2["wiki"]["rebal_q2k"]["mean_kld"],
    ]
    rebal_k_se = [
        t2["code"]["rebal_q4km"]["mean_kld_stderr"],
        t2["wiki"]["rebal_q4km"]["mean_kld_stderr"],
        t2["code"]["rebal_q2k"]["mean_kld_stderr"],
        t2["wiki"]["rebal_q2k"]["mean_kld_stderr"],
    ]
    x = np.arange(len(groups))
    ax.bar(
        x - w / 2,
        orig_k,
        w,
        yerr=orig_k_se,
        capsize=3,
        error_kw={"lw": 1.0, "ecolor": "#111111"},
        color="#d62728",
        alpha=0.86,
        label="Original GGUF (±1 SE)",
    )
    ax.bar(
        x + w / 2,
        rebal_k,
        w,
        yerr=rebal_k_se,
        capsize=3,
        error_kw={"lw": 1.0, "ecolor": "#111111"},
        color="#2ca02c",
        alpha=0.86,
        label="Rebalanced GGUF (±1 SE)",
    )
    for i, (vo, vr, so, sr) in enumerate(zip(orig_k, rebal_k, orig_k_se, rebal_k_se)):
        pct = 100.0 * (vr - vo) / vo
        top_y = max(vo + so, vr + sr)
        ax.text(i, top_y + 0.012, f"{pct:+.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9)
    ax.set_ylabel("Mean KLD vs. Orig BF16 (nats)", fontsize=10)
    ax.set_ylim(0, max(rebal_k) * 1.24)
    ax.set_title("B. Mean KLD: Orig vs. Rebalanced (±1 SE)", fontsize=10.8, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax.legend(fontsize=8.2, loc="upper left", framealpha=0.93)

    # Panel C: Top-1 Agreement (%) starting at 0% with ±1 SE error bars & legend in open headroom
    ax = axes[2]
    orig_t = [
        t2["code"]["orig_q4km"]["same_top1_pct"],
        t2["wiki"]["orig_q4km"]["same_top1_pct"],
        t2["code"]["orig_q2k"]["same_top1_pct"],
        t2["wiki"]["orig_q2k"]["same_top1_pct"],
    ]
    orig_t_se = [
        t2["code"]["orig_q4km"]["same_top1_stderr"],
        t2["wiki"]["orig_q4km"]["same_top1_stderr"],
        t2["code"]["orig_q2k"]["same_top1_stderr"],
        t2["wiki"]["orig_q2k"]["same_top1_stderr"],
    ]
    rebal_t = [
        t2["code"]["rebal_q4km"]["same_top1_pct"],
        t2["wiki"]["rebal_q4km"]["same_top1_pct"],
        t2["code"]["rebal_q2k"]["same_top1_pct"],
        t2["wiki"]["rebal_q2k"]["same_top1_pct"],
    ]
    rebal_t_se = [
        t2["code"]["rebal_q4km"]["same_top1_stderr"],
        t2["wiki"]["rebal_q4km"]["same_top1_stderr"],
        t2["code"]["rebal_q2k"]["same_top1_stderr"],
        t2["wiki"]["rebal_q2k"]["same_top1_stderr"],
    ]
    ax.bar(
        x - w / 2,
        orig_t,
        w,
        yerr=orig_t_se,
        capsize=3,
        error_kw={"lw": 1.0, "ecolor": "#111111"},
        color="#d62728",
        alpha=0.86,
        label="Original GGUF (±1 SE)",
    )
    ax.bar(
        x + w / 2,
        rebal_t,
        w,
        yerr=rebal_t_se,
        capsize=3,
        error_kw={"lw": 1.0, "ecolor": "#111111"},
        color="#2ca02c",
        alpha=0.86,
        label="Rebalanced GGUF (±1 SE)",
    )
    for i, (vo, vr, so, sr) in enumerate(zip(orig_t, rebal_t, orig_t_se, rebal_t_se)):
        top_y = max(vo + so, vr + sr)
        ax.text(i, top_y + 1.4, f"{vr - vo:+.2f}pp", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9)
    ax.set_ylabel("Same Top-1 Token Agreement (%)", fontsize=10)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title("C. Top-1 Agreement (0–100% scale, ±1 SE)", fontsize=10.8, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax.legend(fontsize=8.0, ncol=2, loc="upper center", framealpha=0.93)

    fig.suptitle(
        "Part C Track 2: Qwen2.5-7B Zero-Loss QK/VO Rebalancing A/B (16,320 scored tokens; No Detectable Effect on GGUF k-Quants)",
        fontsize=11.8,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    data = json.loads((RESULTS_DIR / "part_c_results.json").read_text(encoding="utf-8"))
    audit = json.loads((RESULTS_DIR / "part_c_qwen25_7b_rebalance_audit.json").read_text(encoding="utf-8"))

    p1 = RESULTS_DIR / "part_c_qwen4_quant_ladder.png"
    p2 = RESULTS_DIR / "part_c_rebalance_ab.png"
    plot_track1(data, p1)
    plot_track2(data, audit, p2)
    print(f"Saved: {p1}")
    print(f"Saved: {p2}")


if __name__ == "__main__":
    main()
