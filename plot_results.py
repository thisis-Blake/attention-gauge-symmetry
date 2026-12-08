"""Generate Part A summary plots from results/pythia_160m_part_a.json.

Produces 3 clean, publication-ready figures in results/:
  1. results/imbalance_vs_step.png
  2. results/imbalance_vs_kurtosis.png
  3. results/lead_lag.png

Also prints a concise quantitative summary (including half-rise steps and
lagged cross-correlations) to stdout to support RESULTS.md.
"""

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
from scipy.stats import pearsonr, spearmanr

ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"
JSON_PATH = RESULTS_DIR / "pythia_160m_part_a.json"

XTICKS = [0.5, 1, 16, 64, 256, 1000, 4000, 16000, 64000, 143000]
XLABELS = ["0", "1", "16", "64", "256", "1k", "4k", "16k", "64k", "143k"]


def _x_vals(steps: np.ndarray) -> np.ndarray:
    return np.where(steps == 0, 0.5, steps.astype(float))


def _style_log_step_axis(ax: plt.Axes) -> None:
    ax.set_xscale("log")
    ax.set_xticks(XTICKS)
    ax.set_xticklabels(XLABELS, fontsize=9)
    ax.set_xlim(0.38, 190000)
    ax.grid(True, which="major", alpha=0.25, linestyle="--")


def _norm_progress(y: np.ndarray) -> np.ndarray:
    """Normalize series relative to step0 and peak value into [0, 1]."""
    y0 = y[0]
    span = np.max(y) - y0
    if abs(span) < 1e-15:
        return np.zeros_like(y)
    return (y - y0) / span


def _crossing_step(steps: np.ndarray, y: np.ndarray, frac: float = 0.5) -> float:
    """Log-interpolated step where normalized progress first reaches `frac`."""
    p = _norm_progress(y)
    x = _x_vals(steps)
    for i in range(1, len(p)):
        if p[i] >= frac:
            p0, p1 = p[i - 1], p[i]
            if p1 <= p0:
                return float(steps[i])
            w = (frac - p0) / (p1 - p0)
            log_x = np.log10(x[i - 1]) + w * (np.log10(x[i]) - np.log10(x[i - 1]))
            val = 10.0**log_x
            return 0.0 if val < 0.75 else float(val)
    return float(steps[-1])


def _lagged_corr(a_diff: np.ndarray, b_diff: np.ndarray, max_lag: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Compute Pearson correlation corr(a_diff[k], b_diff[k + lag]).

    Positive lag > 0 means series `a` (symmetry drift) LEADS series `b` (kurtosis).
    """
    lags = np.arange(-max_lag, max_lag + 1)
    corrs = np.zeros(len(lags), dtype=float)
    n = len(a_diff)
    for idx, lag in enumerate(lags):
        if lag >= 0:
            x = a_diff[: n - lag]
            y = b_diff[lag:]
        else:
            x = a_diff[-lag:]
            y = b_diff[: n + lag]
        if len(x) < 3 or np.std(x) < 1e-15 or np.std(y) < 1e-15:
            corrs[idx] = np.nan
        else:
            corrs[idx] = float(np.corrcoef(x, y)[0, 1])
    return lags, corrs


def load_data() -> dict[str, Any]:
    with open(JSON_PATH) as f:
        return json.load(f)


def extract_arrays(data: dict[str, Any]) -> dict[str, np.ndarray]:
    ckpts = data["checkpoints"]
    n_steps = len(ckpts)
    n_layers = len(ckpts[0]["layers"])

    steps = np.array([c["summary"]["step"] for c in ckpts], dtype=int)
    keys = [
        "rope_mean_norm_imbalance",
        "rope_l2_norm_imbalance",
        "rope_mean_rho_p",
        "rope_mean_abs_log_rho_p",
        "qk_rope_matrix_norm_imbalance",
        "qk_norope_norm_imbalance",
        "qk_full_norm_imbalance",
        "vo_norm_imbalance",
        "vo_norm_ratio",
        "rope_drift_from_init_norm",
        "qk_norope_drift_from_init_norm",
        "qk_full_drift_from_init_norm",
        "vo_drift_from_init_norm",
        "rope_cum_drift_norm",
        "qk_norope_cum_drift_norm",
        "qk_full_cum_drift_norm",
        "vo_cum_drift_norm",
        "rope_cum_drift_raw",
        "qk_norope_cum_drift_raw",
        "vo_cum_drift_raw",
        "excess_kurtosis",
        "outlier_ratio",
        "residual_rms",
        "attn_logit_max",
        "attn_entropy",
    ]

    arrs: dict[str, np.ndarray] = {"steps": steps}
    arrs["probe_loss"] = np.array([c["summary"]["probe_loss"] for c in ckpts], dtype=float)
    arrs["probe_ppl"] = np.array([c["summary"]["probe_ppl"] for c in ckpts], dtype=float)
    arrs["final_ln_kurtosis"] = np.array(
        [c["summary"]["final_ln_excess_kurtosis"] for c in ckpts], dtype=float
    )
    arrs["embed_kurtosis"] = np.array(
        [c["summary"]["embed_excess_kurtosis"] for c in ckpts], dtype=float
    )

    for k in keys:
        mat = np.zeros((n_steps, n_layers), dtype=float)
        for s_i, c in enumerate(ckpts):
            for l_i, l_rec in enumerate(c["layers"]):
                mat[s_i, l_i] = float(l_rec[k])
        arrs[k] = mat

    # Per-plane normalized imbalance: (n_steps, n_layers, n_planes)
    n_planes = len(ckpts[0]["layers"][0]["per_plane_norm_imbalance"])
    planes = np.zeros((n_steps, n_layers, n_planes), dtype=float)
    planes_rho = np.zeros((n_steps, n_layers, n_planes), dtype=float)
    for s_i, c in enumerate(ckpts):
        for l_i, l_rec in enumerate(c["layers"]):
            planes[s_i, l_i] = l_rec["per_plane_norm_imbalance"]
            planes_rho[s_i, l_i] = l_rec["per_plane_rho"]
    arrs["per_plane_norm_imbalance"] = planes
    arrs["per_plane_rho"] = planes_rho

    return arrs


def plot_imbalance_vs_step(arrs: dict[str, np.ndarray]) -> None:
    steps = arrs["steps"]
    x = _x_vals(steps)
    n_layers = arrs["vo_norm_imbalance"].shape[1]
    cmap = plt.cm.viridis(np.linspace(0.05, 0.95, n_layers))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=180)
    fig.suptitle(
        "Pythia-160M (Part A): Attention Noether Symmetry Imbalance Across Pretraining",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Layer-mean summary with +-1 std bands
    ax = axes[0, 0]
    series = [
        ("RoPE planes (mean $|c_p|/(\\Vert Q_p\\Vert^2+\\Vert K_p\\Vert^2)$)", arrs["rope_mean_norm_imbalance"], "#d62728", "o"),
        ("Non-RoPE QK ($\\Vert C_{\\mathrm{nr}}\\Vert_F / (\\Vert Q\\Vert^2+\\Vert K\\Vert^2)$)", arrs["qk_norope_norm_imbalance"], "#1f77b4", "s"),
        ("Full head QK ($\\Vert C_{\\mathrm{QK}}\\Vert_F / (\\Vert Q\\Vert^2+\\Vert K\\Vert^2)$)", arrs["qk_full_norm_imbalance"], "#9467bd", "^"),
        ("VO ($\\Vert W_V^\\top W_V - W_O W_O^\\top\\Vert_F / (\\Vert W_V\\Vert^2+\\Vert W_O\\Vert^2)$)", arrs["vo_norm_imbalance"], "#2ca02c", "D"),
    ]
    for label, mat, color, marker in series:
        mu = mat.mean(axis=1)
        sd = mat.std(axis=1)
        ax.plot(x, mu, label=label, color=color, marker=marker, markersize=4.5, linewidth=2.0)
        ax.fill_between(x, np.maximum(mu - sd, 0.0), mu + sd, color=color, alpha=0.14)
    _style_log_step_axis(ax)
    ax.set_title("A. Layer-Mean Normalized Imbalance ($\\pm 1\\sigma$ across 12 layers)", fontsize=11)
    ax.set_xlabel("Training Step (log scale, step0 at left)", fontsize=10)
    ax.set_ylabel("Normalized Imbalance", fontsize=10)
    ax.legend(fontsize=8.2, loc="best", framealpha=0.9)

    # Panel B: Per-layer RoPE plane imbalance
    ax = axes[0, 1]
    for l_idx in range(n_layers):
        ax.plot(
            x,
            arrs["rope_mean_norm_imbalance"][:, l_idx],
            color=cmap[l_idx],
            linewidth=1.5,
            marker="o",
            markersize=3.0,
            label=f"L{l_idx}" if l_idx in (0, 2, 5, 8, 11) else None,
        )
    _style_log_step_axis(ax)
    ax.set_title("B. RoPE-Plane Scalar Imbalance by Layer (L0 $\\rightarrow$ L11)", fontsize=11)
    ax.set_xlabel("Training Step", fontsize=10)
    ax.set_ylabel("Mean $|c_p| / (\\Vert Q_p\\Vert^2 + \\Vert K_p\\Vert^2)$", fontsize=10)
    ax.legend(fontsize=8.5, loc="best", ncol=2, framealpha=0.9)

    # Panel C: Per-layer Non-RoPE QK imbalance
    ax = axes[1, 0]
    for l_idx in range(n_layers):
        ax.plot(
            x,
            arrs["qk_norope_norm_imbalance"][:, l_idx],
            color=cmap[l_idx],
            linewidth=1.5,
            marker="s",
            markersize=3.0,
            label=f"L{l_idx}" if l_idx in (0, 2, 5, 8, 11) else None,
        )
    _style_log_step_axis(ax)
    ax.set_title("C. Non-RoPE QK Matrix Imbalance by Layer (L0 $\\rightarrow$ L11)", fontsize=11)
    ax.set_xlabel("Training Step", fontsize=10)
    ax.set_ylabel("$\\Vert Q_{\\mathrm{nr}}^\\top Q_{\\mathrm{nr}} - K_{\\mathrm{nr}}^\\top K_{\\mathrm{nr}}\\Vert_F / (\\Vert Q_{\\mathrm{nr}}\\Vert^2+\\Vert K_{\\mathrm{nr}}\\Vert^2)$", fontsize=9)
    ax.legend(fontsize=8.5, loc="best", ncol=2, framealpha=0.9)

    # Panel D: Per-layer VO imbalance
    ax = axes[1, 1]
    for l_idx in range(n_layers):
        ax.plot(
            x,
            arrs["vo_norm_imbalance"][:, l_idx],
            color=cmap[l_idx],
            linewidth=1.5,
            marker="D",
            markersize=3.0,
            label=f"L{l_idx}" if l_idx in (0, 2, 5, 8, 11) else None,
        )
    _style_log_step_axis(ax)
    ax.set_title("D. VO Matrix Imbalance by Layer (L0 $\\rightarrow$ L11)", fontsize=11)
    ax.set_xlabel("Training Step", fontsize=10)
    ax.set_ylabel("$\\Vert W_V^\\top W_V - W_O W_O^\\top\\Vert_F / (\\Vert W_V\\Vert^2+\\Vert W_O\\Vert^2)$", fontsize=9)
    ax.legend(fontsize=8.5, loc="best", ncol=2, framealpha=0.9)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = RESULTS_DIR / "imbalance_vs_step.png"
    plt.savefig(out_path)
    plt.close(fig)
    print(f"[saved] {out_path}")


def plot_imbalance_vs_kurtosis(arrs: dict[str, np.ndarray]) -> None:
    steps = arrs["steps"]
    x = _x_vals(steps)

    rope_cum = arrs["rope_cum_drift_norm"].mean(axis=1)
    norope_cum = arrs["qk_norope_cum_drift_norm"].mean(axis=1)
    vo_cum = arrs["vo_cum_drift_norm"].mean(axis=1)

    rope_init = arrs["rope_drift_from_init_norm"].mean(axis=1)
    norope_init = arrs["qk_norope_drift_from_init_norm"].mean(axis=1)
    vo_init = arrs["vo_drift_from_init_norm"].mean(axis=1)

    kurt_mean = arrs["excess_kurtosis"].mean(axis=1)
    kurt_max = arrs["excess_kurtosis"].max(axis=1)
    out_mean = arrs["outlier_ratio"].mean(axis=1)
    out_max = arrs["outlier_ratio"].max(axis=1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 9.2), dpi=180, sharex=True)
    fig.suptitle(
        "Pythia-160M: Cumulative Noether Symmetry Drift vs. Residual-Stream Outliers",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Top: Cumulative drift vs excess kurtosis
    l1 = ax1.plot(x, rope_cum, color="#d62728", marker="o", lw=2.0, label="Cum. RoPE plane drift (norm)")
    l2 = ax1.plot(x, norope_cum, color="#1f77b4", marker="s", lw=2.0, label="Cum. Non-RoPE QK drift (norm)")
    l3 = ax1.plot(x, vo_cum, color="#2ca02c", marker="D", lw=2.0, label="Cum. VO drift (norm)")
    ax1.set_ylabel("Cumulative Normalized Charge Drift", fontsize=10.5, color="#222222")
    _style_log_step_axis(ax1)

    ax1_r = ax1.twinx()
    l4 = ax1_r.plot(
        x, kurt_mean, color="#111111", linestyle="--", marker="x", lw=2.2, label="Residual excess kurtosis (layer mean)"
    )
    l5 = ax1_r.plot(
        x, kurt_max, color="#ff7f0e", linestyle=":", marker="^", lw=2.2, label="Residual excess kurtosis (layer max)"
    )
    if np.max(kurt_max) > 50.0 * max(np.min(np.maximum(kurt_mean, 1.0)), 1.0):
        ax1_r.set_yscale("symlog", linthresh=10.0)
        ax1_r.set_ylabel("Residual Excess Kurtosis (symlog)", fontsize=10.5, color="#b35900")
    else:
        ax1_r.set_ylabel("Residual Excess Kurtosis", fontsize=10.5, color="#b35900")

    lines = l1 + l2 + l3 + l4 + l5
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="upper left", fontsize=8.8, framealpha=0.92)
    ax1.set_title("A. Cumulative Step-to-Step Symmetry Drift vs. Residual Excess Kurtosis", fontsize=11)

    # Bottom: Drift from step0 vs max/median outlier ratio
    l1 = ax2.plot(x, rope_init, color="#d62728", marker="o", lw=2.0, label="RoPE drift from step0 $|c_p(t)-c_p(0)|$ (norm)")
    l2 = ax2.plot(x, norope_init, color="#1f77b4", marker="s", lw=2.0, label="Non-RoPE QK drift from step0 (norm)")
    l3 = ax2.plot(x, vo_init, color="#2ca02c", marker="D", lw=2.0, label="VO drift from step0 (norm)")
    ax2.set_ylabel("Normalized Drift from Init $\\Vert C(t)-C(0)\\Vert$", fontsize=10.5, color="#222222")
    ax2.set_xlabel("Training Step (log scale, step0 at left)", fontsize=10.5)
    _style_log_step_axis(ax2)

    ax2_r = ax2.twinx()
    l4 = ax2_r.plot(
        x, out_mean, color="#111111", linestyle="--", marker="x", lw=2.2, label="Outlier ratio max(|x|)/median(|x|) (layer mean)"
    )
    l5 = ax2_r.plot(
        x, out_max, color="#ff7f0e", linestyle=":", marker="^", lw=2.2, label="Outlier ratio max(|x|)/median(|x|) (layer max)"
    )
    ax2_r.set_ylabel("Residual Outlier Ratio max(|x|)/median(|x|)", fontsize=10.5, color="#b35900")

    lines = l1 + l2 + l3 + l4 + l5
    labels = [ln.get_label() for ln in lines]
    ax2.legend(lines, labels, loc="upper left", fontsize=8.8, framealpha=0.92)
    ax2.set_title("B. Net Noether Charge Drift from Initialization vs. Outlier Ratio", fontsize=11)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = RESULTS_DIR / "imbalance_vs_kurtosis.png"
    plt.savefig(out_path)
    plt.close(fig)
    print(f"[saved] {out_path}")


def plot_lead_lag(arrs: dict[str, np.ndarray]) -> dict[str, Any]:
    steps = arrs["steps"]
    x = _x_vals(steps)

    rope_d = arrs["rope_drift_from_init_norm"].mean(axis=1)
    norope_d = arrs["qk_norope_drift_from_init_norm"].mean(axis=1)
    vo_d = arrs["vo_drift_from_init_norm"].mean(axis=1)
    kurt_m = arrs["excess_kurtosis"].mean(axis=1)
    kurt_max = arrs["excess_kurtosis"].max(axis=1)
    out_m = arrs["outlier_ratio"].mean(axis=1)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=180)
    fig.suptitle(
        "Pythia-160M: Lead-Lag Analysis — Does Symmetry Drift Precede Activation Outliers?",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Normalized progress (0 -> 1 of peak rise)
    ax = axes[0, 0]
    curves = [
        ("RoPE drift from init", rope_d, "#d62728", "o", "-"),
        ("Non-RoPE QK drift from init", norope_d, "#1f77b4", "s", "-"),
        ("VO drift from init", vo_d, "#2ca02c", "D", "-"),
        ("Excess kurtosis (layer mean)", kurt_m, "#111111", "x", "--"),
        ("Excess kurtosis (layer max)", kurt_max, "#ff7f0e", "^", ":"),
        ("Outlier ratio (layer mean)", out_m, "#9467bd", "v", "-."),
    ]
    half_rise: dict[str, float] = {}
    q25_rise: dict[str, float] = {}
    for label, y, color, marker, ls in curves:
        p = _norm_progress(y)
        t50 = _crossing_step(steps, y, 0.5)
        t25 = _crossing_step(steps, y, 0.25)
        half_rise[label] = t50
        q25_rise[label] = t25
        ax.plot(
            x,
            p,
            label=f"{label} ($t_{{50\\%}}\\approx${t50:,.0f})",
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.0,
            markersize=4.5,
        )
    ax.axhline(0.25, color="gray", linestyle=":", alpha=0.5, lw=1.0)
    ax.axhline(0.50, color="gray", linestyle="--", alpha=0.6, lw=1.0)
    _style_log_step_axis(ax)
    ax.set_ylim(-0.05, 1.08)
    ax.set_title("A. Normalized Rise to Peak (Earlier Crossing = Leading Indicator)", fontsize=11)
    ax.set_xlabel("Training Step", fontsize=10)
    ax.set_ylabel("Fraction of Peak Rise $(y(t)-y_0)/(y_{\\max}-y_0)$", fontsize=9.5)
    ax.legend(fontsize=8.0, loc="upper left", framealpha=0.92)

    # Panel B: Step-to-step incremental share per log interval
    ax = axes[0, 1]
    interval_labels = [f"{steps[i-1]}→{steps[i]}" for i in range(1, len(steps))]
    idx_pos = np.arange(len(interval_labels))
    w = 0.20

    def _inc_share(y: np.ndarray) -> np.ndarray:
        dy = np.diff(y)
        denom = np.sum(np.abs(dy)) + 1e-15
        return dy / denom

    ax.bar(idx_pos - 1.5 * w, _inc_share(rope_d), width=w, color="#d62728", alpha=0.85, label="Δ RoPE drift")
    ax.bar(idx_pos - 0.5 * w, _inc_share(norope_d), width=w, color="#1f77b4", alpha=0.85, label="Δ Non-RoPE QK")
    ax.bar(idx_pos + 0.5 * w, _inc_share(vo_d), width=w, color="#2ca02c", alpha=0.85, label="Δ VO drift")
    ax.bar(idx_pos + 1.5 * w, _inc_share(kurt_m), width=w, color="#111111", alpha=0.85, label="Δ Excess kurtosis")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(idx_pos)
    ax.set_xticklabels(interval_labels, rotation=45, ha="right", fontsize=7.8)
    ax.set_title("B. Step-to-Step Signed Change Share Across Log Intervals", fontsize=11)
    ax.set_ylabel("$\\Delta y_k / \\sum_j |\\Delta y_j|$", fontsize=10)
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax.legend(fontsize=8.3, loc="upper left", framealpha=0.92)

    # Panel C: Lagged cross-correlation of first differences
    ax = axes[1, 0]
    kurt_diff = np.diff(kurt_m)
    lag_results: dict[str, dict[str, Any]] = {}
    for label, y, color, marker in [
        ("RoPE drift vs Kurtosis", rope_d, "#d62728", "o"),
        ("Non-RoPE QK drift vs Kurtosis", norope_d, "#1f77b4", "s"),
        ("VO drift vs Kurtosis", vo_d, "#2ca02c", "D"),
    ]:
        lags, corrs = _lagged_corr(np.diff(y), kurt_diff, max_lag=5)
        ax.plot(lags, corrs, label=label, color=color, marker=marker, lw=2.0, markersize=5.0)
        valid = np.isfinite(corrs)
        if np.any(valid):
            best_i = int(np.nanargmax(corrs))
            lag_results[label] = {
                "best_lag": int(lags[best_i]),
                "best_corr": float(corrs[best_i]),
                "lag0_corr": float(corrs[lags == 0][0]),
                "corrs": {int(l): (None if np.isnan(c) else float(c)) for l, c in zip(lags, corrs)},
            }

    ax.axvline(0, color="black", linestyle="--", lw=1.1, alpha=0.7)
    ax.axhline(0, color="gray", linestyle=":", lw=1.0, alpha=0.7)
    ax.axvspan(0.15, 5.2, color="#2ca02c", alpha=0.06)
    ax.axvspan(-5.2, -0.15, color="#d62728", alpha=0.06)
    ax.text(2.6, 0.90, "Drift LEADS\nkurtosis ($\\tau > 0$)", ha="center", fontsize=8.5, color="#1a6e1a")
    ax.text(-2.6, 0.90, "Kurtosis LEADS\ndrift ($\\tau < 0$)", ha="center", fontsize=8.5, color="#8f1d1d")
    ax.set_xlim(-5.2, 5.2)
    ax.set_ylim(-1.05, 1.08)
    ax.set_xticks(range(-5, 6))
    ax.set_title("C. Cross-Correlation of Step Increments $\\mathrm{corr}(\\Delta\\mathrm{drift}_k, \\Delta\\mathrm{kurt}_{k+\\tau})$", fontsize=10.5)
    ax.set_xlabel("Lag $\\tau$ (checkpoint intervals; $\\tau > 0$: drift precedes kurtosis)", fontsize=9.5)
    ax.set_ylabel("Pearson $r$", fontsize=10)
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(fontsize=8.2, loc="lower left", framealpha=0.92)

    # Panel D: Per-layer comparison at final step (step143000) — imbalance vs excess kurtosis
    ax = axes[1, 1]
    n_layers = arrs["excess_kurtosis"].shape[1]
    layers = np.arange(n_layers)
    final_kurt = arrs["excess_kurtosis"][-1]
    final_rope = arrs["rope_mean_norm_imbalance"][-1]
    final_norope = arrs["qk_norope_norm_imbalance"][-1]
    final_vo = arrs["vo_norm_imbalance"][-1]

    r_rope = spearmanr(final_rope, final_kurt).statistic
    r_norope = spearmanr(final_norope, final_kurt).statistic
    r_vo = spearmanr(final_vo, final_kurt).statistic

    ax.scatter(final_rope, final_kurt, s=55, color="#d62728", marker="o", label=f"RoPE norm imb. ($\\rho_s={r_rope:+.2f}$)")
    ax.scatter(final_norope, final_kurt, s=55, color="#1f77b4", marker="s", label=f"Non-RoPE QK ($\\rho_s={r_norope:+.2f}$)")
    ax.scatter(final_vo, final_kurt, s=55, color="#2ca02c", marker="D", label=f"VO imb. ($\\rho_s={r_vo:+.2f}$)")
    # Annotate representative layers cleanly to avoid label overlap
    label_offsets = {
        0: (7, -3),
        1: (7, -3),
        2: (-18, -3),
        4: (7, 4),
        7: (-18, -4),
        9: (7, -6),
        10: (7, -2),
        11: (7, 3),
    }
    for l_idx, offset in label_offsets.items():
        ax.annotate(
            f"L{l_idx}",
            (final_vo[l_idx], final_kurt[l_idx]),
            textcoords="offset points",
            xytext=offset,
            fontsize=7.8,
            color="#1b5e20",
            alpha=0.9,
        )
    if np.max(final_kurt) > 50.0 * max(np.min(np.maximum(final_kurt, 1.0)), 1.0):
        ax.set_yscale("symlog", linthresh=10.0)
        ax.set_ylim(-5.0, float(np.max(final_kurt)) * 1.85)
    ax.set_title("D. Final Checkpoint (step143k): Layer Imbalance vs. Excess Kurtosis", fontsize=11)
    ax.set_xlabel("Final Normalized Imbalance at step143k", fontsize=10)
    ax.set_ylabel("Final Residual Excess Kurtosis", fontsize=10)
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(fontsize=8.3, loc="best", framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = RESULTS_DIR / "lead_lag.png"
    plt.savefig(out_path)
    plt.close(fig)
    print(f"[saved] {out_path}")

    return {
        "half_rise_steps": half_rise,
        "q25_rise_steps": q25_rise,
        "lag_correlations": lag_results,
        "final_layer_spearman": {
            "rope_vs_kurtosis": float(r_rope),
            "norope_vs_kurtosis": float(r_norope),
            "vo_vs_kurtosis": float(r_vo),
        },
    }


def main() -> None:
    data = load_data()
    arrs = extract_arrays(data)
    plot_imbalance_vs_step(arrs)
    plot_imbalance_vs_kurtosis(arrs)
    diag = plot_lead_lag(arrs)

    print("\n=== Quantitative Lead-Lag Diagnostics ===")
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
