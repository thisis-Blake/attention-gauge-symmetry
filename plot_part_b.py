"""Generate Part B summary plots from results/part_b_runs.json.

Produces 4 clean, publication-ready figures in results/:
  1. results/part_b_lr_scaling.png
  2. results/part_b_routh_spin.png
  3. results/part_b_symmetry_vs_outliers.png
  4. results/part_b_per_layer_kurtosis.png

Also prints a quantitative summary (fitted power-law LR slopes, sanity check
numbers, matched-loss comparison table, and lead-lag analysis) to stdout.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"
DEFAULT_JSON = RESULTS_DIR / "part_b_runs.json"

OPT_STYLE = {
    "sgd": {"label": "SGD-momentum", "color": "#1f77b4", "marker": "o"},
    "adamw": {"label": "AdamW", "color": "#d62728", "marker": "s"},
    "muon": {"label": "Muon", "color": "#2ca02c", "marker": "^"},
}


def _fit_power_law(lrs: list[float], vals: list[float]) -> tuple[float, float]:
    """Fit log10(val) = slope * log10(lr) + intercept."""
    x = np.log10(np.asarray(lrs, dtype=float))
    y = np.log10(np.clip(np.asarray(vals, dtype=float), 1e-30, None))
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)


def _interpolate_at_val_loss(
    history: list[dict[str, Any]],
    target_loss: float,
    metric_keys: list[str],
) -> dict[str, float] | None:
    """Find first crossing where val_loss <= target_loss and linearly interpolate metrics."""
    for i in range(1, len(history)):
        l0 = float(history[i - 1]["val_loss"])
        l1 = float(history[i]["val_loss"])
        if not (np.isfinite(l0) and np.isfinite(l1)):
            continue
        if l0 >= target_loss >= l1 and l0 > l1:
            w = (l0 - target_loss) / (l0 - l1)
            out = {"step": history[i - 1]["step"] + w * (history[i]["step"] - history[i - 1]["step"])}
            for k in metric_keys:
                v0 = float(history[i - 1][k])
                v1 = float(history[i][k])
                out[k] = v0 + w * (v1 - v0)
            return out
    return None


def plot_lr_scaling(data: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Plot 1: Log-log ||Delta C_k||_F vs learning rate eta for SGD-momentum, AdamW, Muon."""
    runs = data["runs"]
    probe = data["sanity_checks"]["fixed_state_lr_probe"]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.3), dpi=160)
    slopes_summary: dict[str, Any] = {}
    x_ref = np.array([4e-4, 2.5e-2])

    # Record slopes across all runs first
    for opt_name in ["sgd", "adamw", "muon"]:
        opt_runs = sorted(
            [r for r in runs if r["optimizer"] == opt_name and not r.get("diverged", False)],
            key=lambda r: r["lr"],
        )
        if not opt_runs:
            continue
        lrs = [r["lr"] for r in opt_runs]
        means = [r["summary"]["mean_delta_C_qk_all"] for r in opt_runs]
        early = [r["summary"]["mean_delta_C_qk_early50"] for r in opt_runs]
        slope_all, _ = _fit_power_law(lrs, means)
        slope_early, _ = _fit_power_law(lrs, early)
        slopes_summary[opt_name] = {
            "full_run_slope": slope_all,
            "early50_slope": slope_early,
            "probe_step1_slope": probe[opt_name]["slope_step1"],
            "probe_10step_slope": probe[opt_name]["slope_10step_mean"],
        }

    # Panel A: Fixed-state fp64 probe (wd=0.0 across all 3 optimizers)
    ax = axes[0]
    for opt_name in ["sgd", "adamw", "muon"]:
        st = OPT_STYLE[opt_name]
        pts = probe[opt_name]["points"]
        lrs = [p["lr"] for p in pts]
        vals1 = [p["step1_delta_C_qk"] for p in pts]
        vals10 = [p["mean_delta_C_qk"] for p in pts]
        slope1 = probe[opt_name]["slope_step1"]
        slope10 = probe[opt_name]["slope_10step_mean"]
        ax.loglog(
            lrs,
            vals1,
            marker=st["marker"],
            color=st["color"],
            linewidth=2.2,
            markersize=8,
            label=f"{st['label']} (step-1: {slope1:.2f}, 10-step: {slope10:.2f})",
        )
        ax.loglog(
            lrs,
            vals10,
            marker=st["marker"],
            color=st["color"],
            linestyle=":",
            linewidth=1.3,
            markersize=5.5,
            markerfacecolor="white",
            alpha=0.75,
        )

    probe_vals = [p["step1_delta_C_qk"] for opt in probe.values() for p in opt["points"] if p["step1_delta_C_qk"] > 0]
    if probe_vals:
        ax.loglog(
            x_ref,
            max(probe_vals) * 0.4 * (x_ref / x_ref[1]) ** 1.0,
            color="#555555",
            linestyle="--",
            linewidth=1.2,
            alpha=0.7,
            label=r"Ref $O(\eta^1)$",
        )
        ax.loglog(
            x_ref,
            min(probe_vals) * 2.5 * (x_ref / x_ref[0]) ** 2.0,
            color="#222222",
            linestyle="-.",
            linewidth=1.2,
            alpha=0.7,
            label=r"Ref $O(\eta^2)$",
        )

    ax.set_title("A. Fixed-State Probe (fp64, wd=0; solid = step 1, dotted = 10-step)", fontsize=10.2, fontweight="bold")
    ax.set_xlabel(r"Learning rate $\eta$", fontsize=10.5)
    ax.set_ylabel(r"Single-step $\|\Delta C_k\|_F$", fontsize=10.5)
    ax.grid(True, which="both", alpha=0.25, linestyle="--")
    ax.legend(fontsize=8.1, loc="center left")

    # Panel B: Full-run mean ||Delta C_k||_F vs LR (6,000 steps)
    ax = axes[1]
    for opt_name in ["sgd", "adamw", "muon"]:
        st = OPT_STYLE[opt_name]
        opt_runs = sorted(
            [r for r in runs if r["optimizer"] == opt_name and not r.get("diverged", False)],
            key=lambda r: r["lr"],
        )
        if not opt_runs:
            continue
        lrs = [r["lr"] for r in opt_runs]
        means = [r["summary"]["mean_delta_C_qk_all"] for r in opt_runs]
        early = [r["summary"]["mean_delta_C_qk_early50"] for r in opt_runs]
        slope_all = slopes_summary[opt_name]["full_run_slope"]
        slope_early = slopes_summary[opt_name]["early50_slope"]

        ax.loglog(
            lrs,
            means,
            marker=st["marker"],
            color=st["color"],
            linewidth=2.2,
            markersize=8,
            label=f"{st['label']} (6k: {slope_all:.2f}, first-50: {slope_early:.2f})",
        )
        ax.loglog(
            lrs,
            early,
            marker=st["marker"],
            color=st["color"],
            linestyle=":",
            linewidth=1.3,
            markersize=5.5,
            markerfacecolor="white",
            alpha=0.75,
        )

    y_vals_all = [
        r["summary"]["mean_delta_C_qk_all"]
        for r in runs
        if not r.get("diverged", False) and r["summary"]["mean_delta_C_qk_all"] > 0
    ]
    if y_vals_all:
        y_hi = max(y_vals_all) * 0.5
        y_lo = min(y_vals_all) * 3.0
        ax.loglog(
            x_ref,
            y_hi * (x_ref / x_ref[1]) ** 1.0,
            color="#555555",
            linestyle="--",
            linewidth=1.2,
            alpha=0.7,
            label=r"Ref $O(\eta^1)$",
        )
        ax.loglog(
            x_ref,
            y_lo * (x_ref / x_ref[0]) ** 2.0,
            color="#222222",
            linestyle="-.",
            linewidth=1.2,
            alpha=0.7,
            label=r"Ref $O(\eta^2)$",
        )

    ax.set_title("B. Trajectory Mean Drift (solid = 6k steps, dotted = first 50)", fontsize=10.3, fontweight="bold")
    ax.set_xlabel(r"Learning rate $\eta$", fontsize=10.5)
    ax.set_ylabel(r"Mean $\|\Delta C_k\|_F$ per step", fontsize=10.5)
    ax.grid(True, which="both", alpha=0.25, linestyle="--")
    ax.legend(fontsize=8.1, loc="center left")

    fig.suptitle(
        r"Part B: Single-Step QK Charge Drift $\|\Delta C_k\|_F$ ($2.0\times 10^5$ to $6.8\times 10^8\times$ Magnitude Separation at $\eta=3\times 10^{-3}$)",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return slopes_summary


def plot_routh_spin(data: dict[str, Any], out_path: Path) -> None:
    """Plot 2: ||S_k||_F, cumulative sum ||S_j||_F across steps, and fp32 Routh-barrier beta^k decay."""
    runs = data["runs"]
    decay_check = data["sanity_checks"]["routh_barrier_decay"]
    zero_check = data["sanity_checks"]["zero_momentum_exactness"]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15.4, 5.1),
        dpi=160,
        gridspec_kw={"width_ratios": [1.15, 1.15, 0.92]},
    )

    # Identify best (lowest final val_loss) run per optimizer to highlight with thicker line
    best_run_id: dict[str, str] = {}
    for opt_name in ["sgd", "adamw", "muon"]:
        cand = [r for r in runs if r["optimizer"] == opt_name and not r.get("diverged", False)]
        if cand:
            best_run_id[opt_name] = min(cand, key=lambda r: r["summary"]["final_val_loss"])["run_id"]

    # Panel A: Per-step ||S_k||_F (window mean) vs step
    ax = axes[0]
    for opt_name in ["sgd", "adamw", "muon"]:
        st = OPT_STYLE[opt_name]
        opt_runs = sorted([r for r in runs if r["optimizer"] == opt_name], key=lambda r: r["lr"])
        alphas = [0.45, 0.75, 1.0]
        styles = ["--", "-", "-."]
        for idx, run in enumerate(opt_runs):
            hist = [h for h in run["history"] if h["step"] >= 1]
            if not hist:
                continue
            steps = [h["step"] for h in hist]
            s_vals = [max(h["S_qk_win_mean"], 1e-12) for h in hist]
            is_best = run["run_id"] == best_run_id.get(opt_name)
            lw = 2.2 if is_best else 1.2
            ax.semilogy(
                steps,
                s_vals,
                color=st["color"],
                linestyle=styles[idx % len(styles)],
                linewidth=lw,
                alpha=1.0 if is_best else alphas[idx % len(alphas)],
                label=f"{st['label']} lr={run['lr']:.0e}" + (" *" if is_best else ""),
            )

    fp32_ceil = max(zero_check["global_max_S_frob"], 1e-10)
    ax.axhline(
        fp32_ceil,
        color="#333333",
        linestyle=":",
        linewidth=1.3,
        label=f"fp32 SGD max ||S_k|| = {fp32_ceil:.1e}",
    )
    ax.set_title(r"A. Per-Step Angular Momentum $\|S_k\|_F$", fontsize=11, fontweight="bold")
    ax.set_xlabel("Training step", fontsize=10.2)
    ax.set_ylabel(r"Mean head $\|S_k\|_F$ (50-step avg)", fontsize=10.2)
    ax.grid(True, which="both", alpha=0.25, linestyle="--")
    # Place legend in the wide open 1e-7..1e-4 band so neither SGD (1.5e-8) nor AdamW/Muon (>=1.4e-3) is covered
    ax.legend(
        fontsize=7.3,
        ncol=2,
        loc="center",
        bbox_to_anchor=(0.50, 0.36),
        framealpha=0.94,
    )

    # Panel B: Cumulative sum ||S_j||_F vs step (unobstructed — no inset covering SGD!)
    ax = axes[1]
    for opt_name in ["sgd", "adamw", "muon"]:
        st = OPT_STYLE[opt_name]
        opt_runs = sorted([r for r in runs if r["optimizer"] == opt_name], key=lambda r: r["lr"])
        styles = ["--", "-", "-."]
        for idx, run in enumerate(opt_runs):
            hist = [h for h in run["history"] if h["step"] >= 1]
            if not hist:
                continue
            steps = [h["step"] for h in hist]
            cum_s = [max(h["cum_S_qk"], 1e-10) for h in hist]
            is_best = run["run_id"] == best_run_id.get(opt_name)
            ax.semilogy(
                steps,
                cum_s,
                color=st["color"],
                linestyle=styles[idx % len(styles)],
                linewidth=2.2 if is_best else 1.2,
                alpha=1.0 if is_best else 0.55,
                label=f"{st['label']} lr={run['lr']:.0e}" + (" *" if is_best else ""),
            )

    ax.set_title(r"B. Cumulative Spin $\sum_{j \leq k} \|S_j\|_F$", fontsize=11, fontweight="bold")
    ax.set_xlabel("Training step", fontsize=10.2)
    ax.set_ylabel(r"Cumulative $\sum \|S_j\|_F$", fontsize=10.2)
    ax.grid(True, which="both", alpha=0.25, linestyle="--")

    # Panel C: Dedicated fp32 damped-spin beta^k geometric decay check
    ax_c = axes[2]
    dh = decay_check["history"]
    ks = [d["step"] for d in dh]
    ratios = [max(d["ratio"], 1e-12) for d in dh]
    theory = [d["theory_beta_k"] for d in dh]
    ax_c.semilogy(ks, theory, color="#222222", linestyle="--", linewidth=1.9, label=r"Theory $\beta^k = 0.9^k$")
    ax_c.semilogy(
        ks[::2],
        ratios[::2],
        "o",
        color="#1f77b4",
        markersize=4.8,
        alpha=0.9,
        label=f"fp32 SGD (fit $\\beta$={decay_check['fitted_beta']:.6f})",
    )
    ax_c.set_title(r"C. Damped Spin Check ($\beta^k$, fp32)", fontsize=11, fontweight="bold")
    ax_c.set_xlabel("Step $k$ after injected gauge velocity", fontsize=10.2)
    ax_c.set_ylabel(r"$\|S_k\|_F / \|S_0\|_F$", fontsize=10.2)
    ax_c.grid(True, which="both", alpha=0.25, linestyle="--")
    ax_c.legend(fontsize=8.3, loc="upper right", framealpha=0.93)

    fig.suptitle(
        r"Part B: Gauge Angular Momentum $S_k = \mathrm{skew}(Q_k^\top Q_{k+1} + K_k^\top K_{k+1})$",
        fontsize=12.4,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_symmetry_vs_outliers(data: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Plot 3: Matched-loss comparison of QK/VO imbalance, cumulative ||S_k||_F,
    and residual excess kurtosis / outlier ratio across SGD-momentum, AdamW, and Muon.
    """
    runs = data["runs"]

    # Pick the best (lowest final val_loss) run per optimizer as primary, plot others faintly
    best_runs: dict[str, dict[str, Any]] = {}
    for opt_name in ["sgd", "adamw", "muon"]:
        cand = [r for r in runs if r["optimizer"] == opt_name and not r.get("diverged", False)]
        if cand:
            best_runs[opt_name] = min(cand, key=lambda r: r["summary"]["final_val_loss"])

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.6), dpi=160)

    # Panel A: Validation Loss vs Training Step
    ax = axes[0, 0]
    for opt_name in ["sgd", "adamw", "muon"]:
        st = OPT_STYLE[opt_name]
        for run in sorted([r for r in runs if r["optimizer"] == opt_name], key=lambda r: r["lr"]):
            is_best = best_runs.get(opt_name, {}).get("run_id") == run["run_id"]
            hist = run["history"]
            steps = [h["step"] for h in hist]
            vloss = [h["val_loss"] for h in hist]
            ax.plot(
                steps,
                vloss,
                color=st["color"],
                linewidth=2.3 if is_best else 1.1,
                alpha=1.0 if is_best else 0.4,
                linestyle="-" if is_best else "--",
                label=f"{st['label']} lr={run['lr']:.0e}" + (" (best)" if is_best else ""),
            )
    ax.set_title("A. Validation Loss vs. Training Step", fontsize=11, fontweight="bold")
    ax.set_xlabel("Training step", fontsize=10)
    ax.set_ylabel("Validation cross-entropy loss", fontsize=10)
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(fontsize=7.8, ncol=2, loc="upper right")

    # Helper to plot metric vs val_loss (x-axis inverted: training goes left -> right)
    def _plot_vs_loss(ax_sub: plt.Axes, y_key: str, ylabel: str, title: str, logy: bool = False, extra_key: str | None = None):
        for opt_name in ["sgd", "adamw", "muon"]:
            st = OPT_STYLE[opt_name]
            for run in sorted([r for r in runs if r["optimizer"] == opt_name], key=lambda r: r["lr"]):
                is_best = best_runs.get(opt_name, {}).get("run_id") == run["run_id"]
                hist = [h for h in run["history"] if h["step"] >= 1 and np.isfinite(h["val_loss"])]
                if not hist:
                    continue
                vl = [h["val_loss"] for h in hist]
                yv = [max(h[y_key], 1e-10) if logy else h[y_key] for h in hist]
                plot_fn = ax_sub.semilogy if logy else ax_sub.plot
                plot_fn(
                    vl,
                    yv,
                    color=st["color"],
                    linewidth=2.3 if is_best else 1.0,
                    alpha=1.0 if is_best else 0.3,
                    linestyle="-",
                    label=f"{st['label']} lr={run['lr']:.0e}" if is_best else None,
                )
                if extra_key is not None and is_best:
                    ev = [max(h[extra_key], 1e-10) if logy else h[extra_key] for h in hist]
                    extra_lbl = "VO (dashed)" if extra_key == "C_vo_norm" else extra_key.replace("_", " ")
                    plot_fn(
                        vl,
                        ev,
                        color=st["color"],
                        linewidth=1.5,
                        alpha=0.8,
                        linestyle="--",
                        label=f"{st['label']} {extra_lbl}",
                    )
        ax_sub.invert_xaxis()
        ax_sub.set_title(title, fontsize=11, fontweight="bold")
        ax_sub.set_xlabel(r"Validation loss (lower = better $\longrightarrow$)", fontsize=10)
        ax_sub.set_ylabel(ylabel, fontsize=10)
        ax_sub.grid(True, which="both" if logy else "major", alpha=0.25, linestyle="--")
        ax_sub.legend(fontsize=8.0, loc="best")

    # Panel B: QK & VO normalized imbalance vs Val Loss
    _plot_vs_loss(
        axes[0, 1],
        y_key="C_qk_norm",
        ylabel="Normalized Imbalance",
        title="B. Matched-Loss QK (solid) & VO (dashed) Imbalance",
        logy=False,
        extra_key="C_vo_norm",
    )

    # Panel C: Cumulative ||S_k||_F vs Val Loss
    _plot_vs_loss(
        axes[1, 0],
        y_key="cum_S_qk",
        ylabel=r"Cumulative $\sum \|S_j\|_F$",
        title=r"C. Matched-Loss Cumulative Routhian Spin $\sum \|S_j\|_F$",
        logy=True,
    )

    # Panel D: Residual Excess Kurtosis (solid=mean, dashed=max) vs Val Loss
    # Plus inset or twin? Cleanest: mean & max excess kurtosis on Panel D, with outlier ratio noted!
    ax = axes[1, 1]
    for opt_name in ["sgd", "adamw", "muon"]:
        st = OPT_STYLE[opt_name]
        for run in sorted([r for r in runs if r["optimizer"] == opt_name], key=lambda r: r["lr"]):
            is_best = best_runs.get(opt_name, {}).get("run_id") == run["run_id"]
            hist = [h for h in run["history"] if h["step"] >= 1 and np.isfinite(h["val_loss"])]
            if not hist:
                continue
            vl = [h["val_loss"] for h in hist]
            km = [h["mean_excess_kurtosis"] for h in hist]
            kx = [h["max_excess_kurtosis"] for h in hist]
            ax.plot(
                vl,
                km,
                color=st["color"],
                linewidth=2.3 if is_best else 1.0,
                alpha=1.0 if is_best else 0.3,
                linestyle="-",
                label=f"{st['label']} mean kurt (lr={run['lr']:.0e})" if is_best else None,
            )
            if is_best:
                ax.plot(
                    vl,
                    kx,
                    color=st["color"],
                    linewidth=1.5,
                    alpha=0.75,
                    linestyle="--",
                    label=f"{st['label']} max kurt",
                )
    ax.invert_xaxis()
    ax.set_title("D. Matched-Loss Residual Excess Kurtosis (mean & max)", fontsize=11, fontweight="bold")
    ax.set_xlabel(r"Validation loss (lower = better $\longrightarrow$)", fontsize=10)
    ax.set_ylabel("Residual-stream excess kurtosis", fontsize=10)
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(fontsize=7.8, loc="best")

    fig.suptitle(
        "Part B: Matched-Loss Comparison of Symmetry Breaking vs. Activation Outliers",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

    # Compute matched-loss table across shared loss thresholds (including 6.30 and 5.20 across all runs)
    metric_keys = [
        "C_qk_norm",
        "C_vo_norm",
        "cum_S_qk",
        "mean_excess_kurtosis",
        "max_excess_kurtosis",
        "mean_outlier_ratio",
        "max_outlier_ratio",
    ]
    matched_table: dict[str, Any] = {}
    if len(best_runs) == 3:
        shared_floor = max(r["summary"]["best_val_loss"] for r in best_runs.values())
        candidate_losses = [round(shared_floor + d, 2) for d in [1.5, 0.75, 0.25, 0.05]] + [6.30, 5.20]
        for target_loss in candidate_losses:
            row = {}
            for run in runs:
                if run.get("diverged", False):
                    continue
                interp = _interpolate_at_val_loss(run["history"], target_loss, metric_keys)
                if interp is not None:
                    row[run["run_id"]] = interp
            if len(row) >= 2:
                matched_table[f"{target_loss:.2f}"] = row
    return matched_table


def plot_per_layer_kurtosis(data: dict[str, Any], out_path: Path) -> None:
    """Plot 4: Final-step per-layer residual excess kurtosis across embed, L0..L5, and final_ln.

    Compares sgd_lr1e-02, adamw_lr3e-04, adamw_lr1e-03, muon_lr3e-03, muon_lr1e-02,
    and muon_lr3e-02 across depth stages.
    """
    runs_by_id = {r["run_id"]: r for r in data["runs"] if not r.get("diverged", False)}
    target_specs = [
        ("sgd_lr1e-02", "SGD-mom 1e-2", "#1f77b4", "o", "-", 2.3),
        ("adamw_lr3e-04", "AdamW 3e-4 (best AdamW)", "#e6550d", "s", "--", 2.1),
        ("adamw_lr1e-03", "AdamW 1e-3", "#d62728", "s", "-", 2.5),
        ("muon_lr3e-03", "Muon 3e-3 (best overall)", "#2ca02c", "^", "-", 2.6),
        ("muon_lr1e-02", "Muon 1e-2", "#17becf", "v", "-.", 2.1),
        ("muon_lr3e-02", "Muon 3e-2 (high LR)", "#9467bd", "D", ":", 1.9),
    ]

    selected: list[tuple[dict[str, Any], str, str, str, str, float]] = []
    for run_id, label, color, marker, ls, lw in target_specs:
        if run_id in runs_by_id:
            selected.append((runs_by_id[run_id], label, color, marker, ls, lw))

    if not selected:
        # Fallback for synthetic unit-test payloads with different LRs
        for idx, r in enumerate(data["runs"][:6]):
            st = OPT_STYLE.get(r["optimizer"], {"label": r["optimizer"], "color": "#333333", "marker": "o"})
            selected.append((r, f"{st['label']} {r['lr']:.0e}", st["color"], st["marker"], "-", 2.0))

    first_fin = selected[0][0]["history"][-1]
    n_layer = len(first_fin["layer_excess_kurtosis"])
    stage_labels = ["embed"] + [f"L{i}" for i in range(n_layer)] + ["final_ln"]
    x = np.arange(len(stage_labels))

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14.6, 6.2),
        dpi=160,
        gridspec_kw={"width_ratios": [1.18, 1.0]},
    )

    # Panel A: Depth profile curves on symlog scale (legend placed above panel so no data points are covered)
    ax = axes[0]
    if n_layer == 6:
        ax.axvspan(0.7, 4.3, color="#e8f6e8", alpha=0.50, zorder=0)
        ax.axhspan(-0.3, 1.0, color="#2ca02c", alpha=0.06, zorder=0)
        ax.axhline(1.0, color="#2ca02c", linestyle=":", linewidth=1.1, alpha=0.7)

    mat_vals = []
    row_labels = []
    for run, label, color, marker, ls, lw in selected:
        fin = run["history"][-1]
        vloss = run["summary"]["final_val_loss"]
        vals = (
            [float(fin["embed_excess_kurtosis"])]
            + [float(v) for v in fin["layer_excess_kurtosis"]]
            + [float(fin["final_ln_excess_kurtosis"])]
        )
        mat_vals.append(vals)
        row_labels.append(f"{label}\n(val = {vloss:.3f})")
        ax.plot(
            x,
            vals,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=lw,
            markersize=6.5,
            label=f"{label} (val={vloss:.3f})",
            zorder=3,
        )

    ax.set_yscale("symlog", linthresh=1.0)
    yticks = [0, 0.5, 1, 2, 5, 10, 20, 50, 100]
    ax.set_yticks(yticks)
    ax.set_yticklabels(["0", "0.5", "1", "2", "5", "10", "20", "50", "100"], fontsize=9)
    ax.set_ylim(-0.15, 220)
    ax.set_xticks(x)
    ax.set_xticklabels(stage_labels, fontsize=9.5, fontweight="bold")
    ax.set_xlim(-0.35, len(stage_labels) - 0.65)
    ax.set_xlabel("Network Depth Stage (embed → Blocks L0–L5 → final_ln)", fontsize=10)
    ax.set_ylabel("Final Residual Excess Kurtosis (symlog)", fontsize=10.5)
    ax.set_title("A. Final-Step Excess Kurtosis Across Network Depth", fontsize=11.0, fontweight="bold", pad=58)
    ax.grid(True, alpha=0.25, linestyle="--", zorder=1)
    ax.legend(
        fontsize=7.6,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        framealpha=0.94,
    )

    if n_layer == 6 and "adamw_lr1e-03" in runs_by_id and "muon_lr3e-03" in runs_by_id:
        ax.annotate(
            "AdamW 1e-3 (no warmup): 36.5–50.4\nacross L0–L5 (AdamW 3e-4: 4.9–23.5)",
            xy=(2.0, 45.96),
            xytext=(1.65, 102.0),
            fontsize=7.8,
            fontweight="bold",
            color="#b31b1b",
            arrowprops=dict(arrowstyle="->", color="#b31b1b", lw=1.2),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff5f5", edgecolor="#d62728", alpha=0.93),
        )
        ax.annotate(
            "Muon 3e-3 & 1e-2: 0.13–1.02 in L0–L3\n(SGD: 0.18–0.66), rising at L5 / final_ln",
            xy=(1.0, 0.13),
            xytext=(0.55, 1.35),
            fontsize=7.7,
            fontweight="bold",
            color="#1b6e1b",
            arrowprops=dict(arrowstyle="->", color="#1b6e1b", lw=1.2),
            bbox=dict(boxstyle="round,pad=0.26", facecolor="#f3fbf3", edgecolor="#2ca02c", alpha=0.94),
        )

    # Panel B: Exact-value annotated heatmap (log-compressed color map for visual contrast)
    ax2 = axes[1]
    arr = np.asarray(mat_vals, dtype=float)
    arr_color = np.log10(np.clip(arr, 0.0, None) + 1.0)
    im = ax2.imshow(arr_color, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=np.log10(135.0))

    ax2.set_xticks(np.arange(len(stage_labels)))
    ax2.set_xticklabels(stage_labels, fontsize=9.2, fontweight="bold")
    ax2.set_yticks(np.arange(len(row_labels)))
    ax2.set_yticklabels(row_labels, fontsize=8.4)
    ax2.set_xlabel("Network Depth Stage", fontsize=10)
    ax2.set_title("B. Exact Final Excess Kurtosis Table (Step 6,000)", fontsize=11.2, fontweight="bold")

    vmax_c = np.log10(135.0)
    for r_i in range(arr.shape[0]):
        for c_i in range(arr.shape[1]):
            val = arr[r_i, c_i]
            norm_c = arr_color[r_i, c_i] / max(vmax_c, 1e-6)
            txt_color = "white" if norm_c > 0.56 else "#1a1a1a"
            fmt = f"{val:.2f}" if abs(val) < 10.0 else f"{val:.1f}"
            ax2.text(
                c_i,
                r_i,
                fmt,
                ha="center",
                va="center",
                fontsize=8.3,
                fontweight="bold" if (1 <= c_i <= 4 or c_i >= 6) else "normal",
                color=txt_color,
            )

    cbar = fig.colorbar(im, ax=ax2, fraction=0.042, pad=0.03)
    cbar_ticks = [0, 1, 3, 10, 30, 100]
    cbar.set_ticks([np.log10(v + 1.0) for v in cbar_ticks])
    cbar.set_ticklabels([str(v) for v in cbar_ticks])
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("Excess kurtosis", fontsize=9)

    fig.suptitle(
        "Part B: Per-Layer Residual Excess Kurtosis Across Optimizers (Step 6,000)",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Part B plots from results JSON")
    parser.add_argument("--input", type=Path, default=DEFAULT_JSON, help="Path to part_b_runs.json")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR, help="Output directory for PNGs")
    args = parser.parse_args()

    with open(args.input) as f:
        data = json.load(f)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    p1 = args.output_dir / "part_b_lr_scaling.png"
    p2 = args.output_dir / "part_b_routh_spin.png"
    p3 = args.output_dir / "part_b_symmetry_vs_outliers.png"
    p4 = args.output_dir / "part_b_per_layer_kurtosis.png"

    slopes = plot_lr_scaling(data, p1)
    plot_routh_spin(data, p2)
    matched = plot_symmetry_vs_outliers(data, p3)
    plot_per_layer_kurtosis(data, p4)

    print("=== Part B Plot Summary ===", flush=True)
    print(f"Saved: {p1}")
    print(f"Saved: {p2}")
    print(f"Saved: {p3}")
    print(f"Saved: {p4}")
    print("\n--- Sanity Checks ---")
    z = data["sanity_checks"]["zero_momentum_exactness"]
    d = data["sanity_checks"]["routh_barrier_decay"]
    print(
        f"Zero-momentum fp32 SGD: passed={z['passed']} | max ||S_k||_F={z['global_max_S_frob']:.3e} | "
        f"max ||S_k^VO||_F={z['global_max_S_vo_frob']:.3e}"
    )
    print(
        f"Routh barrier fp32 SGD: passed={d['passed']} | S0={d['S0_mean_frob']:.3e} | "
        f"fitted_beta={d['fitted_beta']:.6f} | max_err={d['max_abs_err_verify']:.3e}"
    )
    print("\n--- LR Scaling Slopes (log ||Delta C_k||_F vs log eta) ---")
    for opt_name, s in slopes.items():
        print(
            f"  {opt_name:5s}: full_run={s['full_run_slope']:.3f} | early50={s['early50_slope']:.3f} | "
            f"probe_10step={s['probe_10step_slope']:.3f} | probe_step1={s['probe_step1_slope']:.3f}"
        )
    print("\n--- Run Summaries ---")
    for r in data["runs"]:
        s = r["summary"]
        print(
            f"  {r['run_id']:14s} | val={s['final_val_loss']:.3f} (best {s['best_val_loss']:.3f}) | "
            f"dC={s['mean_delta_C_qk_all']:.2e} | C_qk={s['final_C_qk_norm']:.4f} | "
            f"C_vo={s['final_C_vo_norm']:.4f} | cumS={s['final_cum_S_qk']:.4f} | "
            f"kurt={s['final_mean_excess_kurtosis']:.2f}/{s['final_max_excess_kurtosis']:.2f} | "
            f"out={s['final_mean_outlier_ratio']:.1f}/{s['final_max_outlier_ratio']:.1f}"
        )
    if matched:
        print("\n--- Matched-Loss Comparison ---")
        print(json.dumps(matched, indent=2))

    print("\n--- Cumulative Spin Half-Rise & 50-Step Increment Correlations ---")
    for r in data["runs"]:
        reg = [h for h in r["history"] if h["step"] % 50 == 0]
        if len(reg) >= 4:
            steps_arr = np.array([h["step"] for h in reg], dtype=float)
            cums_arr = np.array([h["cum_S_qk"] for h in reg], dtype=float)
            idx50 = int(np.where(cums_arr >= 0.5 * cums_arr[-1])[0][0])
            ds = np.diff(cums_arr)
            dk = np.diff([h["mean_excess_kurtosis"] for h in reg])
            r0 = float(np.corrcoef(ds, dk)[0, 1]) if np.std(ds) > 0 and np.std(dk) > 0 else 0.0
            r1 = float(np.corrcoef(ds[:-1], dk[1:])[0, 1]) if len(ds) > 2 and np.std(ds[:-1]) > 0 and np.std(dk[1:]) > 0 else 0.0
            print(f"  {r['run_id']:14s} | half_rise_grid_step={int(steps_arr[idx50]):4d} | r(lag0)={r0:+.3f} | r(lag+1)={r1:+.3f}")


if __name__ == "__main__":
    main()
