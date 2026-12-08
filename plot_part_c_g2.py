"""Part C G2: figure and derived-number tables for exact SwiGLU down_proj column equalization.

Reads only committed results:
  results/part_c_swiglu_ab.json        Qwen2.5-7B, no --imatrix: orig, attn_only, swiglu_l2, full_l2,
                                       swiglu_linf, swiglu_down_l2_eq at BF16, Q4_K_M and Q2_K
  results/part_c_g2_imatrix_perm.json  Qwen2.5-7B: orig and down_l2_eq with and without --imatrix
                                       (Q2_K, IQ2_M, Q4_K_M), and the two channel-sort variants
  results/part_c_g2_multimodel.json    (when present) Qwen2.5-7B and Llama-3.1-8B, orig vs. down_l2_eq,
                                       Q2_K/Q3_K_S/Q3_K_M/Q4_K_M without and Q2_K/IQ2_M/Q3_K_S/Q3_K_M/Q4_K_M
                                       with --imatrix, from one pipeline (part_c_g2_multimodel.py)
  results/part_c_logs/g2mm_build/      llama-quantize logs, for the type each ffn_down tensor is stored in

Writes results/part_c_swiglu_imatrix.png. With --print-tables it prints, as markdown, every derived number
the write-ups quote. Each comparison is made inside one run (source file), never across runs:

  delta_pct = 100 * (KLD_variant - KLD_ref) / KLD_ref
  z         = (KLD_variant - KLD_ref) / sqrt(SE_variant^2 + SE_ref^2)

Both runs of a pair score the same 16,320 tokens, so this unpaired z ignores their positive correlation.
The standard errors are llama-perplexity's own, which treat tokens as independent.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"

QUANT_NAMES = {"bf16": "BF16", "q2k": "Q2_K", "iq2m": "IQ2_M", "q3ks": "Q3_K_S", "q3km": "Q3_K_M", "q4km": "Q4_K_M"}
QUANT_TAGS = {v: k for k, v in QUANT_NAMES.items()}
CORPORA = {"code": "Python code", "wiki": "WikiText-2"}
VARIANT_RENAME = {"swiglu_down_l2_eq": "down_l2_eq"}  # one transform, named differently in the two files
SOURCE_LABELS = {
    "g2_qwen": "2026-12-07 run (part_c_swiglu_ab.json, part_c_g2_imatrix_perm.json)",
    "multimodel": "multi-model run (part_c_g2_multimodel.json)",
}

# Figure x groups (setting, quant), in order. Groups with no down_l2_eq data are dropped.
GROUPS = [
    ("plain", "Q2_K"),
    ("plain", "Q3_K_S"),
    ("plain", "Q3_K_M"),
    ("plain", "Q4_K_M"),
    ("imatrix", "Q2_K"),
    ("imatrix", "IQ2_M"),
    ("imatrix", "Q3_K_S"),
    ("imatrix", "Q3_K_M"),
    ("imatrix", "Q4_K_M"),
]
SERIES = [  # (variant, legend label, colour): gray = the attention-only control, blue = the transform
    ("attn_only", "attn_only: Q/K + V/O rebalancing (control)", "#8c8c8c"),
    ("down_l2_eq", "down_l2_eq: SwiGLU down_proj column L2 equalization", "#257de0"),
]
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

RunKey = tuple[str, str, str, str, str, str]  # (source, model, corpus, setting, quant, variant)
Runs = dict[RunKey, dict[str, Any]]


def _model_name(hf_id: str) -> str:
    return hf_id.split("/")[-1]


def _add(runs: Runs, key: RunKey, rec: dict[str, Any]) -> None:
    if key in runs:
        old = runs[key]
        shared = [k for k in rec if k in old and not isinstance(rec[k], (dict, list))]
        mismatch = {k: (old[k], rec[k]) for k in shared if old[k] != rec[k]}
        if mismatch:
            raise ValueError(f"{key} differs between results files: {mismatch}")
    runs[key] = rec


def load_runs(results_dir: Path = RESULTS_DIR) -> Runs:
    """Every evaluation record, keyed by (source, model, corpus, setting, quant, variant)."""
    runs: Runs = {}

    ab = json.loads((results_dir / "part_c_swiglu_ab.json").read_text(encoding="utf-8"))
    model = _model_name(ab["model"])
    for corpus, by_variant in ab["evaluations"].items():
        for variant, by_quant in by_variant.items():
            for quant_key, rec in by_quant.items():
                name = VARIANT_RENAME.get(variant, variant)
                _add(runs, ("g2_qwen", model, corpus, "plain", QUANT_NAMES[quant_key], name), rec)

    perm = json.loads((results_dir / "part_c_g2_imatrix_perm.json").read_text(encoding="utf-8"))
    model = _model_name(perm["model"])
    for corpus, by_variant in perm["evaluations"].items():
        for variant, by_key in by_variant.items():
            for key, rec in by_key.items():
                setting, quant_key = key.split("_", 1)
                setting = {"plain": "plain", "imat": "imatrix"}[setting]
                _add(runs, ("g2_qwen", model, corpus, setting, QUANT_NAMES[quant_key], variant), rec)

    mm_path = results_dir / "part_c_g2_multimodel.json"
    if mm_path.exists():
        mm = json.loads(mm_path.read_text(encoding="utf-8"))
        for model_key, rec in mm["models"].items():
            model = rec["label"]
            for row in rec["comparisons"]:
                setting = "imatrix" if row["imatrix"] else "plain"
                for variant in ("orig", "down_l2_eq"):
                    metrics = dict(row[variant])
                    metrics["model_key"] = model_key
                    metrics["run_name"] = row["runs"][variant]
                    _add(runs, ("multimodel", model, row["corpus"], setting, row["quant"], variant), metrics)
                runs[("multimodel", model, row["corpus"], setting, row["quant"], "paired")] = row["paired_chunks"]
    return runs


def compare(runs: Runs, src: str, model: str, corpus: str, setting: str, quant: str, variant: str,
            ref: str = "orig") -> dict[str, float] | None:
    """Derived numbers for `variant` against `ref` within one source, model, corpus, quant and setting."""
    a = runs.get((src, model, corpus, setting, quant, ref))
    b = runs.get((src, model, corpus, setting, quant, variant))
    if a is None or b is None:
        return None
    d = b["mean_kld"] - a["mean_kld"]
    se = math.sqrt(b["mean_kld_stderr"] ** 2 + a["mean_kld_stderr"] ** 2)
    return {
        "ref_mean_kld": a["mean_kld"],
        "mean_kld": b["mean_kld"],
        "delta_pct": 100.0 * d / a["mean_kld"],
        "se_diff_pct": 100.0 * se / a["mean_kld"],
        "z": d / se,
        "median_pct": 100.0 * (b["median_kld"] - a["median_kld"]) / a["median_kld"],
        "p99_pct": 100.0 * (b["p99_kld"] - a["p99_kld"]) / a["p99_kld"],
        "top1_pp": b["same_top1_pct"] - a["same_top1_pct"],
        "ppl_delta": b["ppl"] - a["ppl"],
    }


def ffn_down_types(results_dir: Path, model_key: str, variant: str, setting: str, quant: str) -> str:
    """The llama.cpp types the ffn_down tensors were stored in, read from the committed quantize log."""
    mode = "imat" if setting == "imatrix" else "plain"
    log = results_dir / "part_c_logs" / "g2mm_build" / f"g2mm_{model_key}_{variant}_{mode}_{QUANT_TAGS[quant]}_quantize.log"
    if not log.exists():
        return "n/a"
    types = re.findall(r"blk\.\d+\.ffn_down\.weight\s+-\s+\[[^\]]*\],\s+type\s+=\s+\w+,\s+converting to\s+(\w+)",
                       log.read_text(encoding="utf-8", errors="replace"))
    counts = Counter(types)
    return " + ".join(f"{n} {t}" for t, n in sorted(counts.items(), key=lambda kv: -kv[1]))


def _pct_label(x: float) -> str:
    return f"{x:+.1f}%".replace("-", "−")


def make_figure(runs: Runs, out_path: Path) -> None:
    has_mm = any(k[0] == "multimodel" for k in runs)
    main_src = "multimodel" if has_mm else "g2_qwen"
    models = sorted({k[1] for k in runs if k[0] == main_src}, key=lambda m: (not m.startswith("Qwen"), m))

    def cmp_for(model: str, corpus: str, setting: str, quant: str, variant: str) -> dict[str, float] | None:
        src = "g2_qwen" if variant == "attn_only" else main_src
        return compare(runs, src, model, corpus, setting, quant, variant)

    groups = [g for g in GROUPS if any(cmp_for(m, c, g[0], g[1], "down_l2_eq") for m in models for c in CORPORA)]
    n_plain = sum(1 for s, _ in groups if s == "plain")
    n_rows, n_cols = len(models), len(CORPORA)

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2})
    head_in, row_in, foot_in, gap_in = 1.75, 3.0, 0.62, 0.95  # inches
    fig_w = 15.0 if len(groups) > 6 else 13.0
    fig_h = head_in + row_in * n_rows + gap_in * (n_rows - 1) + foot_in
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), dpi=160, sharey=True, squeeze=False)
    bar_w = 0.3 if len(groups) > 6 else 0.17

    allvals = [(cmp["delta_pct"], cmp["se_diff_pct"]) for m in models for c in CORPORA for s, q in groups
               for v, _, _ in SERIES if (cmp := cmp_for(m, c, s, q, v))]
    lo = min(d - e for d, e in allvals)
    hi = max(d + e for d, e in allvals)
    span = hi - lo
    pad = 0.045 * span

    for r, model in enumerate(models):
        for c, (corpus, corpus_label) in enumerate(CORPORA.items()):
            ax = axes[r][c]
            ax.set_axisbelow(True)
            ax.grid(True, axis="y", color=GRID, linewidth=0.8, linestyle="-")
            ax.axhline(0.0, color=INK_2, linewidth=0.9, zorder=2)
            tick_labels = []
            for x, (setting, quant) in enumerate(groups):
                present = [(v, col) for v, _, col in SERIES if cmp_for(model, corpus, setting, quant, v)]
                offsets = [0.0] if len(present) == 1 else [-bar_w / 2 - 0.015, bar_w / 2 + 0.015]
                w = bar_w if len(present) == 1 else bar_w * 0.92
                for (variant, color), off in zip(present, offsets):
                    cmp = cmp_for(model, corpus, setting, quant, variant)
                    assert cmp is not None
                    ax.bar(x + off, cmp["delta_pct"], w, color=color, zorder=3)
                    ax.errorbar(x + off, cmp["delta_pct"], yerr=cmp["se_diff_pct"], fmt="none",
                                ecolor=INK, elinewidth=0.9, capsize=2.5, zorder=4)
                    if variant == "down_l2_eq":
                        neg = cmp["delta_pct"] < 0
                        y_end = cmp["delta_pct"] + (-1 if neg else 1) * (cmp["se_diff_pct"] + 0.25 * pad)
                        ax.text(x + off, y_end, _pct_label(cmp["delta_pct"]), ha="center",
                                va="top" if neg else "bottom", fontsize=7.9, color=INK)
                ref = runs.get((main_src, model, corpus, setting, quant, "orig"))
                ref_txt = f"{ref['mean_kld']:#.3g}" if ref else "n/a"
                tick_labels.append(f"{quant}\n{ref_txt}")
            ax.set_xticks(range(len(groups)))
            ax.set_xticklabels(tick_labels, fontsize=8.0)
            if 0 < n_plain < len(groups):
                ax.axvline(n_plain - 0.5, color=AXIS, linewidth=0.8, zorder=1)
                for label, x0, x1 in (("no imatrix", 0, n_plain - 1), ("--imatrix", n_plain, len(groups) - 1)):
                    ax.text((x0 + x1) / 2, hi + pad, label, ha="center", va="bottom", fontsize=8.4, color=INK_2)
            ax.set_xlim(-0.6, len(groups) - 0.4)
            ax.set_title(f"{model} · {corpus_label}", fontsize=10.5, color=INK, loc="left", pad=16)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if c == 0:
                ax.set_ylabel("Change in Mean KLD vs. orig (%)", fontsize=9.3)
                ax.text(-0.6, lo - 2.5 * pad, "orig\nnats", ha="right", va="top", fontsize=7.6, color=INK_2,
                        clip_on=False, transform=ax.transData)

    axes[0][0].set_ylim(lo - 1.9 * pad, hi + 3.2 * pad)

    handles = [Patch(facecolor=col, label=label) for _, label, col in SERIES]
    handles.append(Line2D([0], [0], color=INK, linewidth=0.9, marker="_", markersize=7,
                          label="±1 SE of the difference (unpaired, conservative)"))

    def y_at(inches_from_top: float) -> float:
        return 1.0 - inches_from_top / fig_h

    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.006, y_at(1.0)),
               ncol=3, frameon=False, fontsize=8.6, handlelength=1.4, columnspacing=1.8)
    fig.suptitle("Exact SwiGLU down_proj column equalization vs. attention-only rebalancing, llama.cpp quants",
                 x=0.012, y=y_at(0.12), ha="left", va="top", fontsize=12.0, color=INK)
    notes = [
        "Mean KLD against each model's original BF16 logits; llama-perplexity --kl-divergence, 64 chunks x 255 = "
        "16,320 scored tokens per corpus.",
        "Each bar: change vs. orig at the same quant type and imatrix setting, in the same run. Tick labels: "
        "orig's Mean KLD (nats). IQ2_M needs an imatrix.",
    ]
    if has_mm:
        notes.append("attn_only was run on Qwen2.5-7B without --imatrix only (2026-12-07 run); all other bars "
                     "come from the multi-model run.")
    else:
        notes.append("attn_only was run without --imatrix only.")
    fig.text(0.012, y_at(0.44), "\n".join(notes), ha="left", va="top", fontsize=8.4, color=INK_2,
             linespacing=1.45)
    fig.subplots_adjust(left=0.06, right=0.995, top=y_at(head_in), bottom=y_at(fig_h - foot_in),
                        wspace=0.05, hspace=gap_in / row_in)
    fig.savefig(out_path, dpi=160, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------------------------------
# Markdown tables (every derived number the write-ups quote)
# --------------------------------------------------------------------------------------------------

def _f(x: float, nd: int = 6) -> str:
    return f"{x:.{nd}f}"


def _kld(rec: dict[str, Any]) -> str:
    return f"`{_f(rec['mean_kld'])} ± {_f(rec['mean_kld_stderr'])}`"


def _top1(rec: dict[str, Any]) -> str:
    return f"`{rec['same_top1_pct']:.3f} ± {rec['same_top1_stderr']:.3f}%`"


def table_qwen_plain(runs: Runs) -> list[str]:
    out = ["| Corpus | Quant | Variant | Mean KLD (± SE, nats) | Δ vs. orig | z | Median KLD | p99 KLD | "
           "Same top-1 (± SE) | PPL (± SE) |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for corpus in CORPORA:
        for quant in ("Q2_K", "Q4_K_M"):
            for v in ("orig", "attn_only", "swiglu_l2", "full_l2", "swiglu_linf", "down_l2_eq"):
                rec = runs[("g2_qwen", "Qwen2.5-7B", corpus, "plain", quant, v)]
                cmp = compare(runs, "g2_qwen", "Qwen2.5-7B", corpus, "plain", quant, v)
                d = f"`{cmp['delta_pct']:+.2f}%`" if v != "orig" and cmp else "—"
                z = f"`{cmp['z']:+.2f}`" if v != "orig" and cmp else "—"
                out.append(f"| {CORPORA[corpus]} | `{quant}` | `{v}` | {_kld(rec)} | {d} | {z} | "
                           f"`{_f(rec['median_kld'])}` | `{_f(rec['p99_kld'])}` | {_top1(rec)} | "
                           f"`{rec['ppl']:.4f} ± {rec['ppl_stderr']:.4f}` |")
    return out


def table_qwen_bf16(runs: Runs) -> list[str]:
    out = ["| Corpus | Variant | Mean KLD (± SE, nats) | Median KLD | Same top-1 (± SE) | PPL |",
           "|---|---|---:|---:|---:|---:|"]
    for corpus in CORPORA:
        for v in ("attn_only", "swiglu_l2", "full_l2", "swiglu_linf", "down_l2_eq"):
            rec = runs[("g2_qwen", "Qwen2.5-7B", corpus, "plain", "BF16", v)]
            out.append(f"| {CORPORA[corpus]} | `{v}` | {_kld(rec)} | `{_f(rec['median_kld'])}` | {_top1(rec)} | "
                       f"`{rec['ppl']:.4f}` |")
    return out


def table_qwen_imatrix(runs: Runs) -> list[str]:
    out = ["| Corpus | Setting | Quant | Variant | Mean KLD (± SE, nats) | Δ vs. orig | z | Δ vs. down_l2_eq | z | "
           "Median KLD | Same top-1 (± SE) |",
           "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for corpus in CORPORA:
        for setting, quant in (("plain", "Q2_K"), ("plain", "Q4_K_M"), ("imatrix", "Q2_K"), ("imatrix", "IQ2_M"),
                               ("imatrix", "Q4_K_M")):
            for v in ("orig", "down_l2_eq", "down_l2_eq_perm", "down_linf_eq_perm"):
                rec = runs.get(("g2_qwen", "Qwen2.5-7B", corpus, setting, quant, v))
                if rec is None:
                    continue
                c0 = compare(runs, "g2_qwen", "Qwen2.5-7B", corpus, setting, quant, v) if v != "orig" else None
                c1 = (compare(runs, "g2_qwen", "Qwen2.5-7B", corpus, setting, quant, v, ref="down_l2_eq")
                      if v.endswith("_perm") else None)
                cells = [f"`{c['delta_pct']:+.2f}%` | `{c['z']:+.2f}`" if c else "— | —" for c in (c0, c1)]
                out.append(f"| {CORPORA[corpus]} | {setting} | `{quant}` | `{v}` | {_kld(rec)} | {cells[0]} | "
                           f"{cells[1]} | `{_f(rec['median_kld'])}` | {_top1(rec)} |")
    return out


def table_qwen_stacking(runs: Runs) -> list[str]:
    out = ["| Corpus | Quant | orig, no imatrix | orig + imatrix | down_l2_eq, no imatrix | down_l2_eq + imatrix | "
           "imatrix alone | down_l2_eq alone | both |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for corpus in CORPORA:
        for quant in ("Q2_K", "Q4_K_M"):
            k = lambda s, v: runs[("g2_qwen", "Qwen2.5-7B", corpus, s, quant, v)]["mean_kld"]  # noqa: E731
            base = k("plain", "orig")
            pct = lambda x: f"`{100.0 * (x - base) / base:+.2f}%`"  # noqa: E731
            out.append(f"| {CORPORA[corpus]} | `{quant}` | `{_f(base)}` | `{_f(k('imatrix', 'orig'))}` | "
                       f"`{_f(k('plain', 'down_l2_eq'))}` | `{_f(k('imatrix', 'down_l2_eq'))}` | "
                       f"{pct(k('imatrix', 'orig'))} | {pct(k('plain', 'down_l2_eq'))} | "
                       f"{pct(k('imatrix', 'down_l2_eq'))} |")
    return out


def table_multimodel(runs: Runs, results_dir: Path) -> list[str]:
    out: list[str] = []
    models = sorted({k[1] for k in runs if k[0] == "multimodel"}, key=lambda m: (not m.startswith("Qwen"), m))
    for model in models:
        out += ["", f"**{model}**", "",
                "| Corpus | imatrix | Quant | ffn_down stored as | Mean KLD orig (± SE) | Mean KLD down_l2_eq (± SE) | "
                "Δ | z (unpaired) | z (paired, 64 chunks) | chunks lower | Δ median KLD | Δ same top-1 (pp) |",
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for corpus in CORPORA:
            for setting, quant in GROUPS:
                cmp = compare(runs, "multimodel", model, corpus, setting, quant, "down_l2_eq")
                if cmp is None:
                    continue
                o = runs[("multimodel", model, corpus, setting, quant, "orig")]
                e = runs[("multimodel", model, corpus, setting, quant, "down_l2_eq")]
                p = runs[("multimodel", model, corpus, setting, quant, "paired")]
                t_o = ffn_down_types(results_dir, o["model_key"], "orig", setting, quant)
                t_e = ffn_down_types(results_dir, e["model_key"], "down_l2_eq", setting, quant)
                types = t_o if t_o == t_e else f"{t_o} / {t_e}"
                zp = f"`{p['z_paired_chunks']:+.2f}`" if p.get("z_paired_chunks") is not None else "—"
                out.append(f"| {CORPORA[corpus]} | {'yes' if setting == 'imatrix' else 'no'} | `{quant}` | {types} | "
                           f"{_kld(o)} | {_kld(e)} | `{cmp['delta_pct']:+.2f}%` | `{cmp['z']:+.2f}` | {zp} | "
                           f"{p['down_l2_eq_lower_kld_chunks']}/{p['n_chunks']} | `{cmp['median_pct']:+.2f}%` | "
                           f"`{cmp['top1_pp']:+.3f}` |")
    return out


def table_compact(runs: Runs, results_dir: Path) -> list[str]:
    """One line per model, imatrix setting and quant type: both corpora side by side (multi-model run)."""
    out = ["| Model | imatrix | Quant | `ffn_down` stored as | Python code: Mean KLD `orig -> down_l2_eq` | Δ (z) | "
           "WikiText-2: Mean KLD `orig -> down_l2_eq` | Δ (z) |",
           "|---|---|---|---|---:|---:|---:|---:|"]
    models = sorted({k[1] for k in runs if k[0] == "multimodel"}, key=lambda m: (not m.startswith("Qwen"), m))
    for model in models:
        for setting, quant in GROUPS:
            cells = []
            types = None
            for corpus in CORPORA:
                cmp = compare(runs, "multimodel", model, corpus, setting, quant, "down_l2_eq")
                if cmp is None:
                    break
                o = runs[("multimodel", model, corpus, setting, quant, "orig")]
                types = types or ffn_down_types(results_dir, o["model_key"], "orig", setting, quant)
                cells.append(f"`{_f(cmp['ref_mean_kld'])} -> {_f(cmp['mean_kld'])}` | "
                             f"`{cmp['delta_pct']:+.2f}%` (`{cmp['z']:+.2f}`)")
            if len(cells) == len(CORPORA):
                out.append(f"| {model} | {'yes' if setting == 'imatrix' else 'no'} | `{quant}` | {types} | "
                           + " | ".join(cells) + " |")
    return out


def table_q2k_vs_q3ks(runs: Runs, results_dir: Path) -> list[str]:
    """Absolute Mean KLD change (nats) at Q2_K and Q3_K_S, whose files store ffn_down in the same type."""
    out = ["| Model | Corpus | imatrix | `ffn_down` in `Q2_K` / `Q3_K_S` files | Δ Mean KLD at `Q2_K` (nats) | "
           "Δ at `Q3_K_S` (nats) | Δ at `Q2_K` | Δ at `Q3_K_S` |",
           "|---|---|---|---|---:|---:|---:|---:|"]
    models = sorted({k[1] for k in runs if k[0] == "multimodel"}, key=lambda m: (not m.startswith("Qwen"), m))
    for model in models:
        for corpus, corpus_name in CORPORA.items():
            for setting in ("plain", "imatrix"):
                a = compare(runs, "multimodel", model, corpus, setting, "Q2_K", "down_l2_eq")
                b = compare(runs, "multimodel", model, corpus, setting, "Q3_K_S", "down_l2_eq")
                if a is None or b is None:
                    continue
                key = runs[("multimodel", model, corpus, setting, "Q2_K", "orig")]["model_key"]
                t2 = ffn_down_types(results_dir, key, "orig", setting, "Q2_K")
                t3 = ffn_down_types(results_dir, key, "orig", setting, "Q3_K_S")
                out.append(f"| {model} | {corpus_name} | {'yes' if setting == 'imatrix' else 'no'} | {t2} / {t3} | "
                           f"`{a['mean_kld'] - a['ref_mean_kld']:+.6f}` | `{b['mean_kld'] - b['ref_mean_kld']:+.6f}` | "
                           f"`{a['delta_pct']:+.2f}%` | `{b['delta_pct']:+.2f}%` |")
    return out


def table_mm_weights(results_dir: Path) -> list[str]:
    """down_l2_eq scales, FP32 check and down_proj block statistics for both models (multi-model run)."""
    path = results_dir / "part_c_g2_multimodel.json"
    if not path.exists():
        return []
    models = json.loads(path.read_text(encoding="utf-8"))["models"]
    out = ["| Model | Layers | s_i p05-p95 | s_i min-max | clamped | FP32 max abs logit diff | FP32 mean KL (nats) | "
           "FP32 top-1 | col L2 ratio before -> after | col Linf ratio before -> after | "
           "sim. 2-bit rel. MSE before -> after | `BF16` GGUF tensors changed |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in sorted(models, key=lambda k: (not k.startswith("qwen"), k)):
        rec = models[key]
        ra = rec["rebalance_audit"]
        sc, eq = ra["swiglu_scale_stats"], ra["equivalence_fp32"]
        b, a = ra["down_proj_blk32_before"], ra["down_proj_blk32_after"]
        gi = rec["gguf_integrity"]
        out.append(
            f"| {rec['label']} | {ra['num_layers']} | `{sc['p05']:.3f}-{sc['p95']:.3f}` | `{sc['min']:.3f}-{sc['max']:.3f}` | "
            f"{sc['num_clamped']} | `{eq['max_abs_logit_diff']:.2e}` | `{eq['mean_kl_nats']:.2e}` | "
            f"`{eq['top1_agreement_pct']:.1f}%` | `{b['col_l2_blk32_ratio_mean']:.3f} -> {a['col_l2_blk32_ratio_mean']:.3f}` | "
            f"`{b['col_linf_blk32_ratio_mean']:.3f} -> {a['col_linf_blk32_ratio_mean']:.3f}` | "
            f"`{b['sim_q2_rel_mse']:.5f} -> {a['sim_q2_rel_mse']:.5f}` | "
            f"{gi['n_tensors_with_different_data']} of {gi['n_tensors']} (all `ffn_up`/`ffn_down`) |"
        )
    return out


def table_mm_bf16(results_dir: Path) -> list[str]:
    """BF16 GGUF checks of the multi-model run, against each model's orig BF16 reference logits."""
    path = results_dir / "part_c_g2_multimodel.json"
    if not path.exists():
        return []
    models = json.loads(path.read_text(encoding="utf-8"))["models"]
    out = ["| Model | Corpus | Variant | Mean KLD (± SE, nats) | Median KLD | Same top-1 (± SE) | PPL (reference PPL) |",
           "|---|---|---|---:|---:|---:|---:|"]
    for key in sorted(models, key=lambda k: (not k.startswith("qwen"), k)):
        rec = models[key]
        for corpus, corpus_name in CORPORA.items():
            for variant, r in sorted(rec["bf16_checks"].get(corpus, {}).items(), key=lambda kv: kv[0] != "orig"):
                out.append(f"| {rec['label']} | {corpus_name} | `{variant}` | "
                           f"`{r['mean_kld']:.6f} ± {r['mean_kld_stderr']:.6f}` | `{r['median_kld']:.6f}` | "
                           f"`{r['same_top1_pct']:.3f} ± {r['same_top1_stderr']:.3f}%` | "
                           f"`{r['ppl']:.4f}` (`{r['base_ppl']:.4f}`) |")
    return out


def table_reproduction(runs: Runs) -> list[str]:
    """Qwen2.5-7B configurations measured in both runs: the 2026-12-07 values beside the multi-model rerun."""
    out = ["| Corpus | Setting | Quant | Variant | Mean KLD, 2026-12-07 run | Mean KLD, multi-model run | Same top-1, "
           "2026-12-07 | Same top-1, multi-model |",
           "|---|---|---|---|---:|---:|---:|---:|"]
    n = 0
    for corpus in CORPORA:
        for setting, quant in GROUPS:
            for v in ("orig", "down_l2_eq"):
                a = runs.get(("g2_qwen", "Qwen2.5-7B", corpus, setting, quant, v))
                b = runs.get(("multimodel", "Qwen2.5-7B", corpus, setting, quant, v))
                if a is None or b is None:
                    continue
                n += 1
                out.append(f"| {CORPORA[corpus]} | {setting} | `{quant}` | `{v}` | {_kld(a)} | {_kld(b)} | {_top1(a)} | "
                           f"{_top1(b)} |")
    return out if n else []


def table_weight_stats(results_dir: Path) -> list[str]:
    """Scale ranges, FP32 equivalence and down_proj block statistics recorded by rebalance_swiglu_ab.py."""
    audits: dict[str, dict[str, Any]] = {}
    for name in ("part_c_swiglu_ab.json", "part_c_g2_imatrix_perm.json"):
        data = json.loads((results_dir / name).read_text(encoding="utf-8"))
        for variant, rec in data["variants_audit"].items():
            if rec.get("swiglu_scale_stats"):
                audits.setdefault(VARIANT_RENAME.get(variant, variant).replace("swiglu_down_", "down_"), rec)
    out = ["| Variant | s_i p05-p95 | s_i min-max | FP32 max abs logit diff | FP32 mean KL (nats) | "
           "col L2 ratio | col Linf ratio | sim. 2-bit rel. MSE | sim. 4-bit rel. MSE |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    first = next(iter(audits.values()))["down_proj_blk32_before"]
    out.append(f"| `orig` | — | — | — | — | `{first['col_l2_blk32_ratio_mean']:.3f}` | "
               f"`{first['col_linf_blk32_ratio_mean']:.3f}` | `{first['sim_q2_rel_mse']:.5f}` | "
               f"`{first['sim_q4_rel_mse']:.6f}` |")
    for variant in ("swiglu_l2", "full_l2", "swiglu_linf", "down_l2_eq", "down_l2_eq_perm", "down_linf_eq_perm"):
        rec = audits[variant]
        s, eq, after = rec["swiglu_scale_stats"], rec["equivalence_fp32"], rec["down_proj_blk32_after"]
        assert rec["down_proj_blk32_before"] == first, variant
        out.append(f"| `{variant}` | `{s['p05']:.3f}-{s['p95']:.3f}` | `{s['min']:.3f}-{s['max']:.3f}` | "
                   f"`{eq['max_abs_logit_diff']:.2e}` | `{eq['mean_kl_nats']:.2e}` | "
                   f"`{after['col_l2_blk32_ratio_mean']:.3f}` | `{after['col_linf_blk32_ratio_mean']:.3f}` | "
                   f"`{after['sim_q2_rel_mse']:.5f}` | `{after['sim_q4_rel_mse']:.6f}` |")
    return out


def print_tables(runs: Runs, results_dir: Path) -> None:
    sections = [
        ("Qwen2.5-7B: scales, FP32 equivalence and down_proj block statistics", table_weight_stats(results_dir)),
        ("Qwen2.5-7B, no imatrix (2026-12-07 run)", table_qwen_plain(runs)),
        ("Qwen2.5-7B BF16 exports vs. orig BF16 (2026-12-07 run)", table_qwen_bf16(runs)),
        ("Qwen2.5-7B, imatrix and channel sort (2026-12-07 run)", table_qwen_imatrix(runs)),
        ("Qwen2.5-7B, Mean KLD change vs. orig without imatrix (2026-12-07 run)", table_qwen_stacking(runs)),
    ]
    if any(k[0] == "multimodel" for k in runs):
        sections.append(("Multi-model run: orig vs. down_l2_eq", table_multimodel(runs, results_dir)))
        sections.append(("Multi-model run, compact (README)", table_compact(runs, results_dir)))
        sections.append(("Multi-model run: Q2_K vs. Q3_K_S, absolute change", table_q2k_vs_q3ks(runs, results_dir)))
        sections.append(("Multi-model run: down_l2_eq scales, FP32 check and down_proj block statistics",
                         table_mm_weights(results_dir)))
        sections.append(("Multi-model run: BF16 GGUF checks", table_mm_bf16(results_dir)))
        sections.append(("Qwen2.5-7B configurations measured in both runs", table_reproduction(runs)))
    for title, lines in sections:
        print(f"\n### {title}\n")
        print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "part_c_swiglu_imatrix.png")
    parser.add_argument("--print-tables", action="store_true", help="print the derived-number tables as markdown")
    args = parser.parse_args()

    runs = load_runs(args.results_dir)
    make_figure(runs, args.out)
    shown = args.out.relative_to(ROOT_DIR) if args.out.resolve().is_relative_to(ROOT_DIR) else args.out.name
    print(f"[plot_part_c_g2] wrote {shown}")
    if args.print_tables:
        print_tables(runs, args.results_dir)


if __name__ == "__main__":
    main()
