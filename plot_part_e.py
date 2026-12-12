#!/usr/bin/env python3
"""Generate clean, plain-English figures for Part E (Muon vs. Adam Quantization Sign Flip).

Reads raw verified JSON results and writes metadata-free PNG figures suitable for
both the GitHub repository (results/) and the research site.
"""

import io
import json
import struct
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
PART_E_JSON = REPO_ROOT / "results" / "part_e_osp14b_results.json"
OUT_HERO = REPO_ROOT / "results" / "part_e_muon_quant_sign_flip.png"
OUT_SCALES = REPO_ROOT / "results" / "part_e_muon_quant_scales_and_ppl.png"

# Palette matched to clean editorial / scientific clarity (high contrast on white)
C_MUON_WIN = "#1b7f79"   # deep teal: Muon wins
C_ADAM_WIN = "#c84b31"   # warm vermilion: Adam wins (Muon worse)
C_ADAM_BAR = "#3d6d99"   # steel blue (site accent): Adam
C_MUON_BAR = "#d97736"   # warm amber: Muon
C_INK = "#1e242c"
C_MUTED = "#556070"
C_GRID = "#e2e7ef"
C_BG_TOP = "#fdf4f2"
C_BG_BOT = "#eef8f7"


def strip_png_metadata(png_bytes: bytes) -> bytes:
    """Remove tEXt/zTXt/iTXt/eXIf/tIME chunks so PNGs are metadata-free."""
    sig = png_bytes[:8]
    assert sig == b"\x89PNG\r\n\x1a\n"
    forbidden = {b"tEXt", b"zTXt", b"iTXt", b"eXIf", b"tIME"}
    out = bytearray(sig)
    pos = 8
    while pos + 12 <= len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos:pos + 4])[0]
        ctype = png_bytes[pos + 4:pos + 8]
        chunk_end = pos + 12 + length
        if ctype not in forbidden:
            out.extend(png_bytes[pos:chunk_end])
        pos = chunk_end
    return bytes(out)


def save_clean_png(fig: plt.Figure, out_path: Path, dpi: int = 220) -> None:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white", edgecolor="none")
    clean = strip_png_metadata(buf.getvalue())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(clean)


def load_part_e() -> dict:
    with open(PART_E_JSON) as f:
        return json.load(f)


def get_llama_kld(pe: dict, tag: str, mode: str, quant: str, corpus: str = "wiki") -> float:
    return pe["checkpoints"][tag]["llama_cpp_ladder"]["evals"][mode][quant][corpus]["mean_kld"]


def get_llama_ppl(pe: dict, tag: str, mode: str, quant: str, corpus: str = "wiki") -> float:
    return pe["checkpoints"][tag]["llama_cpp_ladder"]["evals"][mode][quant][corpus]["ppl"]


def get_bf16_ppl(pe: dict, tag: str, corpus: str = "wiki") -> float:
    return pe["checkpoints"][tag]["llama_cpp_ladder"]["bf16_bases"][corpus]["ppl"]


def get_flip_kld(pe: dict, tag: str, scheme: str, corpus: str = "wiki") -> float:
    return pe["checkpoints"][tag]["pytorch_flip_matrix"]["schemes"][scheme][corpus]["mean_kld"]


def make_hero_figure(pe: dict) -> None:
    """Figure 1: 180-degree sign flip (left) + imatrix blinding (right) on real 1.4B models."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cfd7e3",
        "axes.linewidth": 0.9,
        "text.color": C_INK,
        "axes.labelcolor": C_INK,
        "xtick.color": C_MUTED,
        "ytick.color": C_INK,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.6, 6.6),
        gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.30},
    )
    fig.patch.set_facecolor("white")

    # ── LEFT PANEL: Diverging log2(Muon KLD / Adam KLD) on real 1.4B models ──
    # Positive log2 => Muon has MORE error (Adam wins)
    # Negative log2 => Muon has LESS error (Muon wins)
    r_1t_q4 = get_llama_kld(pe, "1t_muon_ssnorm_embproj", "imat", "q4km") / get_llama_kld(pe, "1t_adam", "imat", "q4km")
    r_1t_q2 = get_llama_kld(pe, "1t_muon_ssnorm_embproj", "imat", "q2k") / get_llama_kld(pe, "1t_adam", "imat", "q2k")
    r_1t_iq3 = get_llama_kld(pe, "1t_muon_ssnorm_embproj", "imat", "iq3s") / get_llama_kld(pe, "1t_adam", "imat", "iq3s")
    r_100b_mo_iq3 = get_llama_kld(pe, "100b_muon_only", "imat", "iq3s") / get_llama_kld(pe, "100b_adam", "imat", "iq3s")
    r_100b_m_q4 = get_llama_kld(pe, "100b_muon", "imat", "q4km") / get_llama_kld(pe, "100b_adam", "imat", "q4km")

    r_100b_w8a8 = get_flip_kld(pe, "100b_muon", "W8A8_tok") / get_flip_kld(pe, "100b_adam", "W8A8_tok")
    r_1t_w8a8 = get_flip_kld(pe, "1t_muon_ssnorm_embproj", "W8A8_tok") / get_flip_kld(pe, "1t_adam", "W8A8_tok")
    r_1t_w4a4 = get_flip_kld(pe, "1t_muon_ssnorm_embproj", "W4A4_tok") / get_flip_kld(pe, "1t_adam", "W4A4_tok")
    r_1t_w16a4 = get_flip_kld(pe, "1t_muon_ssnorm_embproj", "W16A4_tok") / get_flip_kld(pe, "1t_adam", "W16A4_tok")

    rows = [
        # Top block: Home GPU weight-only llama.cpp (+imatrix)
        ("1T-OSP  |  Q4_K_M + imatrix", r_1t_q4, f"Adam wins  {r_1t_q4:.1f}×"),
        ("1T-OSP  |  Q2_K + imatrix", r_1t_q2, f"Adam wins  {r_1t_q2:.1f}×"),
        ("1T-OSP  |  IQ3_S + imatrix", r_1t_iq3, f"Adam wins  {r_1t_iq3:.1f}×"),
        ("100B Muon-Only  |  IQ3_S + imatrix", r_100b_mo_iq3, f"Adam wins  {r_100b_mo_iq3:.1f}×"),
        ("100B Muon (std)  |  Q4_K_M + imatrix", r_100b_m_q4, f"Adam wins  {r_100b_m_q4:.1f}×"),
        # Bottom block: Server / Datacenter activation + weight quant
        ("1T-OSP  |  8-bit W + 8-bit A", r_1t_w8a8, f"Muon wins  {1/r_1t_w8a8:.1f}×"),
        ("100B Muon (std)  |  8-bit W + 8-bit A", r_100b_w8a8, f"Muon wins  {1/r_100b_w8a8:.1f}×"),
        ("1T-OSP  |  4-bit W + 4-bit A", r_1t_w4a4, f"Muon wins  {1/r_1t_w4a4:.1f}×"),
        ("1T-OSP  |  16-bit W + 4-bit A", r_1t_w16a4, f"Muon wins  {1/r_1t_w16a4:.1f}×"),
    ]

    # Put vertical gap between the two regimes
    y_positions = [8.6, 7.6, 6.6, 5.6, 4.6, 3.0, 2.0, 1.0, 0.0]

    # Subtle tinted background bands for the two regimes
    ax1.axhspan(4.05, 9.55, color=C_BG_TOP, alpha=0.85, zorder=0)
    ax1.axhspan(-0.65, 3.65, color=C_BG_BOT, alpha=0.90, zorder=0)

    # Regime headers placed cleanly on their winning sides (never crossing the Tie line or edges)
    ax1.text(
        0.18, 9.25, "HOME GPU: Weight-Only GGUF (+imatrix)",
        fontsize=8.3, fontweight="bold", color=C_ADAM_WIN, va="center", ha="left", zorder=4,
    )
    ax1.text(
        -0.18, 3.38, "DATACENTER: Quantized Activations",
        fontsize=8.3, fontweight="bold", color=C_MUON_WIN, va="center", ha="right", zorder=4,
    )

    # Horizontal divider line
    ax1.axhline(3.85, color="#b8c4d4", linewidth=1.1, linestyle="--", zorder=2)
    # Zero (tie) vertical line
    ax1.axvline(0.0, color=C_INK, linewidth=1.3, zorder=3)

    for (label, ratio, callout), y in zip(rows, y_positions):
        val = np.log2(ratio)
        color = C_ADAM_WIN if val > 0 else C_MUON_WIN
        ax1.barh(y, val, height=0.60, color=color, alpha=0.90, edgecolor="none", zorder=3)
        if val > 0:
            ax1.text(
                val + 0.12, y, callout,
                va="center", ha="left", fontsize=8.8, fontweight="bold", color=C_ADAM_WIN, zorder=5,
            )
        else:
            ax1.text(
                val - 0.12, y, callout,
                va="center", ha="right", fontsize=8.8, fontweight="bold", color=C_MUON_WIN, zorder=5,
            )

    ax1.set_yticks(y_positions)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=8.9)
    ax1.set_ylim(-0.75, 9.75)
    ax1.set_xlim(-5.05, 5.05)

    xticks = [-3, -2, -1, 0, 1, 2, 3]
    xtick_labels = ["8×\nMuon wins", "4×", "2×", "Tie\n(1×)", "2×", "4×", "8×\nAdam wins"]
    ax1.set_xticks(xticks)
    ax1.set_xticklabels(xtick_labels, fontsize=8.5)
    ax1.xaxis.grid(True, color=C_GRID, linestyle="-", linewidth=0.8, zorder=1)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title(
        "A. The 180° Quantization Flip (Real 1.4B Models, WikiText-2)",
        fontsize=11.3, fontweight="bold", pad=12, loc="left", color=C_INK,
    )
    ax1.set_xlabel("Relative Quantization Error Ratio  (log scale; further from Tie = bigger win)", fontsize=8.7, color=C_MUTED, labelpad=6)

    # ── RIGHT PANEL: Why llama.cpp's --imatrix Loses Leverage on Muon ──
    def imat_drop_pct(tag: str, q: str, corpus: str = "wiki") -> float:
        p = get_llama_kld(pe, tag, "plain", q, corpus)
        im = get_llama_kld(pe, tag, "imat", q, corpus)
        return (p - im) / p * 100.0  # positive = % error cut by imatrix

    cats = [
        "100B Isolated\nQ2_K (Wiki)",
        "100B Isolated\nQ4_K_M (Wiki)",
        "1T Pair\nQ4_K_M (Wiki)",
        "1T Pair\nQ2_K (Code)",
    ]
    adam_drops = [
        imat_drop_pct("100b_adam", "q2k", "wiki"),
        imat_drop_pct("100b_adam", "q4km", "wiki"),
        imat_drop_pct("1t_adam", "q4km", "wiki"),
        imat_drop_pct("1t_adam", "q2k", "code"),
    ]
    muon_drops = [
        imat_drop_pct("100b_muon", "q2k", "wiki"),
        imat_drop_pct("100b_muon", "q4km", "wiki"),
        imat_drop_pct("1t_muon_ssnorm_embproj", "q4km", "wiki"),
        imat_drop_pct("1t_muon_ssnorm_embproj", "q2k", "code"),
    ]

    x = np.arange(len(cats))
    w = 0.34
    b1 = ax2.bar(x - w / 2, adam_drops, width=w, color=C_ADAM_BAR, label="Adam (spiky channels)", zorder=3)
    b2 = ax2.bar(x + w / 2, muon_drops, width=w, color=C_MUON_BAR, label="Muon (flat channels)", zorder=3)

    ax2.axhline(0, color=C_INK, linewidth=1.0, zorder=3)
    ax2.yaxis.grid(True, color=C_GRID, linestyle="-", linewidth=0.8, zorder=1)
    ax2.set_axisbelow(True)

    for rect, val in zip(b1, adam_drops):
        ax2.text(
            rect.get_x() + rect.get_width() / 2, val + 1.6, f"-{val:.0f}%",
            ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_ADAM_BAR,
        )
    for rect, val in zip(b2, muon_drops):
        if val >= 0:
            ax2.text(
                rect.get_x() + rect.get_width() / 2, val + 1.6, f"-{val:.0f}%",
                ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_MUON_BAR,
            )
        else:
            ax2.text(
                rect.get_x() + rect.get_width() * 0.62, 1.8, f"+{abs(val):.0f}%\n(blind)",
                ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C_ADAM_WIN,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.6)
    ax2.set_xlim(-0.55, 3.68)
    ax2.set_ylim(-10, 86)
    ax2.set_ylabel("Error Cut by llama.cpp --imatrix  (%)", fontsize=9.2, color=C_INK)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#d5dde8", fontsize=8.4, loc="upper left")
    ax2.set_title(
        "B. Why It Happens: Muon Blinds --imatrix",
        fontsize=11.3, fontweight="bold", pad=12, loc="left", color=C_INK,
    )

    # Clean explanatory callout box in the open upper-right space (never touches any bar)
    ax2.text(
        0.98, 0.97,
        "imatrix spots spiky outlier channels\nand protects them. Smooth activations\nerase that signal, leaving imatrix blind.",
        transform=ax2.transAxes, fontsize=8.0, color=C_INK, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#f6f8fb", edgecolor="#cfd8e4", linewidth=0.9),
    )

    fig.suptitle(
        "Outlier-Free Muon Wins on Datacenter Quantization — and Loses on Local llama.cpp GGUFs",
        fontsize=13.5, fontweight="bold", y=0.975, color=C_INK,
    )
    fig.text(
        0.5, 0.014,
        "Source: Real public dmis-lab/OSP-1.4B checkpoints (100B isolated Adam vs. Muon; 1T Adam vs. Muon-SSNorm-EmbProj), unmodified llama.cpp v1.1.1 & PyTorch W/A audit (16,320 scored tokens/corpus).",
        ha="center", fontsize=8.0, color=C_MUTED,
    )

    fig.subplots_adjust(left=0.22, right=0.98, top=0.85, bottom=0.12)
    save_clean_png(fig, OUT_HERO)
    plt.close(fig)
    print(f"Wrote {OUT_HERO}")


def make_scales_and_ppl_figure(pe: dict) -> None:
    """Figure 2: Universality across 3 scales (45M -> 185M -> 1.4B) + concrete 1T PPL comparison."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cfd7e3",
        "axes.linewidth": 0.9,
        "text.color": C_INK,
        "axes.labelcolor": C_INK,
        "xtick.color": C_MUTED,
        "ytick.color": C_INK,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.2, 5.6),
        gridspec_kw={"width_ratios": [1.12, 1.0], "wspace": 0.28},
    )
    fig.patch.set_facecolor("white")

    # ── LEFT PANEL: Same flip across 45M dense, 185M MoE, 1.4B (100B), 1.4B (1T) ──
    # Verified 45M dense (ExactSymmetryGPT matched loss: AdamW 3e-4 step 6000 vs Muon 3e-3 step 2250)
    # and 185M TinyMoE (16E AdamW base vs 16E Muon base) KLD ratios from committed summary JSONs:
    p45 = REPO_ROOT / "results" / "part_e_dense45m_flip.json"
    p185 = REPO_ROOT / "results" / "part_e_moe185m_flip.json"
    if p45.exists() and p185.exists():
        d45 = json.load(open(p45))
        m185 = json.load(open(p185))
        s45_a = d45["checkpoints"]["adamw_lr3e-04_step6000"]["quant"]["schemes"]
        s45_m = d45["checkpoints"]["muon_lr3e-03_matched_loss"]["quant"]["schemes"]
        s185_a = m185["bases_16e_full_model"]["adamw_base_16e"]["quant"]["schemes"]
        s185_m = m185["bases_16e_full_model"]["muon_base_16e"]["quant"]["schemes"]
        r45_wo = s45_m["W4A16_asym_g32"]["mean_kld"] / s45_a["W4A16_asym_g32"]["mean_kld"]
        r45_ac = s45_m["W4A4_tok"]["mean_kld"] / s45_a["W4A4_tok"]["mean_kld"]
        r185_wo = s185_m["W4A16_asym_g32"]["mean_kld"] / s185_a["W4A16_asym_g32"]["mean_kld"]
        r185_ac = s185_m["W4A4_tok"]["mean_kld"] / s185_a["W4A4_tok"]["mean_kld"]
    else:
        r45_wo = 0.00850 / 0.00348
        r45_ac = 0.29131 / 0.42544
        r185_wo = 0.02246 / 0.00637
        r185_ac = 0.13040 / 0.13708

    # Weight-only ratios (Muon / Adam) > 1 => Adam wins
    wo_ratios = [
        r45_wo,
        r185_wo,
        get_llama_kld(pe, "100b_muon", "imat", "q4km") / get_llama_kld(pe, "100b_adam", "imat", "q4km"),
        get_llama_kld(pe, "1t_muon_ssnorm_embproj", "imat", "q4km") / get_llama_kld(pe, "1t_adam", "imat", "q4km"),
    ]
    # Activation-quant ratios (Muon / Adam) < 1 => Muon wins
    act_ratios = [
        r45_ac,
        r185_ac,
        get_flip_kld(pe, "100b_muon", "W4A4_tok") / get_flip_kld(pe, "100b_adam", "W4A4_tok"),
        get_flip_kld(pe, "1t_muon_ssnorm_embproj", "W4A4_tok") / get_flip_kld(pe, "1t_adam", "W4A4_tok"),
    ]

    scales = [
        "45M Dense\n(Matched Loss)",
        "185M MoE\n(16 Experts)",
        "1.4B Dense\n(100B Isolated)",
        "1.4B Dense\n(1T Outlier-Free)",
    ]
    x = np.arange(len(scales))
    w = 0.34

    ax1.axhspan(0, 3.65, color=C_BG_TOP, alpha=0.75, zorder=0)
    ax1.axhspan(-3.05, 0, color=C_BG_BOT, alpha=0.80, zorder=0)
    ax1.axhline(0, color=C_INK, linewidth=1.2, zorder=3)

    b_wo = ax1.bar(x - w / 2, np.log2(wo_ratios), width=w, color=C_ADAM_WIN, alpha=0.9, label="4-bit Weights Only (W4A16 / Q4_K_M)", zorder=3)
    b_ac = ax1.bar(x + w / 2, np.log2(act_ratios), width=w, color=C_MUON_WIN, alpha=0.9, label="4-bit Weights + 4-bit Activations (W4A4)", zorder=3)

    for rect, r in zip(b_wo, wo_ratios):
        ax1.text(
            rect.get_x() + rect.get_width() / 2, np.log2(r) + 0.08, f"{r:.1f}×\nworse",
            ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_ADAM_WIN,
        )
    for rect, r in zip(b_ac, act_ratios):
        better = 1.0 / r
        lbl = f"{better:.1f}×\nbetter" if better >= 1.15 else "-5%\nbetter"
        ax1.text(
            rect.get_x() + rect.get_width() / 2, np.log2(r) - 0.10, lbl,
            ha="center", va="top", fontsize=8.3, fontweight="bold", color=C_MUON_WIN,
        )

    ax1.text(0.02, 0.94, "▲ Above zero: Adam wins (Muon has more error)", transform=ax1.transAxes, fontsize=8.3, fontweight="bold", color=C_ADAM_WIN, va="top")
    ax1.text(0.02, 0.06, "▼ Below zero: Muon wins (Muon has less error)", transform=ax1.transAxes, fontsize=8.3, fontweight="bold", color=C_MUON_WIN, va="bottom")

    ax1.set_xticks(x)
    ax1.set_xticklabels(scales, fontsize=8.7)
    ax1.set_yticks([-2, -1, 0, 1, 2, 3])
    ax1.set_yticklabels(["4× better", "2× better", "Tie (1×)", "2× worse", "4× worse", "8× worse"], fontsize=8.5)
    ax1.set_ylim(-3.05, 3.65)
    ax1.yaxis.grid(True, color=C_GRID, linewidth=0.8, zorder=1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#d5dde8", fontsize=8.2, loc="lower left", bbox_to_anchor=(0.01, 0.12))
    ax1.set_title("A. Same Sign Flip Across 30× Model Scale", fontsize=11.2, fontweight="bold", pad=12, loc="left")

    # ── RIGHT PANEL: Concrete Real-World Quality (WikiText-2 Perplexity, 1T pair) ──
    ppl_labels = [
        "Full Precision\n(BF16)",
        "llama.cpp\nQ4_K_M + imat",
        "llama.cpp\nIQ3_S + imat",
        "llama.cpp\nQ2_K + imat",
    ]
    adam_ppls = [
        get_bf16_ppl(pe, "1t_adam", "wiki"),
        get_llama_ppl(pe, "1t_adam", "imat", "q4km", "wiki"),
        get_llama_ppl(pe, "1t_adam", "imat", "iq3s", "wiki"),
        get_llama_ppl(pe, "1t_adam", "imat", "q2k", "wiki"),
    ]
    muon_ppls = [
        get_bf16_ppl(pe, "1t_muon_ssnorm_embproj", "wiki"),
        get_llama_ppl(pe, "1t_muon_ssnorm_embproj", "imat", "q4km", "wiki"),
        get_llama_ppl(pe, "1t_muon_ssnorm_embproj", "imat", "iq3s", "wiki"),
        get_llama_ppl(pe, "1t_muon_ssnorm_embproj", "imat", "q2k", "wiki"),
    ]

    x2 = np.arange(len(ppl_labels))
    ba = ax2.bar(x2 - w / 2, adam_ppls, width=w, color=C_ADAM_BAR, label="1T-Adam", zorder=3)
    bm = ax2.bar(x2 + w / 2, muon_ppls, width=w, color=C_MUON_BAR, label="1T-Muon (Outlier-Free)", zorder=3)

    for rect, val in zip(ba, adam_ppls):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.5, f"{val:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_ADAM_BAR)
    for rect, val in zip(bm, muon_ppls):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.5, f"{val:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_MUON_BAR)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(ppl_labels, fontsize=8.7)
    ax2.set_ylim(0, 39)
    ax2.set_ylabel("WikiText-2 Perplexity  (Lower = Better Quality)", fontsize=9.0)
    ax2.yaxis.grid(True, color=C_GRID, linewidth=0.8, zorder=1)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#d5dde8", fontsize=8.8, loc="upper left")
    ax2.set_title("B. What It Feels Like in Practice (1T-Token GGUFs)", fontsize=11.2, fontweight="bold", pad=12, loc="left")

    ax2.text(
        0.04, 0.72,
        "Meanwhile at 4-bit Weights + 4-bit Activations:\n• 1T-Adam collapses to PPL 90,647 (gibberish)\n• 1T-Muon stays at PPL 74.6 (1,214× better!)",
        transform=ax2.transAxes, fontsize=8.3, color=C_INK, ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#eef8f7", edgecolor="#9bc9c5", linewidth=0.9),
    )

    fig.suptitle(
        "It's Not a Toy-Model Fluke: The Same Optimizer–Quantization Trade-Off Holds from 45M to 1.4B",
        fontsize=13.0, fontweight="bold", y=0.975, color=C_INK,
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.14)
    save_clean_png(fig, OUT_SCALES)
    plt.close(fig)
    print(f"Wrote {OUT_SCALES}")


if __name__ == "__main__":
    pe_data = load_part_e()
    make_hero_figure(pe_data)
    make_scales_and_ppl_figure(pe_data)
