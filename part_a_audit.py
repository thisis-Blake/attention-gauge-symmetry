"""Part A — Zero-Training Public Checkpoint Audit on EleutherAI/pythia-160m.

Strictly CPU-only: enforces CUDA_VISIBLE_DEVICES="" and device="cpu".
Downloads each revision into a temporary cache directory (/tmp/routh-hf-cache),
measures exact QK (RoPE planes, non-RoPE, full) and VO Noether imbalances +
charge drifts + fixed-probe activation outlier metrics, and clears each
checkpoint's cached weights immediately after measuring.
"""

from __future__ import annotations

import os

# Enforce strict CPU-only execution before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import csv
import gc
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from metrics import (
    compute_activation_metrics,
    compute_layer_symmetry_metrics,
    extract_gpt_neox_attention_weights,
)

MODEL_ID = "EleutherAI/pythia-160m"
REVISIONS = [
    "step0",
    "step1",
    "step16",
    "step64",
    "step256",
    "step512",
    "step1000",
    "step2000",
    "step4000",
    "step8000",
    "step16000",
    "step32000",
    "step64000",
    "step100000",
    "step143000",
]

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
PROBE_CACHE_PATH = DATA_DIR / "probe_batch_32x256.pt"
HF_TMP_CACHE = Path("/tmp/routh-hf-cache")

PROBE_NUM_SEQS = 32
PROBE_SEQ_LEN = 256
PROBE_BATCH_SIZE = 8
EPS = 1e-12


def _parse_step(revision: str) -> int:
    if not revision.startswith("step"):
        raise ValueError(f"Expected revision like 'step1000', got {revision}")
    return int(revision[len("step") :])


def _fallback_public_text() -> str:
    """Deterministic fallback prose if WikiText-2 download is unavailable."""
    paragraphs = [
        (
            "In analytical mechanics, Noether's theorem establishes a direct correspondence "
            "between continuous symmetries of a physical system and conserved quantities. "
            "When a differentiable action is invariant under a continuous Lie group action, "
            "the induced conservation law constrains trajectories throughout phase space."
        ),
        (
            "Transformer neural networks process token sequences through alternating layers "
            "of multi-head self-attention and position-wise feed-forward networks coupled "
            "by residual connections and layer normalization. Within each attention head, "
            "bilinear query-key products and linear value-output compositions admit continuous "
            "reparameterization invariances."
        ),
        (
            "Empirical studies of large language model pretraining have documented the emergence "
            "of systematic outlier features in residual-stream activations. These heavy-tailed "
            "activations complicate low-bit post-training quantization and motivate quantitative "
            "diagnostics across training checkpoints."
        ),
    ]
    return "\n\n".join(paragraphs * 200)


def load_or_create_probe_batch(cache_dir: Path) -> tuple[torch.Tensor, str]:
    """Load fixed 32x256 WikiText-2 validation probe batch (cached locally once)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if PROBE_CACHE_PATH.exists():
        saved = torch.load(PROBE_CACHE_PATH, map_location="cpu", weights_only=True)
        return saved["input_ids"], str(saved.get("source", "cached"))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=str(cache_dir))
    source = "Salesforce/wikitext:wikitext-2-raw-v1:validation"
    text = ""
    try:
        from datasets import load_dataset

        ds = load_dataset(
            "Salesforce/wikitext",
            "wikitext-2-raw-v1",
            split="validation",
            cache_dir=str(cache_dir / "datasets"),
        )
        lines = [row["text"].strip() for row in ds if row["text"] and row["text"].strip()]
        text = "\n\n".join(lines)
    except Exception as exc:
        print(f"[warn] WikiText-2 download failed ({exc}); using deterministic fallback text.")
        source = "deterministic_fallback"
        text = _fallback_public_text()

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    needed = PROBE_NUM_SEQS * PROBE_SEQ_LEN
    if len(token_ids) < needed:
        repeats = (needed // max(len(token_ids), 1)) + 1
        token_ids = (token_ids * repeats)[:needed]
    else:
        token_ids = token_ids[:needed]

    input_ids = torch.tensor(token_ids, dtype=torch.long).view(PROBE_NUM_SEQS, PROBE_SEQ_LEN)
    torch.save({"input_ids": input_ids, "source": source}, PROBE_CACHE_PATH)
    return input_ids, source


def _cleanup_model_cache(cache_dir: Path) -> None:
    """Remove downloaded model weight snapshots from temp cache to keep disk usage minimal."""
    model_cache = cache_dir / f"models--{MODEL_ID.replace('/', '--')}"
    if model_cache.exists():
        shutil.rmtree(model_cache, ignore_errors=True)
    xet_cache = cache_dir / "xet"
    if xet_cache.exists():
        shutil.rmtree(xet_cache, ignore_errors=True)


def run_audit() -> dict[str, Any]:
    # Polite CPU thread count: fast for 160M matmuls without starving host workloads
    n_threads = min(12, os.cpu_count() or 8)
    torch.set_num_threads(n_threads)
    assert not torch.cuda.is_available(), "Safety violation: CUDA must not be visible!"

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    HF_TMP_CACHE.mkdir(parents=True, exist_ok=True)

    print(f"[info] Running Part A CPU-only audit (threads={n_threads}) on {MODEL_ID}")
    input_ids, probe_source = load_or_create_probe_batch(HF_TMP_CACHE)
    print(f"[info] Fixed probe batch ready: shape={tuple(input_ids.shape)}, source={probe_source}")

    # Track initial (step0) and previous-checkpoint charge tensors for exact Noether drift
    # Shapes per layer:
    #   c_p:         (H, n_planes)
    #   C_qk_norope: (H, d_nr, d_nr)
    #   C_qk_full:   (H, d_head, d_head)
    #   C_vo:        (H, d_head, d_head)
    init_charges: list[dict[str, torch.Tensor]] | None = None
    prev_charges: list[dict[str, torch.Tensor]] | None = None
    cum_drift: list[dict[str, float]] | None = None

    checkpoints_data: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    t_start_all = time.time()

    for rev_idx, revision in enumerate(REVISIONS):
        step = _parse_step(revision)
        t0 = time.time()
        print(f"\n[{rev_idx + 1}/{len(REVISIONS)}] Loading {MODEL_ID} @ {revision} ...")

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=revision,
            dtype=torch.float32,
            low_cpu_mem_usage=True,
            cache_dir=str(HF_TMP_CACHE),
        )
        model.to("cpu")
        model.eval()

        num_layers = len(model.gpt_neox.layers)
        if init_charges is None:
            init_charges = []
            prev_charges = []
            cum_drift = [
                {
                    "rope_cum_drift_norm": 0.0,
                    "rope_cum_drift_raw": 0.0,
                    "qk_norope_cum_drift_norm": 0.0,
                    "qk_norope_cum_drift_raw": 0.0,
                    "qk_full_cum_drift_norm": 0.0,
                    "qk_full_cum_drift_raw": 0.0,
                    "vo_cum_drift_norm": 0.0,
                    "vo_cum_drift_raw": 0.0,
                }
                for _ in range(num_layers)
            ]

        # 1. Activation outlier & attention metrics on fixed probe batch
        act_metrics = compute_activation_metrics(
            model, input_ids, batch_size=PROBE_BATCH_SIZE
        )

        # 2. Exact per-layer, per-head Noether symmetry metrics & charge drift
        layer_records: list[dict[str, Any]] = []
        current_charges: list[dict[str, torch.Tensor]] = []

        for l_idx, layer in enumerate(model.gpt_neox.layers):
            weights = extract_gpt_neox_attention_weights(layer.attention, dtype=torch.float64)
            sym = compute_layer_symmetry_metrics(weights, eps=EPS)

            c_p = sym["rope"]["c_p"]  # (H, P)
            q_rope_sq_p = sym["rope"]["q_norm_sq_p"]
            k_rope_sq_p = sym["rope"]["k_norm_sq_p"]
            denom_rope_p = q_rope_sq_p + k_rope_sq_p + EPS

            C_nr = sym["qk_norope"]["C"]  # (H, d_nr, d_nr)
            denom_nr = sym["qk_norope"]["q_norm_sq"] + sym["qk_norope"]["k_norm_sq"] + EPS

            C_full = sym["qk_full"]["C"]  # (H, D, D)
            denom_full = sym["qk_full"]["q_norm_sq"] + sym["qk_full"]["k_norm_sq"] + EPS

            C_vo = sym["vo"]["C"]  # (H, D, D)
            denom_vo = sym["vo"]["v_norm_sq"] + sym["vo"]["o_norm_sq"] + EPS

            charge_dict = {
                "c_p": c_p.clone(),
                "C_nr": C_nr.clone(),
                "C_full": C_full.clone(),
                "C_vo": C_vo.clone(),
            }
            current_charges.append(charge_dict)

            if rev_idx == 0:
                init_charges.append({k: v.clone() for k, v in charge_dict.items()})
                prev_charges.append({k: v.clone() for k, v in charge_dict.items()})

            # Drift relative to step0 (exact Noether conservation violation)
            dc_rope_init = (c_p - init_charges[l_idx]["c_p"]).abs()
            rope_drift_init_raw = float(dc_rope_init.mean().item())
            rope_drift_init_norm = float((dc_rope_init / denom_rope_p).mean().item())

            dC_nr_init = torch.linalg.matrix_norm(C_nr - init_charges[l_idx]["C_nr"], ord="fro")
            qk_nr_drift_init_raw = float(dC_nr_init.mean().item())
            qk_nr_drift_init_norm = float((dC_nr_init / denom_nr).mean().item())

            dC_full_init = torch.linalg.matrix_norm(
                C_full - init_charges[l_idx]["C_full"], ord="fro"
            )
            qk_full_drift_init_raw = float(dC_full_init.mean().item())
            qk_full_drift_init_norm = float((dC_full_init / denom_full).mean().item())

            dC_vo_init = torch.linalg.matrix_norm(C_vo - init_charges[l_idx]["C_vo"], ord="fro")
            vo_drift_init_raw = float(dC_vo_init.mean().item())
            vo_drift_init_norm = float((dC_vo_init / denom_vo).mean().item())

            # Step-to-step cumulative drift
            if rev_idx > 0:
                dc_rope_step = (c_p - prev_charges[l_idx]["c_p"]).abs()
                cum_drift[l_idx]["rope_cum_drift_raw"] += float(dc_rope_step.mean().item())
                cum_drift[l_idx]["rope_cum_drift_norm"] += float(
                    (dc_rope_step / denom_rope_p).mean().item()
                )

                dC_nr_step = torch.linalg.matrix_norm(
                    C_nr - prev_charges[l_idx]["C_nr"], ord="fro"
                )
                cum_drift[l_idx]["qk_norope_cum_drift_raw"] += float(dC_nr_step.mean().item())
                cum_drift[l_idx]["qk_norope_cum_drift_norm"] += float(
                    (dC_nr_step / denom_nr).mean().item()
                )

                dC_full_step = torch.linalg.matrix_norm(
                    C_full - prev_charges[l_idx]["C_full"], ord="fro"
                )
                cum_drift[l_idx]["qk_full_cum_drift_raw"] += float(dC_full_step.mean().item())
                cum_drift[l_idx]["qk_full_cum_drift_norm"] += float(
                    (dC_full_step / denom_full).mean().item()
                )

                dC_vo_step = torch.linalg.matrix_norm(
                    C_vo - prev_charges[l_idx]["C_vo"], ord="fro"
                )
                cum_drift[l_idx]["vo_cum_drift_raw"] += float(dC_vo_step.mean().item())
                cum_drift[l_idx]["vo_cum_drift_norm"] += float(
                    (dC_vo_step / denom_vo).mean().item()
                )

            act_l = act_metrics["per_layer"][l_idx]

            # Per-frequency-plane mean across heads (for high-freq vs low-freq analysis)
            per_plane_norm_imb = sym["rope"]["norm_imbalance_p"].mean(dim=0).tolist()
            per_plane_rho = sym["rope"]["rho_p"].mean(dim=0).tolist()
            per_plane_abs_c = sym["rope"]["c_p"].abs().mean(dim=0).tolist()

            row = {
                "revision": revision,
                "step": step,
                "layer": l_idx,
                "probe_loss": act_metrics["probe_loss"],
                "probe_ppl": act_metrics["probe_ppl"],
                # Instantaneous RoPE plane metrics (mean over heads & planes)
                "rope_mean_norm_imbalance": float(sym["rope"]["mean_norm_imbalance"].mean().item()),
                "rope_l2_norm_imbalance": float(sym["rope"]["l2_norm_imbalance"].mean().item()),
                "rope_mean_abs_c_p": float(sym["rope"]["mean_abs_c_p"].mean().item()),
                "rope_mean_rho_p": float(sym["rope"]["mean_rho_p"].mean().item()),
                "rope_mean_abs_log_rho_p": float(sym["rope"]["mean_abs_log_rho_p"].mean().item()),
                # Full matrix QK metrics (RoPE sub-block, non-RoPE sub-block, full head)
                "qk_rope_matrix_norm_imbalance": float(
                    sym["qk_rope_matrix"]["norm_imbalance"].mean().item()
                ),
                "qk_norope_norm_imbalance": float(
                    sym["qk_norope"]["norm_imbalance"].mean().item()
                ),
                "qk_norope_raw_frob": float(sym["qk_norope"]["raw_frob"].mean().item()),
                "qk_norope_norm_ratio": float(sym["qk_norope"]["qk_norm_ratio"].mean().item()),
                "qk_full_norm_imbalance": float(sym["qk_full"]["norm_imbalance"].mean().item()),
                "qk_full_raw_frob": float(sym["qk_full"]["raw_frob"].mean().item()),
                "qk_full_norm_ratio": float(sym["qk_full"]["qk_norm_ratio"].mean().item()),
                # Full matrix VO metrics
                "vo_norm_imbalance": float(sym["vo"]["norm_imbalance"].mean().item()),
                "vo_raw_frob": float(sym["vo"]["raw_frob"].mean().item()),
                "vo_norm_ratio": float(sym["vo"]["vo_norm_ratio"].mean().item()),
                # Drift from step0 (exact Noether charge deviation)
                "rope_drift_from_init_norm": rope_drift_init_norm,
                "rope_drift_from_init_raw": rope_drift_init_raw,
                "qk_norope_drift_from_init_norm": qk_nr_drift_init_norm,
                "qk_norope_drift_from_init_raw": qk_nr_drift_init_raw,
                "qk_full_drift_from_init_norm": qk_full_drift_init_norm,
                "qk_full_drift_from_init_raw": qk_full_drift_init_raw,
                "vo_drift_from_init_norm": vo_drift_init_norm,
                "vo_drift_from_init_raw": vo_drift_init_raw,
                # Cumulative step-to-step drift
                "rope_cum_drift_norm": cum_drift[l_idx]["rope_cum_drift_norm"],
                "rope_cum_drift_raw": cum_drift[l_idx]["rope_cum_drift_raw"],
                "qk_norope_cum_drift_norm": cum_drift[l_idx]["qk_norope_cum_drift_norm"],
                "qk_norope_cum_drift_raw": cum_drift[l_idx]["qk_norope_cum_drift_raw"],
                "qk_full_cum_drift_norm": cum_drift[l_idx]["qk_full_cum_drift_norm"],
                "qk_full_cum_drift_raw": cum_drift[l_idx]["qk_full_cum_drift_raw"],
                "vo_cum_drift_norm": cum_drift[l_idx]["vo_cum_drift_norm"],
                "vo_cum_drift_raw": cum_drift[l_idx]["vo_cum_drift_raw"],
                # Activation outlier & attention metrics
                "excess_kurtosis": act_l["excess_kurtosis"],
                "outlier_ratio": act_l["outlier_ratio"],
                "residual_rms": act_l["residual_rms"],
                "attn_logit_max": act_l["attn_logit_max"],
                "attn_entropy": act_l["attn_entropy"],
            }
            csv_rows.append(row)

            layer_record = dict(row)
            layer_record["per_plane_norm_imbalance"] = per_plane_norm_imb
            layer_record["per_plane_rho"] = per_plane_rho
            layer_record["per_plane_abs_c_p"] = per_plane_abs_c
            layer_record["per_head"] = {
                "rope_mean_norm_imbalance": sym["rope"]["mean_norm_imbalance"].tolist(),
                "rope_mean_rho_p": sym["rope"]["mean_rho_p"].tolist(),
                "qk_norope_norm_imbalance": sym["qk_norope"]["norm_imbalance"].tolist(),
                "qk_full_norm_imbalance": sym["qk_full"]["norm_imbalance"].tolist(),
                "vo_norm_imbalance": sym["vo"]["norm_imbalance"].tolist(),
                "vo_norm_ratio": sym["vo"]["vo_norm_ratio"].tolist(),
            }
            layer_records.append(layer_record)

        prev_charges = current_charges

        # Model-level summary across layers
        def _mean_key(key: str) -> float:
            return float(np.mean([r[key] for r in layer_records]))

        def _max_key(key: str) -> float:
            return float(np.max([r[key] for r in layer_records]))

        summary = {
            "revision": revision,
            "step": step,
            "probe_loss": act_metrics["probe_loss"],
            "probe_ppl": act_metrics["probe_ppl"],
            "embed_excess_kurtosis": act_metrics["embed_excess_kurtosis"],
            "embed_outlier_ratio": act_metrics["embed_outlier_ratio"],
            "final_ln_excess_kurtosis": act_metrics["final_ln_excess_kurtosis"],
            "final_ln_outlier_ratio": act_metrics["final_ln_outlier_ratio"],
            "mean_rope_norm_imbalance": _mean_key("rope_mean_norm_imbalance"),
            "mean_qk_norope_norm_imbalance": _mean_key("qk_norope_norm_imbalance"),
            "mean_qk_full_norm_imbalance": _mean_key("qk_full_norm_imbalance"),
            "mean_vo_norm_imbalance": _mean_key("vo_norm_imbalance"),
            "mean_rope_drift_from_init_norm": _mean_key("rope_drift_from_init_norm"),
            "mean_qk_norope_drift_from_init_norm": _mean_key("qk_norope_drift_from_init_norm"),
            "mean_qk_full_drift_from_init_norm": _mean_key("qk_full_drift_from_init_norm"),
            "mean_vo_drift_from_init_norm": _mean_key("vo_drift_from_init_norm"),
            "mean_rope_cum_drift_norm": _mean_key("rope_cum_drift_norm"),
            "mean_qk_norope_cum_drift_norm": _mean_key("qk_norope_cum_drift_norm"),
            "mean_qk_full_cum_drift_norm": _mean_key("qk_full_cum_drift_norm"),
            "mean_vo_cum_drift_norm": _mean_key("vo_cum_drift_norm"),
            "mean_excess_kurtosis": _mean_key("excess_kurtosis"),
            "max_excess_kurtosis": _max_key("excess_kurtosis"),
            "mean_outlier_ratio": _mean_key("outlier_ratio"),
            "max_outlier_ratio": _max_key("outlier_ratio"),
            "max_attn_logit": _max_key("attn_logit_max"),
            "mean_attn_entropy": _mean_key("attn_entropy"),
        }

        checkpoints_data.append(
            {
                "summary": summary,
                "layers": layer_records,
            }
        )

        elapsed = time.time() - t0
        print(
            f"  done in {elapsed:.1f}s | loss={summary['probe_loss']:.3f} "
            f"| RoPE={summary['mean_rope_norm_imbalance']:.4f} "
            f"| NoRoPE={summary['mean_qk_norope_norm_imbalance']:.4f} "
            f"| VO={summary['mean_vo_norm_imbalance']:.4f} "
            f"| kurt(mean/max)={summary['mean_excess_kurtosis']:.1f}/{summary['max_excess_kurtosis']:.1f} "
            f"| outRatio(mean/max)={summary['mean_outlier_ratio']:.1f}/{summary['max_outlier_ratio']:.1f}"
        )

        # Free memory & clean checkpoint weights from /tmp cache
        del model
        gc.collect()
        _cleanup_model_cache(HF_TMP_CACHE)

        # Write incremental progress after each checkpoint so partial runs are never lost
        payload = {
            "metadata": {
                "model_id": MODEL_ID,
                "revisions": REVISIONS,
                "probe_source": probe_source,
                "probe_shape": [PROBE_NUM_SEQS, PROBE_SEQ_LEN],
                "device": "cpu",
                "num_layers": num_layers,
                "hidden_size": 768,
                "num_heads": 12,
                "head_dim": 64,
                "rotary_ndims": 16,
                "num_rope_planes": 8,
            },
            "checkpoints": checkpoints_data,
        }
        with open(RESULTS_DIR / "pythia_160m_part_a.json", "w") as f:
            json.dump(payload, f, indent=2)

    # Write flat per-(checkpoint, layer) CSV
    csv_path = RESULTS_DIR / "pythia_160m_part_a.csv"
    if csv_rows:
        fieldnames = list(csv_rows[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)

    # Final cleanup of temp HF cache
    if HF_TMP_CACHE.exists():
        shutil.rmtree(HF_TMP_CACHE, ignore_errors=True)

    total_elapsed = time.time() - t_start_all
    print(f"\n[done] Audited all {len(REVISIONS)} checkpoints in {total_elapsed:.1f}s.")
    print(f"  JSON: {RESULTS_DIR / 'pythia_160m_part_a.json'}")
    print(f"  CSV : {csv_path}")
    return payload


if __name__ == "__main__":
    run_audit()
