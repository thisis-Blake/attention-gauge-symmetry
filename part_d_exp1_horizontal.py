"""Part D — Experiment 1: Exact Horizontal / Compact-Vertical O(d) / Non-Compact-Vertical Sym+(d)
Tangent-Space Decomposition & Causal 'Horizontal AdamW' Suite.

Strict GPU isolation: refuses to run on CUDA unless pinned to a single explicit GPU UUID
via CUDA_VISIBLE_DEVICES (and optionally ROUTH_GPU / ROUTH_GPU_DENY).

Outputs:
  - results/part_d_exp1_horizontal.json
  - results/part_d_exp1_horizontal.csv
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gauge_projection import (
    HorizontalAdamW,
    decompose_qk_vo_batched,
    decompose_swiglu_step,
    extract_model_swiglu_tensors,
)
from metrics import (
    compute_imbalance_drift,
    compute_qk_imbalance_device,
    compute_routh_angular_momentum,
    compute_vo_imbalance_device,
    compute_vo_routh_angular_momentum,
    extract_model_qkvo_tensors,
)
from model import ExactSymmetryGPT, GPTConfig
from part_b_train import (
    DATA_DIR,
    RESULTS_DIR,
    TRAIN_BIN,
    VAL_PROBE_PT,
    DeterministicTokenStream,
    MuonWithAuxAdamW,
    _set_fast_bf16_mode,
    _set_strict_fp32_mode,
)

ALLOWED_GPU_UUID = os.environ.get(
    "ROUTH_GPU", os.environ.get("CUDA_VISIBLE_DEVICES", "")
).strip()
DENIED_GPU_UUIDS = tuple(
    u.strip() for u in os.environ.get("ROUTH_GPU_DENY", "").split(",") if u.strip()
)

EXP1_JSON = RESULTS_DIR / "part_d_exp1_horizontal.json"
EXP1_CSV = RESULTS_DIR / "part_d_exp1_horizontal.csv"


def verify_3090a_pinning(device: torch.device) -> dict[str, Any]:
    """Strictly verify exclusive single-GPU UUID pinning before any CUDA work."""
    if device.type != "cuda":
        return {"device": "cpu"}
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    target = os.environ.get("ROUTH_GPU", vis).strip()
    denied = tuple(
        u.strip() for u in os.environ.get("ROUTH_GPU_DENY", "").split(",") if u.strip()
    )
    if (
        not vis.startswith("GPU-")
        or "," in vis
        or vis != target
        or any(d in vis for d in denied)
    ):
        raise RuntimeError(
            f"GPU isolation violation: CUDA_VISIBLE_DEVICES={vis!r} must be pinned "
            f"to a single allowed GPU-... UUID (ROUTH_GPU={target!r})."
        )
    n_vis = torch.cuda.device_count()
    name = torch.cuda.get_device_name(0)
    if n_vis != 1:
        raise RuntimeError(f"Expected 1 visible GPU, got count={n_vis}, name={name!r}")
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(
        f"[gpu] Verified exclusive single-GPU pinning: {name} | free={free_b/1e9:.2f} GB / {total_b/1e9:.2f} GB",
        flush=True,
    )
    return {
        "device_label": name,
        "total_gb": round(total_b / 1e9, 2),
        "initial_free_gb": round(free_b / 1e9, 2),
    }


def query_3090a_telemetry() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"device": "cpu"}
    info: dict[str, Any] = {
        "device_label": torch.cuda.get_device_name(0),
        "allocated_gb": round(torch.cuda.memory_allocated(0) / 1e9, 3),
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated(0) / 1e9, 3),
    }
    gpu_uuid = os.environ.get("ROUTH_GPU", os.environ.get("CUDA_VISIBLE_DEVICES", "")).strip()
    if not gpu_uuid.startswith("GPU-"):
        return info
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                gpu_uuid,
                "--query-gpu=temperature.gpu,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        parts = [p.strip() for p in out.strip().splitlines()[0].split(",")]
        if len(parts) == 3:
            info["temp_c"] = int(parts[0])
            info["smi_used_mib"] = int(parts[1])
            info["smi_free_mib"] = int(parts[2])
    except Exception:
        pass
    return info


@torch.no_grad()
def _gpu_fp64_kurtosis_and_ratio(x: torch.Tensor, eps: float = 1e-12) -> tuple[float, float, float]:
    """Exact float64 excess kurtosis, max/median outlier ratio, and RMS directly on device."""
    flat = x.detach().to(dtype=torch.float64).reshape(-1)
    if flat.numel() == 0:
        return 0.0, 0.0, 0.0
    mean = flat.mean()
    centered = flat - mean
    var = centered.pow(2).mean()
    rms = float(torch.sqrt(flat.pow(2).mean()).item())
    if var.item() <= eps:
        kurt = 0.0
    else:
        m4 = centered.pow(4).mean()
        kurt = float((m4 / (var.pow(2) + eps) - 3.0).item())
    abs_flat = flat.abs()
    max_val = abs_flat.max()
    med_val = abs_flat.median()
    ratio = float((max_val / (med_val + eps)).item())
    return kurt, ratio, rms


@torch.no_grad()
def compute_fast_gpt_activation_metrics(
    model: ExactSymmetryGPT,
    val_input_ids: torch.Tensor,
    val_targets: torch.Tensor,
    batch_size: int = 32,
    use_bf16: bool = False,
) -> dict[str, Any]:
    """Exact float64 validation loss and per-layer excess kurtosis / outlier ratio on device
    (both full sequence and excluding position 0). Matches CPU metrics.py to < 1e-12.
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    n_total = val_input_ids.shape[0]
    n_layer = len(model.blocks)

    layer_residuals: list[list[torch.Tensor]] = [[] for _ in range(n_layer)]
    embed_residuals: list[torch.Tensor] = []
    final_ln_residuals: list[torch.Tensor] = []

    total_nll = 0.0
    total_tokens = 0

    try:
        autocast_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if (use_bf16 and device.type == "cuda")
            else torch.amp.autocast(device_type=device.type, enabled=False)
        )
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            xb = val_input_ids[start:end].to(device=device, dtype=torch.long)
            yb = val_targets[start:end].to(device=device, dtype=torch.long)
            with autocast_ctx:
                logits, _loss, res = model(xb, targets=None, return_residuals=True)
            loss_sum = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                yb.reshape(-1),
                reduction="sum",
            )
            total_nll += float(loss_sum.item())
            total_tokens += int(yb.numel())

            embed_residuals.append(res["embed"].to(dtype=torch.float32))
            final_ln_residuals.append(res["final_ln"].to(dtype=torch.float32))
            for idx in range(n_layer):
                layer_residuals[idx].append(res["layers"][idx].to(dtype=torch.float32))
    finally:
        model.train(was_training)

    embed_cat = torch.cat(embed_residuals, dim=0)
    final_ln_cat = torch.cat(final_ln_residuals, dim=0)

    emb_k, emb_r, emb_rms = _gpu_fp64_kurtosis_and_ratio(embed_cat)
    fln_k, fln_r, fln_rms = _gpu_fp64_kurtosis_and_ratio(final_ln_cat)
    fln_k_nopos0, _, _ = _gpu_fp64_kurtosis_and_ratio(final_ln_cat[:, 1:, :])

    per_layer = []
    kurts, ratios, kurts_nopos0 = [], [], []
    for idx in range(n_layer):
        res_cat = torch.cat(layer_residuals[idx], dim=0)
        k, r, rms = _gpu_fp64_kurtosis_and_ratio(res_cat)
        k_np0, _, _ = _gpu_fp64_kurtosis_and_ratio(res_cat[:, 1:, :])
        kurts.append(k)
        ratios.append(r)
        kurts_nopos0.append(k_np0)
        per_layer.append(
            {
                "layer": idx,
                "excess_kurtosis": k,
                "excess_kurtosis_nopos0": k_np0,
                "outlier_ratio": r,
                "residual_rms": rms,
            }
        )

    val_loss = total_nll / max(total_tokens, 1)
    return {
        "val_loss": val_loss,
        "val_ppl": float(np.exp(min(val_loss, 50.0))),
        "mean_excess_kurtosis": float(np.mean(kurts)),
        "max_excess_kurtosis": float(np.max(kurts)),
        "mean_excess_kurtosis_nopos0": float(np.mean(kurts_nopos0)),
        "max_excess_kurtosis_nopos0": float(np.max(kurts_nopos0)),
        "mean_outlier_ratio": float(np.mean(ratios)),
        "max_outlier_ratio": float(np.max(ratios)),
        "embed_excess_kurtosis": emb_k,
        "embed_rms": emb_rms,
        "final_ln_excess_kurtosis": fln_k,
        "final_ln_excess_kurtosis_nopos0": fln_k_nopos0,
        "final_ln_outlier_ratio": fln_r,
        "final_ln_rms": fln_rms,
        "per_layer": per_layer,
    }


def _should_log_step(step: int, total_steps: int) -> bool:
    if step in (0, 1, total_steps):
        return True
    if step <= 300:
        return step % 50 == 0
    if step <= 1500:
        return step % 100 == 0
    return step % 200 == 0


def _build_exp1_optimizer(
    spec: dict[str, Any],
    model: ExactSymmetryGPT,
) -> Any:
    opt_kind = spec["optimizer"]
    lr = float(spec["lr"])
    wd = float(spec["weight_decay"])
    if opt_kind == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=0.9,
            dampening=0.0,
            weight_decay=wd,
        )
    if opt_kind == "adamw":
        return HorizontalAdamW(
            model=model,
            lr=lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=wd,
            mode=spec.get("proj_mode", "none"),
            retract_every=int(spec.get("retract_every", 10)),
        )
    if opt_kind == "muon":
        muon_params, adamw_params = model.get_muon_and_adamw_param_groups()
        return MuonWithAuxAdamW(
            muon_params=muon_params,
            adamw_params=adamw_params,
            lr=lr,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            weight_decay=wd,
            adamw_lr=0.1 * lr,
            adamw_betas=(0.9, 0.95),
            adamw_weight_decay=wd,
        )
    raise ValueError(f"Unknown optimizer kind: {opt_kind}")


def run_exp1_trajectory(
    spec: dict[str, Any],
    config: GPTConfig,
    init_state_dict: dict[str, torch.Tensor],
    stream: DeterministicTokenStream,
    val_input_ids: torch.Tensor,
    val_targets: torch.Tensor,
    device: torch.device,
    total_steps: int = 6000,
    grad_clip: float = 1.0,
    micro_batch_size: int = 16,
) -> dict[str, Any]:
    """Run one Experiment 1 trajectory with exact per-step 3-way tangent decomposition."""
    use_bf16 = bool(spec.get("use_bf16", True)) and device.type == "cuda"
    if use_bf16:
        _set_fast_bf16_mode()
    else:
        _set_strict_fp32_mode()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(0)

    t_start = time.time()
    cfg = copy.deepcopy(config)
    cfg.exact_math_attn = not use_bf16
    model = ExactSymmetryGPT(cfg).to(device=device, dtype=torch.float32)
    model.load_state_dict(copy.deepcopy(init_state_dict))
    model.train()

    opt = _build_exp1_optimizer(spec, model)
    forward_model: nn.Module = torch.compile(model) if (use_bf16 and spec.get("compile", True)) else model

    Q_prev, K_prev, V_prev, O_prev = extract_model_qkvo_tensors(model, dtype=torch.float64)
    qk_prev = compute_qk_imbalance_device(Q_prev, K_prev)
    vo_prev = compute_vo_imbalance_device(V_prev, O_prev)
    C_qk_prev = qk_prev["C"]
    C_vo_prev = vo_prev["C"]

    swiglu_prev = extract_model_swiglu_tensors(model, dtype=torch.float64)
    has_swiglu = swiglu_prev is not None

    # Accumulators
    cum: dict[str, float] = {
        "qk_norm_total": 0.0,
        "qk_norm_H": 0.0,
        "qk_norm_compact": 0.0,
        "qk_norm_nc": 0.0,
        "qk_func_change": 0.0,
        "qk_dPhi_nc": 0.0,
        "qk_S": 0.0,
        "qk_dC": 0.0,
        "vo_norm_total": 0.0,
        "vo_norm_H": 0.0,
        "vo_norm_compact": 0.0,
        "vo_norm_nc": 0.0,
        "vo_func_change": 0.0,
        "vo_dPhi_nc": 0.0,
        "vo_S": 0.0,
        "vo_dC": 0.0,
        "mlp_norm_H": 0.0,
        "mlp_norm_nc": 0.0,
        "mlp_dPhi_nc": 0.0,
    }
    win_keys = [
        "loss",
        "qk_norm_total",
        "qk_norm_H",
        "qk_norm_compact",
        "qk_norm_nc",
        "qk_frac_H",
        "qk_frac_compact",
        "qk_frac_nc",
        "qk_nc_radial_cos",
        "qk_dPhi_nc",
        "qk_func_change",
        "qk_S",
        "qk_dC",
        "vo_norm_total",
        "vo_norm_H",
        "vo_norm_compact",
        "vo_norm_nc",
        "vo_frac_H",
        "vo_frac_compact",
        "vo_frac_nc",
        "vo_nc_radial_cos",
        "vo_dPhi_nc",
        "vo_func_change",
        "vo_S",
        "vo_dC",
        "mlp_norm_H",
        "mlp_norm_nc",
        "mlp_frac_nc",
        "mlp_nc_radial_cos",
    ]
    win_sums = {k: 0.0 for k in win_keys}
    win_n = 0

    all_sums = {k: 0.0 for k in win_keys if k != "loss"}
    records: list[dict[str, Any]] = []

    def _make_record(
        step: int,
        qk_imb: dict[str, torch.Tensor],
        vo_imb: dict[str, torch.Tensor],
        mlp_c_norm: float | None,
        wn: int,
    ) -> dict[str, Any]:
        act = compute_fast_gpt_activation_metrics(
            model,
            val_input_ids,
            val_targets,
            batch_size=8,
            use_bf16=use_bf16,
        )
        denom = max(wn, 1)
        rec: dict[str, Any] = {
            "step": step,
            "tokens_seen": step * stream.batch_size * stream.seq_len,
            "train_loss": (win_sums["loss"] / denom) if wn > 0 else float("nan"),
            "val_loss": act["val_loss"],
            "val_ppl": act["val_ppl"],
            "C_qk_raw_frob": float(qk_imb["raw_frob"].mean().item()),
            "C_qk_norm": float(qk_imb["norm_imbalance"].mean().item()),
            "qk_norm_ratio": float(qk_imb["qk_norm_ratio"].mean().item()),
            "C_vo_raw_frob": float(vo_imb["raw_frob"].mean().item()),
            "C_vo_norm": float(vo_imb["norm_imbalance"].mean().item()),
            "vo_norm_ratio": float(vo_imb["vo_norm_ratio"].mean().item()),
            "mlp_c_norm": mlp_c_norm,
            "mean_excess_kurtosis": act["mean_excess_kurtosis"],
            "max_excess_kurtosis": act["max_excess_kurtosis"],
            "mean_excess_kurtosis_nopos0": act["mean_excess_kurtosis_nopos0"],
            "max_excess_kurtosis_nopos0": act["max_excess_kurtosis_nopos0"],
            "mean_outlier_ratio": act["mean_outlier_ratio"],
            "max_outlier_ratio": act["max_outlier_ratio"],
            "embed_excess_kurtosis": act["embed_excess_kurtosis"],
            "final_ln_excess_kurtosis": act["final_ln_excess_kurtosis"],
            "final_ln_excess_kurtosis_nopos0": act["final_ln_excess_kurtosis_nopos0"],
            "layer_excess_kurtosis": [l["excess_kurtosis"] for l in act["per_layer"]],
            "layer_excess_kurtosis_nopos0": [l["excess_kurtosis_nopos0"] for l in act["per_layer"]],
            "layer_outlier_ratio": [l["outlier_ratio"] for l in act["per_layer"]],
            "elapsed_sec": round(time.time() - t_start, 2),
        }
        for k in win_keys:
            if k == "loss":
                continue
            rec[f"win_{k}"] = (win_sums[k] / denom) if wn > 0 else 0.0
        for k, v in cum.items():
            rec[f"cum_{k}"] = v
        return rec

    # Compute initial SwiGLU imbalance if applicable
    mlp_c_init = None
    if has_swiglu and swiglu_prev is not None:
        U0, D0 = swiglu_prev
        u_sq = U0.pow(2).sum(dim=-1)
        d_sq = D0.transpose(-1, -2).pow(2).sum(dim=-1)
        mlp_c_init = float((torch.linalg.vector_norm(u_sq - d_sq, dim=-1) / ((u_sq + d_sq).sum(dim=-1) + 1e-12)).mean().item())

    records.append(_make_record(0, qk_prev, vo_prev, mlp_c_init, 0))

    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else torch.amp.autocast(device_type=device.type, enabled=False)
    )

    diverged = False
    completed_steps = 0

    if stream.batch_size % micro_batch_size != 0:
        raise ValueError(f"batch_size ({stream.batch_size}) must be divisible by micro_batch_size ({micro_batch_size})")
    accum_steps = stream.batch_size // micro_batch_size

    for step in range(1, total_steps + 1):
        xb_full, yb_full = stream.get_batch(step - 1, device)
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for mb in range(accum_steps):
            s0 = mb * micro_batch_size
            s1 = s0 + micro_batch_size
            with autocast_ctx:
                _, mb_loss = forward_model(xb_full[s0:s1], targets=yb_full[s0:s1])
            assert mb_loss is not None
            scaled_loss = mb_loss / accum_steps
            lv = float(mb_loss.item())
            if not math.isfinite(lv):
                loss_val = float("nan")
                break
            loss_val += lv / accum_steps
            scaled_loss.backward()
        if not math.isfinite(loss_val):
            print(f"[warn] {spec['run_id']} diverged at step {step}", flush=True)
            diverged = True
            break

        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt_diag = opt.step()
        if not isinstance(opt_diag, dict):
            opt_diag = {}

        # Exact float64 tangent-space decomposition of the ACTUAL applied step (theta_t - theta_{t-1})
        Q_curr, K_curr, V_curr, O_curr = extract_model_qkvo_tensors(model, dtype=torch.float64)
        dQ, dK, dV, dO = Q_curr - Q_prev, K_curr - K_prev, V_curr - V_prev, O_curr - O_prev

        is_log = _should_log_step(step, total_steps)
        if ("applied_qk_dec" in opt_diag) and (not is_log):
            # Reuse exact post-projection decomposition from HorizontalAdamW on non-log steps
            # (on every log step we independently re-decompose actual fp32 weight diffs as audit!)
            qk_dec = opt_diag["applied_qk_dec"]
            vo_dec = opt_diag["applied_vo_dec"]
        else:
            qk_dec, vo_dec = decompose_qk_vo_batched(Q_prev, K_prev, V_prev, O_prev, dQ, dK, dV, dO)

        qk_curr = compute_qk_imbalance_device(Q_curr, K_curr)
        vo_curr = compute_vo_imbalance_device(V_curr, O_curr)

        dC_qk = float(compute_imbalance_drift(C_qk_prev, qk_curr["C"]).mean().item())
        dC_vo = float(compute_imbalance_drift(C_vo_prev, vo_curr["C"]).mean().item())
        S_qk = float(compute_routh_angular_momentum(Q_prev, K_prev, Q_curr, K_curr)["frob"].mean().item())
        S_vo = float(compute_vo_routh_angular_momentum(V_prev, O_prev, V_curr, O_curr)["frob"].mean().item())

        # Fractional squared-norm energy shares (sum to 1.0 identically)
        qk_tot_sq = qk_dec["norm_total"].pow(2).clamp_min(1e-30)
        vo_tot_sq = vo_dec["norm_total"].pow(2).clamp_min(1e-30)

        step_vals = {
            "loss": loss_val,
            "qk_norm_total": float(qk_dec["norm_total"].mean().item()),
            "qk_norm_H": float(qk_dec["norm_H"].mean().item()),
            "qk_norm_compact": float(qk_dec["norm_compact"].mean().item()),
            "qk_norm_nc": float(qk_dec["norm_nc"].mean().item()),
            "qk_frac_H": float((qk_dec["norm_H"].pow(2) / qk_tot_sq).mean().item()),
            "qk_frac_compact": float((qk_dec["norm_compact"].pow(2) / qk_tot_sq).mean().item()),
            "qk_frac_nc": float((qk_dec["norm_nc"].pow(2) / qk_tot_sq).mean().item()),
            "qk_nc_radial_cos": float(qk_dec["nc_radial_cos"].mean().item()),
            "qk_dPhi_nc": float(qk_dec["dPhi_nc"].mean().item()),
            "qk_func_change": float(qk_dec["func_finite"].mean().item()),
            "qk_S": S_qk,
            "qk_dC": dC_qk,
            "vo_norm_total": float(vo_dec["norm_total"].mean().item()),
            "vo_norm_H": float(vo_dec["norm_H"].mean().item()),
            "vo_norm_compact": float(vo_dec["norm_compact"].mean().item()),
            "vo_norm_nc": float(vo_dec["norm_nc"].mean().item()),
            "vo_frac_H": float((vo_dec["norm_H"].pow(2) / vo_tot_sq).mean().item()),
            "vo_frac_compact": float((vo_dec["norm_compact"].pow(2) / vo_tot_sq).mean().item()),
            "vo_frac_nc": float((vo_dec["norm_nc"].pow(2) / vo_tot_sq).mean().item()),
            "vo_nc_radial_cos": float(vo_dec["nc_radial_cos"].mean().item()),
            "vo_dPhi_nc": float(vo_dec["dPhi_nc"].mean().item()),
            "vo_func_change": float(vo_dec["func_finite"].mean().item()),
            "vo_S": S_vo,
            "vo_dC": dC_vo,
            "mlp_norm_H": 0.0,
            "mlp_norm_nc": 0.0,
            "mlp_frac_nc": 0.0,
            "mlp_nc_radial_cos": 0.0,
        }

        mlp_c_curr: float | None = None
        if has_swiglu and swiglu_prev is not None:
            swiglu_curr = extract_model_swiglu_tensors(model, dtype=torch.float64)
            assert swiglu_curr is not None
            mlp_dec = decompose_swiglu_step(
                swiglu_prev[0],
                swiglu_prev[1],
                swiglu_curr[0] - swiglu_prev[0],
                swiglu_curr[1] - swiglu_prev[1],
            )
            mlp_tot_sq = mlp_dec["norm_total"].pow(2).clamp_min(1e-30)
            step_vals["mlp_norm_H"] = float(mlp_dec["norm_H"].mean().item())
            step_vals["mlp_norm_nc"] = float(mlp_dec["norm_nc"].mean().item())
            step_vals["mlp_frac_nc"] = float((mlp_dec["norm_nc"].pow(2) / mlp_tot_sq).mean().item())
            step_vals["mlp_nc_radial_cos"] = float(mlp_dec["nc_radial_cos"].mean().item())
            cum["mlp_norm_H"] += step_vals["mlp_norm_H"]
            cum["mlp_norm_nc"] += step_vals["mlp_norm_nc"]
            cum["mlp_dPhi_nc"] += float(mlp_dec["dPhi_nc"].mean().item())
            mlp_c_curr = float(mlp_dec["c_mlp_norm"].mean().item())
            swiglu_prev = swiglu_curr

        for k in ("qk_norm_total", "qk_norm_H", "qk_norm_compact", "qk_norm_nc", "qk_func_change", "qk_dPhi_nc", "qk_S", "qk_dC",
                  "vo_norm_total", "vo_norm_H", "vo_norm_compact", "vo_norm_nc", "vo_func_change", "vo_dPhi_nc", "vo_S", "vo_dC"):
            cum[k] += step_vals[k]

        for k in win_keys:
            win_sums[k] += step_vals[k]
            if k != "loss":
                all_sums[k] += step_vals[k]
        win_n += 1
        completed_steps = step

        if is_log:
            rec = _make_record(step, qk_curr, vo_curr, mlp_c_curr, win_n)
            records.append(rec)
            if step in (1, 500, 1500, 3000, total_steps):
                tel = query_3090a_telemetry()
                temp_s = f" | {tel['temp_c']}C" if "temp_c" in tel else ""
                print(
                    f"[{spec['run_id']:30s}] step {step:4d}/{total_steps} | "
                    f"val={rec['val_loss']:.3f} | "
                    f"frac(H/c/nc)={rec['win_qk_frac_H']:.3f}/{rec['win_qk_frac_compact']:.3f}/{rec['win_qk_frac_nc']:.3f} | "
                    f"cos_nc={rec['win_qk_nc_radial_cos']:+.3f} | "
                    f"C_qk={rec['C_qk_norm']:.4f} | "
                    f"kurt={rec['mean_excess_kurtosis']:.2f}/{rec['max_excess_kurtosis']:.2f} | "
                    f"{rec['elapsed_sec']:.1f}s{temp_s}",
                    flush=True,
                )
                if tel.get("temp_c", 0) >= 78:
                    print(f"[thermal] 3090_A temp {tel['temp_c']}C >= 78C; pausing 15s...", flush=True)
                    time.sleep(15)
            if step > 1:
                for k in win_keys:
                    win_sums[k] = 0.0
                win_n = 0

        Q_prev, K_prev, V_prev, O_prev = Q_curr, K_curr, V_curr, O_curr
        C_qk_prev, C_vo_prev = qk_curr["C"], vo_curr["C"]

    elapsed = round(time.time() - t_start, 2)
    tel_end = query_3090a_telemetry()
    if device.type == "cuda":
        del model, opt, Q_prev, K_prev, V_prev, O_prev, C_qk_prev, C_vo_prev
        torch.cuda.empty_cache()

    final_rec = records[-1]
    best_val_loss = min(r["val_loss"] for r in records)
    mean_over_all = {k: all_sums[k] / max(completed_steps, 1) for k in all_sums}

    return {
        "run_id": spec["run_id"],
        "group": spec["group"],
        "mlp_type": cfg.mlp_type,
        "optimizer": spec["optimizer"],
        "proj_mode": spec.get("proj_mode", "none"),
        "lr": float(spec["lr"]),
        "weight_decay": float(spec["weight_decay"]),
        "precision": "bf16" if use_bf16 else "fp32",
        "total_steps": total_steps,
        "completed_steps": completed_steps,
        "diverged": diverged,
        "elapsed_sec": elapsed,
        "telemetry": tel_end,
        "summary": {
            "final_val_loss": final_rec["val_loss"],
            "best_val_loss": best_val_loss,
            "final_C_qk_norm": final_rec["C_qk_norm"],
            "final_C_vo_norm": final_rec["C_vo_norm"],
            "final_mlp_c_norm": final_rec["mlp_c_norm"],
            "final_mean_excess_kurtosis": final_rec["mean_excess_kurtosis"],
            "final_max_excess_kurtosis": final_rec["max_excess_kurtosis"],
            "final_mean_excess_kurtosis_nopos0": final_rec["mean_excess_kurtosis_nopos0"],
            "final_final_ln_excess_kurtosis": final_rec["final_ln_excess_kurtosis"],
            "final_layer_excess_kurtosis": final_rec["layer_excess_kurtosis"],
            "mean_qk_norm_H": mean_over_all["qk_norm_H"],
            "mean_qk_norm_compact": mean_over_all["qk_norm_compact"],
            "mean_qk_norm_nc": mean_over_all["qk_norm_nc"],
            "mean_qk_frac_H": mean_over_all["qk_frac_H"],
            "mean_qk_frac_compact": mean_over_all["qk_frac_compact"],
            "mean_qk_frac_nc": mean_over_all["qk_frac_nc"],
            "mean_qk_nc_radial_cos": mean_over_all["qk_nc_radial_cos"],
            "mean_vo_frac_H": mean_over_all["vo_frac_H"],
            "mean_vo_frac_compact": mean_over_all["vo_frac_compact"],
            "mean_vo_frac_nc": mean_over_all["vo_frac_nc"],
            "mean_vo_nc_radial_cos": mean_over_all["vo_nc_radial_cos"],
            "mean_mlp_frac_nc": mean_over_all["mlp_frac_nc"],
            "mean_mlp_nc_radial_cos": mean_over_all["mlp_nc_radial_cos"],
            "cum_qk_norm_H": cum["qk_norm_H"],
            "cum_qk_norm_compact": cum["qk_norm_compact"],
            "cum_qk_norm_nc": cum["qk_norm_nc"],
            "cum_qk_func_change": cum["qk_func_change"],
            "cum_qk_dPhi_nc": cum["qk_dPhi_nc"],
            "cum_qk_S": cum["qk_S"],
            "cum_vo_norm_H": cum["vo_norm_H"],
            "cum_vo_norm_compact": cum["vo_norm_compact"],
            "cum_vo_norm_nc": cum["vo_norm_nc"],
            "cum_vo_func_change": cum["vo_func_change"],
            "cum_vo_dPhi_nc": cum["vo_dPhi_nc"],
            "cum_mlp_norm_nc": cum["mlp_norm_nc"],
        },
        "history": records,
    }


def interpolate_at_val_loss(history: list[dict[str, Any]], target_loss: float) -> dict[str, Any] | None:
    """Linearly interpolate metrics at the first crossing of val_loss <= target_loss."""
    for i in range(1, len(history)):
        h0, h1 = history[i - 1], history[i]
        v0, v1 = h0["val_loss"], h1["val_loss"]
        if v0 >= target_loss >= v1 and v0 > v1:
            t = (v0 - target_loss) / (v0 - v1)
            out: dict[str, Any] = {"target_val_loss": target_loss}
            for k in (
                "step",
                "C_qk_norm",
                "C_vo_norm",
                "mean_excess_kurtosis",
                "max_excess_kurtosis",
                "mean_excess_kurtosis_nopos0",
                "final_ln_excess_kurtosis",
                "mean_outlier_ratio",
                "cum_qk_norm_H",
                "cum_qk_norm_compact",
                "cum_qk_norm_nc",
                "cum_qk_func_change",
                "cum_qk_dPhi_nc",
                "cum_qk_S",
                "cum_vo_norm_H",
                "cum_vo_norm_compact",
                "cum_vo_norm_nc",
                "cum_mlp_norm_nc",
            ):
                if h0.get(k) is not None and h1.get(k) is not None:
                    out[k] = float(h0[k] + t * (h1[k] - h0[k]))
            if h0.get("mlp_c_norm") is not None and h1.get("mlp_c_norm") is not None:
                out["mlp_c_norm"] = float(h0["mlp_c_norm"] + t * (h1["mlp_c_norm"] - h0["mlp_c_norm"]))
            return out
    return None


def write_exp1_outputs(payload: dict[str, Any], json_path: Path, csv_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    # Recompute matched-loss summary table before writing
    matched: dict[str, dict[str, Any]] = {"6.30": {}, "5.20": {}}
    for r in payload.get("runs", []):
        for thr_s, thr_f in (("6.30", 6.30), ("5.20", 5.20)):
            m = interpolate_at_val_loss(r["history"], thr_f)
            if m is not None:
                matched[thr_s][r["run_id"]] = m
    payload["matched_loss"] = matched

    tmp = json_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(json_path)

    csv_fields = [
        "run_id",
        "group",
        "mlp_type",
        "optimizer",
        "proj_mode",
        "lr",
        "step",
        "tokens_seen",
        "train_loss",
        "val_loss",
        "C_qk_norm",
        "C_vo_norm",
        "mlp_c_norm",
        "win_qk_norm_H",
        "win_qk_norm_compact",
        "win_qk_norm_nc",
        "win_qk_frac_H",
        "win_qk_frac_compact",
        "win_qk_frac_nc",
        "win_qk_nc_radial_cos",
        "win_qk_func_change",
        "win_vo_frac_H",
        "win_vo_frac_compact",
        "win_vo_frac_nc",
        "win_vo_nc_radial_cos",
        "win_mlp_frac_nc",
        "cum_qk_norm_H",
        "cum_qk_norm_compact",
        "cum_qk_norm_nc",
        "cum_qk_func_change",
        "cum_qk_S",
        "mean_excess_kurtosis",
        "max_excess_kurtosis",
        "mean_excess_kurtosis_nopos0",
        "final_ln_excess_kurtosis",
        "mean_outlier_ratio",
        "elapsed_sec",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in payload.get("runs", []):
            for row in r["history"]:
                flat = {
                    "run_id": r["run_id"],
                    "group": r["group"],
                    "mlp_type": r["mlp_type"],
                    "optimizer": r["optimizer"],
                    "proj_mode": r["proj_mode"],
                    "lr": r["lr"],
                }
                for k in csv_fields[6:]:
                    val = row.get(k, "")
                    flat[k] = "" if val is None else val
                w.writerow(flat)


def default_run_specs() -> list[dict[str, Any]]:
    return [
        # --- Observational suite on exact Part B 44.75M GELU ExactSymmetryGPT ---
        {"run_id": "obs_gelu_sgd_lr1e-02", "group": "obs_gelu", "mlp_type": "gelu", "optimizer": "sgd", "lr": 1e-2, "weight_decay": 0.0, "use_bf16": False},
        {"run_id": "obs_gelu_adamw_lr3e-04", "group": "obs_gelu", "mlp_type": "gelu", "optimizer": "adamw", "proj_mode": "none", "lr": 3e-4, "weight_decay": 0.01, "use_bf16": True},
        {"run_id": "obs_gelu_adamw_lr1e-03", "group": "obs_gelu", "mlp_type": "gelu", "optimizer": "adamw", "proj_mode": "none", "lr": 1e-3, "weight_decay": 0.01, "use_bf16": True},
        {"run_id": "obs_gelu_muon_lr3e-03", "group": "obs_gelu", "mlp_type": "gelu", "optimizer": "muon", "lr": 3e-3, "weight_decay": 0.01, "use_bf16": True},
        {"run_id": "obs_gelu_muon_lr1e-02", "group": "obs_gelu", "mlp_type": "gelu", "optimizer": "muon", "lr": 1e-2, "weight_decay": 0.01, "use_bf16": True},
        # Direct GELU causal controls (Arm A on exact Part B model)
        {"run_id": "causal_gelu_adamw_horiz_attn_lr3e-04", "group": "causal_gelu", "mlp_type": "gelu", "optimizer": "adamw", "proj_mode": "horiz_attn", "lr": 3e-4, "weight_decay": 0.01, "use_bf16": True},
        {"run_id": "causal_gelu_adamw_horiz_attn_lr1e-03", "group": "causal_gelu", "mlp_type": "gelu", "optimizer": "adamw", "proj_mode": "horiz_attn", "lr": 1e-3, "weight_decay": 0.01, "use_bf16": True},
        # --- Causal 2x2 Horizontal AdamW suite on parameter-matched 44.78M SwiGLU ExactSymmetryGPT ---
        {"run_id": "swiglu_muon_lr3e-03", "group": "causal_swiglu", "mlp_type": "swiglu", "optimizer": "muon", "lr": 3e-3, "weight_decay": 0.01, "use_bf16": True},
        {"run_id": "swiglu_adamw_base_lr3e-04", "group": "causal_swiglu", "mlp_type": "swiglu", "optimizer": "adamw", "proj_mode": "none", "lr": 3e-4, "weight_decay": 0.01, "use_bf16": True},
        {"run_id": "swiglu_adamw_base_lr1e-03", "group": "causal_swiglu", "mlp_type": "swiglu", "optimizer": "adamw", "proj_mode": "none", "lr": 1e-3, "weight_decay": 0.01, "use_bf16": True},
        {"run_id": "swiglu_adamw_horiz_attn_lr3e-04", "group": "causal_swiglu", "mlp_type": "swiglu", "optimizer": "adamw", "proj_mode": "horiz_attn", "lr": 3e-4, "weight_decay": 0.01, "use_bf16": True},
        {"run_id": "swiglu_adamw_horiz_attn_lr1e-03", "group": "causal_swiglu", "mlp_type": "swiglu", "optimizer": "adamw", "proj_mode": "horiz_attn", "lr": 1e-3, "weight_decay": 0.01, "use_bf16": True},
        {"run_id": "swiglu_adamw_horiz_attn_mlp_lr3e-04", "group": "causal_swiglu", "mlp_type": "swiglu", "optimizer": "adamw", "proj_mode": "horiz_attn_mlp", "lr": 3e-4, "weight_decay": 0.01, "use_bf16": True},
        {"run_id": "swiglu_adamw_horiz_attn_mlp_lr1e-03", "group": "causal_swiglu", "mlp_type": "swiglu", "optimizer": "adamw", "proj_mode": "horiz_attn_mlp", "lr": 1e-3, "weight_decay": 0.01, "use_bf16": True},
        {"run_id": "swiglu_adamw_full_horiz_lr3e-04", "group": "causal_swiglu", "mlp_type": "swiglu", "optimizer": "adamw", "proj_mode": "full_horiz", "lr": 3e-4, "weight_decay": 0.01, "use_bf16": True},
        {"run_id": "swiglu_adamw_full_horiz_lr1e-03", "group": "causal_swiglu", "mlp_type": "swiglu", "optimizer": "adamw", "proj_mode": "full_horiz", "lr": 1e-3, "weight_decay": 0.01, "use_bf16": True},
        {"run_id": "swiglu_adamw_retract10_lr3e-04", "group": "causal_swiglu", "mlp_type": "swiglu", "optimizer": "adamw", "proj_mode": "retract_balanced", "retract_every": 10, "lr": 3e-4, "weight_decay": 0.01, "use_bf16": True},
        {"run_id": "swiglu_adamw_retract10_lr1e-03", "group": "causal_swiglu", "mlp_type": "swiglu", "optimizer": "adamw", "proj_mode": "retract_balanced", "retract_every": 10, "lr": 1e-3, "weight_decay": 0.01, "use_bf16": True},
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Part D Exp 1: Horizontal Decomposition & Horizontal AdamW")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of run_ids to execute")
    parser.add_argument("--output-json", type=Path, default=EXP1_JSON)
    parser.add_argument("--output-csv", type=Path, default=EXP1_CSV)
    parser.add_argument("--resume", action="store_true", help="Skip run_ids already present in output-json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info = verify_3090a_pinning(device)

    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    probe_dict = torch.load(VAL_PROBE_PT, map_location="cpu", weights_only=True)
    val_input_ids = probe_dict["input_ids"]
    val_targets = probe_dict["targets"]
    stream = DeterministicTokenStream(train_tokens, batch_size=args.batch_size, seq_len=args.seq_len)

    # Build deterministic initial state dicts (seed=1337) for GELU and SwiGLU
    configs: dict[str, GPTConfig] = {}
    init_sds: dict[str, dict[str, torch.Tensor]] = {}
    param_counts: dict[str, int] = {}
    for mlp_type in ("gelu", "swiglu"):
        cfg = GPTConfig(
            vocab_size=50257,
            seq_len=args.seq_len,
            n_layer=6,
            n_head=8,
            d_model=512,
            mlp_ratio=4,
            use_rope=False,
            attn_bias=False,
            mlp_bias=False,
            dropout=0.0,
            tie_weights=True,
            init_std=0.02,
            mlp_type=mlp_type,
        )
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        m = ExactSymmetryGPT(cfg)
        configs[mlp_type] = cfg
        init_sds[mlp_type] = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        param_counts[mlp_type] = m.count_parameters(non_embedding=False)
        del m
        print(f"[init] ExactSymmetryGPT ({mlp_type}): {param_counts[mlp_type]/1e6:.2f}M params", flush=True)

    specs = default_run_specs()
    if args.only:
        only_set = set(args.only)
        specs = [s for s in specs if s["run_id"] in only_set]

    if args.resume and args.output_json.exists():
        payload = json.loads(args.output_json.read_text(encoding="utf-8"))
        done_ids = {r["run_id"] for r in payload.get("runs", [])}
    else:
        payload = {
            "meta": {
                "seed": args.seed,
                "total_steps": args.steps,
                "batch_size": args.batch_size,
                "seq_len": args.seq_len,
                "param_counts": param_counts,
                "gpu": gpu_info,
            },
            "runs": [],
        }
        done_ids = set()

    t_all = time.time()
    for idx, spec in enumerate(specs, start=1):
        rid = spec["run_id"]
        if rid in done_ids:
            print(f"[skip] {rid} already completed", flush=True)
            continue
        print(f"\n=== Exp 1 [{idx}/{len(specs)}] {rid} ({spec['mlp_type']}, {spec['optimizer']}, lr={spec['lr']:.0e}) ===", flush=True)
        res = run_exp1_trajectory(
            spec=spec,
            config=configs[spec["mlp_type"]],
            init_state_dict=init_sds[spec["mlp_type"]],
            stream=stream,
            val_input_ids=val_input_ids,
            val_targets=val_targets,
            device=device,
            total_steps=args.steps,
            grad_clip=1.0,
            micro_batch_size=args.micro_batch_size,
        )
        payload["runs"].append(res)
        done_ids.add(rid)
        write_exp1_outputs(payload, args.output_json, args.output_csv)

    payload["meta"]["total_wall_sec"] = round(time.time() - t_all, 2)
    write_exp1_outputs(payload, args.output_json, args.output_csv)
    print(f"\n[done] Experiment 1 complete ({len(payload['runs'])} runs) in {payload['meta']['total_wall_sec']/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
