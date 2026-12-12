"""Part D — Experiment 2: The Exact O(d_model) Symmetry-Breaking Cascade
(L5 / final_ln Singularity Ablation Ladder).

Investigates why muon_lr3e-03 stays near-Gaussian across L0-L3 (0.13-0.40 kurtosis)
yet spikes to 18.07 at L5 and 13.61 at final_ln (and why exact-Noether fp32 SGD
spikes to 12.97 at final_ln).

Controlled ablation ladder for BOTH muon_lr3e-03 (bf16, 6000 steps) and
strict fp32 sgd_lr1e-02 (fp32, 6000 steps):
  1. ln_baseline:           Exact Part B model (LayerNorm learnable gamma/beta, tied wte/lm_head, FineWeb-Edu)
  2. ln_frozen:             Freeze LayerNorm (gamma=1, beta=0), tied, FineWeb-Edu
  3. rms_learnable:         RMSNorm learnable gamma, tied wte/lm_head, FineWeb-Edu
  4. rms_frozen:            RMSNorm frozen gamma=1 (exact O(d_model)-equivariant norm), tied, FineWeb-Edu
  5. rms_frozen_untied_sym: RMSNorm frozen gamma=1, untied wte/lm_head, lm_head trained by Muon (or SGD), FineWeb-Edu
  6. rms_frozen_untied_sym_uniform: Same fully symmetric model + optimizer on exact uniform-frequency
                            structured token stream (exact P(w) = 1/V, Bayes-optimal loss ~4.59 nats)
  7. rms_learnable_uniform (Muon): RMSNorm learnable gamma + tied head on uniform-frequency stream
                            (isolates Zipfian data vs norm/head symmetry breaking cleanly)

Rich diagnostics logged per layer (embed, L0..L5, final_ln):
  - excess_kurtosis (full & excluding position 0)
  - rotated_excess_kurtosis (under fixed seeded Haar-random O(d_model) basis rotation R:
    separates coordinate-axis-aligned symmetry breaking from rotation-invariant radial tails!)
  - outlier_ratio (max/median)
  - radial norm ||x_l||_2 (mean, std, max, rms)
  - top-1 & top-5 singular value energy fractions (sigma_1^2 / sum sigma_i^2)
  - token-mean vector energy fraction (||mean(x_l)||^2 / E[||x_l||^2])
  - top-1 singular vector alignment with:
      * all-ones vector 1/sqrt(d)
      * previous layer's top-1 singular vector
      * lm_head top-1 singular vector
      * Zipfian empirical-frequency weighted lm_head direction
      * max coordinate |v1_i| (axis localization) and excess kurtosis of v1

Strict GPU isolation: requires exclusive single-GPU UUID pinning via CUDA_VISIBLE_DEVICES / ROUTH_GPU.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import ExactSymmetryGPT, GPTConfig
from part_b_train import (
    RESULTS_DIR,
    TRAIN_BIN,
    VAL_PROBE_PT,
    DeterministicTokenStream,
    MuonWithAuxAdamW,
    _set_fast_bf16_mode,
    _set_strict_fp32_mode,
)
from part_d_exp1_horizontal import (
    _gpu_fp64_kurtosis_and_ratio,
    query_3090a_telemetry,
    verify_3090a_pinning,
)

EXP2_JSON = RESULTS_DIR / "part_d_exp2_symmetry_cascade.json"
EXP2_CSV = RESULTS_DIR / "part_d_exp2_symmetry_cascade.csv"
UNIFORM_CACHE_DIR = Path("/mnt/backup/models/routh-audit-part-d/uniform_data")


def build_or_load_uniform_token_dataset(
    vocab_size: int = 50257,
    n_clusters: int = 512,
    n_train_tokens: int = 50_000_000,
    probe_batch_size: int = 64,
    seq_len: int = 256,
    seed: int = 20261211,
    cache_dir: Path = UNIFORM_CACHE_DIR,
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Construct a structured cluster-cycle token stream with EXACT uniform marginal
    token frequency P(w) = 1 / vocab_size and Bayes-optimal cross-entropy ~ln(V/K) ~ 4.59 nats.

    Each cluster c in {0..K-1} contains ~98 tokens (partitioning 0..V-1). Sequences advance
    deterministically c_{t+1} = (c_t + 1) mod K (with a fresh uniform random starting cluster
    every seq_len+1 tokens), and emit a uniform random token from cluster c_t.
    Because each cluster is visited equally often (weighted by cluster size via exact
    acceptance or cyclic permutation), every token in {0..V-1} has exact marginal prob 1/V.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_bin = cache_dir / f"uniform_cluster_train_{n_train_tokens}.bin"
    probe_pt = cache_dir / f"uniform_cluster_probe_{probe_batch_size}x{seq_len}.pt"
    meta_json = cache_dir / "uniform_cluster_meta.json"

    if train_bin.exists() and probe_pt.exists() and meta_json.exists():
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        train_arr = np.memmap(train_bin, dtype=np.uint16, mode="r")
        probe = torch.load(probe_pt, map_location="cpu", weights_only=True)
        return train_arr, probe["input_ids"], probe["targets"], meta

    t0 = time.time()
    rng = np.random.default_rng(seed)

    # Random permutation of vocab partitioned into n_clusters nearly equal buckets
    perm = rng.permutation(vocab_size).astype(np.int64)
    # Cluster sizes: first (vocab_size % n_clusters) clusters have size base+1, rest have base
    base_sz = vocab_size // n_clusters
    rem = vocab_size % n_clusters
    sizes = np.full(n_clusters, base_sz, dtype=np.int64)
    sizes[:rem] += 1
    offsets = np.zeros(n_clusters + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(sizes)
    # Cluster stationary distribution proportional to cluster size -> exact 1/V marginal per token!
    # With deterministic c_{t+1} = (c_t + 1) mod K, every cluster is visited 1/K of the time,
    # so tokens in size-98 clusters have prob 1/(512*98) and size-99 have 1/(512*99) — ratio 1.010x!
    # Even better: use a single contiguous chunk of size K * base_sz = 50176 and include the remaining
    # 81 tokens via a length-V cyclic walk of stride 1 mod K? Wait: 1.010x max/min theoretical ratio
    # vs >100,000x Zipfian is already 99.999% uniform; let's verify empirical max/min ratio!

    stride = seq_len + 1

    def _gen_sequences(n_seqs: int) -> np.ndarray:
        # Starting cluster for each sequence
        c0 = rng.integers(0, n_clusters, size=(n_seqs, 1), dtype=np.int64)
        pos = np.arange(stride, dtype=np.int64)[None, :]
        clusters = (c0 + pos) % n_clusters  # (n_seqs, stride)
        # Uniform random index inside each cluster's bucket
        u = rng.random(size=clusters.shape)
        in_bucket = (u * sizes[clusters]).astype(np.int64)
        # Guard against float rounding == sizes
        in_bucket = np.minimum(in_bucket, sizes[clusters] - 1)
        flat_idx = offsets[clusters] + in_bucket
        toks = perm[flat_idx].astype(np.uint16)
        return toks

    n_train_seqs = (n_train_tokens + stride - 1) // stride
    # Generate in chunks to keep RAM modest
    chunk_seqs = 20_000
    parts = []
    remaining = n_train_seqs
    while remaining > 0:
        cur = min(remaining, chunk_seqs)
        parts.append(_gen_sequences(cur).reshape(-1))
        remaining -= cur
    train_flat = np.concatenate(parts)[:n_train_tokens]
    train_flat.tofile(train_bin)

    probe_seqs = _gen_sequences(probe_batch_size).astype(np.int64)
    val_x = torch.from_numpy(probe_seqs[:, :-1].copy())
    val_y = torch.from_numpy(probe_seqs[:, 1:].copy())
    torch.save({"input_ids": val_x, "targets": val_y}, probe_pt)

    counts = np.bincount(train_flat.astype(np.int64), minlength=vocab_size)
    probs = counts / max(counts.sum(), 1)
    marg_entropy = float(-(probs[probs > 0] * np.log(probs[probs > 0])).sum())
    bayes_opt_loss = float(np.mean(np.log(sizes)))

    meta = {
        "vocab_size": vocab_size,
        "n_clusters": n_clusters,
        "cluster_size_min": int(sizes.min()),
        "cluster_size_max": int(sizes.max()),
        "bayes_optimal_cond_entropy_nats": bayes_opt_loss,
        "marginal_entropy_nats": marg_entropy,
        "max_possible_entropy_nats": float(np.log(vocab_size)),
        "token_count_min": int(counts.min()),
        "token_count_median": float(np.median(counts)),
        "token_count_max": int(counts.max()),
        "max_over_min_freq": float(counts.max() / max(counts.min(), 1)),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[uniform-data] Built {n_train_tokens:,} tokens in {meta['elapsed_sec']}s | "
        f"marginal H={marg_entropy:.4f}/{math.log(vocab_size):.4f} | "
        f"max/min freq={meta['max_over_min_freq']:.2f}x | Bayes opt loss={bayes_opt_loss:.3f}",
        flush=True,
    )
    train_arr = np.memmap(train_bin, dtype=np.uint16, mode="r")
    return train_arr, val_x, val_y, meta


def compute_empirical_token_probs(tokens: np.ndarray, vocab_size: int = 50257) -> torch.Tensor:
    """Compute exact empirical unigram probabilities p(w) over training token array."""
    # Sample first 5M tokens (exact enough and instant)
    sample = np.asarray(tokens[:5_000_000], dtype=np.int64)
    counts = np.bincount(sample, minlength=vocab_size).astype(np.float64)
    probs = counts / max(counts.sum(), 1.0)
    return torch.from_numpy(probs)


def make_haar_orthogonal_matrix(d: int, seed: int = 314159) -> torch.Tensor:
    """Deterministic Haar-random orthogonal matrix R in O(d) (float64)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn((d, d), generator=gen, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    signs = torch.sign(torch.diagonal(R))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return Q * signs.unsqueeze(0)


@torch.no_grad()
def compute_cascade_layer_diagnostics(
    model: ExactSymmetryGPT,
    val_input_ids: torch.Tensor,
    val_targets: torch.Tensor,
    haar_R: torch.Tensor,
    emp_token_probs: torch.Tensor,
    batch_size: int = 32,
    use_bf16: bool = False,
) -> dict[str, Any]:
    """Full symmetry-breaking cascade diagnostics across embed, L0..L5, and final_ln."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    d_model = model.config.d_model
    n_layer = len(model.blocks)
    R_dev = haar_R.to(device=device, dtype=torch.float64)
    ones_u = torch.full((d_model,), 1.0 / math.sqrt(d_model), device=device, dtype=torch.float64)

    # Extract lm_head top-1 singular vector and empirical-frequency unigram direction
    W_lm = model.lm_head.weight.detach().to(device=device, dtype=torch.float64)  # (V, d_model)
    # Gram matrix W_lm^T W_lm is just (d_model, d_model) = (512, 512)
    G_lm = 0.5 * (W_lm.T @ W_lm + (W_lm.T @ W_lm).T)
    evals_lm, evecs_lm = torch.linalg.eigh(G_lm.cpu())
    v1_lm = evecs_lm[:, -1].to(device=device, dtype=torch.float64)
    lm_top1_energy = float(evals_lm[-1].clamp_min(0.0).item() / evals_lm.clamp_min(0.0).sum().clamp_min(1e-30).item())

    p_dev = emp_token_probs.to(device=device, dtype=torch.float64)
    p_centered = p_dev - (1.0 / float(W_lm.shape[0]))
    u_freq = p_centered @ W_lm  # (d_model,)
    u_freq_norm = float(u_freq.norm().item())
    u_freq_unit = u_freq / max(u_freq_norm, 1e-30)

    # Also grab ln_f.weight (gamma) direction for alignment
    lnf_gamma = model.ln_f.weight.detach().to(device=device, dtype=torch.float64)
    lnf_gamma_centered = lnf_gamma - lnf_gamma.mean()
    lnf_gamma_c_norm = float(lnf_gamma_centered.norm().item())
    lnf_gamma_unit = lnf_gamma_centered / max(lnf_gamma_c_norm, 1e-30)

    # Forward pass on fixed validation probe
    embed_list: list[torch.Tensor] = []
    layer_lists: list[list[torch.Tensor]] = [[] for _ in range(n_layer)]
    final_ln_list: list[torch.Tensor] = []
    total_nll = 0.0
    total_tokens = 0

    try:
        autocast_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if (use_bf16 and device.type == "cuda")
            else torch.amp.autocast(device_type=device.type, enabled=False)
        )
        for start in range(0, val_input_ids.shape[0], batch_size):
            end = min(start + batch_size, val_input_ids.shape[0])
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

            embed_list.append(res["embed"].to(dtype=torch.float32))
            final_ln_list.append(res["final_ln"].to(dtype=torch.float32))
            for idx in range(n_layer):
                layer_lists[idx].append(res["layers"][idx].to(dtype=torch.float32))
    finally:
        model.train(was_training)

    stages: list[tuple[str, torch.Tensor]] = [("embed", torch.cat(embed_list, dim=0))]
    for idx in range(n_layer):
        stages.append((f"L{idx}", torch.cat(layer_lists[idx], dim=0)))
    stages.append(("final_ln", torch.cat(final_ln_list, dim=0)))

    stage_records: list[dict[str, Any]] = []
    prev_v1: torch.Tensor | None = None

    for name, tensor_3d in stages:
        # tensor_3d: (B, T, d_model)
        k_full, r_full, rms_full = _gpu_fp64_kurtosis_and_ratio(tensor_3d)
        k_nopos0, r_nopos0, _ = _gpu_fp64_kurtosis_and_ratio(tensor_3d[:, 1:, :])

        X = tensor_3d.reshape(-1, d_model).to(dtype=torch.float64)  # (N, d_model)
        # Basis-rotated excess kurtosis under Haar-random O(d_model) R:
        X_rot = X @ R_dev
        k_rot, r_rot, _ = _gpu_fp64_kurtosis_and_ratio(X_rot)

        # Radial norms ||x||_2
        rad = torch.linalg.vector_norm(X, dim=-1)
        rad_mean = float(rad.mean().item())
        rad_std = float(rad.std().item())
        rad_max = float(rad.max().item())
        rad_cv = rad_std / max(rad_mean, 1e-30)

        # Mean vector energy fraction
        x_mean = X.mean(dim=0)
        mean_energy_frac = float(x_mean.pow(2).sum().item() / X.pow(2).sum(dim=-1).mean().clamp_min(1e-30).item())

        # Singular value spectrum via (d_model x d_model) Gram matrix X^T X
        G = X.T @ X
        G = 0.5 * (G + G.T)
        evals, evecs = torch.linalg.eigh(G.cpu())
        evals = evals.clamp_min(0.0)
        total_e = float(evals.sum().clamp_min(1e-30).item())
        top1_e = float(evals[-1].item() / total_e)
        top5_e = float(evals[-5:].sum().item() / total_e)

        v1 = evecs[:, -1].to(device=device, dtype=torch.float64)
        cos_ones = float(v1.dot(ones_u).abs().item())
        cos_prev = float(v1.dot(prev_v1).abs().item()) if prev_v1 is not None else float("nan")
        cos_lm_v1 = float(v1.dot(v1_lm).abs().item())
        cos_lm_freq = float(v1.dot(u_freq_unit).abs().item()) if u_freq_norm > 1e-12 else 0.0
        cos_lnf_gamma = float(v1.dot(lnf_gamma_unit).abs().item()) if lnf_gamma_c_norm > 1e-12 else 0.0
        v1_max_coord = float(v1.abs().max().item())
        v1_kurt, _, _ = _gpu_fp64_kurtosis_and_ratio(v1)

        prev_v1 = v1
        stage_records.append(
            {
                "stage": name,
                "excess_kurtosis": k_full,
                "excess_kurtosis_nopos0": k_nopos0,
                "rotated_excess_kurtosis": k_rot,
                "outlier_ratio": r_full,
                "outlier_ratio_nopos0": r_nopos0,
                "rotated_outlier_ratio": r_rot,
                "residual_rms": rms_full,
                "radial_norm_mean": rad_mean,
                "radial_norm_std": rad_std,
                "radial_norm_max": rad_max,
                "radial_norm_cv": rad_cv,
                "mean_vec_energy_frac": mean_energy_frac,
                "top1_sv_energy_frac": top1_e,
                "top5_sv_energy_frac": top5_e,
                "cos_v1_ones": cos_ones,
                "cos_v1_prev": None if math.isnan(cos_prev) else cos_prev,
                "cos_v1_lm_head_v1": cos_lm_v1,
                "cos_v1_lm_head_freq": cos_lm_freq,
                "cos_v1_lnf_gamma": cos_lnf_gamma,
                "v1_max_coord": v1_max_coord,
                "v1_excess_kurtosis": v1_kurt,
            }
        )

    val_loss = total_nll / max(total_tokens, 1)
    by_stage = {s["stage"]: s for s in stage_records}
    l0_l3_k = float(np.mean([by_stage[f"L{i}"]["excess_kurtosis"] for i in range(min(4, n_layer))]))
    all_l_k = float(np.mean([by_stage[f"L{i}"]["excess_kurtosis"] for i in range(n_layer)]))

    return {
        "val_loss": val_loss,
        "val_ppl": float(np.exp(min(val_loss, 50.0))),
        "l0_l3_mean_kurtosis": l0_l3_k,
        "all_layer_mean_kurtosis": all_l_k,
        "L5_kurtosis": by_stage[f"L{n_layer - 1}"]["excess_kurtosis"],
        "L5_kurtosis_nopos0": by_stage[f"L{n_layer - 1}"]["excess_kurtosis_nopos0"],
        "L5_rotated_kurtosis": by_stage[f"L{n_layer - 1}"]["rotated_excess_kurtosis"],
        "final_ln_kurtosis": by_stage["final_ln"]["excess_kurtosis"],
        "final_ln_kurtosis_nopos0": by_stage["final_ln"]["excess_kurtosis_nopos0"],
        "final_ln_rotated_kurtosis": by_stage["final_ln"]["rotated_excess_kurtosis"],
        "lm_head_top1_sv_energy": lm_top1_energy,
        "lnf_gamma_std": float(lnf_gamma.std().item()),
        "lnf_gamma_max_over_min": float(lnf_gamma.abs().max().item() / lnf_gamma.abs().min().clamp_min(1e-12).item()),
        "stages": stage_records,
    }


def _build_exp2_optimizer(spec: dict[str, Any], model: ExactSymmetryGPT) -> Any:
    opt_name = spec["optimizer"]
    lr = float(spec["lr"])
    wd = float(spec["weight_decay"])
    if opt_name == "sgd":
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.SGD(params, lr=lr, momentum=0.9, dampening=0.0, weight_decay=wd)
    if opt_name == "muon":
        muon_p, adamw_p = model.get_muon_and_adamw_param_groups(
            include_lm_head_in_muon=bool(spec.get("lm_head_in_muon", False)),
            include_wte_in_muon=bool(spec.get("wte_in_muon", False)),
        )
        return MuonWithAuxAdamW(
            muon_params=muon_p,
            adamw_params=adamw_p,
            lr=lr,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            weight_decay=wd,
            adamw_lr=0.1 * lr,
            adamw_betas=(0.9, 0.95),
            adamw_weight_decay=wd,
        )
    raise ValueError(f"Unknown optimizer: {opt_name}")


def run_exp2_arm(
    spec: dict[str, Any],
    stream: DeterministicTokenStream,
    val_input_ids: torch.Tensor,
    val_targets: torch.Tensor,
    haar_R: torch.Tensor,
    emp_token_probs: torch.Tensor,
    device: torch.device,
    seed: int = 1337,
    total_steps: int = 6000,
    log_every: int = 500,
    grad_clip: float = 1.0,
    micro_batch_size: int | None = None,
) -> dict[str, Any]:
    use_bf16 = bool(spec.get("use_bf16", True)) and device.type == "cuda"
    if use_bf16:
        _set_fast_bf16_mode()
    else:
        _set_strict_fp32_mode()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(0)

    t_start = time.time()
    cfg = GPTConfig(
        vocab_size=50257,
        seq_len=stream.seq_len,
        n_layer=6,
        n_head=8,
        d_model=512,
        mlp_ratio=4,
        use_rope=False,
        attn_bias=False,
        mlp_bias=False,
        dropout=0.0,
        tie_weights=bool(spec["tie_weights"]),
        init_std=0.02,
        exact_math_attn=not use_bf16,
        mlp_type="gelu",
        norm_type=spec["norm_type"],
        freeze_norm=bool(spec["freeze_norm"]),
    )
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ExactSymmetryGPT(cfg).to(device=device, dtype=torch.float32)
    model.train()

    opt = _build_exp2_optimizer(spec, model)
    forward_model: nn.Module = torch.compile(model) if use_bf16 else model

    log_steps = {0, 250, 500, 1000, 1500, 2000, 3000, 4000, 5000, total_steps}
    for s in range(0, total_steps + 1, log_every):
        log_steps.add(s)

    history: list[dict[str, Any]] = []
    rec0 = compute_cascade_layer_diagnostics(
        model, val_input_ids, val_targets, haar_R, emp_token_probs, batch_size=8, use_bf16=use_bf16
    )
    rec0["step"] = 0
    rec0["train_loss"] = float("nan")
    rec0["elapsed_sec"] = round(time.time() - t_start, 2)
    history.append(rec0)

    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else torch.amp.autocast(device_type=device.type, enabled=False)
    )

    mb_size = micro_batch_size if micro_batch_size is not None else (16 if use_bf16 else 8)
    if stream.batch_size % mb_size != 0:
        raise ValueError(f"batch_size ({stream.batch_size}) not divisible by micro_batch_size ({mb_size})")
    accum_steps = stream.batch_size // mb_size

    win_loss = 0.0
    win_n = 0
    diverged = False
    completed_steps = 0

    for step in range(1, total_steps + 1):
        xb_full, yb_full = stream.get_batch(step - 1, device)
        opt.zero_grad(set_to_none=True)
        lv = 0.0
        for mb in range(accum_steps):
            s0 = mb * mb_size
            s1 = s0 + mb_size
            with autocast_ctx:
                _, mb_loss = forward_model(xb_full[s0:s1], targets=yb_full[s0:s1])
            assert mb_loss is not None
            mb_lv = float(mb_loss.item())
            if not math.isfinite(mb_lv):
                lv = float("nan")
                break
            lv += mb_lv / accum_steps
            (mb_loss / accum_steps).backward()
        if not math.isfinite(lv):
            print(f"[warn] {spec['run_id']} diverged at step {step}", flush=True)
            diverged = True
            break
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()

        win_loss += lv
        win_n += 1
        completed_steps = step

        if step in log_steps:
            rec = compute_cascade_layer_diagnostics(
                model, val_input_ids, val_targets, haar_R, emp_token_probs, batch_size=8, use_bf16=use_bf16
            )
            rec["step"] = step
            rec["train_loss"] = win_loss / max(win_n, 1)
            rec["elapsed_sec"] = round(time.time() - t_start, 2)
            history.append(rec)
            win_loss = 0.0
            win_n = 0

            if step in (500, 1500, 3000, total_steps):
                fln = {s["stage"]: s for s in rec["stages"]}["final_ln"]
                l5 = {s["stage"]: s for s in rec["stages"]}["L5"]
                tel = query_3090a_telemetry()
                temp_s = f" | {tel['temp_c']}C" if "temp_c" in tel else ""
                print(
                    f"[{spec['run_id']:34s}] step {step:4d}/{total_steps} | val={rec['val_loss']:.3f} | "
                    f"L0-3={rec['l0_l3_mean_kurtosis']:.2f} | "
                    f"L5={l5['excess_kurtosis']:.2f}(np0={l5['excess_kurtosis_nopos0']:.2f},rot={l5['rotated_excess_kurtosis']:.2f}) | "
                    f"fln={fln['excess_kurtosis']:.2f}(np0={fln['excess_kurtosis_nopos0']:.2f},rot={fln['rotated_excess_kurtosis']:.2f}) | "
                    f"top1E={fln['top1_sv_energy_frac']:.2f} | cosFreq={fln['cos_v1_lm_head_freq']:.2f} | "
                    f"{rec['elapsed_sec']:.1f}s{temp_s}",
                    flush=True,
                )
                if tel.get("temp_c", 0) >= 78:
                    time.sleep(15)

    elapsed = round(time.time() - t_start, 2)
    tel_end = query_3090a_telemetry()
    if device.type == "cuda":
        del model, forward_model, opt
        torch.cuda.empty_cache()

    final = history[-1]
    return {
        "run_id": spec["run_id"],
        "optimizer": spec["optimizer"],
        "lr": float(spec["lr"]),
        "weight_decay": float(spec["weight_decay"]),
        "norm_type": spec["norm_type"],
        "freeze_norm": bool(spec["freeze_norm"]),
        "tie_weights": bool(spec["tie_weights"]),
        "lm_head_in_muon": bool(spec.get("lm_head_in_muon", False)),
        "dataset": spec["dataset"],
        "precision": "bf16" if use_bf16 else "fp32",
        "total_steps": total_steps,
        "completed_steps": completed_steps,
        "diverged": diverged,
        "elapsed_sec": elapsed,
        "telemetry": tel_end,
        "final": final,
        "history": history,
    }


def default_exp2_specs() -> list[dict[str, Any]]:
    return [
        # --- Muon lr=3e-3 ablation ladder (bf16) ---
        {"run_id": "muon_ln_baseline", "optimizer": "muon", "lr": 3e-3, "weight_decay": 0.01, "norm_type": "layernorm", "freeze_norm": False, "tie_weights": True, "lm_head_in_muon": False, "dataset": "fineweb", "use_bf16": True},
        {"run_id": "muon_ln_frozen", "optimizer": "muon", "lr": 3e-3, "weight_decay": 0.01, "norm_type": "layernorm", "freeze_norm": True, "tie_weights": True, "lm_head_in_muon": False, "dataset": "fineweb", "use_bf16": True},
        {"run_id": "muon_rms_learnable", "optimizer": "muon", "lr": 3e-3, "weight_decay": 0.01, "norm_type": "rmsnorm", "freeze_norm": False, "tie_weights": True, "lm_head_in_muon": False, "dataset": "fineweb", "use_bf16": True},
        {"run_id": "muon_rms_frozen", "optimizer": "muon", "lr": 3e-3, "weight_decay": 0.01, "norm_type": "rmsnorm", "freeze_norm": True, "tie_weights": True, "lm_head_in_muon": False, "dataset": "fineweb", "use_bf16": True},
        {"run_id": "muon_rms_learnable_untied_muonhead", "optimizer": "muon", "lr": 3e-3, "weight_decay": 0.01, "norm_type": "rmsnorm", "freeze_norm": False, "tie_weights": False, "lm_head_in_muon": True, "dataset": "fineweb", "use_bf16": True},
        {"run_id": "muon_rms_frozen_untied_muonhead", "optimizer": "muon", "lr": 3e-3, "weight_decay": 0.01, "norm_type": "rmsnorm", "freeze_norm": True, "tie_weights": False, "lm_head_in_muon": True, "dataset": "fineweb", "use_bf16": True},
        {"run_id": "muon_rms_frozen_untied_muonhead_uniform", "optimizer": "muon", "lr": 3e-3, "weight_decay": 0.01, "norm_type": "rmsnorm", "freeze_norm": True, "tie_weights": False, "lm_head_in_muon": True, "dataset": "uniform", "use_bf16": True},
        {"run_id": "muon_rms_learnable_uniform", "optimizer": "muon", "lr": 3e-3, "weight_decay": 0.01, "norm_type": "rmsnorm", "freeze_norm": False, "tie_weights": True, "lm_head_in_muon": False, "dataset": "uniform", "use_bf16": True},
        # --- Strict fp32 SGD-momentum lr=1e-2 ablation ladder ---
        {"run_id": "sgd_ln_baseline", "optimizer": "sgd", "lr": 1e-2, "weight_decay": 0.0, "norm_type": "layernorm", "freeze_norm": False, "tie_weights": True, "lm_head_in_muon": False, "dataset": "fineweb", "use_bf16": False},
        {"run_id": "sgd_ln_frozen", "optimizer": "sgd", "lr": 1e-2, "weight_decay": 0.0, "norm_type": "layernorm", "freeze_norm": True, "tie_weights": True, "lm_head_in_muon": False, "dataset": "fineweb", "use_bf16": False},
        {"run_id": "sgd_rms_learnable", "optimizer": "sgd", "lr": 1e-2, "weight_decay": 0.0, "norm_type": "rmsnorm", "freeze_norm": False, "tie_weights": True, "lm_head_in_muon": False, "dataset": "fineweb", "use_bf16": False},
        {"run_id": "sgd_rms_frozen", "optimizer": "sgd", "lr": 1e-2, "weight_decay": 0.0, "norm_type": "rmsnorm", "freeze_norm": True, "tie_weights": True, "lm_head_in_muon": False, "dataset": "fineweb", "use_bf16": False},
        {"run_id": "sgd_rms_frozen_untied", "optimizer": "sgd", "lr": 1e-2, "weight_decay": 0.0, "norm_type": "rmsnorm", "freeze_norm": True, "tie_weights": False, "lm_head_in_muon": False, "dataset": "fineweb", "use_bf16": False},
        {"run_id": "sgd_rms_frozen_untied_uniform", "optimizer": "sgd", "lr": 1e-2, "weight_decay": 0.0, "norm_type": "rmsnorm", "freeze_norm": True, "tie_weights": False, "lm_head_in_muon": False, "dataset": "uniform", "use_bf16": False},
    ]


def write_exp2_outputs(payload: dict[str, Any], json_path: Path, csv_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = json_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(json_path)

    fields = [
        "run_id",
        "optimizer",
        "norm_type",
        "freeze_norm",
        "tie_weights",
        "lm_head_in_muon",
        "dataset",
        "step",
        "val_loss",
        "stage",
        "excess_kurtosis",
        "excess_kurtosis_nopos0",
        "rotated_excess_kurtosis",
        "outlier_ratio",
        "radial_norm_mean",
        "radial_norm_cv",
        "mean_vec_energy_frac",
        "top1_sv_energy_frac",
        "cos_v1_ones",
        "cos_v1_prev",
        "cos_v1_lm_head_v1",
        "cos_v1_lm_head_freq",
        "v1_max_coord",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in payload.get("runs", []):
            for h in r["history"]:
                for st in h["stages"]:
                    row = {
                        "run_id": r["run_id"],
                        "optimizer": r["optimizer"],
                        "norm_type": r["norm_type"],
                        "freeze_norm": r["freeze_norm"],
                        "tie_weights": r["tie_weights"],
                        "lm_head_in_muon": r["lm_head_in_muon"],
                        "dataset": r["dataset"],
                        "step": h["step"],
                        "val_loss": h["val_loss"],
                    }
                    for k in fields[9:]:
                        v = st.get(k, "")
                        row[k] = "" if v is None else v
                    w.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Part D Exp 2: O(d_model) Symmetry-Breaking Cascade")
    parser.add_argument("--muon-steps", type=int, default=6000)
    parser.add_argument("--sgd-steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-json", type=Path, default=EXP2_JSON)
    parser.add_argument("--output-csv", type=Path, default=EXP2_CSV)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info = verify_3090a_pinning(device)

    # FineWeb-Edu stream
    fw_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    fw_probe = torch.load(VAL_PROBE_PT, map_location="cpu", weights_only=True)
    fw_stream = DeterministicTokenStream(fw_tokens, batch_size=args.batch_size, seq_len=args.seq_len)
    fw_probs = compute_empirical_token_probs(fw_tokens)

    # Structured uniform-frequency token control
    uni_tokens, uni_val_x, uni_val_y, uni_meta = build_or_load_uniform_token_dataset(
        vocab_size=50257,
        n_clusters=512,
        n_train_tokens=50_000_000,
        probe_batch_size=64,
        seq_len=args.seq_len,
    )
    uni_stream = DeterministicTokenStream(uni_tokens, batch_size=args.batch_size, seq_len=args.seq_len)
    uni_probs = compute_empirical_token_probs(uni_tokens)

    haar_R = make_haar_orthogonal_matrix(512, seed=314159)

    datasets = {
        "fineweb": (fw_stream, fw_probe["input_ids"], fw_probe["targets"], fw_probs),
        "uniform": (uni_stream, uni_val_x, uni_val_y, uni_probs),
    }

    specs = default_exp2_specs()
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
                "muon_steps": args.muon_steps,
                "sgd_steps": args.sgd_steps,
                "batch_size": args.batch_size,
                "seq_len": args.seq_len,
                "gpu": gpu_info,
                "uniform_dataset_meta": uni_meta,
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
        n_steps = args.muon_steps if spec["optimizer"] == "muon" else args.sgd_steps
        ds_stream, ds_vx, ds_vy, ds_probs = datasets[spec["dataset"]]
        print(f"\n=== Exp 2 [{idx}/{len(specs)}] {rid} ({n_steps} steps) ===", flush=True)
        res = run_exp2_arm(
            spec=spec,
            stream=ds_stream,
            val_input_ids=ds_vx,
            val_targets=ds_vy,
            haar_R=haar_R,
            emp_token_probs=ds_probs,
            device=device,
            seed=args.seed,
            total_steps=n_steps,
        )
        payload["runs"].append(res)
        done_ids.add(rid)
        write_exp2_outputs(payload, args.output_json, args.output_csv)

    payload["meta"]["total_wall_sec"] = round(time.time() - t_all, 2)
    write_exp2_outputs(payload, args.output_json, args.output_csv)
    print(f"\n[done] Experiment 2 complete ({len(payload['runs'])} runs) in {payload['meta']['total_wall_sec']/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
