"""Part B: Controlled Optimizer Comparison (SGD-momentum vs. AdamW vs. Muon)
on Exact-Symmetry ~45M GPT (Single RTX 4090).

Pipeline:
  1. Prepare/load cached ~50M train + 1M val GPT-2 tokens (FineWeb-Edu sample-10BT,
     fallback WikiText-103) under data/.
  2. Run MANDATORY fp32 physics sanity checks (exact_math_attn=True, allow_tf32=False):
       (a) Zero-momentum exactness: 50 steps fp32 heavy-ball SGD-momentum
           (beta=0.9, coupled L2). Must satisfy max ||S_k||_F < 1e-5 every step.
       (b) Routh barrier decay test: inject nonzero O(d_head) gauge angular momentum
           at step 0 and verify ||S_k||_F / ||S_0||_F == beta^k geometrically.
       (c) Fixed-state 10-step fp32 LR-scaling probe (wd=0.0 across all 3 optimizers)
           to measure clean O(eta^2) vs O(eta) slopes free of loss-basin drift.
  3. Run 9 controlled bf16 training trajectories (3 optimizers x 3 LRs, identical init
     and identical batch sequence, 6,000 steps x batch 32 x seq 256 = ~49.2M tokens):
       - SGD-momentum (beta=0.9, wd=0.0):       lr in {1e-3, 3e-3, 1e-2}
       - AdamW        (beta=(0.9,0.95), wd=1e-2): lr in {3e-4, 1e-3, 3e-3}
       - Muon         (mom=0.95, wd=1e-2 + aux AdamW): lr in {3e-3, 1e-2, 3e-2}
  4. Save full logs to results/part_b_runs.json and results/part_b_runs.csv.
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

from metrics import (
    compute_gpt_activation_metrics,
    compute_imbalance_drift,
    compute_qk_imbalance_device,
    compute_routh_angular_momentum,
    compute_vo_imbalance_device,
    compute_vo_routh_angular_momentum,
    extract_model_qkvo_tensors,
)
from model import ExactSymmetryGPT, GPTConfig

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"

TRAIN_BIN = DATA_DIR / "part_b_train_50m.bin"
VAL_BIN = DATA_DIR / "part_b_val_1m.bin"
VAL_PROBE_PT = DATA_DIR / "part_b_val_probe_64x256.pt"
DATA_META_JSON = DATA_DIR / "part_b_data_meta.json"

RUNS_JSON = RESULTS_DIR / "part_b_runs.json"
RUNS_CSV = RESULTS_DIR / "part_b_runs.csv"


# ---------------------------------------------------------------------------
# Muon Optimizer (Newton-Schulz 5-step polar factor + aux AdamW)
# ---------------------------------------------------------------------------


def zeropower_via_newtonschulz5(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute approximate polar factor UV^T of 2D matrix G via Keller Jordan's
    5-step quintic Newton-Schulz iteration.
    """
    if G.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {tuple(G.shape)}")
    a, b, c = (3.4445, -4.7750, 2.0315)
    if G.dtype == torch.float64:
        compute_dtype = torch.float64
    else:
        compute_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(dtype=compute_dtype)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(dtype=G.dtype)


class MuonWithAuxAdamW:
    """Muon (Newton-Schulz orthogonalized momentum) on 2D hidden Transformer weight
    matrices, paired with standard AdamW on embeddings, lm_head, and LayerNorms.
    """

    def __init__(
        self,
        muon_params: list[nn.Parameter],
        adamw_params: list[nn.Parameter],
        lr: float = 1e-2,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
        adamw_lr: float | None = None,
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        adamw_weight_decay: float = 0.01,
        adamw_eps: float = 1e-8,
    ) -> None:
        self.muon_params = list(muon_params)
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self.ns_steps = int(ns_steps)
        self.weight_decay = float(weight_decay)
        self.state: dict[nn.Parameter, dict[str, torch.Tensor]] = {}

        aux_lr = float(0.1 * lr) if adamw_lr is None else float(adamw_lr)
        self.adamw = (
            torch.optim.AdamW(
                adamw_params,
                lr=aux_lr,
                betas=adamw_betas,
                eps=adamw_eps,
                weight_decay=adamw_weight_decay,
            )
            if len(adamw_params) > 0
            else None
        )

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.muon_params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self) -> None:
        for p in self.muon_params:
            g = p.grad
            if g is None:
                continue
            st = self.state.get(p)
            if st is None:
                st = {"momentum_buffer": torch.zeros_like(g)}
                self.state[p] = st
            buf = st["momentum_buffer"]
            buf.mul_(self.momentum).add_(g)
            update = g.add(buf, alpha=self.momentum) if self.nesterov else buf
            orth = zeropower_via_newtonschulz5(update, steps=self.ns_steps)
            scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
            if self.weight_decay != 0.0:
                p.mul_(1.0 - self.lr * self.weight_decay)
            p.add_(orth, alpha=-self.lr * scale)

        if self.adamw is not None:
            self.adamw.step()


# ---------------------------------------------------------------------------
# Dataset Preparation & Deterministic Loader
# ---------------------------------------------------------------------------


def prepare_dataset(
    target_train_tokens: int = 50_000_000,
    target_val_tokens: int = 1_000_000,
    probe_batch_size: int = 64,
    seq_len: int = 256,
    force: bool = False,
) -> dict[str, Any]:
    """Download, GPT-2 tokenize, and cache ~50M train + 1M val tokens as uint16 binary
    files plus a fixed (64, 256) validation probe batch. Runs 100% on CPU.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if (
        not force
        and TRAIN_BIN.exists()
        and VAL_BIN.exists()
        and VAL_PROBE_PT.exists()
        and DATA_META_JSON.exists()
    ):
        with open(DATA_META_JSON) as f:
            return json.load(f)

    from datasets import load_dataset
    from transformers import AutoTokenizer

    t0 = time.time()
    print("[data] Loading GPT-2 fast tokenizer...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained("gpt2", use_fast=True)
    eos_id = int(tokenizer.eos_token_id)

    total_needed = target_train_tokens + target_val_tokens
    source_name = ""

    def _stream_texts():
        nonlocal source_name
        try:
            ds = load_dataset(
                "HuggingFaceFW/fineweb-edu",
                name="sample-10BT",
                split="train",
                streaming=True,
            )
            source_name = "HuggingFaceFW/fineweb-edu (sample-10BT)"
            for row in ds:
                text = row.get("text", "")
                if text and len(text) > 50:
                    yield text
        except Exception as exc:
            print(
                f"[data] FineWeb-Edu streaming failed ({exc}); falling back to wikitext-103-raw-v1",
                flush=True,
            )
            ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
            source_name = "Salesforce/wikitext (wikitext-103-raw-v1)"
            for row in ds:
                text = row.get("text", "")
                if text and len(text.strip()) > 30:
                    yield text

    chunks: list[np.ndarray] = []
    collected = 0
    batch_texts: list[str] = []
    batch_size_docs = 256

    print(
        f"[data] Tokenizing {total_needed:,} tokens ({target_train_tokens:,} train + {target_val_tokens:,} val)...",
        flush=True,
    )
    for text in _stream_texts():
        batch_texts.append(text)
        if len(batch_texts) >= batch_size_docs:
            enc = tokenizer(
                batch_texts,
                add_special_tokens=False,
                truncation=False,
                return_attention_mask=False,
            )["input_ids"]
            flat: list[int] = []
            for ids in enc:
                flat.extend(ids)
                flat.append(eos_id)
            arr = np.asarray(flat, dtype=np.uint16)
            chunks.append(arr)
            collected += arr.size
            batch_texts.clear()
            if collected % 5_000_000 < arr.size:
                print(
                    f"[data]   collected {collected:,} / {total_needed:,} tokens ({time.time() - t0:.1f}s)",
                    flush=True,
                )
            if collected >= total_needed:
                break

    if batch_texts and collected < total_needed:
        enc = tokenizer(
            batch_texts,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
        )["input_ids"]
        flat = []
        for ids in enc:
            flat.extend(ids)
            flat.append(eos_id)
        arr = np.asarray(flat, dtype=np.uint16)
        chunks.append(arr)
        collected += arr.size

    if collected < total_needed:
        raise RuntimeError(
            f"Only collected {collected:,} tokens, fewer than target {total_needed:,}"
        )

    all_tokens = np.concatenate(chunks)[:total_needed]
    val_tokens = all_tokens[:target_val_tokens]
    train_tokens = all_tokens[target_val_tokens : target_val_tokens + target_train_tokens]

    train_tokens.tofile(TRAIN_BIN)
    val_tokens.tofile(VAL_BIN)

    # Fixed validation probe batch: (probe_batch_size, seq_len) inputs + next-token targets
    stride = seq_len + 1
    probe_needed = probe_batch_size * stride
    probe_slice = val_tokens[:probe_needed].astype(np.int64).reshape(probe_batch_size, stride)
    val_input_ids = torch.from_numpy(probe_slice[:, :-1].copy())
    val_targets = torch.from_numpy(probe_slice[:, 1:].copy())
    torch.save({"input_ids": val_input_ids, "targets": val_targets}, VAL_PROBE_PT)

    meta = {
        "source": source_name,
        "tokenizer": "gpt2",
        "vocab_size": int(tokenizer.vocab_size),
        "train_tokens": int(train_tokens.size),
        "val_tokens": int(val_tokens.size),
        "probe_shape": [int(probe_batch_size), int(seq_len)],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(DATA_META_JSON, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[data] Cached dataset in {meta['elapsed_sec']}s from {source_name}", flush=True)
    return meta


class DeterministicTokenStream:
    """Deterministic, identical batch sequence from a uint16 token array."""

    def __init__(self, tokens: np.ndarray, batch_size: int, seq_len: int) -> None:
        self.tokens = tokens
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.stride = self.seq_len + 1
        self.n_seqs = (len(tokens) - 1) // self.stride
        if self.n_seqs < self.batch_size:
            raise ValueError(
                f"Token buffer too small ({len(tokens)}) for batch_size={batch_size}, seq_len={seq_len}"
            )

    def get_batch(self, step: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        start_seq = (step * self.batch_size) % (self.n_seqs - self.batch_size + 1)
        start_tok = start_seq * self.stride
        end_tok = start_tok + self.batch_size * self.stride
        chunk = np.asarray(self.tokens[start_tok:end_tok], dtype=np.int64).reshape(
            self.batch_size, self.stride
        )
        x = torch.from_numpy(chunk[:, :-1].copy()).to(device=device, non_blocking=True)
        y = torch.from_numpy(chunk[:, 1:].copy()).to(device=device, non_blocking=True)
        return x, y


# ---------------------------------------------------------------------------
# Hardware & Precision Helpers
# ---------------------------------------------------------------------------


def _set_strict_fp32_mode() -> None:
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def _set_fast_bf16_mode() -> None:
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def _query_gpu_telemetry() -> dict[str, Any]:
    """Read visible GPU temperature and memory via nvidia-smi (safe, non-intrusive)."""
    if not torch.cuda.is_available():
        return {"device": "cpu"}
    info: dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(0),
        "allocated_gb": round(torch.cuda.memory_allocated(0) / 1e9, 3),
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated(0) / 1e9, 3),
    }
    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=temperature.gpu,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ]
        out = subprocess.check_output(cmd, text=True, timeout=5)
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 3:
                info["temp_c"] = int(parts[0])
                info["smi_used_mib"] = int(parts[1])
                info["smi_free_mib"] = int(parts[2])
                break
    except Exception:
        pass
    return info


def _verify_4090_pinning(device: torch.device, allow_non_4090: bool = False) -> None:
    if device.type != "cuda":
        return
    n_vis = torch.cuda.device_count()
    name = torch.cuda.get_device_name(0)
    if not allow_non_4090:
        if n_vis != 1 or "4090" not in name:
            raise RuntimeError(
                f"Safety check failed: expected 1 visible RTX 4090, got count={n_vis}, name='{name}'. "
                f"Set CUDA_VISIBLE_DEVICES=<4090-UUID>."
            )
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(
        f"[gpu] Verified pinned GPU: {name} | free={free_b/1e9:.2f} GB / {total_b/1e9:.2f} GB",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Mandatory Physics Sanity Checks (fp32)
# ---------------------------------------------------------------------------


def run_zero_momentum_exactness_check(
    config: GPTConfig,
    init_state_dict: dict[str, torch.Tensor],
    stream: DeterministicTokenStream,
    device: torch.device,
    steps: int = 50,
    lr: float = 3e-3,
    beta: float = 0.9,
    weight_decay: float = 1e-2,
    tol: float = 1e-5,
) -> dict[str, Any]:
    """Sanity Check 1: 50 steps of fp32 heavy-ball SGD-momentum (beta=0.9,
    zero-init momentum buffer, coupled L2). Must satisfy ||S_k||_F < tol on every step.
    """
    _set_strict_fp32_mode()
    cfg = copy.deepcopy(config)
    cfg.exact_math_attn = True
    model = ExactSymmetryGPT(cfg).to(device=device, dtype=torch.float32)
    model.load_state_dict(copy.deepcopy(init_state_dict))
    model.train()

    opt = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=beta,
        dampening=0.0,
        weight_decay=weight_decay,
    )

    Q_prev, K_prev, V_prev, O_prev = extract_model_qkvo_tensors(model, dtype=torch.float64)

    step_records = []
    global_max_s = 0.0
    global_max_s_vo = 0.0

    for step in range(steps):
        xb, yb = stream.get_batch(step, device)
        opt.zero_grad(set_to_none=True)
        _, loss = model(xb, targets=yb)
        assert loss is not None
        loss.backward()
        opt.step()

        Q_curr, K_curr, V_curr, O_curr = extract_model_qkvo_tensors(model, dtype=torch.float64)
        s_qk = compute_routh_angular_momentum(Q_prev, K_prev, Q_curr, K_curr)["frob"]
        s_vo = compute_vo_routh_angular_momentum(V_prev, O_prev, V_curr, O_curr)["frob"]

        max_s = float(s_qk.max().item())
        mean_s = float(s_qk.mean().item())
        max_s_vo = float(s_vo.max().item())
        global_max_s = max(global_max_s, max_s)
        global_max_s_vo = max(global_max_s_vo, max_s_vo)

        step_records.append(
            {
                "step": step,
                "loss": float(loss.item()),
                "mean_S_frob": mean_s,
                "max_S_frob": max_s,
                "max_S_vo_frob": max_s_vo,
            }
        )
        Q_prev, K_prev, V_prev, O_prev = Q_curr, K_curr, V_curr, O_curr

    passed = global_max_s < tol
    return {
        "name": "zero_momentum_exactness_fp32",
        "passed": passed,
        "tol": tol,
        "steps": steps,
        "lr": lr,
        "beta": beta,
        "weight_decay": weight_decay,
        "global_max_S_frob": global_max_s,
        "global_max_S_vo_frob": global_max_s_vo,
        "history": step_records,
    }


def inject_gauge_angular_momentum(
    model: ExactSymmetryGPT,
    optimizer: torch.optim.SGD,
    alpha: float = 2.0,
    seed: int = 2026,
) -> None:
    """Inject nonzero O(d_head) gauge-orbit tangent velocity into the SGD momentum
    buffers of q_proj and k_proj BEFORE step 0:
        v_{Q,-1} = alpha * Q_0 @ Omega,   v_{K,-1} = alpha * K_0 @ Omega
    where Omega = -Omega^T in so(d_head) per (layer, head).
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Initialize zero momentum buffers on all parameters first
    for p in model.parameters():
        optimizer.state[p]["momentum_buffer"] = torch.zeros_like(p)

    with torch.no_grad():
        for block in model.blocks:
            attn = block.attn
            n_head = attn.n_head
            d_head = attn.d_head
            d_model = attn.d_model
            device = attn.q_proj.weight.device
            dtype = attn.q_proj.weight.dtype

            # Random unit-Frobenius skew-symmetric Omega per head: (n_head, d_head, d_head)
            A = torch.randn((n_head, d_head, d_head), generator=gen, dtype=torch.float64)
            Omega = 0.5 * (A - A.transpose(-1, -2))
            Omega = Omega / Omega.flatten(1).norm(dim=1).view(n_head, 1, 1).clamp_min(1e-12)
            Omega = Omega.to(device=device, dtype=torch.float64)

            # Row-vector Q0, K0: (n_head, d_model, d_head)
            Q0 = attn.q_proj.weight.detach().to(torch.float64).view(n_head, d_head, d_model).transpose(-1, -2)
            K0 = attn.k_proj.weight.detach().to(torch.float64).view(n_head, d_head, d_model).transpose(-1, -2)

            vQ_row = alpha * (Q0 @ Omega)  # (n_head, d_model, d_head)
            vK_row = alpha * (K0 @ Omega)

            vQ_pt = vQ_row.transpose(-1, -2).contiguous().view(d_model, d_model).to(dtype=dtype)
            vK_pt = vK_row.transpose(-1, -2).contiguous().view(d_model, d_model).to(dtype=dtype)

            optimizer.state[attn.q_proj.weight]["momentum_buffer"] = vQ_pt
            optimizer.state[attn.k_proj.weight]["momentum_buffer"] = vK_pt


def run_routh_barrier_decay_check(
    config: GPTConfig,
    init_state_dict: dict[str, torch.Tensor],
    stream: DeterministicTokenStream,
    device: torch.device,
    steps: int = 50,
    lr: float = 3e-3,
    beta: float = 0.9,
    weight_decay: float = 1e-2,
    alpha: float = 2.0,
    max_rel_err_tol: float = 1e-3,
    verify_steps: int = 35,
) -> dict[str, Any]:
    """Sanity Check 2: Inject nonzero O(d_head) angular momentum at step 0 and verify
    ||S_k||_F / ||S_0||_F == beta^k decays geometrically on real Transformer minibatches.
    """
    _set_strict_fp32_mode()
    cfg = copy.deepcopy(config)
    cfg.exact_math_attn = True
    model = ExactSymmetryGPT(cfg).to(device=device, dtype=torch.float32)
    model.load_state_dict(copy.deepcopy(init_state_dict))
    model.train()

    opt = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=beta,
        dampening=0.0,
        weight_decay=weight_decay,
    )
    inject_gauge_angular_momentum(model, opt, alpha=alpha, seed=2026)

    Q_prev, K_prev, _, _ = extract_model_qkvo_tensors(model, dtype=torch.float64)

    history = []
    s0_mean: float | None = None
    max_abs_err_verify = 0.0

    for step in range(steps):
        xb, yb = stream.get_batch(step, device)
        opt.zero_grad(set_to_none=True)
        _, loss = model(xb, targets=yb)
        assert loss is not None
        loss.backward()
        opt.step()

        Q_curr, K_curr, _, _ = extract_model_qkvo_tensors(model, dtype=torch.float64)
        s_qk = compute_routh_angular_momentum(Q_prev, K_prev, Q_curr, K_curr)["frob"]
        mean_s = float(s_qk.mean().item())
        if s0_mean is None:
            s0_mean = mean_s
        ratio = mean_s / max(s0_mean, 1e-30)
        theory = beta**step
        abs_err = abs(ratio - theory)
        if step < verify_steps:
            max_abs_err_verify = max(max_abs_err_verify, abs_err)

        history.append(
            {
                "step": step,
                "mean_S_frob": mean_s,
                "ratio": ratio,
                "theory_beta_k": theory,
                "abs_err": abs_err,
            }
        )
        Q_prev, K_prev = Q_curr, K_curr

    # Fit log-linear decay slope to verify fitted beta
    ks = np.arange(verify_steps, dtype=float)
    log_ratios = np.log(np.clip([h["ratio"] for h in history[:verify_steps]], 1e-30, None))
    fitted_log_beta = float(np.polyfit(ks, log_ratios, 1)[0])
    fitted_beta = float(np.exp(fitted_log_beta))

    passed = (
        s0_mean is not None
        and s0_mean > 1e-4
        and max_abs_err_verify < max_rel_err_tol
        and abs(fitted_beta - beta) < 1e-3
    )
    return {
        "name": "routh_barrier_decay_fp32",
        "passed": passed,
        "steps": steps,
        "verify_steps": verify_steps,
        "lr": lr,
        "beta": beta,
        "weight_decay": weight_decay,
        "alpha": alpha,
        "S0_mean_frob": s0_mean,
        "fitted_beta": fitted_beta,
        "max_abs_err_verify": max_abs_err_verify,
        "history": history,
    }


def _build_optimizer(
    optimizer_name: str,
    model: ExactSymmetryGPT,
    lr: float,
    weight_decay: float,
    sgd_beta: float = 0.9,
) -> Any:
    if optimizer_name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=sgd_beta,
            dampening=0.0,
            weight_decay=weight_decay,
        )
    if optimizer_name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=weight_decay,
        )
    if optimizer_name == "muon":
        muon_params, adamw_params = model.get_muon_and_adamw_param_groups()
        return MuonWithAuxAdamW(
            muon_params=muon_params,
            adamw_params=adamw_params,
            lr=lr,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            weight_decay=weight_decay,
            adamw_lr=0.1 * lr,
            adamw_betas=(0.9, 0.95),
            adamw_weight_decay=weight_decay,
        )
    raise ValueError(f"Unknown optimizer_name: {optimizer_name}")


def run_fixed_state_lr_scaling_probe(
    config: GPTConfig,
    init_state_dict: dict[str, torch.Tensor],
    stream: DeterministicTokenStream,
    device: torch.device,
    lr_grid: dict[str, list[float]],
    probe_steps: int = 10,
) -> dict[str, Any]:
    """Fixed-state float64 LR-scaling probe (wd=0.0 across all 3 optimizers, 10 identical
    batches) to isolate pure discretization scaling ||Delta C_k||_F ~ eta^p cleanly
    well above floating-point rounding floors even at eta=1e-3.
    """
    _set_strict_fp32_mode()
    cfg = copy.deepcopy(config)
    cfg.exact_math_attn = True

    results: dict[str, Any] = {}
    for opt_name, lrs in lr_grid.items():
        points = []
        for lr in lrs:
            model = ExactSymmetryGPT(cfg).to(device=device, dtype=torch.float64)
            model.load_state_dict(
                {k: v.to(dtype=torch.float64) for k, v in init_state_dict.items()}
            )
            model.train()
            opt = _build_optimizer(opt_name, model, lr=lr, weight_decay=0.0)

            Q_prev, K_prev, _, _ = extract_model_qkvo_tensors(model, dtype=torch.float64)
            C_prev = compute_qk_imbalance_device(Q_prev, K_prev)["C"]

            drifts = []
            spins = []
            for step in range(probe_steps):
                xb, yb = stream.get_batch(step, device)
                # Use at most 8 sequences in fp64 probe to keep VRAM < 3 GB on 4090
                if xb.size(0) > 8:
                    xb = xb[:8]
                    yb = yb[:8]
                opt.zero_grad(set_to_none=True)
                _, loss = model(xb, targets=yb)
                assert loss is not None
                loss.backward()
                opt.step()

                Q_curr, K_curr, _, _ = extract_model_qkvo_tensors(model, dtype=torch.float64)
                C_curr = compute_qk_imbalance_device(Q_curr, K_curr)["C"]
                dC = float(compute_imbalance_drift(C_prev, C_curr).mean().item())
                s_val = float(compute_routh_angular_momentum(Q_prev, K_prev, Q_curr, K_curr)["frob"].mean().item())
                drifts.append(dC)
                spins.append(s_val)
                Q_prev, K_prev, C_prev = Q_curr, K_curr, C_curr

            points.append(
                {
                    "lr": lr,
                    "step1_delta_C_qk": drifts[0],
                    "mean_delta_C_qk": float(np.mean(drifts)),
                    "mean_S_qk": float(np.mean(spins)),
                }
            )

        log_lr = np.log10([p["lr"] for p in points])
        log_dC_step1 = np.log10(np.clip([p["step1_delta_C_qk"] for p in points], 1e-30, None))
        log_dC_mean = np.log10(np.clip([p["mean_delta_C_qk"] for p in points], 1e-30, None))
        slope_step1 = float(np.polyfit(log_lr, log_dC_step1, 1)[0])
        slope_mean = float(np.polyfit(log_lr, log_dC_mean, 1)[0])
        results[opt_name] = {
            "points": points,
            "slope_step1": slope_step1,
            "slope_10step_mean": slope_mean,
        }
    return results


# ---------------------------------------------------------------------------
# Controlled Optimizer Training Run
# ---------------------------------------------------------------------------


def run_single_training(
    optimizer_name: str,
    lr: float,
    weight_decay: float,
    config: GPTConfig,
    init_state_dict: dict[str, torch.Tensor],
    stream: DeterministicTokenStream,
    val_input_ids: torch.Tensor,
    val_targets: torch.Tensor,
    device: torch.device,
    total_steps: int = 6000,
    log_every: int = 50,
    use_bf16: bool = True,
    grad_clip: float = 1.0,
) -> dict[str, Any]:
    """Run one controlled training trajectory with exact per-step tracking of
    ||Delta C_k||_F and ||S_k||_F, plus full validation & kurtosis logging every log_every steps.
    """
    if use_bf16 and device.type == "cuda":
        _set_fast_bf16_mode()
    else:
        _set_strict_fp32_mode()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(0)

    t_start = time.time()
    cfg = copy.deepcopy(config)
    cfg.exact_math_attn = not (use_bf16 and device.type == "cuda")
    model = ExactSymmetryGPT(cfg).to(device=device, dtype=torch.float32)
    model.load_state_dict(copy.deepcopy(init_state_dict))
    model.train()

    opt = _build_optimizer(optimizer_name, model, lr=lr, weight_decay=weight_decay)

    Q_prev, K_prev, V_prev, O_prev = extract_model_qkvo_tensors(model, dtype=torch.float64)
    qk_prev = compute_qk_imbalance_device(Q_prev, K_prev)
    vo_prev = compute_vo_imbalance_device(V_prev, O_prev)
    C_qk_prev = qk_prev["C"]
    C_vo_prev = vo_prev["C"]
    C_qk_init = C_qk_prev.clone()
    C_vo_init = C_vo_prev.clone()

    def _eval_and_make_record(
        step: int,
        train_loss_val: float,
        inst_dC_qk: float,
        win_dC_qk: float,
        inst_dC_vo: float,
        inst_S_qk: float,
        win_S_qk: float,
        inst_S_vo: float,
        cum_S_qk: float,
        cum_dC_qk: float,
        qk_dict: dict[str, torch.Tensor],
        vo_dict: dict[str, torch.Tensor],
    ) -> dict[str, Any]:
        act = compute_gpt_activation_metrics(
            model,
            val_input_ids,
            val_targets,
            batch_size=16,
            use_bf16=(use_bf16 and device.type == "cuda"),
        )
        qk_drift_init = float(
            (
                compute_imbalance_drift(C_qk_init, qk_dict["C"])
                / (qk_dict["q_norm_sq"] + qk_dict["k_norm_sq"] + 1e-12)
            )
            .mean()
            .item()
        )
        vo_drift_init = float(
            (
                compute_imbalance_drift(C_vo_init, vo_dict["C"])
                / (vo_dict["v_norm_sq"] + vo_dict["o_norm_sq"] + 1e-12)
            )
            .mean()
            .item()
        )
        # Per-layer summary (mean across heads)
        layer_qk_norm = qk_dict["norm_imbalance"].mean(dim=1).detach().cpu().tolist()
        layer_vo_norm = vo_dict["norm_imbalance"].mean(dim=1).detach().cpu().tolist()
        return {
            "step": step,
            "tokens_seen": step * stream.batch_size * stream.seq_len,
            "train_loss": train_loss_val,
            "val_loss": act["val_loss"],
            "val_ppl": act["val_ppl"],
            "delta_C_qk_inst": inst_dC_qk,
            "delta_C_qk_win_mean": win_dC_qk,
            "delta_C_vo_inst": inst_dC_vo,
            "C_qk_raw_frob": float(qk_dict["raw_frob"].mean().item()),
            "C_qk_norm": float(qk_dict["norm_imbalance"].mean().item()),
            "qk_norm_ratio": float(qk_dict["qk_norm_ratio"].mean().item()),
            "C_vo_raw_frob": float(vo_dict["raw_frob"].mean().item()),
            "C_vo_norm": float(vo_dict["norm_imbalance"].mean().item()),
            "vo_norm_ratio": float(vo_dict["vo_norm_ratio"].mean().item()),
            "qk_drift_from_init_norm": qk_drift_init,
            "vo_drift_from_init_norm": vo_drift_init,
            "S_qk_inst": inst_S_qk,
            "S_qk_win_mean": win_S_qk,
            "S_vo_inst": inst_S_vo,
            "cum_S_qk": cum_S_qk,
            "cum_delta_C_qk": cum_dC_qk,
            "mean_excess_kurtosis": act["mean_excess_kurtosis"],
            "max_excess_kurtosis": act["max_excess_kurtosis"],
            "mean_outlier_ratio": act["mean_outlier_ratio"],
            "max_outlier_ratio": act["max_outlier_ratio"],
            "embed_excess_kurtosis": act["embed_excess_kurtosis"],
            "final_ln_excess_kurtosis": act["final_ln_excess_kurtosis"],
            "layer_excess_kurtosis": [l["excess_kurtosis"] for l in act["per_layer"]],
            "layer_outlier_ratio": [l["outlier_ratio"] for l in act["per_layer"]],
            "layer_C_qk_norm": layer_qk_norm,
            "layer_C_vo_norm": layer_vo_norm,
            "elapsed_sec": round(time.time() - t_start, 2),
        }

    records: list[dict[str, Any]] = []
    # Step 0 baseline
    records.append(
        _eval_and_make_record(
            step=0,
            train_loss_val=float("nan"),
            inst_dC_qk=0.0,
            win_dC_qk=0.0,
            inst_dC_vo=0.0,
            inst_S_qk=0.0,
            win_S_qk=0.0,
            inst_S_vo=0.0,
            cum_S_qk=0.0,
            cum_dC_qk=0.0,
            qk_dict=qk_prev,
            vo_dict=vo_prev,
        )
    )

    cum_S_qk = 0.0
    cum_dC_qk = 0.0
    all_dC_qk_sum = 0.0
    all_S_qk_sum = 0.0
    early_dC_qk_sum = 0.0
    early_dC_qk_count = 0

    win_dC_sum = 0.0
    win_S_sum = 0.0
    win_loss_sum = 0.0
    win_count = 0

    diverged = False
    completed_steps = 0

    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else torch.amp.autocast(device_type=device.type, enabled=False)
    )

    for step in range(1, total_steps + 1):
        xb, yb = stream.get_batch(step - 1, device)
        opt.zero_grad(set_to_none=True)
        with autocast_ctx:
            _, loss = model(xb, targets=yb)
        assert loss is not None
        loss_val = float(loss.item())
        if not math.isfinite(loss_val):
            print(
                f"[warn] {optimizer_name} lr={lr:.1e} diverged (non-finite loss) at step {step}",
                flush=True,
            )
            diverged = True
            break

        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()

        # Vectorized float64 step-to-step symmetry metrics directly on device
        Q_curr, K_curr, V_curr, O_curr = extract_model_qkvo_tensors(model, dtype=torch.float64)
        qk_curr = compute_qk_imbalance_device(Q_curr, K_curr)
        C_qk_curr = qk_curr["C"]

        dC_qk = float(compute_imbalance_drift(C_qk_prev, C_qk_curr).mean().item())
        S_qk = float(
            compute_routh_angular_momentum(Q_prev, K_prev, Q_curr, K_curr)["frob"].mean().item()
        )

        cum_S_qk += S_qk
        cum_dC_qk += dC_qk
        all_dC_qk_sum += dC_qk
        all_S_qk_sum += S_qk
        if step <= 50:
            early_dC_qk_sum += dC_qk
            early_dC_qk_count += 1

        win_dC_sum += dC_qk
        win_S_sum += S_qk
        win_loss_sum += loss_val
        win_count += 1
        completed_steps = step

        should_log = (step == 1) or (step % log_every == 0) or (step == total_steps)
        if should_log:
            vo_curr = compute_vo_imbalance_device(V_curr, O_curr)
            dC_vo = float(compute_imbalance_drift(C_vo_prev, vo_curr["C"]).mean().item())
            S_vo = float(
                compute_vo_routh_angular_momentum(V_prev, O_prev, V_curr, O_curr)["frob"]
                .mean()
                .item()
            )
            rec = _eval_and_make_record(
                step=step,
                train_loss_val=win_loss_sum / max(win_count, 1),
                inst_dC_qk=dC_qk,
                win_dC_qk=win_dC_sum / max(win_count, 1),
                inst_dC_vo=dC_vo,
                inst_S_qk=S_qk,
                win_S_qk=win_S_sum / max(win_count, 1),
                inst_S_vo=S_vo,
                cum_S_qk=cum_S_qk,
                cum_dC_qk=cum_dC_qk,
                qk_dict=qk_curr,
                vo_dict=vo_curr,
            )
            records.append(rec)
            if step % (log_every * 10) == 0 or step == 1 or step == total_steps:
                tel = _query_gpu_telemetry()
                temp_str = f" | {tel['temp_c']}C" if "temp_c" in tel else ""
                vram_str = (
                    f" | peak={tel['peak_allocated_gb']:.2f}GB"
                    if "peak_allocated_gb" in tel
                    else ""
                )
                print(
                    f"[{optimizer_name:5s} lr={lr:.0e}] step {step:4d}/{total_steps} | "
                    f"val={rec['val_loss']:.3f} | dC={rec['delta_C_qk_win_mean']:.2e} | "
                    f"S={rec['S_qk_win_mean']:.2e} | cumS={rec['cum_S_qk']:.3f} | "
                    f"kurt={rec['mean_excess_kurtosis']:.2f}/{rec['max_excess_kurtosis']:.2f} | "
                    f"{rec['elapsed_sec']:.1f}s{vram_str}{temp_str}",
                    flush=True,
                )
                # Thermal safety check
                if tel.get("temp_c", 0) >= 75:
                    print(
                        f"[thermal] GPU temp {tel['temp_c']}C >= 75C; pausing 15s to cool...",
                        flush=True,
                    )
                    time.sleep(15)

            if step > 1:
                win_dC_sum = 0.0
                win_S_sum = 0.0
                win_loss_sum = 0.0
                win_count = 0

        Q_prev, K_prev, V_prev, O_prev = Q_curr, K_curr, V_curr, O_curr
        C_qk_prev = C_qk_curr
        if should_log:
            C_vo_prev = vo_curr["C"]
        else:
            # Update C_vo_prev only right before a log step (step + 1 will be logged)
            if (step + 1 == total_steps) or ((step + 1) % log_every == 0):
                C_vo_prev = compute_vo_imbalance_device(V_curr, O_curr)["C"]

    elapsed = round(time.time() - t_start, 2)
    tel_end = _query_gpu_telemetry()
    if device.type == "cuda":
        del model, opt, Q_prev, K_prev, V_prev, O_prev, C_qk_prev, C_vo_prev, C_qk_init, C_vo_init
        torch.cuda.empty_cache()

    mean_dC_all = all_dC_qk_sum / max(completed_steps, 1)
    mean_S_all = all_S_qk_sum / max(completed_steps, 1)
    mean_dC_early = early_dC_qk_sum / max(early_dC_qk_count, 1)
    best_val_loss = min(r["val_loss"] for r in records)
    final_rec = records[-1]

    return {
        "run_id": f"{optimizer_name}_lr{lr:.0e}",
        "optimizer": optimizer_name,
        "lr": lr,
        "weight_decay": weight_decay,
        "precision": "bf16" if (use_bf16 and device.type == "cuda") else "fp32",
        "total_steps": total_steps,
        "completed_steps": completed_steps,
        "diverged": diverged,
        "elapsed_sec": elapsed,
        "telemetry": tel_end,
        "summary": {
            "final_val_loss": final_rec["val_loss"],
            "best_val_loss": best_val_loss,
            "mean_delta_C_qk_all": mean_dC_all,
            "mean_delta_C_qk_early50": mean_dC_early,
            "mean_S_qk_all": mean_S_all,
            "final_cum_S_qk": final_rec["cum_S_qk"],
            "final_C_qk_norm": final_rec["C_qk_norm"],
            "final_C_vo_norm": final_rec["C_vo_norm"],
            "final_mean_excess_kurtosis": final_rec["mean_excess_kurtosis"],
            "final_max_excess_kurtosis": final_rec["max_excess_kurtosis"],
            "final_mean_outlier_ratio": final_rec["mean_outlier_ratio"],
            "final_max_outlier_ratio": final_rec["max_outlier_ratio"],
        },
        "history": records,
    }


def _write_outputs(payload: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "part_b_runs.json"
    csv_path = out_dir / "part_b_runs.csv"

    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    csv_fields = [
        "run_id",
        "optimizer",
        "lr",
        "weight_decay",
        "step",
        "tokens_seen",
        "train_loss",
        "val_loss",
        "val_ppl",
        "delta_C_qk_inst",
        "delta_C_qk_win_mean",
        "delta_C_vo_inst",
        "C_qk_raw_frob",
        "C_qk_norm",
        "qk_norm_ratio",
        "C_vo_raw_frob",
        "C_vo_norm",
        "vo_norm_ratio",
        "qk_drift_from_init_norm",
        "vo_drift_from_init_norm",
        "S_qk_inst",
        "S_qk_win_mean",
        "S_vo_inst",
        "cum_S_qk",
        "cum_delta_C_qk",
        "mean_excess_kurtosis",
        "max_excess_kurtosis",
        "mean_outlier_ratio",
        "max_outlier_ratio",
        "embed_excess_kurtosis",
        "final_ln_excess_kurtosis",
        "elapsed_sec",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for run in payload.get("runs", []):
            for row in run["history"]:
                flat = {
                    "run_id": run["run_id"],
                    "optimizer": run["optimizer"],
                    "lr": run["lr"],
                    "weight_decay": run["weight_decay"],
                }
                for k in csv_fields[4:]:
                    flat[k] = row.get(k, "")
                writer.writerow(flat)


def main() -> None:
    parser = argparse.ArgumentParser(description="Part B controlled optimizer comparison")
    parser.add_argument("--prepare-data-only", action="store_true", help="Only cache dataset on CPU and exit")
    parser.add_argument("--sanity-only", action="store_true", help="Only run fp32 sanity checks and exit")
    parser.add_argument("--steps", type=int, default=6000, help="Training steps per run")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--seq-len", type=int, default=256, help="Sequence length")
    parser.add_argument("--log-every", type=int, default=50, help="Validation/kurtosis log cadence")
    parser.add_argument("--seed", type=int, default=1337, help="Global RNG seed")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR, help="Output directory")
    parser.add_argument("--allow-non-4090", action="store_true", help="Allow running on non-4090 GPU")
    args = parser.parse_args()

    data_meta = prepare_dataset(
        target_train_tokens=50_000_000,
        target_val_tokens=1_000_000,
        probe_batch_size=64,
        seq_len=args.seq_len,
    )
    if args.prepare_data_only:
        print(f"[data] Ready: {json.dumps(data_meta)}", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _verify_4090_pinning(device, allow_non_4090=args.allow_non_4090)

    train_tokens = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    probe_dict = torch.load(VAL_PROBE_PT, map_location="cpu", weights_only=True)
    val_input_ids = probe_dict["input_ids"]
    val_targets = probe_dict["targets"]

    stream = DeterministicTokenStream(
        train_tokens, batch_size=args.batch_size, seq_len=args.seq_len
    )

    config = GPTConfig(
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
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    init_model = ExactSymmetryGPT(config)
    n_params = init_model.count_parameters(non_embedding=False)
    n_non_emb = init_model.count_parameters(non_embedding=True)
    init_state_dict = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
    del init_model

    print(
        f"[model] ExactSymmetryGPT: {n_params/1e6:.2f}M total params "
        f"({n_non_emb/1e6:.2f}M non-emb) | 6L, d=512, 8H, d_head=64, seq={args.seq_len}",
        flush=True,
    )

    # ---- Mandatory fp32 Physics Sanity Checks ----
    print("\n=== [1/3] Running fp32 Zero-Momentum Exactness Check (50 steps) ===", flush=True)
    sanity_zero = run_zero_momentum_exactness_check(
        config=config,
        init_state_dict=init_state_dict,
        stream=stream,
        device=device,
        steps=50,
        lr=3e-3,
        beta=0.9,
        weight_decay=1e-2,
        tol=1e-5,
    )
    print(
        f"[sanity-1] passed={sanity_zero['passed']} | "
        f"global_max_S_frob={sanity_zero['global_max_S_frob']:.3e} | "
        f"global_max_S_vo_frob={sanity_zero['global_max_S_vo_frob']:.3e}",
        flush=True,
    )
    if not sanity_zero["passed"]:
        raise RuntimeError(
            f"Zero-momentum exactness FAILED: max ||S_k||_F = {sanity_zero['global_max_S_frob']:.3e} >= 1e-5"
        )

    print("\n=== [2/3] Running fp32 Routh Barrier Decay Check (50 steps) ===", flush=True)
    sanity_decay = run_routh_barrier_decay_check(
        config=config,
        init_state_dict=init_state_dict,
        stream=stream,
        device=device,
        steps=50,
        lr=3e-3,
        beta=0.9,
        weight_decay=1e-2,
        alpha=2.0,
    )
    print(
        f"[sanity-2] passed={sanity_decay['passed']} | "
        f"S0={sanity_decay['S0_mean_frob']:.3e} | "
        f"fitted_beta={sanity_decay['fitted_beta']:.6f} (target=0.900000) | "
        f"max_err(0..34)={sanity_decay['max_abs_err_verify']:.3e}",
        flush=True,
    )
    if not sanity_decay["passed"]:
        raise RuntimeError(
            f"Routh barrier decay check FAILED: fitted_beta={sanity_decay['fitted_beta']:.6f}, "
            f"max_err={sanity_decay['max_abs_err_verify']:.3e}"
        )

    lr_grid = {
        "sgd": [1e-3, 3e-3, 1e-2],
        "adamw": [3e-4, 1e-3, 3e-3],
        "muon": [3e-3, 1e-2, 3e-2],
    }

    print("\n=== [3/3] Running fp64 Fixed-State 10-Step LR-Scaling Probe (wd=0.0) ===", flush=True)
    fixed_state_probe = run_fixed_state_lr_scaling_probe(
        config=config,
        init_state_dict=init_state_dict,
        stream=stream,
        device=device,
        lr_grid=lr_grid,
        probe_steps=10,
    )
    for opt_name, res in fixed_state_probe.items():
        print(
            f"[probe] {opt_name:5s}: step1_slope={res['slope_step1']:.3f} | "
            f"10step_mean_slope={res['slope_10step_mean']:.3f}",
            flush=True,
        )

    payload: dict[str, Any] = {
        "meta": {
            "seed": args.seed,
            "total_steps": args.steps,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "log_every": args.log_every,
            "tokens_per_run": args.steps * args.batch_size * args.seq_len,
            "n_params_total": n_params,
            "n_params_non_emb": n_non_emb,
            "config": config.__dict__,
            "dataset": data_meta,
            "device": _query_gpu_telemetry(),
        },
        "sanity_checks": {
            "zero_momentum_exactness": sanity_zero,
            "routh_barrier_decay": sanity_decay,
            "fixed_state_lr_probe": fixed_state_probe,
        },
        "runs": [],
    }
    _write_outputs(payload, args.output_dir)

    if args.sanity_only:
        print("[done] Sanity checks complete and saved.", flush=True)
        return

    # ---- Main 9 Controlled Optimizer Runs ----
    # Run SGD-momentum in strict fp32 so bf16 gradient rounding never contaminates
    # SGD's exact S_k=0 and O(eta^2) conservation across the 6,000-step trajectory;
    # run AdamW and Muon in fast bf16 autocast (fp32 master weights).
    run_specs = [
        ("sgd", 1e-3, 0.0, False),
        ("sgd", 3e-3, 0.0, False),
        ("sgd", 1e-2, 0.0, False),
        ("adamw", 3e-4, 0.01, True),
        ("adamw", 1e-3, 0.01, True),
        ("adamw", 3e-3, 0.01, True),
        ("muon", 3e-3, 0.01, True),
        ("muon", 1e-2, 0.01, True),
        ("muon", 3e-2, 0.01, True),
    ]

    t_all = time.time()
    print(f"\n=== Starting {len(run_specs)} Controlled Optimizer Runs ({args.steps} steps each) ===", flush=True)
    for idx, (opt_name, lr, wd, run_bf16) in enumerate(run_specs, start=1):
        prec_label = "bf16" if (run_bf16 and device.type == "cuda") else "fp32"
        print(
            f"\n--- Run {idx}/{len(run_specs)}: {opt_name} | lr={lr:.0e} | wd={wd} | {prec_label} ---",
            flush=True,
        )
        run_res = run_single_training(
            optimizer_name=opt_name,
            lr=lr,
            weight_decay=wd,
            config=config,
            init_state_dict=init_state_dict,
            stream=stream,
            val_input_ids=val_input_ids,
            val_targets=val_targets,
            device=device,
            total_steps=args.steps,
            log_every=args.log_every,
            use_bf16=(run_bf16 and device.type == "cuda"),
            grad_clip=1.0,
        )
        payload["runs"].append(run_res)
        _write_outputs(payload, args.output_dir)

    payload["meta"]["total_wall_sec"] = round(time.time() - t_all, 2)
    _write_outputs(payload, args.output_dir)
    print(
        f"\n[done] All {len(run_specs)} runs finished in {payload['meta']['total_wall_sec']/60:.1f} min. "
        f"Saved to {args.output_dir / 'part_b_runs.json'} and {args.output_dir / 'part_b_runs.csv'}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
