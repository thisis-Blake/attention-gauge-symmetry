"""Unit tests for Part B: ExactSymmetryGPT, Routhian angular momentum S_k,
50-step fp32 zero-momentum exactness, 50-step fp32 Routh barrier beta^k decay,
O(eta^2) vs O(eta) LR scaling, Muon Newton-Schulz, and end-to-end plotting smoke.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from metrics import (
    compute_gpt_activation_metrics,
    compute_qk_imbalance_device,
    compute_vo_imbalance_device,
    extract_gpt_attention_weights,
    extract_model_qkvo_tensors,
)
from model import ExactSymmetryGPT, GPTConfig
from part_b_train import (
    DeterministicTokenStream,
    MuonWithAuxAdamW,
    _write_outputs,
    run_fixed_state_lr_scaling_probe,
    run_routh_barrier_decay_check,
    run_single_training,
    run_zero_momentum_exactness_check,
    zeropower_via_newtonschulz5,
)
from plot_part_b import (
    plot_lr_scaling,
    plot_per_layer_kurtosis,
    plot_routh_spin,
    plot_symmetry_vs_outliers,
)


def _tiny_config(use_rope: bool = False, exact_math_attn: bool = True) -> GPTConfig:
    return GPTConfig(
        vocab_size=256,
        seq_len=32,
        n_layer=2,
        n_head=4,
        d_model=64,
        mlp_ratio=4,
        use_rope=use_rope,
        attn_bias=False,
        mlp_bias=False,
        dropout=0.0,
        tie_weights=True,
        init_std=0.04,
        exact_math_attn=exact_math_attn,
    )


def _make_synthetic_stream(n_tokens: int = 8192, vocab_size: int = 256, batch_size: int = 8, seq_len: int = 32):
    rng = np.random.default_rng(12345)
    toks = rng.integers(0, vocab_size, size=n_tokens, dtype=np.uint16)
    return DeterministicTokenStream(toks, batch_size=batch_size, seq_len=seq_len)


def test_exact_symmetry_gpt_full_config_and_gl_invariance():
    """Verify full 6-layer d=512 config builds cleanly, and verify exact GL(d_head)
    gauge invariance of QK and VO projections in ExactSymmetryGPT (float64).
    """
    full_cfg = GPTConfig()
    full_model = ExactSymmetryGPT(full_cfg)
    assert full_cfg.n_layer == 6
    assert full_cfg.d_model == 512
    assert full_cfg.n_head == 8
    assert full_cfg.d_head == 64
    assert full_cfg.vocab_size == 50257
    assert full_cfg.seq_len == 256
    assert full_model.wpe is not None
    for block in full_model.blocks:
        assert block.attn.q_proj.bias is None
        assert block.attn.k_proj.bias is None
        assert block.attn.v_proj.bias is None
        assert block.attn.o_proj.bias is None
    total_params = full_model.count_parameters(non_embedding=False)
    assert 25_000_000 <= total_params <= 55_000_000

    # Test exact GL(d_head) gauge invariance in float64 on tiny model
    torch.manual_seed(7)
    cfg = _tiny_config(use_rope=False, exact_math_attn=True)
    model = ExactSymmetryGPT(cfg).double().eval()
    x_ids = torch.randint(0, cfg.vocab_size, (3, 16), dtype=torch.long)
    y_ids = torch.randint(0, cfg.vocab_size, (3, 16), dtype=torch.long)

    with torch.no_grad():
        logits0, loss0 = model(x_ids, targets=y_ids)

    # Apply random invertible GL(d_head) transforms per (layer, head):
    #   Q_h -> Q_h @ A_h, K_h -> K_h @ A_h^{-T}
    #   V_h -> V_h @ B_h, O_h -> B_h^{-1} @ O_h
    gen = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for block in model.blocks:
            attn = block.attn
            w = extract_gpt_attention_weights(attn, dtype=torch.float64)
            H, D_m, D_h = w.num_heads, w.hidden_size, w.head_dim

            # Well-conditioned random invertible matrices A, B = I + 0.3 * randn
            A = torch.eye(D_h, dtype=torch.float64).unsqueeze(0) + 0.3 * torch.randn(
                (H, D_h, D_h), generator=gen, dtype=torch.float64
            )
            A_inv_T = torch.linalg.inv(A).transpose(-1, -2)

            B = torch.eye(D_h, dtype=torch.float64).unsqueeze(0) + 0.3 * torch.randn(
                (H, D_h, D_h), generator=gen, dtype=torch.float64
            )
            B_inv = torch.linalg.inv(B)

            Q_new = w.Q @ A
            K_new = w.K @ A_inv_T
            V_new = w.V @ B
            O_new = B_inv @ w.O

            attn.q_proj.weight.copy_(Q_new.transpose(-1, -2).contiguous().view(D_m, D_m))
            attn.k_proj.weight.copy_(K_new.transpose(-1, -2).contiguous().view(D_m, D_m))
            attn.v_proj.weight.copy_(V_new.transpose(-1, -2).contiguous().view(D_m, D_m))
            attn.o_proj.weight.copy_(O_new.permute(2, 0, 1).contiguous().view(D_m, D_m))

        logits1, loss1 = model(x_ids, targets=y_ids)

    assert (logits1 - logits0).abs().max().item() < 1e-11
    assert abs(loss1.item() - loss0.item()) < 1e-12


def test_extracted_weights_reproduce_attention_forward():
    """Verify extract_gpt_attention_weights reproduces ExactSymmetryAttention forward to <1e-5."""
    torch.manual_seed(42)
    cfg = _tiny_config(use_rope=False, exact_math_attn=True)
    model = ExactSymmetryGPT(cfg).eval()
    attn = model.blocks[0].attn

    x = torch.randn((2, 12, cfg.d_model), dtype=torch.float32)
    with torch.no_grad():
        real_out = attn(x, causal_mask=model.causal_mask)
        w = extract_gpt_attention_weights(attn, dtype=torch.float32)
        q = torch.einsum("btm,hmd->bhtd", x, w.Q)
        k = torch.einsum("btm,hmd->bhtd", x, w.K)
        v = torch.einsum("btm,hmd->bhtd", x, w.V)
        logits = torch.matmul(q, k.transpose(-1, -2)) * attn.scaling
        logits = logits.masked_fill(model.causal_mask[:12, :12], float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        ctx = torch.matmul(probs, v)
        man_out = torch.einsum("bhtd,hdm->btm", ctx, w.O)

    assert (man_out - real_out).abs().max().item() < 1e-5

    # Also check balanced init (QK and VO norm ratios near 1.0)
    Q, K, V, O = extract_model_qkvo_tensors(model, dtype=torch.float64)
    qk = compute_qk_imbalance_device(Q, K)
    vo = compute_vo_imbalance_device(V, O)
    assert 0.85 < qk["qk_norm_ratio"].mean().item() < 1.15
    assert 0.85 < vo["vo_norm_ratio"].mean().item() < 1.15


def test_mandatory_sanity_1_zero_momentum_exactness_50_steps_fp32():
    """Mandatory Sanity Check 1: 50 steps of fp32 heavy-ball SGD-momentum (beta=0.9,
    zero-init momentum buffer, coupled L2). ||S_k||_F must stay < 1e-5 on every step.
    """
    torch.manual_seed(1337)
    cfg = _tiny_config(use_rope=False, exact_math_attn=True)
    model = ExactSymmetryGPT(cfg)
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stream = _make_synthetic_stream()

    res = run_zero_momentum_exactness_check(
        config=cfg,
        init_state_dict=init_sd,
        stream=stream,
        device=torch.device("cpu"),
        steps=50,
        lr=1e-2,
        beta=0.9,
        weight_decay=1e-2,
        tol=1e-5,
    )
    assert res["passed"], f"Zero-momentum check failed: max_S={res['global_max_S_frob']:.3e}"
    assert res["global_max_S_frob"] < 1e-5
    assert res["global_max_S_vo_frob"] < 1e-5
    assert len(res["history"]) == 50


def test_mandatory_sanity_2_routh_barrier_decay_50_steps_fp32():
    """Mandatory Sanity Check 2: Inject nonzero O(d_head) gauge angular momentum at step 0
    and verify ||S_k||_F / ||S_0||_F == beta^k decays geometrically across 50 fp32 steps.
    """
    torch.manual_seed(1337)
    cfg = _tiny_config(use_rope=False, exact_math_attn=True)
    model = ExactSymmetryGPT(cfg)
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stream = _make_synthetic_stream()

    res = run_routh_barrier_decay_check(
        config=cfg,
        init_state_dict=init_sd,
        stream=stream,
        device=torch.device("cpu"),
        steps=50,
        lr=5e-3,
        beta=0.9,
        weight_decay=1e-2,
        alpha=2.0,
        max_rel_err_tol=1e-3,
        verify_steps=35,
    )
    assert res["passed"], (
        f"Routh barrier decay failed: fitted_beta={res['fitted_beta']:.6f}, "
        f"max_err={res['max_abs_err_verify']:.3e}"
    )
    assert abs(res["fitted_beta"] - 0.9) < 1e-3
    assert res["max_abs_err_verify"] < 1e-4


def test_lr_scaling_sgd_o_eta2_vs_adamw_muon_o_eta1():
    """Verify SGD-momentum drifts at O(eta^2) (slope ~ 2.0) while AdamW and Muon drift
    at O(eta) (slope ~ 1.0), and only AdamW/Muon inject nonzero S_k.
    """
    torch.manual_seed(2026)
    cfg = _tiny_config(use_rope=False, exact_math_attn=True)
    model = ExactSymmetryGPT(cfg)
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stream = _make_synthetic_stream()

    lr_grid = {
        "sgd": [1e-3, 3e-3, 1e-2],
        "adamw": [3e-4, 1e-3, 3e-3],
        "muon": [3e-3, 1e-2, 3e-2],
    }
    probe = run_fixed_state_lr_scaling_probe(
        config=cfg,
        init_state_dict=init_sd,
        stream=stream,
        device=torch.device("cpu"),
        lr_grid=lr_grid,
        probe_steps=8,
    )

    assert 1.95 < probe["sgd"]["slope_step1"] < 2.05, f"SGD step1 slope={probe['sgd']['slope_step1']}"
    assert 1.85 < probe["sgd"]["slope_10step_mean"] < 2.15, f"SGD 8-step slope={probe['sgd']['slope_10step_mean']}"
    assert 0.90 < probe["adamw"]["slope_step1"] < 1.15, f"AdamW step1 slope={probe['adamw']['slope_step1']}"
    assert 0.90 < probe["muon"]["slope_step1"] < 1.15, f"Muon step1 slope={probe['muon']['slope_step1']}"

    # Routhian angular momentum separation: SGD ~ 0, AdamW & Muon >> 1e-4
    sgd_s = max(p["mean_S_qk"] for p in probe["sgd"]["points"])
    adam_s = min(p["mean_S_qk"] for p in probe["adamw"]["points"])
    muon_s = min(p["mean_S_qk"] for p in probe["muon"]["points"])
    assert sgd_s < 1e-5
    assert adam_s > 1e-4
    assert muon_s > 1e-4


def test_newton_schulz_and_muon_step():
    """Verify Newton-Schulz polar factor yields near-orthonormal rows/cols and Muon updates cleanly."""
    torch.manual_seed(0)
    for shape in [(32, 32), (64, 16), (16, 64)]:
        G = torch.randn(shape, dtype=torch.float32)
        X = zeropower_via_newtonschulz5(G, steps=5)
        assert X.shape == G.shape
        gram = (X.T @ X) if shape[0] >= shape[1] else (X @ X.T)
        svs = torch.linalg.eigvalsh(gram).sqrt()
        # 5-step quintic NS maps singular values into ~[0.7, 1.3] around 1.0
        assert svs.min().item() > 0.55
        assert svs.max().item() < 1.35

    cfg = _tiny_config(use_rope=False, exact_math_attn=True)
    model = ExactSymmetryGPT(cfg)
    muon_p, adamw_p = model.get_muon_and_adamw_param_groups()
    assert len(muon_p) == cfg.n_layer * 6  # Q, K, V, O, fc1, fc2 per layer
    assert len(adamw_p) > 0

    opt = MuonWithAuxAdamW(muon_p, adamw_p, lr=1e-2, weight_decay=0.01)
    x = torch.randint(0, cfg.vocab_size, (4, 16))
    y = torch.randint(0, cfg.vocab_size, (4, 16))
    _, loss0 = model(x, targets=y)
    for _ in range(5):
        opt.zero_grad()
        _, loss = model(x, targets=y)
        loss.backward()
        opt.step()
    _, loss1 = model(x, targets=y)
    assert loss1.item() < loss0.item()


def test_end_to_end_training_and_plotting_smoke(tmp_path: Path):
    """End-to-end CPU smoke test of run_single_training, JSON/CSV serialization, and all 3 plots."""
    torch.manual_seed(42)
    cfg = _tiny_config(use_rope=False, exact_math_attn=True)
    model = ExactSymmetryGPT(cfg)
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stream = _make_synthetic_stream()
    val_x, val_y = stream.get_batch(10, torch.device("cpu"))

    sanity_zero = run_zero_momentum_exactness_check(
        cfg, init_sd, stream, torch.device("cpu"), steps=6, lr=5e-3, beta=0.9, weight_decay=1e-2
    )
    sanity_decay = run_routh_barrier_decay_check(
        cfg, init_sd, stream, torch.device("cpu"), steps=8, lr=5e-3, beta=0.9, weight_decay=1e-2, verify_steps=6
    )
    lr_grid = {
        "sgd": [1e-3, 1e-2],
        "adamw": [3e-4, 3e-3],
        "muon": [3e-3, 3e-2],
    }
    probe = run_fixed_state_lr_scaling_probe(
        cfg, init_sd, stream, torch.device("cpu"), lr_grid=lr_grid, probe_steps=3
    )

    runs = []
    for opt_name, lrs in lr_grid.items():
        wd = 0.0 if opt_name == "sgd" else 0.01
        for lr in lrs:
            runs.append(
                run_single_training(
                    optimizer_name=opt_name,
                    lr=lr,
                    weight_decay=wd,
                    config=cfg,
                    init_state_dict=init_sd,
                    stream=stream,
                    val_input_ids=val_x,
                    val_targets=val_y,
                    device=torch.device("cpu"),
                    total_steps=4,
                    log_every=2,
                    use_bf16=False,
                )
            )

    payload = {
        "meta": {"seed": 42, "total_steps": 4},
        "sanity_checks": {
            "zero_momentum_exactness": sanity_zero,
            "routh_barrier_decay": sanity_decay,
            "fixed_state_lr_probe": probe,
        },
        "runs": runs,
    }
    _write_outputs(payload, tmp_path)
    assert (tmp_path / "part_b_runs.json").exists()
    assert (tmp_path / "part_b_runs.csv").exists()

    p1 = tmp_path / "part_b_lr_scaling.png"
    p2 = tmp_path / "part_b_routh_spin.png"
    p3 = tmp_path / "part_b_symmetry_vs_outliers.png"
    p4 = tmp_path / "part_b_per_layer_kurtosis.png"
    plot_lr_scaling(payload, p1)
    plot_routh_spin(payload, p2)
    plot_symmetry_vs_outliers(payload, p3)
    plot_per_layer_kurtosis(payload, p4)
    assert p1.stat().st_size > 10_000
    assert p2.stat().st_size > 10_000
    assert p3.stat().st_size > 10_000
    assert p4.stat().st_size > 10_000
