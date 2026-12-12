"""Mandatory fp64 unit tests (< 1e-12 tol) for exact tangent-space decomposition,
Horizontal AdamW, balanced-slice retraction, SwiGLU scaling gauge, and O(d_model) RMSNorm.
"""

from __future__ import annotations

import pytest
import torch

from gauge_projection import (
    HorizontalAdamW,
    _bilinear_first_order_change_frob,
    _bilinear_product_diff_frob,
    decompose_qk_step,
    decompose_swiglu_step,
    decompose_vo_step,
    extract_model_swiglu_tensors,
    retract_bilinear_balanced,
    retract_model_balanced_inplace,
    retract_swiglu_balanced,
)
from metrics import (
    compute_qk_imbalance_device,
    compute_routh_angular_momentum,
    compute_vo_imbalance_device,
    extract_model_qkvo_tensors,
)
from model import ExactSymmetryGPT, GPTConfig, RMSNorm


def _pair_inner(a1: torch.Tensor, b1: torch.Tensor, a2: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    return (a1 * a2).sum(dim=(-2, -1)) + (b1 * b2).sum(dim=(-2, -1))


def _make_imbalanced_qk_vo(seed: int = 123, n_head: int = 4, d_m: int = 32, d_h: int = 8):
    gen = torch.Generator().manual_seed(seed)
    Q = torch.randn((n_head, d_m, d_h), generator=gen, dtype=torch.float64)
    K = torch.randn((n_head, d_m, d_h), generator=gen, dtype=torch.float64)
    # Induce strong non-trivial imbalance C_QK != 0 via anisotropic scaling
    scales = torch.linspace(0.3, 3.5, d_h, dtype=torch.float64).view(1, 1, d_h)
    Q = Q * scales
    K = K / scales

    V = torch.randn((n_head, d_m, d_h), generator=gen, dtype=torch.float64) * scales
    O = torch.randn((n_head, d_h, d_m), generator=gen, dtype=torch.float64) / scales.transpose(-1, -2)

    dQ = torch.randn((n_head, d_m, d_h), generator=gen, dtype=torch.float64)
    dK = torch.randn((n_head, d_m, d_h), generator=gen, dtype=torch.float64)
    dV = torch.randn((n_head, d_m, d_h), generator=gen, dtype=torch.float64)
    dO = torch.randn((n_head, d_h, d_m), generator=gen, dtype=torch.float64)
    return Q, K, V, O, dQ, dK, dV, dO


def test_1_qk_vo_swiglu_orthogonality_and_reconstruction_fp64():
    """Verify exact mutual orthogonality (< 1e-12), Pythagorean norm identity (< 1e-12),
    and exact reconstruction Delta = Delta_H + Delta_compact + Delta_noncompact (< 1e-12)
    on BOTH strongly imbalanced (C != 0) and balanced (C = 0) fibers.
    """
    Q, K, V, O, dQ, dK, dV, dO = _make_imbalanced_qk_vo(seed=101)

    for label, (Q_in, K_in, V_in, O_in) in [
        ("imbalanced", (Q, K, V, O)),
        (
            "balanced",
            (
                *retract_bilinear_balanced(Q, K),
                retract_bilinear_balanced(V, O.transpose(-1, -2))[0],
                retract_bilinear_balanced(V, O.transpose(-1, -2))[1].transpose(-1, -2),
            ),
        ),
    ]:
        # --- QK ---
        qk = decompose_qk_step(Q_in, K_in, dQ, dK)
        rec_Q = qk["dQ_H"] + qk["dQ_compact"] + qk["dQ_nc"]
        rec_K = qk["dK_H"] + qk["dK_compact"] + qk["dK_nc"]
        assert (rec_Q - dQ).abs().max().item() < 1e-12, f"{label} QK rec_Q failed"
        assert (rec_K - dK).abs().max().item() < 1e-12, f"{label} QK rec_K failed"

        # Mutual orthogonality normalized by pair norms
        ip_Hc = _pair_inner(qk["dQ_H"], qk["dK_H"], qk["dQ_compact"], qk["dK_compact"]).abs()
        ip_Hnc = _pair_inner(qk["dQ_H"], qk["dK_H"], qk["dQ_nc"], qk["dK_nc"]).abs()
        ip_cnc = _pair_inner(qk["dQ_compact"], qk["dK_compact"], qk["dQ_nc"], qk["dK_nc"]).abs()
        denom = qk["norm_total"].pow(2).clamp_min(1e-30)
        assert (ip_Hc / denom).max().item() < 1e-12, f"{label} QK <H, compact> != 0"
        assert (ip_Hnc / denom).max().item() < 1e-12, f"{label} QK <H, nc> != 0"
        assert (ip_cnc / denom).max().item() < 1e-12, f"{label} QK <compact, nc> != 0"

        # Pythagorean theorem
        pyth = torch.sqrt(qk["norm_H"].pow(2) + qk["norm_compact"].pow(2) + qk["norm_nc"].pow(2))
        assert ((pyth - qk["norm_total"]).abs() / qk["norm_total"]).max().item() < 1e-12

        # On balanced slice C=0, Z = X - Omega must be strictly symmetric
        if label == "balanced":
            Z = qk["Z"]
            sym_err = (Z - Z.transpose(-1, -2)).abs().max().item() / Z.abs().max().item()
            assert sym_err < 1e-12, f"Balanced slice Z not symmetric: {sym_err}"

        # Omega strictly skew-symmetric
        Om = qk["Omega"]
        assert (Om + Om.transpose(-1, -2)).abs().max().item() < 1e-13

        # --- VO ---
        vo = decompose_vo_step(V_in, O_in, dV, dO)
        rec_V = vo["dV_H"] + vo["dV_compact"] + vo["dV_nc"]
        rec_O = vo["dO_H"] + vo["dO_compact"] + vo["dO_nc"]
        assert (rec_V - dV).abs().max().item() < 1e-12
        assert (rec_O - dO).abs().max().item() < 1e-12

        ip_Hc_v = _pair_inner(vo["dV_H"], vo["dO_H"], vo["dV_compact"], vo["dO_compact"]).abs()
        ip_Hnc_v = _pair_inner(vo["dV_H"], vo["dO_H"], vo["dV_nc"], vo["dO_nc"]).abs()
        ip_cnc_v = _pair_inner(vo["dV_compact"], vo["dO_compact"], vo["dV_nc"], vo["dO_nc"]).abs()
        denom_v = vo["norm_total"].pow(2).clamp_min(1e-30)
        assert (ip_Hc_v / denom_v).max().item() < 1e-12
        assert (ip_Hnc_v / denom_v).max().item() < 1e-12
        assert (ip_cnc_v / denom_v).max().item() < 1e-12

    # --- SwiGLU R_+^{d_ff} ---
    gen = torch.Generator().manual_seed(202)
    W_up = torch.randn((3, 64, 32), generator=gen, dtype=torch.float64)
    W_down = torch.randn((3, 32, 64), generator=gen, dtype=torch.float64)
    ch_scale = torch.linspace(0.2, 5.0, 64, dtype=torch.float64)
    W_up = W_up * ch_scale.view(1, 64, 1)
    W_down = W_down / ch_scale.view(1, 1, 64)
    dW_up = torch.randn((3, 64, 32), generator=gen, dtype=torch.float64)
    dW_down = torch.randn((3, 32, 64), generator=gen, dtype=torch.float64)

    mlp = decompose_swiglu_step(W_up, W_down, dW_up, dW_down)
    assert ((mlp["dW_up_H"] + mlp["dW_up_nc"]) - dW_up).abs().max().item() < 1e-12
    assert ((mlp["dW_down_H"] + mlp["dW_down_nc"]) - dW_down).abs().max().item() < 1e-12
    ip_mlp = (mlp["dW_up_H"] * mlp["dW_up_nc"]).sum(dim=(-2, -1)) + (
        mlp["dW_down_H"] * mlp["dW_down_nc"]
    ).sum(dim=(-2, -1))
    assert (ip_mlp.abs() / mlp["norm_total"].pow(2)).max().item() < 1e-12
    pyth_mlp = torch.sqrt(mlp["norm_H"].pow(2) + mlp["norm_nc"].pow(2))
    assert ((pyth_mlp - mlp["norm_total"]).abs() / mlp["norm_total"]).max().item() < 1e-12


def test_2_first_order_functional_invariance_and_horizontal_completeness_fp64():
    """Verify perturbing along pure Delta_compact or Delta_noncompact changes Q K^T, V O,
    and SwiGLU(x) by O(eps^2) (< 1e-12 at eps=1e-7), while Delta_H captures 100% of
    the first-order functional change.
    """
    eps = 1e-7
    Q, K, V, O, dQ, dK, dV, dO = _make_imbalanced_qk_vo(seed=303)
    qk = decompose_qk_step(Q, K, dQ, dK)
    vo = decompose_vo_step(V, O, dV, dO)

    M_qk0 = Q @ K.transpose(-1, -2)
    M_vo0 = V @ O

    # Pure compact & pure non-compact perturbations change QK^T and VO by O(eps^2) < 1e-12
    M_qk_c = (Q + eps * qk["dQ_compact"]) @ (K + eps * qk["dK_compact"]).transpose(-1, -2)
    M_qk_nc = (Q + eps * qk["dQ_nc"]) @ (K + eps * qk["dK_nc"]).transpose(-1, -2)
    assert (M_qk_c - M_qk0).abs().max().item() < 1e-12
    assert (M_qk_nc - M_qk0).abs().max().item() < 1e-12

    M_vo_c = (V + eps * vo["dV_compact"]) @ (O + eps * vo["dO_compact"])
    M_vo_nc = (V + eps * vo["dV_nc"]) @ (O + eps * vo["dO_nc"])
    assert (M_vo_c - M_vo0).abs().max().item() < 1e-12
    assert (M_vo_nc - M_vo0).abs().max().item() < 1e-12

    # First-order functional change of total step == first-order functional change of Delta_H
    dM_qk_total = dQ @ K.transpose(-1, -2) + Q @ dK.transpose(-1, -2)
    dM_qk_H = qk["dQ_H"] @ K.transpose(-1, -2) + Q @ qk["dK_H"].transpose(-1, -2)
    assert (dM_qk_H - dM_qk_total).abs().max().item() / dM_qk_total.abs().max().item() < 1e-12

    dM_vo_total = dV @ O + V @ dO
    dM_vo_H = vo["dV_H"] @ O + V @ vo["dO_H"]
    assert (dM_vo_H - dM_vo_total).abs().max().item() / dM_vo_total.abs().max().item() < 1e-12

    # Fast Gram functional-change norms match direct d_m x d_m Frobenius norms to < 1e-12
    direct_fo = torch.linalg.matrix_norm(dM_qk_total, ord="fro")
    fast_fo = _bilinear_first_order_change_frob(Q, K, dQ, dK)
    assert ((fast_fo - direct_fo).abs() / direct_fo).max().item() < 1e-12

    direct_fin = torch.linalg.matrix_norm((Q + dQ) @ (K + dK).transpose(-1, -2) - M_qk0, ord="fro")
    fast_fin = _bilinear_product_diff_frob(Q, K, Q + dQ, K + dK)
    assert ((fast_fin - direct_fin).abs() / direct_fin).max().item() < 1e-12

    # SwiGLU first-order invariance along dW_nc
    gen = torch.Generator().manual_seed(404)
    x = torch.randn((4, 32), generator=gen, dtype=torch.float64)
    W_gate = torch.randn((48, 32), generator=gen, dtype=torch.float64)
    W_up = torch.randn((48, 32), generator=gen, dtype=torch.float64)
    W_down = torch.randn((32, 48), generator=gen, dtype=torch.float64)
    dW_up = torch.randn((48, 32), generator=gen, dtype=torch.float64)
    dW_down = torch.randn((32, 48), generator=gen, dtype=torch.float64)

    dec = decompose_swiglu_step(W_up, W_down, dW_up, dW_down)
    g = torch.nn.functional.silu(x @ W_gate.T)
    y0 = (g * (x @ W_up.T)) @ W_down.T
    y_nc = (g * (x @ (W_up + eps * dec["dW_up_nc"]).T)) @ (W_down + eps * dec["dW_down_nc"]).T
    assert (y_nc - y0).abs().max().item() < 1e-12

    # Horizontal captures 100% of first-order SwiGLU output change
    dy_total = (g * (x @ dW_up.T)) @ W_down.T + (g * (x @ W_up.T)) @ dW_down.T
    dy_H = (g * (x @ dec["dW_up_H"].T)) @ W_down.T + (g * (x @ W_up.T)) @ dec["dW_down_H"].T
    assert (dy_H - dy_total).abs().max().item() / dy_total.abs().max().item() < 1e-12


def test_3_raw_loss_gradient_is_strictly_horizontal_fp64():
    """Verify raw loss gradient nabla L on full ExactSymmetryGPT (SwiGLU + GELU) satisfies
    ||proj_vertical(nabla L)|| / ||nabla L|| < 1e-12 for Attention QK, VO, and SwiGLU up/down.
    """
    for mlp_type in ("gelu", "swiglu"):
        torch.manual_seed(555)
        cfg = GPTConfig(
            vocab_size=128,
            seq_len=16,
            n_layer=2,
            n_head=4,
            d_model=32,
            mlp_ratio=4,
            use_rope=False,
            attn_bias=False,
            mlp_bias=False,
            tie_weights=True,
            init_std=0.1,
            exact_math_attn=True,
            mlp_type=mlp_type,
        )
        model = ExactSymmetryGPT(cfg).double().train()

        # Deliberately apply a strong non-compact gauge warp first so C_QK, C_VO, c_mlp != 0
        with torch.no_grad():
            Q, K, V, O = extract_model_qkvo_tensors(model, dtype=torch.float64)
            scales = torch.linspace(0.4, 2.5, cfg.d_head, dtype=torch.float64).view(1, 1, 1, cfg.d_head)
            for idx, block in enumerate(model.blocks):
                attn = block.attn
                d_m = attn.d_model
                attn.q_proj.weight.copy_((Q[idx] * scales[0]).transpose(-1, -2).contiguous().view(d_m, d_m))
                attn.k_proj.weight.copy_((K[idx] / scales[0]).transpose(-1, -2).contiguous().view(d_m, d_m))
                attn.v_proj.weight.copy_((V[idx] * scales[0]).transpose(-1, -2).contiguous().view(d_m, d_m))
                attn.o_proj.weight.copy_(
                    (O[idx] / scales[0].transpose(-1, -2)).permute(2, 0, 1).contiguous().view(d_m, d_m)
                )

        x = torch.randint(0, cfg.vocab_size, (3, 12), dtype=torch.long)
        y = torch.randint(0, cfg.vocab_size, (3, 12), dtype=torch.long)
        _, loss = model(x, targets=y)
        assert loss is not None
        loss.backward()

        Q, K, V, O = extract_model_qkvo_tensors(model, dtype=torch.float64)
        gQs, gKs, gVs, gOs = [], [], [], []
        for block in model.blocks:
            attn = block.attn
            H, D_h, D_m = attn.n_head, attn.d_head, attn.d_model
            gQs.append(attn.q_proj.weight.grad.detach().view(H, D_h, D_m).transpose(-1, -2))
            gKs.append(attn.k_proj.weight.grad.detach().view(H, D_h, D_m).transpose(-1, -2))
            gVs.append(attn.v_proj.weight.grad.detach().view(H, D_h, D_m).transpose(-1, -2))
            gOs.append(attn.o_proj.weight.grad.detach().view(D_m, H, D_h).permute(1, 2, 0))
        gQ, gK, gV, gO = torch.stack(gQs), torch.stack(gKs), torch.stack(gVs), torch.stack(gOs)

        qk_dec = decompose_qk_step(Q, K, gQ, gK)
        vo_dec = decompose_vo_step(V, O, gV, gO)
        rel_qk = (qk_dec["norm_vert"] / qk_dec["norm_total"]).max().item()
        rel_vo = (vo_dec["norm_vert"] / vo_dec["norm_total"]).max().item()
        assert rel_qk < 1e-12, f"{mlp_type}: QK raw grad not horizontal: {rel_qk}"
        assert rel_vo < 1e-12, f"{mlp_type}: VO raw grad not horizontal: {rel_vo}"

        if mlp_type == "swiglu":
            swiglu = extract_model_swiglu_tensors(model, dtype=torch.float64)
            assert swiglu is not None
            W_up, W_down = swiglu
            gU = torch.stack([b.mlp.up_proj.weight.grad.detach() for b in model.blocks])
            gD = torch.stack([b.mlp.down_proj.weight.grad.detach() for b in model.blocks])
            mlp_dec = decompose_swiglu_step(W_up, W_down, gU, gD)
            rel_mlp = (mlp_dec["norm_nc"] / mlp_dec["norm_total"]).max().item()
            assert rel_mlp < 1e-12, f"SwiGLU raw grad not horizontal: {rel_mlp}"


def test_4_routhian_angular_momentum_and_imbalance_gradient_identities_fp64():
    """Verify:
      (a) S(d_H) = 0, S(d_nc) = 0, S(d_compact) = S(d) to < 1e-12.
      (b) Imbalance potential gradient grad(1/4 ||C||_F^2) = (Q C, -K C) lies 100% in V_nc.
    """
    Q, K, _, _, dQ, dK, _, _ = _make_imbalanced_qk_vo(seed=777)
    dec = decompose_qk_step(Q, K, dQ, dK)

    S_total = compute_routh_angular_momentum(Q, K, Q + dQ, K + dK)["S"]
    S_H = compute_routh_angular_momentum(Q, K, Q + dec["dQ_H"], K + dec["dK_H"])["S"]
    S_c = compute_routh_angular_momentum(Q, K, Q + dec["dQ_compact"], K + dec["dK_compact"])["S"]
    S_nc = compute_routh_angular_momentum(Q, K, Q + dec["dQ_nc"], K + dec["dK_nc"])["S"]

    scale = S_total.abs().max().item()
    assert S_H.abs().max().item() / scale < 1e-12
    assert S_nc.abs().max().item() / scale < 1e-12
    assert (S_c - S_total).abs().max().item() / scale < 1e-12

    # Gradient of imbalance potential Phi = 1/4 ||C||_F^2
    C = Q.transpose(-1, -2) @ Q - K.transpose(-1, -2) @ K
    gQ_phi = Q @ C
    gK_phi = -K @ C
    phi_dec = decompose_qk_step(Q, K, gQ_phi, gK_phi)
    assert (phi_dec["norm_H"] / phi_dec["norm_total"]).max().item() < 1e-12
    assert (phi_dec["norm_compact"] / phi_dec["norm_total"]).max().item() < 1e-12
    assert ((phi_dec["norm_nc"] - phi_dec["norm_total"]).abs() / phi_dec["norm_total"]).max().item() < 1e-12
    assert (phi_dec["nc_radial_cos"] - 1.0).abs().max().item() < 1e-12


def test_5_balanced_retraction_and_horizontal_adamw_fp64():
    """Verify exact balanced-slice retraction zeroes C_QK, C_VO, and MLP imbalance with
    < 1e-12 logit invariance, and verify HorizontalAdamW removes exact vertical components.
    """
    torch.manual_seed(888)
    cfg = GPTConfig(
        vocab_size=128,
        seq_len=16,
        n_layer=2,
        n_head=4,
        d_model=32,
        mlp_ratio=4,
        use_rope=False,
        attn_bias=False,
        mlp_bias=False,
        tie_weights=True,
        init_std=0.1,
        exact_math_attn=True,
        mlp_type="swiglu",
    )
    model = ExactSymmetryGPT(cfg).double().eval()
    x = torch.randint(0, cfg.vocab_size, (3, 12), dtype=torch.long)
    y = torch.randint(0, cfg.vocab_size, (3, 12), dtype=torch.long)

    with torch.no_grad():
        logits0, loss0 = model(x, targets=y)
        retract_model_balanced_inplace(model)
        logits1, loss1 = model(x, targets=y)

    assert (logits1 - logits0).abs().max().item() < 1e-12
    assert abs(loss1.item() - loss0.item()) < 1e-12

    Q, K, V, O = extract_model_qkvo_tensors(model, dtype=torch.float64)
    assert compute_qk_imbalance_device(Q, K)["raw_frob"].max().item() < 1e-12
    assert compute_vo_imbalance_device(V, O)["raw_frob"].max().item() < 1e-12
    swiglu = extract_model_swiglu_tensors(model, dtype=torch.float64)
    assert swiglu is not None
    u_n = swiglu[0].pow(2).sum(dim=-1)
    d_n = swiglu[1].transpose(-1, -2).pow(2).sum(dim=-1)
    assert (u_n - d_n).abs().max().item() < 1e-12

    # Check HorizontalAdamW modes actually enforce zero vertical motion on applied step
    for mode in ("horiz_attn", "horiz_attn_mlp", "full_horiz"):
        m = ExactSymmetryGPT(cfg).double().train()
        opt = HorizontalAdamW(m, lr=1e-2, weight_decay=0.01, mode=mode)
        Q0, K0, V0, O0 = extract_model_qkvo_tensors(m, dtype=torch.float64)
        U0, D0 = extract_model_swiglu_tensors(m, dtype=torch.float64)

        opt.zero_grad()
        _, loss = m(x, targets=y)
        loss.backward()
        opt.step()

        Q1, K1, V1, O1 = extract_model_qkvo_tensors(m, dtype=torch.float64)
        U1, D1 = extract_model_swiglu_tensors(m, dtype=torch.float64)
        qk_after = decompose_qk_step(Q0, K0, Q1 - Q0, K1 - K0)
        vo_after = decompose_vo_step(V0, O0, V1 - V0, O1 - O0)
        mlp_after = decompose_swiglu_step(U0, D0, U1 - U0, D1 - D0)

        assert (qk_after["norm_nc"] / qk_after["norm_total"]).max().item() < 1e-12
        assert (vo_after["norm_nc"] / vo_after["norm_total"]).max().item() < 1e-12
        if mode in ("horiz_attn_mlp", "full_horiz"):
            assert (mlp_after["norm_nc"] / mlp_after["norm_total"]).max().item() < 1e-12
        if mode == "full_horiz":
            assert (qk_after["norm_compact"] / qk_after["norm_total"]).max().item() < 1e-12
            assert (vo_after["norm_compact"] / vo_after["norm_total"]).max().item() < 1e-12


def test_6_rmsnorm_orthogonal_equivariance_and_swiglu_param_count_fp64():
    """Verify frozen RMSNorm is exactly O(d_model)-equivariant (< 1e-12) and full SwiGLU
    ExactSymmetryGPT matches ~44.78M params with exact R_+^{d_ff} scaling invariance.
    """
    gen = torch.Generator().manual_seed(999)
    d = 32
    norm = RMSNorm(d, eps=1e-5, freeze=True).double()
    assert not norm.weight.requires_grad
    x = torch.randn((4, 8, d), generator=gen, dtype=torch.float64)
    A = torch.randn((d, d), generator=gen, dtype=torch.float64)
    R, _ = torch.linalg.qr(A)
    y1 = norm(x @ R)
    y2 = norm(x) @ R
    assert (y1 - y2).abs().max().item() < 1e-12

    # Full 6L SwiGLU config matches ~44.78M parameters
    cfg_swi = GPTConfig(mlp_type="swiglu", norm_type="rmsnorm", freeze_norm=True)
    m_swi = ExactSymmetryGPT(cfg_swi)
    n_p = m_swi.count_parameters(non_embedding=False)
    assert 44_500_000 <= n_p <= 45_000_000
    for name, p in m_swi.named_parameters():
        if "ln" in name:
            assert not p.requires_grad
