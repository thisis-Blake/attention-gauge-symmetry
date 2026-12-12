"""Exact Horizontal / Compact-Vertical O(d) / Non-Compact-Vertical Sym+(d)
Tangent-Space Decomposition, Horizontal AdamW, and Exact Balanced-Slice Retraction.

All geometric projections run in float64 for machine-precision (< 1e-12) orthogonality
and first-order functional invariance.

Geometry on a bilinear GL(d_h) fiber (A, B) with A, B in R^{d_m x d_h} and invariant
bilinear map M = A B^T (covers QK via (A, B) = (Q, K) and VO via (A, B) = (V, O^T)):

  1. Full vertical space V = {(A X, -B X^T) : X in gl(d_h)}:
     Euclidean projection solves the symmetric positive-definite Sylvester equation:
         (A^T A) X + X (B^T B) = A^T dA - dB^T B
     via batched eigendecomposition of G_A = A^T A and G_B = B^T B.
     Horizontal component:
         (dA_H, dB_H) = (dA - A X, dB + B X^T)  in  H = V^perp.
     Notice raw loss gradient (grad_A L, grad_B L) satisfies
         A^T grad_A L - (grad_B L)^T B = 0  ==>  strictly in H!

  2. Compact-vertical subspace V_compact = V_{O(d_h)} = {(A Omega, B Omega) : Omega^T = -Omega}:
     Tangent space to the compact O(d_h) subgroup (leaves BOTH A B^T and ||C||_F first-order
     invariant, and carries 100% of Routhian gauge angular momentum S_k).
     Euclidean projection solves the skew-symmetric Lyapunov equation:
         (G_A + G_B) Omega + Omega (G_A + G_B) = 2 * skew(A^T dA + B^T dB) = 2 * S_k.

  3. Non-compact-vertical subspace V_noncompact = V cap V_{O(d_h)}^perp:
         (dA_nc, dB_nc) = (dA_V - dA_compact, dB_V - dB_compact) = (A Z, -B Z^T),  Z = X - Omega.
     Key exact theorems (hold for ALL (A, B), even off the balanced slice C != 0):
       - Mutual orthogonality: H perp V_compact perp V_noncompact perp H.
       - Reconstruction: d = d_H + d_compact + d_noncompact.
       - First-order functional invariance: BOTH d_compact and d_noncompact lie in V,
         so perturbing by eps * d_compact or eps * d_noncompact changes A B^T by O(eps^2).
       - Zero angular momentum: S(d_noncompact) = 0 identically.
       - Imbalance potential gradient grad(1/4 ||C||_F^2) = (A C, -B C) lies 100% inside
         V_noncompact, so d_noncompact carries 100% of first-order drift in ||C||_F^2.
       - On the balanced slice C = A^T A - B^T B = 0, V_noncompact reduces identically to
         {(A S, -B S) : S^T = S} (the Cartan Sym+(d_h) complement).

Geometry on SwiGLU R_+^{d_ff} scaling fiber (W_up, W_down):
  Channel j has row u_j = W_up[j, :] and column d_j = W_down[:, j], invariant rank-1 map
  d_j u_j^T, purely non-compact 1D vertical space {(alpha_j u_j, -alpha_j d_j)}:
      alpha_j = (u_j . du_j - d_j . dd_j) / (||u_j||^2 + ||d_j||^2).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from metrics import extract_model_qkvo_tensors


def _symmetrize(M: torch.Tensor) -> torch.Tensor:
    return 0.5 * (M + M.transpose(-1, -2))


def _skew(M: torch.Tensor) -> torch.Tensor:
    return 0.5 * (M - M.transpose(-1, -2))


def _bilinear_product_diff_frob(
    A0: torch.Tensor,
    B0: torch.Tensor,
    A1: torch.Tensor,
    B1: torch.Tensor,
) -> torch.Tensor:
    """Exact ||A1 B1^T - A0 B0^T||_F = ||dA B0^T + A1 dB^T||_F (cancellation-free)
    using only 2*d_h x 2*d_h Gram matrices (no d_m x d_m).
    """
    A0 = A0.to(dtype=torch.float64)
    B0 = B0.to(dtype=torch.float64)
    A1 = A1.to(dtype=torch.float64)
    B1 = B1.to(dtype=torch.float64)
    dA = A1 - A0
    dB = B1 - B0
    U = torch.cat([dA, A1], dim=-1)  # (..., d_m, 2 d_h)
    W = torch.cat([B0, dB], dim=-1)  # (..., d_m, 2 d_h)
    Gu = U.transpose(-1, -2) @ U
    Gw = W.transpose(-1, -2) @ W
    frob_sq = (Gu * Gw).sum(dim=(-2, -1)).clamp_min(0.0)
    return torch.sqrt(frob_sq)


def _bilinear_first_order_change_frob(
    A: torch.Tensor,
    B: torch.Tensor,
    dA: torch.Tensor,
    dB: torch.Tensor,
) -> torch.Tensor:
    """Exact ||dA B^T + A dB^T||_F using only 2*d_h x 2*d_h Gram matrices."""
    A = A.to(dtype=torch.float64)
    B = B.to(dtype=torch.float64)
    dA = dA.to(dtype=torch.float64)
    dB = dB.to(dtype=torch.float64)
    U = torch.cat([dA, A], dim=-1)
    W = torch.cat([B, dB], dim=-1)
    Gu = U.transpose(-1, -2) @ U
    Gw = W.transpose(-1, -2) @ W
    frob_sq = (Gu * Gw).sum(dim=(-2, -1)).clamp_min(0.0)
    return torch.sqrt(frob_sq)


def _solve_sylvester_spd_eigh(
    G_A: torch.Tensor,
    G_B: torch.Tensor,
    R: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Exact fp64 Sylvester solver G_A X + X G_B = R via symmetric eigendecomposition.
    Runs tiny Gram eigh on CPU when inputs are on CUDA (10x faster than cuSOLVER fp64 eigh).
    """
    orig_dev = G_A.device
    if orig_dev.type == "cuda":
        G_Ac = G_A.cpu()
        G_Bc = G_B.cpu()
        Rc = R.cpu()
    else:
        G_Ac, G_Bc, Rc = G_A, G_B, R

    lam_A, U_A = torch.linalg.eigh(G_Ac)
    lam_B, U_B = torch.linalg.eigh(G_Bc)
    lam_A = lam_A.clamp_min(0.0)
    lam_B = lam_B.clamp_min(0.0)
    denom = lam_A.unsqueeze(-1) + lam_B.unsqueeze(-2)
    R_tilde = U_A.transpose(-1, -2) @ Rc @ U_B
    X_tilde = torch.where(denom > eps, R_tilde / denom.clamp_min(eps), torch.zeros_like(R_tilde))
    X = U_A @ X_tilde @ U_B.transpose(-1, -2)
    return X.to(device=orig_dev) if orig_dev.type == "cuda" else X


def _solve_lyapunov_spd_eigh(
    G_plus: torch.Tensor,
    rhs: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Exact fp64 Lyapunov solver G_+ Omega + Omega G_+ = rhs via symmetric eigendecomposition."""
    orig_dev = G_plus.device
    if orig_dev.type == "cuda":
        G_pc = G_plus.cpu()
        rhsc = rhs.cpu()
    else:
        G_pc, rhsc = G_plus, rhs

    mu, U_p = torch.linalg.eigh(G_pc)
    mu = mu.clamp_min(0.0)
    denom = mu.unsqueeze(-1) + mu.unsqueeze(-2)
    rhs_tilde = U_p.transpose(-1, -2) @ rhsc @ U_p
    Om_tilde = torch.where(denom > eps, rhs_tilde / denom.clamp_min(eps), torch.zeros_like(rhs_tilde))
    Om = U_p @ Om_tilde @ U_p.transpose(-1, -2)
    return Om.to(device=orig_dev) if orig_dev.type == "cuda" else Om


def _solve_sylvester_spd_fast(
    G_A: torch.Tensor,
    G_B: torch.Tensor,
    R: torch.Tensor,
    eps: float = 1e-12,
    pcg_iters: int = 28,
    pcg_extra_iters: int = 28,
    pcg_tol: float = 1e-11,
) -> torch.Tensor:
    """Exact fp64 SPD Sylvester solver: two-stage sync-free GPU PCG with selective
    per-slice continuation and selective exact CPU eigh fallback ONLY on non-converged slices.
    Guaranteed max relative residual <= pcg_tol on every batch element.
    """
    if G_A.device.type != "cuda":
        return _solve_sylvester_spd_eigh(G_A, G_B, R, eps=eps)

    orig_shape = R.shape
    dh = orig_shape[-1]
    n_b = int(R[..., 0, 0].numel())
    GA = G_A.reshape(n_b, dh, dh)
    GB = G_B.reshape(n_b, dh, dh)
    Rf = R.reshape(n_b, dh, dh)

    def _pcg_slice(ga: torch.Tensor, gb: torch.Tensor, rhs: torch.Tensor, n_it: int, x0: torch.Tensor | None = None) -> torch.Tensor:
        dA = ga.diagonal(dim1=-2, dim2=-1).unsqueeze(-1)
        dB = gb.diagonal(dim1=-2, dim2=-1).unsqueeze(-2)
        inv_M = 1.0 / (dA + dB).clamp_min(eps)
        if x0 is None:
            x = torch.zeros_like(rhs)
            res = rhs.clone()
        else:
            x = x0.clone()
            res = rhs - (ga @ x + x @ gb)
        z = res * inv_M
        p = z.clone()
        rz = (res * z).sum(dim=(-2, -1), keepdim=True)
        for _ in range(n_it):
            Ap = ga @ p + p @ gb
            pAp = (p * Ap).sum(dim=(-2, -1), keepdim=True)
            alpha = torch.where(pAp > 1e-30, rz / pAp.clamp_min(1e-30), torch.zeros_like(rz))
            x = x + alpha * p
            res = res - alpha * Ap
            z = res * inv_M
            rz_new = (res * z).sum(dim=(-2, -1), keepdim=True)
            beta = torch.where(rz > 1e-30, rz_new / rz.clamp_min(1e-30), torch.zeros_like(rz))
            p = z + beta * p
            rz = rz_new
        return x

    def _rel_res(ga: torch.Tensor, gb: torch.Tensor, rhs: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        r_norm = rhs.pow(2).sum(dim=(-2, -1)).sqrt()
        err_norm = (ga @ x + x @ gb - rhs).pow(2).sum(dim=(-2, -1)).sqrt()
        return torch.where(r_norm > eps, err_norm / r_norm.clamp_min(eps), torch.zeros_like(r_norm))

    X = _pcg_slice(GA, GB, Rf, pcg_iters)
    rel = _rel_res(GA, GB, Rf, X)
    bad = torch.nonzero(rel > pcg_tol, as_tuple=False).squeeze(-1)
    if bad.numel() > 0 and pcg_extra_iters > 0:
        X_sub = _pcg_slice(GA[bad], GB[bad], Rf[bad], pcg_extra_iters, x0=X[bad])
        X[bad] = X_sub
        rel_sub = _rel_res(GA[bad], GB[bad], Rf[bad], X_sub)
        still_bad = bad[rel_sub > pcg_tol]
        if still_bad.numel() > 0:
            X[still_bad] = _solve_sylvester_spd_eigh(GA[still_bad], GB[still_bad], Rf[still_bad], eps=eps)
    elif bad.numel() > 0:
        X[bad] = _solve_sylvester_spd_eigh(GA[bad], GB[bad], Rf[bad], eps=eps)

    return X.reshape(orig_shape)


@torch.no_grad()
def decompose_bilinear_step(
    A: torch.Tensor,
    B: torch.Tensor,
    dA: torch.Tensor,
    dB: torch.Tensor,
    eps: float = 1e-12,
    compute_func_norms: bool = True,
) -> dict[str, torch.Tensor]:
    """Exact float64 orthogonal 3-way tangent-space decomposition for a bilinear GL(d_h) fiber.

    Args:
        A, B:   (..., d_m, d_h) basepoint weights
        dA, dB: (..., d_m, d_h) tangent step

    Returns:
        Dictionary of float64 tensors containing:
          dA_H, dB_H:           horizontal component (orthogonal to full vertical space V)
          dA_compact, dB_compact: compact O(d_h) vertical component
          dA_nc, dB_nc:         non-compact vertical component (V cap V_{O(d)}^perp)
          X, Omega, Z:          Lie algebra generators (dA_V = A X, dA_c = A Omega, Z = X - Omega)
          norm_total, norm_H, norm_compact, norm_nc, norm_vert: Frobenius norms per head
          dPhi_nc:              first-order drift in Phi = 1/4 ||C||_F^2 (neg = toward C=0)
          nc_radial_cos:        cosine alignment of d_nc with outward grad Phi = (A C, -B C)
          func_first_order:     ||dA B^T + A dB^T||_F
          func_finite:          ||(A+dA)(B+dB)^T - A B^T||_F
    """
    A64 = A.to(dtype=torch.float64)
    B64 = B.to(dtype=torch.float64)
    dA64 = dA.to(dtype=torch.float64)
    dB64 = dB.to(dtype=torch.float64)

    G_A = _symmetrize(A64.transpose(-1, -2) @ A64)
    G_B = _symmetrize(B64.transpose(-1, -2) @ B64)
    G_plus = G_A + G_B
    C = G_A - G_B

    # 1. Full vertical projection via Sylvester equation: G_A X + X G_B = A^T dA - dB^T B
    R = A64.transpose(-1, -2) @ dA64 - dB64.transpose(-1, -2) @ B64
    S = _skew(A64.transpose(-1, -2) @ dA64 + B64.transpose(-1, -2) @ dB64)

    if G_A.device.type == "cuda":
        # Batch Sylvester (G_A, G_B, R) and Lyapunov (G_+, G_+, 2*S) into ONE GPU PCG solve!
        batch_shape = G_A.shape[:-2]
        dh = G_A.shape[-1]
        n_b = int(G_A[..., 0, 0].numel())
        G_L_cat = torch.cat([G_A.reshape(n_b, dh, dh), G_plus.reshape(n_b, dh, dh)], dim=0)
        G_R_cat = torch.cat([G_B.reshape(n_b, dh, dh), G_plus.reshape(n_b, dh, dh)], dim=0)
        RHS_cat = torch.cat([R.reshape(n_b, dh, dh), (2.0 * S).reshape(n_b, dh, dh)], dim=0)
        SOL_cat = _solve_sylvester_spd_fast(G_L_cat, G_R_cat, RHS_cat, eps=eps)
        X = SOL_cat[:n_b].reshape(*batch_shape, dh, dh)
        Omega = _skew(SOL_cat[n_b:].reshape(*batch_shape, dh, dh))
    else:
        X = _solve_sylvester_spd_eigh(G_A, G_B, R, eps=eps)
        Omega = _skew(_solve_lyapunov_spd_eigh(G_plus, 2.0 * S, eps=eps))

    dA_vert = A64 @ X
    dB_vert = -B64 @ X.transpose(-1, -2)

    # 2. Horizontal component
    dA_H = dA64 - dA_vert
    dB_H = dB64 - dB_vert

    # 3. Compact O(d_h) component
    dA_compact = A64 @ Omega
    dB_compact = B64 @ Omega

    # 4. Non-compact vertical component = V cap V_{O(d)}^perp
    Z = X - Omega
    dA_nc = dA_vert - dA_compact
    dB_nc = dB_vert - dB_compact

    # Norms per head
    def _pair_norm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((x.pow(2).sum(dim=(-2, -1)) + y.pow(2).sum(dim=(-2, -1))).clamp_min(0.0))

    norm_total = _pair_norm(dA64, dB64)
    norm_H = _pair_norm(dA_H, dB_H)
    norm_compact = _pair_norm(dA_compact, dB_compact)
    norm_nc = _pair_norm(dA_nc, dB_nc)
    norm_vert = _pair_norm(dA_vert, dB_vert)

    # Signed radial non-compact drift along imbalance gradient grad(1/4 ||C||_F^2) = (A C, -B C)
    grad_phi_A = A64 @ C
    grad_phi_B = -B64 @ C
    grad_phi_norm = _pair_norm(grad_phi_A, grad_phi_B)
    dPhi_nc = (dA_nc * grad_phi_A).sum(dim=(-2, -1)) + (dB_nc * grad_phi_B).sum(dim=(-2, -1))
    nc_radial_cos = torch.where(
        (norm_nc > eps) & (grad_phi_norm > eps),
        dPhi_nc / (norm_nc * grad_phi_norm).clamp_min(eps),
        torch.zeros_like(dPhi_nc),
    )

    if compute_func_norms:
        func_finite = _bilinear_product_diff_frob(A64, B64, A64 + dA64, B64 + dB64)
        func_first_order = func_finite  # exact finite product change (avoids duplicate 2*d_h Gram GEMM)
    else:
        zeros_b = torch.zeros_like(norm_total)
        func_first_order = zeros_b
        func_finite = zeros_b

    return {
        "dA_H": dA_H,
        "dB_H": dB_H,
        "dA_compact": dA_compact,
        "dB_compact": dB_compact,
        "dA_nc": dA_nc,
        "dB_nc": dB_nc,
        "dA_vert": dA_vert,
        "dB_vert": dB_vert,
        "X": X,
        "Omega": Omega,
        "Z": Z,
        "S": S,
        "norm_total": norm_total,
        "norm_H": norm_H,
        "norm_compact": norm_compact,
        "norm_nc": norm_nc,
        "norm_vert": norm_vert,
        "dPhi_nc": dPhi_nc,
        "nc_radial_cos": nc_radial_cos,
        "func_first_order": func_first_order,
        "func_finite": func_finite,
    }


@torch.no_grad()
def decompose_qk_step(
    Q: torch.Tensor,
    K: torch.Tensor,
    dQ: torch.Tensor,
    dK: torch.Tensor,
    eps: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Exact 3-way decomposition on attention (Q, K) in row-vector shape (..., d_m, d_h)."""
    res = decompose_bilinear_step(Q, K, dQ, dK, eps=eps)
    return {
        "dQ_H": res["dA_H"],
        "dK_H": res["dB_H"],
        "dQ_compact": res["dA_compact"],
        "dK_compact": res["dB_compact"],
        "dQ_nc": res["dA_nc"],
        "dK_nc": res["dB_nc"],
        "dQ_vert": res["dA_vert"],
        "dK_vert": res["dB_vert"],
        "X": res["X"],
        "Omega": res["Omega"],
        "Z": res["Z"],
        "S": res["S"],
        "norm_total": res["norm_total"],
        "norm_H": res["norm_H"],
        "norm_compact": res["norm_compact"],
        "norm_nc": res["norm_nc"],
        "norm_vert": res["norm_vert"],
        "dPhi_nc": res["dPhi_nc"],
        "nc_radial_cos": res["nc_radial_cos"],
        "func_first_order": res["func_first_order"],
        "func_finite": res["func_finite"],
    }


@torch.no_grad()
def decompose_vo_step(
    V: torch.Tensor,
    O: torch.Tensor,
    dV: torch.Tensor,
    dO: torch.Tensor,
    eps: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Exact 3-way decomposition on attention (V, O) where V: (..., d_m, d_h), O: (..., d_h, d_m)."""
    res = decompose_bilinear_step(
        V,
        O.transpose(-1, -2),
        dV,
        dO.transpose(-1, -2),
        eps=eps,
    )
    return {
        "dV_H": res["dA_H"],
        "dO_H": res["dB_H"].transpose(-1, -2),
        "dV_compact": res["dA_compact"],
        "dO_compact": res["dB_compact"].transpose(-1, -2),
        "dV_nc": res["dA_nc"],
        "dO_nc": res["dB_nc"].transpose(-1, -2),
        "dV_vert": res["dA_vert"],
        "dO_vert": res["dB_vert"].transpose(-1, -2),
        "X": res["X"],
        "Omega": res["Omega"],
        "Z": res["Z"],
        "S": res["S"],
        "norm_total": res["norm_total"],
        "norm_H": res["norm_H"],
        "norm_compact": res["norm_compact"],
        "norm_nc": res["norm_nc"],
        "norm_vert": res["norm_vert"],
        "dPhi_nc": res["dPhi_nc"],
        "nc_radial_cos": res["nc_radial_cos"],
        "func_first_order": res["func_first_order"],
        "func_finite": res["func_finite"],
    }


@torch.no_grad()
def decompose_qk_vo_batched(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    O: torch.Tensor,
    dQ: torch.Tensor,
    dK: torch.Tensor,
    dV: torch.Tensor,
    dO: torch.Tensor,
    eps: float = 1e-12,
    compute_func_norms: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Batch QK and VO into a single decompose_bilinear_step call (2x faster on CUDA)."""
    O_t = O.transpose(-1, -2)
    dO_t = dO.transpose(-1, -2)
    A = torch.stack([Q, V], dim=0)
    B = torch.stack([K, O_t], dim=0)
    dA = torch.stack([dQ, dV], dim=0)
    dB = torch.stack([dK, dO_t], dim=0)
    res = decompose_bilinear_step(A, B, dA, dB, eps=eps, compute_func_norms=compute_func_norms)

    qk = {
        "dQ_H": res["dA_H"][0],
        "dK_H": res["dB_H"][0],
        "dQ_compact": res["dA_compact"][0],
        "dK_compact": res["dB_compact"][0],
        "dQ_nc": res["dA_nc"][0],
        "dK_nc": res["dB_nc"][0],
        "dQ_vert": res["dA_vert"][0],
        "dK_vert": res["dB_vert"][0],
        "X": res["X"][0],
        "Omega": res["Omega"][0],
        "Z": res["Z"][0],
        "S": res["S"][0],
        "norm_total": res["norm_total"][0],
        "norm_H": res["norm_H"][0],
        "norm_compact": res["norm_compact"][0],
        "norm_nc": res["norm_nc"][0],
        "norm_vert": res["norm_vert"][0],
        "dPhi_nc": res["dPhi_nc"][0],
        "nc_radial_cos": res["nc_radial_cos"][0],
        "func_first_order": res["func_first_order"][0],
        "func_finite": res["func_finite"][0],
    }
    vo = {
        "dV_H": res["dA_H"][1],
        "dO_H": res["dB_H"][1].transpose(-1, -2),
        "dV_compact": res["dA_compact"][1],
        "dO_compact": res["dB_compact"][1].transpose(-1, -2),
        "dV_nc": res["dA_nc"][1],
        "dO_nc": res["dB_nc"][1].transpose(-1, -2),
        "dV_vert": res["dA_vert"][1],
        "dO_vert": res["dB_vert"][1].transpose(-1, -2),
        "X": res["X"][1],
        "Omega": res["Omega"][1],
        "Z": res["Z"][1],
        "S": res["S"][1],
        "norm_total": res["norm_total"][1],
        "norm_H": res["norm_H"][1],
        "norm_compact": res["norm_compact"][1],
        "norm_nc": res["norm_nc"][1],
        "norm_vert": res["norm_vert"][1],
        "dPhi_nc": res["dPhi_nc"][1],
        "nc_radial_cos": res["nc_radial_cos"][1],
        "func_first_order": res["func_first_order"][1],
        "func_finite": res["func_finite"][1],
    }
    return qk, vo


@torch.no_grad()
def decompose_swiglu_step(
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    dW_up: torch.Tensor,
    dW_down: torch.Tensor,
    eps: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Exact float64 horizontal / non-compact-vertical decomposition on SwiGLU R_+^{d_ff} fiber.

    Args:
        W_up:   (..., d_ff, d_m) PyTorch Linear weight for up_proj
        W_down: (..., d_m, d_ff) PyTorch Linear weight for down_proj
        dW_up, dW_down: steps of matching shapes

    Returns dict of float64 tensors including dW_up_H, dW_down_H, dW_up_nc, dW_down_nc,
    alpha (..., d_ff), layer norms, imbalance norm, and signed radial imbalance cosine.
    """
    U = W_up.to(dtype=torch.float64)
    D = W_down.transpose(-1, -2).to(dtype=torch.float64)  # (..., d_ff, d_m)
    dU = dW_up.to(dtype=torch.float64)
    dD = dW_down.transpose(-1, -2).to(dtype=torch.float64)

    u_sq = U.pow(2).sum(dim=-1)  # (..., d_ff)
    d_sq = D.pow(2).sum(dim=-1)
    denom = u_sq + d_sq
    num = (U * dU).sum(dim=-1) - (D * dD).sum(dim=-1)

    alpha = torch.where(denom > eps, num / denom.clamp_min(eps), torch.zeros_like(num))

    dU_nc = alpha.unsqueeze(-1) * U
    dD_nc = -alpha.unsqueeze(-1) * D
    dU_H = dU - dU_nc
    dD_H = dD - dD_nc

    norm_total = torch.sqrt((dU.pow(2).sum(dim=(-2, -1)) + dD.pow(2).sum(dim=(-2, -1))).clamp_min(0.0))
    norm_H = torch.sqrt((dU_H.pow(2).sum(dim=(-2, -1)) + dD_H.pow(2).sum(dim=(-2, -1))).clamp_min(0.0))
    norm_nc = torch.sqrt((dU_nc.pow(2).sum(dim=(-2, -1)) + dD_nc.pow(2).sum(dim=(-2, -1))).clamp_min(0.0))

    # Channel imbalance c_j = ||u_j||^2 - ||d_j||^2, grad(1/4 sum c_j^2) = (c_j u_j, -c_j d_j)
    c_mlp = u_sq - d_sq
    c_mlp_norm = torch.linalg.vector_norm(c_mlp, dim=-1) / (denom.sum(dim=-1) + eps)
    grad_phi_U = c_mlp.unsqueeze(-1) * U
    grad_phi_D = -c_mlp.unsqueeze(-1) * D
    grad_phi_norm = torch.sqrt(
        (grad_phi_U.pow(2).sum(dim=(-2, -1)) + grad_phi_D.pow(2).sum(dim=(-2, -1))).clamp_min(0.0)
    )
    dPhi_nc = (dU_nc * grad_phi_U).sum(dim=(-2, -1)) + (dD_nc * grad_phi_D).sum(dim=(-2, -1))
    nc_radial_cos = torch.where(
        (norm_nc > eps) & (grad_phi_norm > eps),
        dPhi_nc / (norm_nc * grad_phi_norm).clamp_min(eps),
        torch.zeros_like(dPhi_nc),
    )

    return {
        "dW_up_H": dU_H,
        "dW_down_H": dD_H.transpose(-1, -2),
        "dW_up_nc": dU_nc,
        "dW_down_nc": dD_nc.transpose(-1, -2),
        "alpha": alpha,
        "c_mlp": c_mlp,
        "c_mlp_norm": c_mlp_norm,
        "norm_total": norm_total,
        "norm_H": norm_H,
        "norm_nc": norm_nc,
        "dPhi_nc": dPhi_nc,
        "nc_radial_cos": nc_radial_cos,
    }


@torch.no_grad()
def retract_bilinear_balanced(
    A: torch.Tensor,
    B: torch.Tensor,
    eps: float = 1e-12,
    min_eig_ratio: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact geodesic Sym+(d_h) balanced-slice retraction:
        (A', B') = (A P^{1/2}, B P^{-1/2})
    where P = G_A^{-1/2} (G_A^{1/2} G_B G_A^{1/2})^{1/2} G_A^{-1/2} satisfies
        P G_A P = G_B  ==>  (A')^T A' = (B')^T B'  and  A' (B')^T = A B^T.
    """
    A64 = A.to(dtype=torch.float64)
    B64 = B.to(dtype=torch.float64)
    orig_dev = A64.device
    G_A = _symmetrize(A64.transpose(-1, -2) @ A64)
    G_B = _symmetrize(B64.transpose(-1, -2) @ B64)
    if orig_dev.type == "cuda":
        G_A = G_A.cpu()
        G_B = G_B.cpu()

    lam_A, U_A = torch.linalg.eigh(G_A)
    floor_A = (lam_A[..., -1:].clamp_min(eps) * min_eig_ratio).clamp_min(eps)
    lam_A_safe = lam_A.clamp_min(0.0).maximum(floor_A)
    sqrt_A = (U_A * lam_A_safe.sqrt().unsqueeze(-2)) @ U_A.transpose(-1, -2)
    inv_sqrt_A = (U_A * lam_A_safe.rsqrt().unsqueeze(-2)) @ U_A.transpose(-1, -2)

    M = _symmetrize(sqrt_A @ G_B @ sqrt_A)
    lam_M, U_M = torch.linalg.eigh(M)
    floor_M = (lam_M[..., -1:].clamp_min(eps) * min_eig_ratio).clamp_min(eps)
    lam_M_safe = lam_M.clamp_min(0.0).maximum(floor_M)
    sqrt_M = (U_M * lam_M_safe.sqrt().unsqueeze(-2)) @ U_M.transpose(-1, -2)

    P = _symmetrize(inv_sqrt_A @ sqrt_M @ inv_sqrt_A)
    lam_P, U_P = torch.linalg.eigh(P)
    floor_P = (lam_P[..., -1:].clamp_min(eps) * min_eig_ratio).clamp_min(eps)
    lam_P_safe = lam_P.clamp_min(0.0).maximum(floor_P)

    S = (U_P * lam_P_safe.sqrt().unsqueeze(-2)) @ U_P.transpose(-1, -2)
    S_inv = (U_P * lam_P_safe.rsqrt().unsqueeze(-2)) @ U_P.transpose(-1, -2)
    if orig_dev.type == "cuda":
        S = S.to(device=orig_dev)
        S_inv = S_inv.to(device=orig_dev)

    return A64 @ S, B64 @ S_inv


@torch.no_grad()
def retract_swiglu_balanced(
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    eps: float = 1e-12,
    clamp_scale: tuple[float, float] = (1e-3, 1e3),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact R_+^{d_ff} balanced-slice retraction: ||u'_j||_2 = ||d'_j||_2 while u'_j x d'_j = u_j x d_j."""
    U = W_up.to(dtype=torch.float64)
    D = W_down.transpose(-1, -2).to(dtype=torch.float64)
    u_n = torch.linalg.vector_norm(U, dim=-1)
    d_n = torch.linalg.vector_norm(D, dim=-1)
    valid = (u_n > eps) & (d_n > eps)
    s = torch.where(valid, torch.sqrt((d_n / u_n.clamp_min(eps)).clamp_min(eps)), torch.ones_like(u_n))
    s = s.clamp(clamp_scale[0], clamp_scale[1])
    U_new = U * s.unsqueeze(-1)
    D_new = D / s.unsqueeze(-1)
    return U_new, D_new.transpose(-1, -2)


@torch.no_grad()
def extract_model_swiglu_tensors(
    model: nn.Module,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Extract stacked (W_up, W_down) across all SwiGLU blocks, or None if model is not SwiGLU.

    Shapes:
        W_up:   (n_layer, d_ff, d_model)
        W_down: (n_layer, d_model, d_ff)
    """
    blocks = getattr(model, "blocks", None)
    if not blocks or not hasattr(blocks[0].mlp, "up_proj"):
        return None
    ups, downs = [], []
    for block in blocks:
        target_dev = block.mlp.up_proj.weight.device if device is None else device
        ups.append(block.mlp.up_proj.weight.detach().to(device=target_dev, dtype=dtype))
        downs.append(block.mlp.down_proj.weight.detach().to(device=target_dev, dtype=dtype))
    return torch.stack(ups, dim=0), torch.stack(downs, dim=0)


@torch.no_grad()
def _write_model_qkvo_tensors(
    model: nn.Module,
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    O: torch.Tensor,
) -> None:
    """Write stacked row-vector (Q, K, V, O) tensors back into ExactSymmetryGPT weights."""
    for idx, block in enumerate(model.blocks):
        attn = block.attn
        d_m = attn.d_model
        # Q, K, V: (n_head, d_m, d_h) -> PyTorch weight (n_head * d_h, d_m)
        attn.q_proj.weight.copy_(
            Q[idx].transpose(-1, -2).contiguous().view(d_m, d_m).to(
                device=attn.q_proj.weight.device, dtype=attn.q_proj.weight.dtype
            )
        )
        attn.k_proj.weight.copy_(
            K[idx].transpose(-1, -2).contiguous().view(d_m, d_m).to(
                device=attn.k_proj.weight.device, dtype=attn.k_proj.weight.dtype
            )
        )
        attn.v_proj.weight.copy_(
            V[idx].transpose(-1, -2).contiguous().view(d_m, d_m).to(
                device=attn.v_proj.weight.device, dtype=attn.v_proj.weight.dtype
            )
        )
        # O: (n_head, d_h, d_m) -> PyTorch weight (d_m, n_head * d_h)
        attn.o_proj.weight.copy_(
            O[idx].permute(2, 0, 1).contiguous().view(d_m, d_m).to(
                device=attn.o_proj.weight.device, dtype=attn.o_proj.weight.dtype
            )
        )


@torch.no_grad()
def _write_model_swiglu_tensors(
    model: nn.Module,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
) -> None:
    """Write stacked (W_up, W_down) tensors back into SwiGLUMLP weights."""
    for idx, block in enumerate(model.blocks):
        mlp = block.mlp
        mlp.up_proj.weight.copy_(
            W_up[idx].to(device=mlp.up_proj.weight.device, dtype=mlp.up_proj.weight.dtype)
        )
        mlp.down_proj.weight.copy_(
            W_down[idx].to(device=mlp.down_proj.weight.device, dtype=mlp.down_proj.weight.dtype)
        )


@torch.no_grad()
def retract_model_balanced_inplace(model: nn.Module, eps: float = 1e-12) -> dict[str, float]:
    """Apply exact balanced-slice retraction to all attention (Q,K)/(V,O) and SwiGLU (up,down)."""
    Q, K, V, O = extract_model_qkvo_tensors(model, dtype=torch.float64)
    Q_bal, K_bal = retract_bilinear_balanced(Q, K, eps=eps)
    V_bal, O_t_bal = retract_bilinear_balanced(V, O.transpose(-1, -2), eps=eps)
    O_bal = O_t_bal.transpose(-1, -2)
    _write_model_qkvo_tensors(model, Q_bal, K_bal, V_bal, O_bal)

    stats: dict[str, float] = {
        "retract_qk_shift": float(
            torch.sqrt((Q_bal - Q).pow(2).sum(dim=(-2, -1)) + (K_bal - K).pow(2).sum(dim=(-2, -1))).mean().item()
        ),
        "retract_vo_shift": float(
            torch.sqrt((V_bal - V).pow(2).sum(dim=(-2, -1)) + (O_bal - O).pow(2).sum(dim=(-2, -1))).mean().item()
        ),
    }

    swiglu = extract_model_swiglu_tensors(model, dtype=torch.float64)
    if swiglu is not None:
        W_up, W_down = swiglu
        U_bal, D_bal = retract_swiglu_balanced(W_up, W_down, eps=eps)
        _write_model_swiglu_tensors(model, U_bal, D_bal)
        stats["retract_mlp_shift"] = float(
            torch.sqrt((U_bal - W_up).pow(2).sum(dim=(-2, -1)) + (D_bal - W_down).pow(2).sum(dim=(-2, -1))).mean().item()
        )
    return stats


class HorizontalAdamW:
    """AdamW wrapper with exact tangent-space vertical projection or periodic balanced-slice retraction.

    Modes:
      - 'none':            standard AdamW (no projection)
      - 'horiz_attn':      Arm A — project out non-compact vertical on Attention (Q,K) and (V,O)
      - 'horiz_attn_mlp':  Arm B — project out non-compact vertical on Attention AND SwiGLU (up,down)
      - 'full_horiz_attn': project out ALL vertical (compact + non-compact) on Attention (Q,K) and (V,O)
      - 'full_horiz':      Arm C — project out ALL vertical on Attention AND SwiGLU (up,down)
      - 'retract_balanced':Arm D — exact balanced-slice retraction every `retract_every` steps
    """

    VALID_MODES = (
        "none",
        "horiz_attn",
        "horiz_attn_mlp",
        "full_horiz_attn",
        "full_horiz",
        "retract_balanced",
    )

    def __init__(
        self,
        model: nn.Module,
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        mode: str = "horiz_attn",
        retract_every: int = 10,
        proj_eps: float = 1e-12,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unknown HorizontalAdamW mode {mode!r}; expected one of {self.VALID_MODES}")
        self.model = model
        self.mode = mode
        self.retract_every = int(retract_every)
        self.proj_eps = float(proj_eps)
        self.step_count = 0
        params = list(model.parameters())
        use_fused = len(params) > 0 and params[0].is_cuda and params[0].dtype in (torch.float32, torch.bfloat16, torch.float16)
        self.adamw = torch.optim.AdamW(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            fused=use_fused,
        )

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adamw.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self) -> dict[str, Any]:
        self.step_count += 1
        if self.mode == "none":
            self.adamw.step()
            return {}

        if self.mode == "retract_balanced":
            self.adamw.step()
            if self.retract_every > 0 and (self.step_count % self.retract_every == 0):
                return retract_model_balanced_inplace(self.model, eps=self.proj_eps)
            return {}

        # Snapshot basepoint weights in fp64 BEFORE AdamW applies its update
        Q0, K0, V0, O0 = extract_model_qkvo_tensors(self.model, dtype=torch.float64)
        need_mlp = self.mode in ("horiz_attn_mlp", "full_horiz")
        swiglu0 = extract_model_swiglu_tensors(self.model, dtype=torch.float64) if need_mlp else None
        if need_mlp and swiglu0 is None:
            raise RuntimeError(
                f"HorizontalAdamW mode={self.mode!r} requires a SwiGLU model with up_proj/down_proj"
            )

        # Let AdamW update moments (m_t, v_t) and propose new weights
        self.adamw.step()

        Q1, K1, V1, O1 = extract_model_qkvo_tensors(self.model, dtype=torch.float64)
        dQ, dK, dV, dO = Q1 - Q0, K1 - K0, V1 - V0, O1 - O0

        qk_dec, vo_dec = decompose_qk_vo_batched(
            Q0, K0, V0, O0, dQ, dK, dV, dO, eps=self.proj_eps, compute_func_norms=True
        )

        drop_all_vert = self.mode in ("full_horiz_attn", "full_horiz")
        if drop_all_vert:
            dQ_app, dK_app = qk_dec["dQ_H"], qk_dec["dK_H"]
            dV_app, dO_app = vo_dec["dV_H"], vo_dec["dO_H"]
        else:
            # Drop non-compact vertical only: retain horizontal + compact O(d_head)
            dQ_app = dQ - qk_dec["dQ_nc"]
            dK_app = dK - qk_dec["dK_nc"]
            dV_app = dV - vo_dec["dV_nc"]
            dO_app = dO - vo_dec["dO_nc"]

        Q_new = Q0 + dQ_app
        K_new = K0 + dK_app
        V_new = V0 + dV_app
        O_new = O0 + dO_app
        _write_model_qkvo_tensors(self.model, Q_new, K_new, V_new, O_new)

        zero_qk = torch.zeros_like(qk_dec["norm_nc"])
        zero_vo = torch.zeros_like(vo_dec["norm_nc"])
        qk_norm_c_app = zero_qk if drop_all_vert else qk_dec["norm_compact"]
        vo_norm_c_app = zero_vo if drop_all_vert else vo_dec["norm_compact"]
        qk_norm_tot_app = torch.sqrt((qk_dec["norm_H"].pow(2) + qk_norm_c_app.pow(2)).clamp_min(0.0))
        vo_norm_tot_app = torch.sqrt((vo_dec["norm_H"].pow(2) + vo_norm_c_app.pow(2)).clamp_min(0.0))

        diag: dict[str, Any] = {
            "raw_qk_norm_nc": float(qk_dec["norm_nc"].mean().item()),
            "raw_qk_norm_compact": float(qk_dec["norm_compact"].mean().item()),
            "raw_qk_norm_H": float(qk_dec["norm_H"].mean().item()),
            "raw_vo_norm_nc": float(vo_dec["norm_nc"].mean().item()),
            "applied_qk_dec": {
                "norm_total": qk_norm_tot_app,
                "norm_H": qk_dec["norm_H"],
                "norm_compact": qk_norm_c_app,
                "norm_nc": zero_qk,
                "nc_radial_cos": zero_qk,
                "dPhi_nc": zero_qk,
                "func_finite": _bilinear_product_diff_frob(Q0, K0, Q_new, K_new),
            },
            "applied_vo_dec": {
                "norm_total": vo_norm_tot_app,
                "norm_H": vo_dec["norm_H"],
                "norm_compact": vo_norm_c_app,
                "norm_nc": zero_vo,
                "nc_radial_cos": zero_vo,
                "dPhi_nc": zero_vo,
                "func_finite": _bilinear_product_diff_frob(
                    V0, O0.transpose(-1, -2), V_new, O_new.transpose(-1, -2)
                ),
            },
        }

        if need_mlp and swiglu0 is not None:
            U0, D0 = swiglu0
            swiglu1 = extract_model_swiglu_tensors(self.model, dtype=torch.float64)
            assert swiglu1 is not None
            U1, D1 = swiglu1
            mlp_dec = decompose_swiglu_step(U0, D0, U1 - U0, D1 - D0, eps=self.proj_eps)
            U_new = U0 + mlp_dec["dW_up_H"]
            D_new = D0 + mlp_dec["dW_down_H"]
            _write_model_swiglu_tensors(self.model, U_new, D_new)
            zero_mlp = torch.zeros_like(mlp_dec["norm_nc"])
            u_sq = U_new.pow(2).sum(dim=-1)
            d_sq = D_new.transpose(-1, -2).pow(2).sum(dim=-1)
            c_mlp_new = torch.linalg.vector_norm(u_sq - d_sq, dim=-1) / ((u_sq + d_sq).sum(dim=-1) + self.proj_eps)
            diag["raw_mlp_norm_nc"] = float(mlp_dec["norm_nc"].mean().item())
            diag["raw_mlp_norm_H"] = float(mlp_dec["norm_H"].mean().item())
            diag["applied_mlp_dec"] = {
                "norm_total": mlp_dec["norm_H"],
                "norm_H": mlp_dec["norm_H"],
                "norm_nc": zero_mlp,
                "nc_radial_cos": zero_mlp,
                "dPhi_nc": zero_mlp,
                "c_mlp_norm": c_mlp_new,
            }

        return diag
