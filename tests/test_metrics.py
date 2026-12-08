"""Unit tests verifying GPTNeoX weight extraction, RoPE plane pairing,
exact Noether charge math, orthogonal invariance, and activation kurtosis.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
from transformers.models.gpt_neox.modeling_gpt_neox import (
    GPTNeoXAttention,
    GPTNeoXRotaryEmbedding,
    apply_rotary_pos_emb,
)

from metrics import (
    compute_activation_metrics,
    compute_excess_kurtosis,
    compute_layer_symmetry_metrics,
    compute_matrix_qk_imbalance,
    compute_outlier_ratio,
    compute_rope_plane_imbalance,
    compute_vo_imbalance,
    extract_gpt_neox_attention_weights,
)


def _random_orthogonal(n: int, generator: torch.Generator) -> torch.Tensor:
    a = torch.randn((n, n), generator=generator, dtype=torch.float64)
    q, r = torch.linalg.qr(a)
    signs = torch.sign(torch.diag(r))
    signs[signs == 0] = 1.0
    return q * signs.unsqueeze(0)


def _make_pythia_config(
    hidden_size: int = 96,
    num_heads: int = 4,
    num_layers: int = 2,
    partial_rotary_factor: float = 0.25,
) -> GPTNeoXConfig:
    return GPTNeoXConfig(
        vocab_size=256,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        intermediate_size=hidden_size * 4,
        rotary_pct=partial_rotary_factor,
        attention_bias=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        use_parallel_residual=True,
    )


@pytest.mark.parametrize(
    "hidden_size,num_heads",
    [
        (96, 4),   # small fast config: head_dim=24, rotary_ndims=6
        (768, 12), # exact Pythia-160M dims: head_dim=64, rotary_ndims=16
    ],
)
def test_extracted_qkvo_matches_gpt_neox_attention_forward(hidden_size: int, num_heads: int):
    """Prove extracted Q, K, V, O reproduce GPTNeoXAttention's real forward pass to <1e-5."""
    torch.manual_seed(42)
    config = _make_pythia_config(hidden_size=hidden_size, num_heads=num_heads)
    config._attn_implementation = "eager"

    attn = GPTNeoXAttention(config, layer_idx=0).eval()
    rotary_emb = GPTNeoXRotaryEmbedding(config).eval()

    # Initialize weights and biases with distinct non-trivial random values at realistic scale
    std = 1.0 / math.sqrt(hidden_size)
    with torch.no_grad():
        attn.query_key_value.weight.normal_(0.0, std)
        attn.query_key_value.bias.normal_(0.0, 0.05)
        attn.dense.weight.normal_(0.0, std)
        attn.dense.bias.normal_(0.0, 0.05)

    batch_size, seq_len = 2, 11
    x = torch.randn((batch_size, seq_len, hidden_size), dtype=torch.float32)
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    cos, sin = rotary_emb(x, position_ids=position_ids)

    # Causal additive mask matching eager attention convention: 0 for valid, -inf for masked
    causal = torch.triu(
        torch.full((seq_len, seq_len), float("-inf"), dtype=torch.float32), diagonal=1
    )
    attention_mask = causal.unsqueeze(0).unsqueeze(0)

    # 1. Real GPTNeoXAttention forward pass
    with torch.no_grad():
        real_out, _ = attn(
            x,
            attention_mask=attention_mask,
            position_embeddings=(cos, sin),
        )
        # Also extract real q, k, v from module's exact slicing
        qkv = attn.query_key_value(x).view(batch_size, seq_len, num_heads, 3 * attn.head_size).transpose(1, 2)
        real_q, real_k, real_v = qkv.chunk(3, dim=-1)

    # 2. Manual forward pass using our extracted Q, K, V, O
    w = extract_gpt_neox_attention_weights(attn, dtype=torch.float32)
    assert w.rotary_ndims == int((hidden_size // num_heads) * 0.25)

    # q[b, h, t, d] = sum_m x[b, t, m] * Q[h, m, d] + b_Q[h, d]
    man_q = torch.einsum("btm,hmd->bhtd", x, w.Q) + w.b_Q.view(1, num_heads, 1, -1)
    man_k = torch.einsum("btm,hmd->bhtd", x, w.K) + w.b_K.view(1, num_heads, 1, -1)
    man_v = torch.einsum("btm,hmd->bhtd", x, w.V) + w.b_V.view(1, num_heads, 1, -1)

    assert (man_q - real_q).abs().max().item() < 1e-5
    assert (man_k - real_k).abs().max().item() < 1e-5
    assert (man_v - real_v).abs().max().item() < 1e-5

    # Complete full attention + dense output projection using extracted O
    rot_q, rot_k = apply_rotary_pos_emb(man_q, man_k, cos, sin)
    logits = torch.matmul(rot_q, rot_k.transpose(-1, -2)) * attn.scaling + attention_mask
    probs = F.softmax(logits, dim=-1)
    head_ctx = torch.matmul(probs, man_v)  # (B, H, T, D)
    man_out = torch.einsum("bhtd,hdm->btm", head_ctx, w.O) + w.b_O.view(1, 1, -1)

    max_err = (man_out - real_out).abs().max().item()
    assert max_err < 1e-5, f"Manual attention output diverged from GPTNeoXAttention: max_err={max_err}"


def test_rope_plane_pairing_symmetry_matches_rotary_emb():
    """Verify per-plane scaling (alpha_p, 1/alpha_p) and 2D SO(2) rotation on
    GPTNeoX pairs (p, p + rotary_ndims//2) leave RoPE attention logits EXACTLY invariant.
    """
    torch.manual_seed(123)
    config = _make_pythia_config(hidden_size=96, num_heads=4, partial_rotary_factor=0.25)
    attn = GPTNeoXAttention(config, layer_idx=0).eval()
    rotary_emb = GPTNeoXRotaryEmbedding(config).eval()
    w = extract_gpt_neox_attention_weights(attn, dtype=torch.float64)

    batch_size, seq_len = 2, 9
    x = torch.randn((batch_size, seq_len, config.hidden_size), dtype=torch.float64)
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    cos, sin = rotary_emb(x.float(), position_ids=position_ids)
    cos, sin = cos.double(), sin.double()

    q0 = torch.einsum("btm,hmd->bhtd", x, w.Q)
    k0 = torch.einsum("btm,hmd->bhtd", x, w.K)
    q0_rot, k0_rot = apply_rotary_pos_emb(q0, k0, cos, sin)
    logits0 = torch.matmul(q0_rot, k0_rot.transpose(-1, -2))

    # Apply random per-plane scale alpha_p and 2D rotation angle phi_p to (p, p + n_planes)
    Q_mod = w.Q.clone()
    K_mod = w.K.clone()
    n_planes = w.rotary_ndims // 2
    assert n_planes == 3
    for p in range(n_planes):
        alpha = 0.5 + 0.7 * (p + 1)
        phi = 0.37 * (p + 1)
        c, s = math.cos(phi), math.sin(phi)
        R2 = torch.tensor([[c, -s], [s, c]], dtype=torch.float64)
        idx = [p, p + n_planes]
        Q_mod[:, :, idx] = (w.Q[:, :, idx] @ R2) * alpha
        K_mod[:, :, idx] = (w.K[:, :, idx] @ R2) / alpha

    q1 = torch.einsum("btm,hmd->bhtd", x, Q_mod)
    k1 = torch.einsum("btm,hmd->bhtd", x, K_mod)
    q1_rot, k1_rot = apply_rotary_pos_emb(q1, k1, cos, sin)
    logits1 = torch.matmul(q1_rot, k1_rot.transpose(-1, -2))

    assert (logits1 - logits0).abs().max().item() < 1e-10


def test_synthetic_balanced_matrices_give_zero_imbalance():
    """Balanced Q, K (K = U @ Q for orthogonal U) and V, O (O = V^T @ U) give 0.0 imbalance."""
    gen = torch.Generator().manual_seed(7)
    d_model, d_head, rotary_ndims = 64, 16, 4
    Q = torch.randn((4, d_model, d_head), generator=gen, dtype=torch.float64)
    U_qk = _random_orthogonal(d_model, gen)
    K = torch.einsum("mn,hnd->hmd", U_qk, Q)  # Q^T Q == K^T K identically

    rope = compute_rope_plane_imbalance(Q, K, rotary_ndims)
    assert rope["c_p"].abs().max().item() < 1e-11
    assert rope["norm_imbalance_p"].abs().max().item() < 1e-11
    assert (rope["rho_p"] - 1.0).abs().max().item() < 1e-11

    qk_nr = compute_matrix_qk_imbalance(Q[..., rotary_ndims:], K[..., rotary_ndims:])
    qk_full = compute_matrix_qk_imbalance(Q, K)
    assert qk_nr["raw_frob"].max().item() < 1e-11
    assert qk_nr["norm_imbalance"].max().item() < 1e-11
    assert qk_full["raw_frob"].max().item() < 1e-11
    assert qk_full["norm_imbalance"].max().item() < 1e-11

    V = torch.randn((4, d_model, d_head), generator=gen, dtype=torch.float64)
    U_vo = _random_orthogonal(d_model, gen)
    # O = V^T @ U_vo => O O^T = V^T U_vo U_vo^T V = V^T V
    O = torch.einsum("hmd,mn->hdn", V, U_vo)
    vo = compute_vo_imbalance(V, O)
    assert vo["raw_frob"].max().item() < 1e-11
    assert vo["norm_imbalance"].max().item() < 1e-11


def test_orthogonal_rotation_invariance():
    """Orthogonal transformations leave QK, non-RoPE QK, VO, and per-plane RoPE imbalance invariant."""
    gen = torch.Generator().manual_seed(99)
    d_model, d_head, rotary_ndims = 64, 16, 4
    Q = torch.randn((3, d_model, d_head), generator=gen, dtype=torch.float64)
    K = torch.randn((3, d_model, d_head), generator=gen, dtype=torch.float64) * 1.4
    V = torch.randn((3, d_model, d_head), generator=gen, dtype=torch.float64)
    O = torch.randn((3, d_head, d_model), generator=gen, dtype=torch.float64) * 0.7

    # 1. Full QK invariance under Q -> Q R, K -> K R
    R_full = _random_orthogonal(d_head, gen)
    m0 = compute_matrix_qk_imbalance(Q, K)
    m1 = compute_matrix_qk_imbalance(Q @ R_full, K @ R_full)
    assert (m1["raw_frob"] - m0["raw_frob"]).abs().max().item() < 1e-11
    assert (m1["norm_imbalance"] - m0["norm_imbalance"]).abs().max().item() < 1e-11

    # 2. Non-RoPE QK invariance
    R_nr = _random_orthogonal(d_head - rotary_ndims, gen)
    nr0 = compute_matrix_qk_imbalance(Q[..., rotary_ndims:], K[..., rotary_ndims:])
    nr1 = compute_matrix_qk_imbalance(
        Q[..., rotary_ndims:] @ R_nr, K[..., rotary_ndims:] @ R_nr
    )
    assert (nr1["norm_imbalance"] - nr0["norm_imbalance"]).abs().max().item() < 1e-11

    # 3. VO invariance under V -> V R, O -> R^T O
    vo0 = compute_vo_imbalance(V, O)
    vo1 = compute_vo_imbalance(V @ R_full, R_full.T @ O)
    assert (vo1["raw_frob"] - vo0["raw_frob"]).abs().max().item() < 1e-11
    assert (vo1["norm_imbalance"] - vo0["norm_imbalance"]).abs().max().item() < 1e-11

    # 4. Per-RoPE-plane invariance under independent 2D rotations on (p, p + n_planes)
    rope0 = compute_rope_plane_imbalance(Q, K, rotary_ndims)
    Q_rot, K_rot = Q.clone(), K.clone()
    n_planes = rotary_ndims // 2
    for p in range(n_planes):
        phi = 1.1 * (p + 1)
        R2 = torch.tensor(
            [[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]],
            dtype=torch.float64,
        )
        idx = [p, p + n_planes]
        Q_rot[:, :, idx] = Q[:, :, idx] @ R2
        K_rot[:, :, idx] = K[:, :, idx] @ R2
    rope1 = compute_rope_plane_imbalance(Q_rot, K_rot, rotary_ndims)
    assert (rope1["c_p"] - rope0["c_p"]).abs().max().item() < 1e-11
    assert (rope1["rho_p"] - rope0["rho_p"]).abs().max().item() < 1e-11


def test_excess_kurtosis_and_outlier_ratio_heavy_tail():
    """Gaussian tensor has ~0 excess kurtosis; heavy-tailed spike tensor has very high kurtosis & outlier ratio."""
    gen = torch.Generator().manual_seed(2026)
    gaussian = torch.randn((100_000,), generator=gen, dtype=torch.float64)
    g_kurt = compute_excess_kurtosis(gaussian)
    g_ratio = compute_outlier_ratio(gaussian)
    assert abs(g_kurt) < 0.15, f"Expected Gaussian excess kurtosis near 0, got {g_kurt}"
    assert g_ratio < 15.0

    # Inject a few large outliers (100x std) into 0.05% of entries
    heavy = gaussian.clone()
    heavy[:50] = 50.0
    h_kurt = compute_excess_kurtosis(heavy)
    h_ratio = compute_outlier_ratio(heavy)
    assert h_kurt > 500.0, f"Expected high excess kurtosis for heavy-tailed tensor, got {h_kurt}"
    assert h_ratio > 50.0, f"Expected high outlier ratio, got {h_ratio}"


def test_end_to_end_activation_and_layer_metrics_cpu():
    """Verify end-to-end activation & symmetry metrics on a tiny CPU GPTNeoXForCausalLM."""
    torch.manual_seed(0)
    config = _make_pythia_config(hidden_size=64, num_heads=4, num_layers=2, partial_rotary_factor=0.25)
    model = GPTNeoXForCausalLM(config).eval()
    input_ids = torch.randint(0, config.vocab_size, (4, 16), dtype=torch.long)

    act = compute_activation_metrics(model, input_ids, batch_size=2)
    assert math.isfinite(act["probe_loss"]) and act["probe_loss"] > 0
    assert len(act["per_layer"]) == 2
    for layer_stat in act["per_layer"]:
        assert math.isfinite(layer_stat["excess_kurtosis"])
        assert layer_stat["outlier_ratio"] > 0
        assert layer_stat["attn_logit_max"] >= 0
        assert layer_stat["attn_entropy"] >= 0

    for layer in model.gpt_neox.layers:
        w = extract_gpt_neox_attention_weights(layer.attention)
        sym = compute_layer_symmetry_metrics(w)
        assert sym["rope"]["c_p"].shape == (4, 2)  # head_dim=16, rotary_ndims=4 => 2 planes
        assert sym["qk_norope"]["C"].shape == (4, 12, 12)
        assert sym["qk_full"]["C"].shape == (4, 16, 16)
        assert sym["vo"]["C"].shape == (4, 16, 16)
