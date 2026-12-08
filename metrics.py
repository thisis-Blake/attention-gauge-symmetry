"""Exact Noether / Routhian attention symmetry and activation outlier metrics.

All computations run strictly on CPU in float64 for numerical stability.

Weight convention (row-vector Transformer convention):
    For input row vector x in R^{1 x d_model}:
        q = x @ Q + b_Q,   Q in R^{d_model x d_head}
        k = x @ K + b_K,   K in R^{d_model x d_head}
        v = x @ V + b_V,   V in R^{d_model x d_head}
        o = v @ O + b_O,   O in R^{d_head x d_model}

Under this convention, the exact gradient-flow conserved Noether charges are:
    - Non-RoPE / full QK: C_QK = Q^T Q - K^T K  in R^{r x r}
    - Per-RoPE-plane p:   c_p  = ||Q_(p)||_F^2 - ||K_(p)||_F^2  in R
      where GPTNeoX rotate_half pairs head dims (p, p + rotary_ndims // 2).
    - VO:                 C_VO = V^T V - O O^T  in R^{d_head x d_head}
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers.models.gpt_neox.modeling_gpt_neox import (
    GPTNeoXAttention,
    GPTNeoXForCausalLM,
    apply_rotary_pos_emb,
)


@dataclass
class AttentionHeadWeights:
    """Extracted per-head Q, K, V, O matrices in row-vector convention."""

    Q: torch.Tensor  # (num_heads, hidden_size, head_dim)
    K: torch.Tensor  # (num_heads, hidden_size, head_dim)
    V: torch.Tensor  # (num_heads, hidden_size, head_dim)
    O: torch.Tensor  # (num_heads, head_dim, hidden_size)
    b_Q: torch.Tensor | None  # (num_heads, head_dim)
    b_K: torch.Tensor | None  # (num_heads, head_dim)
    b_V: torch.Tensor | None  # (num_heads, head_dim)
    b_O: torch.Tensor | None  # (hidden_size,)
    rotary_ndims: int
    num_heads: int
    head_dim: int
    hidden_size: int


def extract_gpt_neox_attention_weights(
    attn: GPTNeoXAttention,
    dtype: torch.dtype = torch.float64,
) -> AttentionHeadWeights:
    """Extract exact per-head Q, K, V, O matrices from a GPTNeoXAttention layer.

    GPTNeoXAttention packs query_key_value.weight as:
        [num_heads, 3 * head_size, hidden_size]
    where each head's rows are [Q (head_size), K (head_size), V (head_size)].
    dense.weight has shape [hidden_size, num_heads * head_size].
    """
    hidden_size = attn.config.hidden_size
    num_heads = attn.config.num_attention_heads
    head_dim = attn.head_size
    rotary_ndims = int(attn.rotary_ndims)

    w_qkv = attn.query_key_value.weight.detach().to(device="cpu", dtype=dtype)
    expected_qkv_shape = (3 * hidden_size, hidden_size)
    if tuple(w_qkv.shape) != expected_qkv_shape:
        raise ValueError(
            f"Unexpected query_key_value.weight shape {tuple(w_qkv.shape)}, "
            f"expected {expected_qkv_shape}"
        )

    # Reshape to (num_heads, 3 * head_dim, hidden_size) and split along dim=1
    w_qkv_heads = w_qkv.view(num_heads, 3 * head_dim, hidden_size)
    w_q_pt, w_k_pt, w_v_pt = w_qkv_heads.chunk(3, dim=1)

    # Convert from PyTorch (head_dim, hidden_size) to row-vector (hidden_size, head_dim)
    Q = w_q_pt.transpose(-1, -2).contiguous()
    K = w_k_pt.transpose(-1, -2).contiguous()
    V = w_v_pt.transpose(-1, -2).contiguous()

    # dense.weight is (hidden_size, num_heads * head_dim);
    # for head h, W_O_pt = dense.weight[:, h*head_dim : (h+1)*head_dim] of shape (hidden_size, head_dim).
    # In row-vector convention O = W_O_pt^T has shape (head_dim, hidden_size).
    w_dense = attn.dense.weight.detach().to(device="cpu", dtype=dtype)
    expected_dense_shape = (hidden_size, hidden_size)
    if tuple(w_dense.shape) != expected_dense_shape:
        raise ValueError(
            f"Unexpected dense.weight shape {tuple(w_dense.shape)}, "
            f"expected {expected_dense_shape}"
        )
    O = w_dense.view(hidden_size, num_heads, head_dim).permute(1, 2, 0).contiguous()

    b_Q = b_K = b_V = b_O = None
    if attn.query_key_value.bias is not None:
        b_qkv = attn.query_key_value.bias.detach().to(device="cpu", dtype=dtype)
        b_Q, b_K, b_V = b_qkv.view(num_heads, 3 * head_dim).chunk(3, dim=1)
        b_Q, b_K, b_V = b_Q.contiguous(), b_K.contiguous(), b_V.contiguous()
    if attn.dense.bias is not None:
        b_O = attn.dense.bias.detach().to(device="cpu", dtype=dtype).contiguous()

    return AttentionHeadWeights(
        Q=Q,
        K=K,
        V=V,
        O=O,
        b_Q=b_Q,
        b_K=b_K,
        b_V=b_V,
        b_O=b_O,
        rotary_ndims=rotary_ndims,
        num_heads=num_heads,
        head_dim=head_dim,
        hidden_size=hidden_size,
    )


def compute_rope_plane_imbalance(
    Q: torch.Tensor,
    K: torch.Tensor,
    rotary_ndims: int,
    eps: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Compute per-RoPE-plane scalar imbalance c_p and ratio rho_p.

    GPTNeoX uses rotate_half on the first `rotary_ndims` dimensions of each head,
    so frequency plane p in {0, ..., rotary_ndims//2 - 1} pairs dimensions:
        (p, p + rotary_ndims // 2).

    Args:
        Q: (..., d_model, d_head)
        K: (..., d_model, d_head)
        rotary_ndims: number of RoPE-rotated dimensions per head (must be even).
    """
    if rotary_ndims % 2 != 0:
        raise ValueError(f"rotary_ndims must be even, got {rotary_ndims}")

    Q = Q.to(device="cpu", dtype=torch.float64)
    K = K.to(device="cpu", dtype=torch.float64)
    n_planes = rotary_ndims // 2

    if n_planes == 0:
        batch_shape = Q.shape[:-2]
        empty = torch.zeros((*batch_shape, 0), dtype=torch.float64)
        zeros = torch.zeros(batch_shape, dtype=torch.float64)
        return {
            "c_p": empty,
            "norm_imbalance_p": empty,
            "rho_p": empty,
            "abs_log_rho_p": empty,
            "q_norm_sq_p": empty,
            "k_norm_sq_p": empty,
            "mean_abs_c_p": zeros,
            "mean_norm_imbalance": zeros,
            "l2_norm_imbalance": zeros,
            "mean_rho_p": zeros,
            "mean_abs_log_rho_p": zeros,
        }

    # Stack paired dimensions (p, p + n_planes) -> shape (..., d_model, n_planes, 2)
    Q_first = Q[..., :n_planes]
    Q_second = Q[..., n_planes:rotary_ndims]
    K_first = K[..., :n_planes]
    K_second = K[..., n_planes:rotary_ndims]

    # Frobenius norm squared per 2D plane: sum over d_model and the 2 paired dims
    q_norm_sq_p = (Q_first.pow(2) + Q_second.pow(2)).sum(dim=-2)  # (..., n_planes)
    k_norm_sq_p = (K_first.pow(2) + K_second.pow(2)).sum(dim=-2)  # (..., n_planes)

    q_norm_p = torch.sqrt(q_norm_sq_p.clamp_min(0.0))
    k_norm_p = torch.sqrt(k_norm_sq_p.clamp_min(0.0))

    c_p = q_norm_sq_p - k_norm_sq_p
    denom_p = q_norm_sq_p + k_norm_sq_p + eps
    norm_imbalance_p = c_p.abs() / denom_p
    rho_p = q_norm_p / (k_norm_p + eps)
    abs_log_rho_p = torch.log((q_norm_p + eps) / (k_norm_p + eps)).abs()

    total_rope_denom = (q_norm_sq_p + k_norm_sq_p).sum(dim=-1) + eps
    l2_norm_imbalance = torch.linalg.vector_norm(c_p, dim=-1) / total_rope_denom

    return {
        "c_p": c_p,
        "norm_imbalance_p": norm_imbalance_p,
        "rho_p": rho_p,
        "abs_log_rho_p": abs_log_rho_p,
        "q_norm_sq_p": q_norm_sq_p,
        "k_norm_sq_p": k_norm_sq_p,
        "mean_abs_c_p": c_p.abs().mean(dim=-1),
        "mean_norm_imbalance": norm_imbalance_p.mean(dim=-1),
        "l2_norm_imbalance": l2_norm_imbalance,
        "mean_rho_p": rho_p.mean(dim=-1),
        "mean_abs_log_rho_p": abs_log_rho_p.mean(dim=-1),
    }


def compute_matrix_qk_imbalance(
    Q: torch.Tensor,
    K: torch.Tensor,
    eps: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Compute full matrix QK imbalance C = Q^T Q - K^T K.

    Args:
        Q: (..., d_model, r)
        K: (..., d_model, r)
    """
    Q = Q.to(device="cpu", dtype=torch.float64)
    K = K.to(device="cpu", dtype=torch.float64)

    C = Q.transpose(-1, -2) @ Q - K.transpose(-1, -2) @ K  # (..., r, r)
    raw_frob = torch.linalg.matrix_norm(C, ord="fro")
    q_norm_sq = Q.pow(2).sum(dim=(-2, -1))
    k_norm_sq = K.pow(2).sum(dim=(-2, -1))
    denom = q_norm_sq + k_norm_sq + eps
    norm_imbalance = raw_frob / denom
    qk_norm_ratio = torch.sqrt(q_norm_sq.clamp_min(0.0)) / (
        torch.sqrt(k_norm_sq.clamp_min(0.0)) + eps
    )

    return {
        "C": C,
        "raw_frob": raw_frob,
        "norm_imbalance": norm_imbalance,
        "q_norm_sq": q_norm_sq,
        "k_norm_sq": k_norm_sq,
        "qk_norm_ratio": qk_norm_ratio,
    }


def compute_vo_imbalance(
    V: torch.Tensor,
    O: torch.Tensor,
    eps: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Compute full matrix VO imbalance C_VO = V^T V - O O^T.

    Args:
        V: (..., d_model, d_head)
        O: (..., d_head, d_model)
    """
    V = V.to(device="cpu", dtype=torch.float64)
    O = O.to(device="cpu", dtype=torch.float64)

    C = V.transpose(-1, -2) @ V - O @ O.transpose(-1, -2)  # (..., d_head, d_head)
    raw_frob = torch.linalg.matrix_norm(C, ord="fro")
    v_norm_sq = V.pow(2).sum(dim=(-2, -1))
    o_norm_sq = O.pow(2).sum(dim=(-2, -1))
    denom = v_norm_sq + o_norm_sq + eps
    norm_imbalance = raw_frob / denom
    vo_norm_ratio = torch.sqrt(v_norm_sq.clamp_min(0.0)) / (
        torch.sqrt(o_norm_sq.clamp_min(0.0)) + eps
    )

    return {
        "C": C,
        "raw_frob": raw_frob,
        "norm_imbalance": norm_imbalance,
        "v_norm_sq": v_norm_sq,
        "o_norm_sq": o_norm_sq,
        "vo_norm_ratio": vo_norm_ratio,
    }


def compute_layer_symmetry_metrics(
    weights: AttentionHeadWeights,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compute all QK (RoPE planes, non-RoPE, full) and VO symmetry metrics for one layer."""
    r = weights.rotary_ndims
    rope = compute_rope_plane_imbalance(weights.Q, weights.K, r, eps=eps)
    qk_rope_matrix = compute_matrix_qk_imbalance(
        weights.Q[..., :r], weights.K[..., :r], eps=eps
    )
    qk_norope = compute_matrix_qk_imbalance(
        weights.Q[..., r:], weights.K[..., r:], eps=eps
    )
    qk_full = compute_matrix_qk_imbalance(weights.Q, weights.K, eps=eps)
    vo = compute_vo_imbalance(weights.V, weights.O, eps=eps)

    return {
        "rope": rope,
        "qk_rope_matrix": qk_rope_matrix,
        "qk_norope": qk_norope,
        "qk_full": qk_full,
        "vo": vo,
    }


def compute_excess_kurtosis(x: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute Fisher excess kurtosis E[(x - mu)^4] / Var(x)^2 - 3 in float64."""
    flat = x.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    if flat.numel() == 0:
        return 0.0
    mean = flat.mean()
    centered = flat - mean
    var = centered.pow(2).mean()
    if var.item() <= eps:
        return 0.0
    m4 = centered.pow(4).mean()
    return float((m4 / (var.pow(2) + eps) - 3.0).item())


def compute_outlier_ratio(x: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute max(|x|) / (median(|x|) + eps) in float64."""
    abs_flat = x.detach().to(device="cpu", dtype=torch.float64).abs().reshape(-1)
    if abs_flat.numel() == 0:
        return 0.0
    max_val = abs_flat.max()
    med_val = abs_flat.median()
    return float((max_val / (med_val + eps)).item())


@torch.no_grad()
def compute_activation_metrics(
    model: GPTNeoXForCausalLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Run CPU forward passes on a fixed probe batch to measure residual-stream
    excess kurtosis, max/median outlier ratio, attention logit max magnitude,
    attention entropy, and probe cross-entropy loss.
    """
    model.eval()
    input_ids = input_ids.to(device="cpu", dtype=torch.long)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device="cpu")

    num_layers = len(model.gpt_neox.layers)
    n_total = input_ids.shape[0]
    seq_len = input_ids.shape[1]

    # Accumulate residual streams per layer on CPU across mini-batches so kurtosis &
    # median are computed over the exact full probe batch (not averaged per mini-batch).
    layer_residuals: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]
    embed_residuals: list[torch.Tensor] = []
    final_ln_residuals: list[torch.Tensor] = []

    # Per-layer attention stats (logit max over batch, sum of entropy over tokens/heads)
    attn_logit_max = [0.0 for _ in range(num_layers)]
    attn_entropy_sum = [0.0 for _ in range(num_layers)]
    attn_entropy_count = [0 for _ in range(num_layers)]

    # Precompute causal mask for attention logit stats (upper triangle masked out)
    causal_triu = torch.triu(
        torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1
    )

    hooks = []

    def make_layer_hook(layer_idx: int):
        def _hook(_module, _inputs, output):
            hs = output[0] if isinstance(output, tuple) else output
            layer_residuals[layer_idx].append(hs.detach().to(device="cpu", dtype=torch.float32))

        return _hook

    def make_attn_hook(layer_idx: int):
        def _hook(module: GPTNeoXAttention, args, kwargs, _output):
            hidden_states = args[0] if len(args) > 0 else kwargs["hidden_states"]
            position_embeddings = kwargs.get("position_embeddings", None)
            if position_embeddings is None and len(args) >= 4:
                position_embeddings = args[3]
            if position_embeddings is None:
                return

            bsz, q_len, _ = hidden_states.shape
            hidden_shape = (bsz, q_len, -1, 3 * module.head_size)
            qkv = module.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
            q, k, _ = qkv.chunk(3, dim=-1)
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            # Pre-softmax scaled attention logits: (B, H, T, T)
            logits = torch.matmul(q, k.transpose(-1, -2)) * module.scaling
            valid_mask = ~causal_triu[:q_len, :q_len]
            valid_max = float(logits[:, :, valid_mask].abs().max().item())
            if valid_max > attn_logit_max[layer_idx]:
                attn_logit_max[layer_idx] = valid_max

            masked_logits = logits.masked_fill(causal_triu[:q_len, :q_len], float("-inf"))
            probs = F.softmax(masked_logits, dim=-1, dtype=torch.float32)
            # Entropy H(p) = -sum p log(p)
            ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)  # (B, H, T)
            attn_entropy_sum[layer_idx] += float(ent.sum(dtype=torch.float64).item())
            attn_entropy_count[layer_idx] += int(ent.numel())

        return _hook

    hooks.append(
        model.gpt_neox.embed_in.register_forward_hook(
            lambda _m, _i, o: embed_residuals.append(o.detach().to(device="cpu", dtype=torch.float32))
        )
    )
    hooks.append(
        model.gpt_neox.final_layer_norm.register_forward_hook(
            lambda _m, _i, o: final_ln_residuals.append(o.detach().to(device="cpu", dtype=torch.float32))
        )
    )
    for idx, layer in enumerate(model.gpt_neox.layers):
        hooks.append(layer.register_forward_hook(make_layer_hook(idx)))
        hooks.append(layer.attention.register_forward_hook(make_attn_hook(idx), with_kwargs=True))

    total_nll = 0.0
    total_tokens = 0
    try:
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            batch_ids = input_ids[start:end]
            batch_mask = attention_mask[start:end] if attention_mask is not None else None
            outputs = model(
                input_ids=batch_ids,
                attention_mask=batch_mask,
                use_cache=False,
            )
            # Compute causal LM cross-entropy loss on shifted logits
            logits = outputs.logits[:, :-1, :].contiguous()
            labels = batch_ids[:, 1:].contiguous()
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                reduction="sum",
            )
            total_nll += float(loss.item())
            total_tokens += int(labels.numel())
    finally:
        for h in hooks:
            h.remove()

    embed_cat = torch.cat(embed_residuals, dim=0)
    final_ln_cat = torch.cat(final_ln_residuals, dim=0)

    per_layer = []
    for idx in range(num_layers):
        res_cat = torch.cat(layer_residuals[idx], dim=0)
        mean_ent = (
            attn_entropy_sum[idx] / attn_entropy_count[idx]
            if attn_entropy_count[idx] > 0
            else 0.0
        )
        per_layer.append(
            {
                "layer": idx,
                "excess_kurtosis": compute_excess_kurtosis(res_cat),
                "outlier_ratio": compute_outlier_ratio(res_cat),
                "residual_rms": float(
                    torch.sqrt(res_cat.to(torch.float64).pow(2).mean()).item()
                ),
                "attn_logit_max": attn_logit_max[idx],
                "attn_entropy": mean_ent,
            }
        )

    probe_loss = total_nll / max(total_tokens, 1)
    return {
        "probe_loss": probe_loss,
        "probe_ppl": float(np.exp(min(probe_loss, 50.0))),
        "embed_excess_kurtosis": compute_excess_kurtosis(embed_cat),
        "embed_outlier_ratio": compute_outlier_ratio(embed_cat),
        "final_ln_excess_kurtosis": compute_excess_kurtosis(final_ln_cat),
        "final_ln_outlier_ratio": compute_outlier_ratio(final_ln_cat),
        "per_layer": per_layer,
    }


# ---------------------------------------------------------------------------
# Part B: Exact-symmetry GPT extraction, step-to-step Noether drift &
# Routhian gauge angular momentum S_k
# ---------------------------------------------------------------------------


def extract_gpt_attention_weights(
    attn: Any,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> AttentionHeadWeights:
    """Extract exact per-head Q, K, V, O matrices from ExactSymmetryAttention.

    Returns matrices in row-vector convention:
        Q, K, V: (num_heads, d_model, d_head)
        O:       (num_heads, d_head, d_model)
    """
    n_head = int(attn.n_head)
    d_head = int(attn.d_head)
    d_model = int(attn.d_model)
    target_device = attn.q_proj.weight.device if device is None else device

    w_q = attn.q_proj.weight.detach().to(device=target_device, dtype=dtype)
    w_k = attn.k_proj.weight.detach().to(device=target_device, dtype=dtype)
    w_v = attn.v_proj.weight.detach().to(device=target_device, dtype=dtype)
    w_o = attn.o_proj.weight.detach().to(device=target_device, dtype=dtype)

    Q = w_q.view(n_head, d_head, d_model).transpose(-1, -2).contiguous()
    K = w_k.view(n_head, d_head, d_model).transpose(-1, -2).contiguous()
    V = w_v.view(n_head, d_head, d_model).transpose(-1, -2).contiguous()
    O = w_o.view(d_model, n_head, d_head).permute(1, 2, 0).contiguous()

    b_Q = (
        attn.q_proj.bias.detach().to(device=target_device, dtype=dtype).view(n_head, d_head).contiguous()
        if attn.q_proj.bias is not None
        else None
    )
    b_K = (
        attn.k_proj.bias.detach().to(device=target_device, dtype=dtype).view(n_head, d_head).contiguous()
        if attn.k_proj.bias is not None
        else None
    )
    b_V = (
        attn.v_proj.bias.detach().to(device=target_device, dtype=dtype).view(n_head, d_head).contiguous()
        if attn.v_proj.bias is not None
        else None
    )
    b_O = (
        attn.o_proj.bias.detach().to(device=target_device, dtype=dtype).contiguous()
        if attn.o_proj.bias is not None
        else None
    )

    rotary_ndims = d_head if getattr(attn, "use_rope", False) else 0
    return AttentionHeadWeights(
        Q=Q,
        K=K,
        V=V,
        O=O,
        b_Q=b_Q,
        b_K=b_K,
        b_V=b_V,
        b_O=b_O,
        rotary_ndims=rotary_ndims,
        num_heads=n_head,
        head_dim=d_head,
        hidden_size=d_model,
    )


@torch.no_grad()
def extract_model_qkvo_tensors(
    model: Any,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract stacked (Q, K, V, O) tensors across all layers of ExactSymmetryGPT.

    Shapes:
        Q, K, V: (n_layer, n_head, d_model, d_head)
        O:       (n_layer, n_head, d_head, d_model)
    """
    qs, ks, vs, os_ = [], [], [], []
    for block in model.blocks:
        w = extract_gpt_attention_weights(block.attn, dtype=dtype, device=device)
        qs.append(w.Q)
        ks.append(w.K)
        vs.append(w.V)
        os_.append(w.O)
    return torch.stack(qs, dim=0), torch.stack(ks, dim=0), torch.stack(vs, dim=0), torch.stack(os_, dim=0)


@torch.no_grad()
def compute_qk_imbalance_device(
    Q: torch.Tensor,
    K: torch.Tensor,
    eps: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Compute C_QK = Q^T Q - K^T K in float64 on the input tensors' device."""
    Q64 = Q.to(dtype=torch.float64)
    K64 = K.to(dtype=torch.float64)
    C = Q64.transpose(-1, -2) @ Q64 - K64.transpose(-1, -2) @ K64
    raw_frob = torch.linalg.matrix_norm(C, ord="fro")
    q_norm_sq = Q64.pow(2).sum(dim=(-2, -1))
    k_norm_sq = K64.pow(2).sum(dim=(-2, -1))
    denom = q_norm_sq + k_norm_sq + eps
    norm_imbalance = raw_frob / denom
    qk_norm_ratio = torch.sqrt(q_norm_sq.clamp_min(0.0)) / (
        torch.sqrt(k_norm_sq.clamp_min(0.0)) + eps
    )
    return {
        "C": C,
        "raw_frob": raw_frob,
        "norm_imbalance": norm_imbalance,
        "q_norm_sq": q_norm_sq,
        "k_norm_sq": k_norm_sq,
        "qk_norm_ratio": qk_norm_ratio,
    }


@torch.no_grad()
def compute_vo_imbalance_device(
    V: torch.Tensor,
    O: torch.Tensor,
    eps: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Compute C_VO = V^T V - O O^T in float64 on the input tensors' device."""
    V64 = V.to(dtype=torch.float64)
    O64 = O.to(dtype=torch.float64)
    C = V64.transpose(-1, -2) @ V64 - O64 @ O64.transpose(-1, -2)
    raw_frob = torch.linalg.matrix_norm(C, ord="fro")
    v_norm_sq = V64.pow(2).sum(dim=(-2, -1))
    o_norm_sq = O64.pow(2).sum(dim=(-2, -1))
    denom = v_norm_sq + o_norm_sq + eps
    norm_imbalance = raw_frob / denom
    vo_norm_ratio = torch.sqrt(v_norm_sq.clamp_min(0.0)) / (
        torch.sqrt(o_norm_sq.clamp_min(0.0)) + eps
    )
    return {
        "C": C,
        "raw_frob": raw_frob,
        "norm_imbalance": norm_imbalance,
        "v_norm_sq": v_norm_sq,
        "o_norm_sq": o_norm_sq,
        "vo_norm_ratio": vo_norm_ratio,
    }


@torch.no_grad()
def compute_imbalance_drift(
    C_prev: torch.Tensor,
    C_curr: torch.Tensor,
) -> torch.Tensor:
    """Compute single-step Frobenius imbalance drift ||C_{k+1} - C_k||_F in float64."""
    diff = C_curr.to(dtype=torch.float64) - C_prev.to(dtype=torch.float64)
    return torch.linalg.matrix_norm(diff, ord="fro")


@torch.no_grad()
def compute_routh_angular_momentum(
    Q_prev: torch.Tensor,
    K_prev: torch.Tensor,
    Q_curr: torch.Tensor,
    K_curr: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute Routhian gauge angular momentum:
        S_k = skew(Q_k^T Q_{k+1} + K_k^T K_{k+1})
    where skew(M) = 0.5 * (M - M^T), in float64 on the input tensors' device.
    """
    Qp = Q_prev.to(dtype=torch.float64)
    Kp = K_prev.to(dtype=torch.float64)
    Qc = Q_curr.to(dtype=torch.float64)
    Kc = K_curr.to(dtype=torch.float64)

    M = Qp.transpose(-1, -2) @ Qc + Kp.transpose(-1, -2) @ Kc
    S = 0.5 * (M - M.transpose(-1, -2))
    frob = torch.linalg.matrix_norm(S, ord="fro")
    return {"S": S, "frob": frob}


@torch.no_grad()
def compute_vo_routh_angular_momentum(
    V_prev: torch.Tensor,
    O_prev: torch.Tensor,
    V_curr: torch.Tensor,
    O_curr: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute VO Routhian gauge angular momentum:
        S_k^{VO} = skew(V_k^T V_{k+1} + O_k O_{k+1}^T)
    in float64 on the input tensors' device.
    """
    Vp = V_prev.to(dtype=torch.float64)
    Op = O_prev.to(dtype=torch.float64)
    Vc = V_curr.to(dtype=torch.float64)
    Oc = O_curr.to(dtype=torch.float64)

    M = Vp.transpose(-1, -2) @ Vc + Op @ Oc.transpose(-1, -2)
    S = 0.5 * (M - M.transpose(-1, -2))
    frob = torch.linalg.matrix_norm(S, ord="fro")
    return {"S": S, "frob": frob}


@torch.no_grad()
def compute_gpt_activation_metrics(
    model: Any,
    val_input_ids: torch.Tensor,
    val_targets: torch.Tensor,
    batch_size: int = 16,
    use_bf16: bool = False,
) -> dict[str, Any]:
    """Evaluate validation loss and residual-stream excess kurtosis / outlier ratio
    on a fixed validation batch for ExactSymmetryGPT.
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

            embed_residuals.append(res["embed"].to(device="cpu", dtype=torch.float32))
            final_ln_residuals.append(res["final_ln"].to(device="cpu", dtype=torch.float32))
            for idx in range(n_layer):
                layer_residuals[idx].append(
                    res["layers"][idx].to(device="cpu", dtype=torch.float32)
                )
    finally:
        model.train(was_training)

    embed_cat = torch.cat(embed_residuals, dim=0)
    final_ln_cat = torch.cat(final_ln_residuals, dim=0)

    per_layer = []
    kurts = []
    ratios = []
    for idx in range(n_layer):
        res_cat = torch.cat(layer_residuals[idx], dim=0)
        k = compute_excess_kurtosis(res_cat)
        r = compute_outlier_ratio(res_cat)
        rms = float(torch.sqrt(res_cat.to(torch.float64).pow(2).mean()).item())
        kurts.append(k)
        ratios.append(r)
        per_layer.append(
            {
                "layer": idx,
                "excess_kurtosis": k,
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
        "mean_outlier_ratio": float(np.mean(ratios)),
        "max_outlier_ratio": float(np.max(ratios)),
        "embed_excess_kurtosis": compute_excess_kurtosis(embed_cat),
        "final_ln_excess_kurtosis": compute_excess_kurtosis(final_ln_cat),
        "per_layer": per_layer,
    }
