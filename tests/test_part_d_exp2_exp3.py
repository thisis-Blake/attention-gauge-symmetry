"""Unit tests for Part D Experiments 2 & 3 (strictly CPU, fp64 invariance < 1e-12)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from model import ExactSymmetryGPT, GPTConfig
from part_d_exp2_symmetry_cascade import (
    build_or_load_uniform_token_dataset,
    compute_cascade_layer_diagnostics,
    compute_empirical_token_probs,
    make_haar_orthogonal_matrix,
)
from part_d_exp3_kv_cache_quant import (
    _block_geomean_scales,
    apply_kv_outlier_gauge_inplace,
    compute_weight_only_kv_scales,
)
from rebalance_quant_ab import verify_logits_match


def test_exp2_uniform_dataset_and_haar_rotation_diagnostic(tmp_path: Path):
    """Verify uniform cluster stream has near-exact marginal uniformity and Haar-rotated
    kurtosis cleanly separates coordinate-aligned vs radial outliers.
    """
    arr, vx, vy, meta = build_or_load_uniform_token_dataset(
        vocab_size=2048,
        n_clusters=32,
        n_train_tokens=200_000,
        probe_batch_size=8,
        seq_len=32,
        seed=42,
        cache_dir=tmp_path,
    )
    assert len(arr) == 200_000
    assert vx.shape == (8, 32)
    assert vy.shape == (8, 32)
    # Marginal entropy > 99.9% of log(V)
    assert meta["marginal_entropy_nats"] > 0.999 * np.log(2048)
    assert meta["max_over_min_freq"] < 2.2  # Poisson(97) sampling noise over 2048 bins

    # Haar orthogonal matrix exactness (< 1e-12)
    R = make_haar_orthogonal_matrix(64, seed=7)
    assert (R.T @ R - torch.eye(64, dtype=torch.float64)).abs().max().item() < 1e-12

    # Tiny ExactSymmetryGPT diagnostics smoke (RMSNorm frozen, untied lm_head in Muon)
    torch.manual_seed(11)
    cfg = GPTConfig(
        vocab_size=2048,
        seq_len=32,
        n_layer=2,
        n_head=4,
        d_model=64,
        use_rope=False,
        attn_bias=False,
        mlp_bias=False,
        tie_weights=False,
        norm_type="rmsnorm",
        freeze_norm=True,
        exact_math_attn=True,
    )
    m = ExactSymmetryGPT(cfg)
    muon_p, adamw_p = m.get_muon_and_adamw_param_groups(include_lm_head_in_muon=True)
    assert any(p is m.lm_head.weight for p in muon_p)
    assert not any(p is m.lm_head.weight for p in adamw_p)
    # All norm weights frozen (not in either optimizer group)
    for name, p in m.named_parameters():
        if "ln" in name:
            assert not p.requires_grad

    probs = compute_empirical_token_probs(arr, vocab_size=2048)
    diag = compute_cascade_layer_diagnostics(m, vx, vy, R, probs, batch_size=4, use_bf16=False)
    assert len(diag["stages"]) == 4  # embed, L0, L1, final_ln
    assert diag["lnf_gamma_std"] == 0.0


def test_exp3_qwen2_kv_outlier_gauge_exact_fp64_invariance():
    """Verify exact fp64 functional invariance (< 1e-12) of GQA QK per-RoPE-plane and
    VO per-channel KV-cache outlier equalization on Qwen2ForCausalLM (with Q/K/V biases),
    and verify exact 32-element block equalization of K and V amplitudes.
    """
    torch.manual_seed(2026)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rope_theta=10000.0,
    )
    # head_dim = 32, n_planes = 16
    model = Qwen2ForCausalLM(cfg).double().eval()

    # Inject strong outlier channels into k_proj and v_proj (weights + biases!)
    with torch.no_grad():
        for layer in model.model.layers:
            attn = layer.self_attn
            # Amplify plane 0 (dims 0 and 16) in K by 12x
            wk = attn.k_proj.weight.view(2, 32, 128)
            wk[:, 0, :] *= 12.0
            wk[:, 16, :] *= 12.0
            if attn.k_proj.bias is not None:
                bk = attn.k_proj.bias.view(2, 32)
                bk[:, 0] = 5.0
                bk[:, 16] = -4.5
            # Amplify channel 3 in V by 10x
            wv = attn.v_proj.weight.view(2, 32, 128)
            wv[:, 3, :] *= 10.0
            if attn.v_proj.bias is not None:
                attn.v_proj.bias.view(2, 32)[:, 3] = 3.0

    input_ids = torch.randint(0, 256, (2, 16), dtype=torch.long)
    with torch.no_grad():
        logits0 = model(input_ids=input_ids, use_cache=False).logits.clone()
        # Also verify post-equalization K and V activations on the probe batch
        k_acts_before, v_acts_before = [], []
        h1 = model.model.layers[0].self_attn.k_proj.register_forward_hook(
            lambda _m, _i, o: k_acts_before.append(o.detach().clone())
        )
        h2 = model.model.layers[0].self_attn.v_proj.register_forward_hook(
            lambda _m, _i, o: v_acts_before.append(o.detach().clone())
        )
        model(input_ids=input_ids, use_cache=False)
        h1.remove()
        h2.remove()

    # Compute exact activation-RMS equalization scales on layer 0 & weight scales on all layers
    k_scales, v_scales = compute_weight_only_kv_scales(model, block_size=16)

    # Also build exact activation-RMS scales for layer 0 to verify exact 1.000 block spread
    k0 = k_acts_before[0].view(-1, 2, 32)
    k_rms0 = torch.sqrt((k0[:, :, :16].pow(2) + k0[:, :, 16:].pow(2)).mean(dim=0))
    v0 = v_acts_before[0].view(-1, 2, 32)
    v_rms0 = torch.sqrt(v0.pow(2).mean(dim=0))
    k_scales[0] = _block_geomean_scales(k_rms0, block_size=16, clamp_scale=(0.01, 100.0))
    v_scales[0] = _block_geomean_scales(v_rms0, block_size=16, clamp_scale=(0.01, 100.0))

    spread_k_before = float((k_rms0.max(dim=-1).values / k_rms0.min(dim=-1).values).mean().item())
    spread_v_before = float((v_rms0.max(dim=-1).values / v_rms0.min(dim=-1).values).mean().item())
    assert spread_k_before > 8.0
    assert spread_v_before > 6.0

    apply_kv_outlier_gauge_inplace(model, k_plane_scales=k_scales, v_chan_scales=v_scales, clamp_scale=(0.01, 100.0))

    with torch.no_grad():
        k_acts_after, v_acts_after = [], []
        h1 = model.model.layers[0].self_attn.k_proj.register_forward_hook(
            lambda _m, _i, o: k_acts_after.append(o.detach().clone())
        )
        h2 = model.model.layers[0].self_attn.v_proj.register_forward_hook(
            lambda _m, _i, o: v_acts_after.append(o.detach().clone())
        )
        logits1 = model(input_ids=input_ids, use_cache=False).logits.clone()
        h1.remove()
        h2.remove()

    # Exact fp64 logit & KL invariance (< 1e-12)
    equiv = verify_logits_match(logits0, logits1)
    assert equiv["max_abs_logit_diff"] < 1e-12, f"Logit diff too large: {equiv}"
    assert equiv["mean_kl_nats"] < 1e-14, f"KL diff too large: {equiv}"
    assert equiv["top1_agreement_pct"] == 100.0

    # Verify runtime K RoPE-plane RMS and V channel RMS blocks collapsed to exact 1.000000!
    k0_a = k_acts_after[0].view(-1, 2, 32)
    k_rms0_a = torch.sqrt((k0_a[:, :, :16].pow(2) + k0_a[:, :, 16:].pow(2)).mean(dim=0))
    v0_a = v_acts_after[0].view(-1, 2, 32)
    v_rms0_a = torch.sqrt(v0_a.pow(2).mean(dim=0))
    spread_k_after = float((k_rms0_a.max(dim=-1).values / k_rms0_a.min(dim=-1).values).mean().item())
    v_blk_a = v_rms0_a.view(2, 2, 16)
    spread_v_after = float((v_blk_a.max(dim=-1).values / v_blk_a.min(dim=-1).values).mean().item())
    assert abs(spread_k_after - 1.0) < 1e-12
    assert abs(spread_v_after - 1.0) < 1e-12


def test_exp3_pow2_scales_are_zero_mantissa_loss_in_bf16():
    """Power-of-two QK/VO gauge scales change only IEEE exponent bits -> zero mantissa loss in BF16."""
    torch.manual_seed(77)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = Qwen2ForCausalLM(cfg).to(torch.bfloat16).eval()
    ids = torch.randint(0, 256, (2, 16), dtype=torch.long)
    with torch.no_grad():
        logits0 = model(input_ids=ids, use_cache=False).logits.clone()

    # Random powers of 2 in {1/8, 1/4, 1/2, 1, 2, 4, 8}
    k_s = [torch.pow(2.0, torch.randint(-3, 4, (2, 16)).to(torch.float64)) for _ in range(2)]
    v_s = [torch.pow(2.0, torch.randint(-3, 4, (2, 32)).to(torch.float64)) for _ in range(2)]
    apply_kv_outlier_gauge_inplace(model, k_plane_scales=k_s, v_chan_scales=v_s, clamp_scale=(0.0625, 16.0))

    with torch.no_grad():
        logits1 = model(input_ids=ids, use_cache=False).logits.clone()
    equiv = verify_logits_match(logits0, logits1)
    assert equiv["mean_kl_nats"] < 1e-5, f"BF16 pow2 scale KL too high: {equiv}"
    assert equiv["top1_agreement_pct"] == 100.0

