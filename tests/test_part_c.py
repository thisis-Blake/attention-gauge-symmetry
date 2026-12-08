"""CPU unit tests for Part C Track 2 exact zero-loss GQA QK/VO gauge rebalancing."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from part_c_eval import parse_perplexity_output
from rebalance_quant_ab import (
    audit_hf_attention_imbalance,
    rebalance_hf_attention_inplace,
    verify_logits_match,
)


def _make_imbalanced_qwen2(dtype: torch.dtype = torch.float64) -> Qwen2ForCausalLM:
    torch.manual_seed(2026)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=96,
        intermediate_size=192,
        num_hidden_layers=2,
        num_attention_heads=6,
        num_key_value_heads=2,  # GQA group size = 3, head_dim = 16
        max_position_embeddings=64,
    )
    model = Qwen2ForCausalLM(cfg).to(dtype=dtype).eval()
    # Deliberately introduce strong QK & VO imbalance + non-zero Q/K/V biases!
    with torch.no_grad():
        for layer in model.model.layers:
            attn = layer.self_attn
            attn.q_proj.weight.mul_(4.0)
            attn.k_proj.weight.mul_(0.25)
            attn.v_proj.weight.mul_(3.5)
            attn.o_proj.weight.mul_(0.3)
            if attn.q_proj.bias is not None:
                attn.q_proj.bias.normal_(0.0, 0.2)
            if attn.k_proj.bias is not None:
                attn.k_proj.bias.normal_(0.0, 0.2)
            if attn.v_proj.bias is not None:
                attn.v_proj.bias.normal_(0.0, 0.2)
    return model


@pytest.mark.parametrize("vo_per_channel", [False, True])
def test_qwen2_gqa_zero_loss_gauge_rebalance_fp64(vo_per_channel: bool):
    """Verify QK per-RoPE-plane and VO rebalancing on GQA Qwen2 with biases:
    - Eliminates QK and VO imbalance to ~0
    - Preserves forward logits identically (< 1e-11 in fp64, KL == 0, 100% Top-1 match)
    """
    model = _make_imbalanced_qwen2(dtype=torch.float64)
    input_ids = torch.randint(0, 256, (2, 16), dtype=torch.long)

    before = audit_hf_attention_imbalance(model)
    assert before["mean_qk_plane_norm_imb"] > 0.85
    assert before["mean_vo_norm_imb"] > 0.85

    with torch.no_grad():
        logits0 = model(input_ids=input_ids, use_cache=False).logits.clone()

    rebalance_hf_attention_inplace(
        model, rebalance_qk=True, rebalance_vo=True, vo_per_channel=vo_per_channel
    )
    after = audit_hf_attention_imbalance(model)
    assert after["mean_qk_plane_norm_imb"] < 1e-10
    assert after["mean_vo_norm_imb"] < (0.05 if vo_per_channel else 1e-10)

    with torch.no_grad():
        logits1 = model(input_ids=input_ids, use_cache=False).logits.clone()

    equiv = verify_logits_match(logits0, logits1)
    assert equiv["max_abs_logit_diff"] < 1e-11
    assert equiv["mean_kl_nats"] < 1e-14
    assert equiv["top1_agreement_pct"] == 100.0


def test_qwen2_gqa_zero_loss_gauge_rebalance_fp32():
    """Verify exactness < 1e-4 in float32 (Part C spec mandatory verification criterion)."""
    model = _make_imbalanced_qwen2(dtype=torch.float32)
    input_ids = torch.randint(0, 256, (2, 16), dtype=torch.long)

    with torch.no_grad():
        logits0 = model(input_ids=input_ids, use_cache=False).logits.clone()

    rebalance_hf_attention_inplace(model, rebalance_qk=True, rebalance_vo=True, vo_per_channel=False)

    with torch.no_grad():
        logits1 = model(input_ids=input_ids, use_cache=False).logits.clone()

    equiv = verify_logits_match(logits0, logits1)
    assert equiv["max_abs_logit_diff"] < 1e-4
    assert equiv["top1_agreement_pct"] == 100.0


def test_parse_perplexity_output_matches_real_log():
    """Verify part_c_eval.parse_perplexity_output parses real llama.cpp KLD logs cleanly."""
    log_path = Path(__file__).resolve().parent.parent / "results/part_c_logs/track2_wiki_rebal_q4km.log"
    parsed = parse_perplexity_output(log_path.read_text(encoding="utf-8"))
    assert parsed["ppl"] == pytest.approx(6.787472)
    assert parsed["mean_kld"] == pytest.approx(0.032787)
    assert parsed["median_kld"] == pytest.approx(0.015173)
    assert parsed["p99_kld"] == pytest.approx(0.315459)
    assert parsed["max_kld"] == pytest.approx(2.258313)
    assert parsed["same_top1_pct"] == pytest.approx(91.562)
