"""CPU unit tests for rebalance_swiglu_ab.py (Part C G2: SwiGLU channel scaling and sorting).

Tiny random Qwen2 and Llama models check that every SwiGLU transform used in the G2 runs
leaves the logits unchanged, that `down_l2_eq` gives every `down_proj` column the same L2
norm while `up_proj` absorbs the scale, that MLP biases are handled, and that the channel
sort is exact. No downloads and no GPU.
"""

from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from rebalance_quant_ab import rebalance_hf_attention_inplace, verify_logits_match
from rebalance_swiglu_ab import (
    audit_hf_swiglu_and_vo,
    compute_row_block_metrics,
    permute_hf_swiglu_channels_inplace,
    rebalance_hf_swiglu_inplace,
)

VOCAB = 128
D_MODEL = 256  # o_proj rows hold d_model inputs: one 256-element super-block
D_FF = 512  # down_proj rows hold d_ff inputs: two 256-element super-blocks
ARCHS = ["qwen2", "llama"]
SWIGLU_MODES = ["l2", "linf", "down_l2_eq", "down_linf_eq"]

# Pass bars per dtype. float32 matches the script's own mandatory check (Top-1 == 100%, mean KL < 1e-9).
TOL = {
    torch.float32: {"max_abs_logit_diff": 1e-4, "mean_kl_nats": 1e-9},
    torch.float64: {"max_abs_logit_diff": 1e-9, "mean_kl_nats": 1e-15},
}


def _make_tiny_swiglu(
    arch: str,
    *,
    mlp_bias: bool = False,
    dtype: torch.dtype = torch.float32,
    seed: int = 2026,
) -> torch.nn.Module:
    """Tiny GQA model (2 layers, 4 query heads, 2 KV heads) with spread-out SwiGLU channel norms."""
    torch.manual_seed(seed)
    common = dict(
        vocab_size=VOCAB,
        hidden_size=D_MODEL,
        intermediate_size=D_FF,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        initializer_range=0.1,
    )
    if arch == "qwen2":
        if mlp_bias:
            raise ValueError("Qwen2 MLPs have no bias option")
        model = Qwen2ForCausalLM(Qwen2Config(**common))
    elif arch == "llama":
        model = LlamaForCausalLM(LlamaConfig(**common, mlp_bias=mlp_bias))
    else:
        raise ValueError(arch)
    model = model.to(dtype=dtype).eval()

    gen = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for layer in model.model.layers:
            mlp = layer.mlp
            # Log-normal per-channel factors (sigma 0.5) stay well inside the (0.05, 20) scale clamp.
            col = torch.exp(0.5 * torch.randn(D_FF, generator=gen, dtype=torch.float64)).to(dtype)
            row = torch.exp(0.5 * torch.randn(D_FF, generator=gen, dtype=torch.float64)).to(dtype)
            mlp.down_proj.weight.mul_(col[None, :])
            mlp.up_proj.weight.mul_(row[:, None])
            for lin in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
                if lin.bias is not None:
                    lin.bias.normal_(0.0, 0.2, generator=gen)
            attn = layer.self_attn
            for lin in (attn.q_proj, attn.k_proj, attn.v_proj):
                if lin.bias is not None:  # Qwen2 has Q/K/V biases
                    lin.bias.normal_(0.0, 0.2, generator=gen)
    return model


def _logits(model: torch.nn.Module, seed: int = 7) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(0, VOCAB, (2, 24), generator=gen)
    with torch.no_grad():
        return model(input_ids=input_ids, use_cache=False).logits.clone()


def _assert_same_function(logits0: torch.Tensor, logits1: torch.Tensor, dtype: torch.dtype) -> None:
    equiv = verify_logits_match(logits0, logits1)
    assert equiv["max_abs_logit_diff"] < TOL[dtype]["max_abs_logit_diff"], equiv
    assert equiv["mean_kl_nats"] < TOL[dtype]["mean_kl_nats"], equiv
    assert equiv["top1_agreement_pct"] == 100.0, equiv


def _geomean(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(torch.log(x).mean())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["fp32", "fp64"])
@pytest.mark.parametrize("mode", SWIGLU_MODES)
@pytest.mark.parametrize("arch", ARCHS)
def test_swiglu_scaling_keeps_logits(arch: str, mode: str, dtype: torch.dtype):
    """Each SwiGLU scaling mode leaves the logits unchanged (float32 bar = the script's own check)."""
    model = _make_tiny_swiglu(arch, dtype=dtype)
    logits0 = _logits(model)
    stats = rebalance_hf_swiglu_inplace(model, mode=mode)
    assert stats["mode"] == mode
    assert stats["num_clamped"] == 0
    _assert_same_function(logits0, _logits(model), dtype)


@pytest.mark.parametrize("arch", ARCHS)
def test_down_l2_eq_equalizes_down_columns_and_up_proj_absorbs_scale(arch: str):
    """down_l2_eq: every down_proj column ends at the geometric-mean L2 norm; up_proj rows carry s_i."""
    model = _make_tiny_swiglu(arch, dtype=torch.float64)
    layers = model.model.layers
    norms0 = [layer.mlp.down_proj.weight.norm(dim=0).clone() for layer in layers]
    up0 = [layer.mlp.up_proj.weight.clone() for layer in layers]
    gate0 = [layer.mlp.gate_proj.weight.clone() for layer in layers]
    before = compute_row_block_metrics(layers[0].mlp.down_proj.weight)
    assert before["col_l2_blk32_ratio_mean"] > 1.5  # the test model has spread to remove

    rebalance_hf_swiglu_inplace(model, mode="down_l2_eq")

    for layer, n0, w_up0, w_gate0 in zip(layers, norms0, up0, gate0):
        gm = _geomean(n0)
        s = n0 / gm
        n1 = layer.mlp.down_proj.weight.norm(dim=0)
        torch.testing.assert_close(n1, gm.expand_as(n1), rtol=1e-9, atol=0.0)
        torch.testing.assert_close(layer.mlp.up_proj.weight, w_up0 * s[:, None], rtol=1e-9, atol=0.0)
        assert torch.equal(layer.mlp.gate_proj.weight, w_gate0)
        after = compute_row_block_metrics(layer.mlp.down_proj.weight)  # computed in float32
        assert after["col_l2_blk32_ratio_max"] == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("arch", ARCHS)
def test_down_l2_eq_column_ratio_in_audit_fp32(arch: str):
    """The audit's 32-column block ratio goes to 1.0 in float32, as in the G2 audit JSON."""
    model = _make_tiny_swiglu(arch, dtype=torch.float32)
    before = audit_hf_swiglu_and_vo(model)["down_proj_blk32_mean"]["col_l2_blk32_ratio_mean"]
    rebalance_hf_swiglu_inplace(model, mode="down_l2_eq")
    after = audit_hf_swiglu_and_vo(model)["down_proj_blk32_mean"]
    assert before > 1.5
    assert after["col_l2_blk32_ratio_mean"] == pytest.approx(1.0, abs=1e-5)
    assert after["col_l2_blk32_ratio_max"] == pytest.approx(1.0, abs=1e-5)


def test_mlp_bias_handling_llama():
    """With MLP biases, b_up is scaled with W_up's rows; b_gate and b_down stay as they are."""
    model = _make_tiny_swiglu("llama", mlp_bias=True, dtype=torch.float64)
    assert audit_hf_swiglu_and_vo(model, compute_blocks=False)["has_mlp_bias"] is True
    mlps = [layer.mlp for layer in model.model.layers]
    b_gate0 = [m.gate_proj.bias.clone() for m in mlps]
    b_up0 = [m.up_proj.bias.clone() for m in mlps]
    b_down0 = [m.down_proj.bias.clone() for m in mlps]
    s_all = [m.down_proj.weight.norm(dim=0) / _geomean(m.down_proj.weight.norm(dim=0)) for m in mlps]
    logits0 = _logits(model)

    rebalance_hf_swiglu_inplace(model, mode="down_l2_eq")

    for m, bg, bu, bd, s in zip(mlps, b_gate0, b_up0, b_down0, s_all):
        torch.testing.assert_close(m.up_proj.bias, bu * s, rtol=1e-9, atol=0.0)
        assert torch.equal(m.gate_proj.bias, bg)
        assert torch.equal(m.down_proj.bias, bd)
    _assert_same_function(logits0, _logits(model), torch.float64)

    # Sensitivity check: leaving b_up unscaled breaks the equivalence.
    with torch.no_grad():
        mlps[0].up_proj.bias.copy_(b_up0[0])
    assert verify_logits_match(logits0, _logits(model))["max_abs_logit_diff"] > 1e-4


def test_qwen2_has_no_mlp_bias():
    model = _make_tiny_swiglu("qwen2", dtype=torch.float32)
    assert audit_hf_swiglu_and_vo(model, compute_blocks=False)["has_mlp_bias"] is False


@pytest.mark.parametrize(
    ("mode", "sort_by"),
    [("down_l2_eq", "down_linf"), ("down_linf_eq", "down_l2")],
    ids=["down_l2_eq_perm", "down_linf_eq_perm"],
)
@pytest.mark.parametrize("arch", ARCHS)
def test_channel_sort_is_exact_and_sorted(arch: str, mode: str, sort_by: str):
    """Sorting intermediate channels (rows of gate/up and their biases, columns of down) is exact."""
    model = _make_tiny_swiglu(arch, mlp_bias=(arch == "llama"), dtype=torch.float32)
    logits0 = _logits(model)
    rebalance_hf_swiglu_inplace(model, mode=mode)
    stats = permute_hf_swiglu_channels_inplace(model, sort_by=sort_by, descending=True)
    assert stats == {"sort_by": sort_by, "descending": True, "num_layers": 2}
    _assert_same_function(logits0, _logits(model), torch.float32)
    for layer in model.model.layers:
        w_down = layer.mlp.down_proj.weight
        key = w_down.abs().amax(dim=0) if sort_by == "down_linf" else w_down.pow(2).sum(dim=0)
        assert torch.all(key[:-1] >= key[1:])


@pytest.mark.parametrize("arch", ARCHS)
def test_full_l2_with_attention_keeps_logits(arch: str):
    """The full_l2 variant (per-RoPE-plane QK + per-channel V/O + SwiGLU l2) is exact."""
    model = _make_tiny_swiglu(arch, dtype=torch.float32)
    logits0 = _logits(model)
    rebalance_hf_attention_inplace(model, rebalance_qk=True, rebalance_vo=True, vo_per_channel=True)
    rebalance_hf_swiglu_inplace(model, mode="l2")
    _assert_same_function(logits0, _logits(model), torch.float32)


def test_none_modes_leave_weights_untouched():
    model = _make_tiny_swiglu("llama", mlp_bias=True, dtype=torch.float32)
    state0 = {k: v.clone() for k, v in model.state_dict().items()}
    assert rebalance_hf_swiglu_inplace(model, mode="none") == {"mode": "none"}
    assert permute_hf_swiglu_channels_inplace(model, sort_by="none") == {"sort_by": "none"}
    for k, v in model.state_dict().items():
        assert torch.equal(v, state0[k]), k


def test_unknown_modes_raise_before_changing_weights():
    model = _make_tiny_swiglu("qwen2", dtype=torch.float32)
    state0 = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(ValueError):
        rebalance_hf_swiglu_inplace(model, mode="bogus")
    with pytest.raises(ValueError):
        permute_hf_swiglu_channels_inplace(model, sort_by="bogus")
    for k, v in model.state_dict().items():
        assert torch.equal(v, state0[k]), k


def test_row_block_quantizer_absorbs_row_scaling_but_not_column_scaling():
    """In the audit's simulated row-block quantizer, scaling a whole row (what up_proj receives) leaves
    that row's relative error unchanged, while unequal column scales inside a block (what down_proj
    receives) change it. Powers of two keep the row check exact in floating point."""
    gen = torch.Generator().manual_seed(11)
    w = torch.randn(4, D_FF, generator=gen, dtype=torch.float64)
    for i, c in enumerate([0.25, 0.5, 2.0, 8.0]):
        row = w[i : i + 1]
        base = compute_row_block_metrics(row)
        scaled = compute_row_block_metrics(row * c)
        for key in ("sim_q2_rel_mse", "sim_q4_rel_mse", "crest_mean", "span_rms_mean"):
            assert scaled[key] == pytest.approx(base[key], rel=1e-12), key
    col_scale = torch.exp(torch.randn(D_FF, generator=gen, dtype=torch.float64))
    base_all = compute_row_block_metrics(w)
    col_scaled = compute_row_block_metrics(w * col_scale[None, :])
    assert col_scaled["sim_q2_rel_mse"] != pytest.approx(base_all["sim_q2_rel_mse"], rel=1e-3)


# --------------------------------------------------------------------------------------------------
# Command line and input checks
# --------------------------------------------------------------------------------------------------


def _save_tiny_checkpoint(arch: str, path) -> None:
    """Save a tiny model with an offline word-level tokenizer that covers the probe prompt."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from rebalance_swiglu_ab import PROBE_TEXT

    _make_tiny_swiglu(arch).save_pretrained(str(path), safe_serialization=True)
    pre = pre_tokenizers.Whitespace()
    words = sorted({w for w, _ in pre.pre_tokenize_str(PROBE_TEXT)})
    assert len(words) < VOCAB
    vocab = {"[UNK]": 0, **{w: i + 1 for i, w in enumerate(words)}}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]").save_pretrained(str(path))


@pytest.mark.parametrize("arch,expected", [("qwen2", "Qwen2ForCausalLM"), ("llama", "LlamaForCausalLM")])
def test_cli_down_l2_eq_end_to_end(tmp_path, monkeypatch, arch: str, expected: str) -> None:
    import json

    from transformers import AutoModelForCausalLM

    from rebalance_swiglu_ab import main

    src, out, rep = tmp_path / "src", tmp_path / "out", tmp_path / "report.json"
    _save_tiny_checkpoint(arch, src)
    monkeypatch.chdir(tmp_path)
    report = main(["--model-dir", str(src), "--output-dir", str(out), "--report-json", str(rep),
                   "--swiglu-mode", "down_l2_eq"])

    assert report["architecture"] == expected
    assert report["swiglu_mode"] == "down_l2_eq"
    assert report["equivalence"]["top1_agreement_pct"] == 100.0
    assert report["equivalence"]["mean_kl_nats"] < 1e-9
    assert report["model_dir"] == "src" and report["output_dir"] == "out"  # no absolute paths in reports
    assert json.loads(rep.read_text(encoding="utf-8")) == json.loads(json.dumps(report))

    saved = AutoModelForCausalLM.from_pretrained(str(out), dtype=torch.float32).eval()
    assert next(saved.parameters()).dtype == torch.float32
    for layer in saved.model.layers:
        norms = layer.mlp.down_proj.weight.to(torch.float64).norm(dim=0)
        # Saved in BF16: every column norm within BF16 rounding of the layer's geometric mean.
        assert torch.allclose(norms, torch.exp(torch.log(norms).mean()).expand_as(norms), rtol=5e-3)


def test_cli_defaults_are_unchanged() -> None:
    from rebalance_swiglu_ab import build_parser

    args = build_parser().parse_args(["--model-dir", "m"])
    assert (args.swiglu_mode, args.sort_down_channels, args.include_attn, args.vo_per_channel) == (
        "l2", "none", False, False)
    assert args.output_dir is None and args.report_json is None and not args.no_verify_fp32


def test_structure_check_rejects_non_swiglu_models() -> None:
    from transformers import GPT2Config, GPT2LMHeadModel

    from rebalance_swiglu_ab import check_swiglu_structure

    gpt2 = GPT2LMHeadModel(GPT2Config(n_layer=1, n_embd=32, n_head=2, vocab_size=64, n_positions=32))
    before = {k: v.clone() for k, v in gpt2.state_dict().items()}
    with pytest.raises(ValueError, match="model.model.layers"):
        check_swiglu_structure(gpt2)
    with pytest.raises(ValueError, match="model.model.layers"):
        rebalance_hf_swiglu_inplace(gpt2, mode="down_l2_eq")
    with pytest.raises(ValueError, match="model.model.layers"):
        permute_hf_swiglu_channels_inplace(gpt2, sort_by="down_l2")
    assert all(torch.equal(before[k], v) for k, v in gpt2.state_dict().items())

    gelu = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                        num_attention_heads=2, num_key_value_heads=1, hidden_act="gelu"))
    with pytest.raises(ValueError, match="silu"):
        check_swiglu_structure(gelu)

    from rebalance_swiglu_ab import check_swiglu_structure as check

    assert check(_make_tiny_swiglu("qwen2")) == "Qwen2ForCausalLM"
    assert check(_make_tiny_swiglu("llama")) == "LlamaForCausalLM"
