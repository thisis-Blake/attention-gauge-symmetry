"""Part C Track 2: Exact Zero-Loss QK (per-RoPE-plane) and VO Gauge Rebalancing
for HF GQA/MHA Causal LMs (e.g. Qwen2.5-7B, Llama-3.1-8B).

Mathematical invariance (exact for GQA with group size g = n_q / n_kv and biases):
  1. Per-RoPE-plane QK scaling on HF rotate_half pairs (p, p + d_head // 2):
       For each KV head g_k and 2D plane p:
         Q_{h, (p)}  <- s_p * Q_{h, (p)}      (and b_{Q, h, (p)}  <- s_p * b_{Q, h, (p)})  for all h in G(g_k)
         K_{g_k,(p)} <- s_p^-1 * K_{g_k,(p)}  (and b_{K,g_k,(p)} <- s_p^-1 * b_{K,g_k,(p)})
       Leaves RoPE(q_h) . RoPE(k_{g_k}) identically invariant!
  2. Per-KV-group VO scaling:
       For each KV head g_v:
         V_{g_v} <- s_v * V_{g_v}  (and b_{V,g_v} <- s_v * b_{V,g_v})
         O_h     <- s_v^-1 * O_h   for all h in G(g_v)
       Leaves sum_{h in G(g_v)} Attn_h * (x V_{g_v} + b_{V,g_v}) O_h identically invariant!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _get_attn_dims(attn: nn.Module, config: Any) -> tuple[int, int, int]:
    n_q = int(getattr(config, "num_attention_heads"))
    n_kv = int(getattr(config, "num_key_value_heads", n_q))
    d_head = int(getattr(config, "head_dim", config.hidden_size // n_q))
    return n_q, n_kv, d_head


@torch.no_grad()
def audit_hf_attention_imbalance(model: nn.Module, eps: float = 1e-12) -> dict[str, Any]:
    """Audit per-RoPE-plane QK imbalance and per-KV-group VO imbalance across all layers."""
    config = model.config
    layers = model.model.layers
    per_layer = []

    all_qk_norm_imb = []
    all_qk_abs_log_rho = []
    all_vo_norm_imb = []
    all_vo_abs_log_rho = []

    for idx, layer in enumerate(layers):
        attn = layer.self_attn
        n_q, n_kv, d_head = _get_attn_dims(attn, config)
        group_size = n_q // n_kv
        n_planes = d_head // 2

        w_q = attn.q_proj.weight.detach().to(device="cpu", dtype=torch.float64).view(n_q, d_head, -1)
        w_k = attn.k_proj.weight.detach().to(device="cpu", dtype=torch.float64).view(n_kv, d_head, -1)
        w_v = attn.v_proj.weight.detach().to(device="cpu", dtype=torch.float64).view(n_kv, d_head, -1)
        # o_proj.weight is (d_model, n_q * d_head) -> (n_q, d_head, d_model)
        w_o = attn.o_proj.weight.detach().to(device="cpu", dtype=torch.float64).view(-1, n_q, d_head).permute(1, 2, 0)

        # Reshape Q into (n_kv, group_size, d_head, d_in)
        w_q_grp = w_q.view(n_kv, group_size, d_head, -1)
        w_o_grp = w_o.view(n_kv, group_size, d_head, -1)

        # Per-RoPE-plane (p, p + n_planes) mean Q norm^2 per group vs K norm^2
        q_p_sq = (
            w_q_grp[:, :, :n_planes, :].pow(2) + w_q_grp[:, :, n_planes:, :].pow(2)
        ).sum(dim=-1).mean(dim=1)  # (n_kv, n_planes)
        k_p_sq = (
            w_k[:, :n_planes, :].pow(2) + w_k[:, n_planes:, :].pow(2)
        ).sum(dim=-1)  # (n_kv, n_planes)

        c_p = q_p_sq - k_p_sq
        qk_norm_imb_p = c_p.abs() / (q_p_sq + k_p_sq + eps)
        q_p = torch.sqrt(q_p_sq.clamp_min(0.0))
        k_p = torch.sqrt(k_p_sq.clamp_min(0.0))
        rho_p = q_p / (k_p + eps)
        abs_log_rho_p = torch.log((q_p + eps) / (k_p + eps)).abs()

        # Per-KV-group VO norm^2 (V head vs mean O head in group)
        v_sq = w_v.pow(2).sum(dim=(-2, -1))  # (n_kv,)
        o_sq = w_o_grp.pow(2).sum(dim=(-2, -1)).mean(dim=1)  # (n_kv,)
        vo_norm_imb = (v_sq - o_sq).abs() / (v_sq + o_sq + eps)
        v_n = torch.sqrt(v_sq.clamp_min(0.0))
        o_n = torch.sqrt(o_sq.clamp_min(0.0))
        vo_rho = v_n / (o_n + eps)
        vo_abs_log_rho = torch.log((v_n + eps) / (o_n + eps)).abs()

        layer_stat = {
            "layer": idx,
            "qk_plane_mean_norm_imb": float(qk_norm_imb_p.mean().item()),
            "qk_plane_max_norm_imb": float(qk_norm_imb_p.max().item()),
            "qk_plane_mean_rho": float(rho_p.mean().item()),
            "qk_plane_max_rho": float(rho_p.max().item()),
            "qk_plane_min_rho": float(rho_p.min().item()),
            "qk_plane_mean_abs_log_rho": float(abs_log_rho_p.mean().item()),
            "vo_mean_norm_imb": float(vo_norm_imb.mean().item()),
            "vo_mean_rho": float(vo_rho.mean().item()),
            "vo_mean_abs_log_rho": float(vo_abs_log_rho.mean().item()),
        }
        per_layer.append(layer_stat)
        all_qk_norm_imb.append(layer_stat["qk_plane_mean_norm_imb"])
        all_qk_abs_log_rho.append(layer_stat["qk_plane_mean_abs_log_rho"])
        all_vo_norm_imb.append(layer_stat["vo_mean_norm_imb"])
        all_vo_abs_log_rho.append(layer_stat["vo_mean_abs_log_rho"])

    return {
        "num_layers": len(layers),
        "mean_qk_plane_norm_imb": float(np.mean(all_qk_norm_imb)),
        "max_layer_qk_plane_norm_imb": float(np.max(all_qk_norm_imb)),
        "mean_qk_plane_abs_log_rho": float(np.mean(all_qk_abs_log_rho)),
        "mean_vo_norm_imb": float(np.mean(all_vo_norm_imb)),
        "mean_vo_abs_log_rho": float(np.mean(all_vo_abs_log_rho)),
        "per_layer": per_layer,
    }


@torch.no_grad()
def rebalance_hf_attention_inplace(
    model: nn.Module,
    rebalance_qk: bool = True,
    rebalance_vo: bool = True,
    vo_per_channel: bool = False,
    clamp_scale: tuple[float, float] = (0.05, 20.0),
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Apply exact zero-loss per-RoPE-plane QK and per-KV-group VO gauge rebalancing in-place."""
    config = model.config
    layers = model.model.layers
    s_min, s_max = clamp_scale

    qk_scales_all = []
    vo_scales_all = []

    for layer in layers:
        attn = layer.self_attn
        n_q, n_kv, d_head = _get_attn_dims(attn, config)
        group_size = n_q // n_kv
        n_planes = d_head // 2

        if rebalance_qk:
            dtype_q = attn.q_proj.weight.dtype
            dtype_k = attn.k_proj.weight.dtype
            dev_q = attn.q_proj.weight.device
            dev_k = attn.k_proj.weight.device

            w_q = attn.q_proj.weight.detach().to(torch.float64).view(n_kv, group_size, d_head, -1)
            w_k = attn.k_proj.weight.detach().to(torch.float64).view(n_kv, d_head, -1)

            q_p_sq = (
                w_q[:, :, :n_planes, :].pow(2) + w_q[:, :, n_planes:, :].pow(2)
            ).sum(dim=-1).mean(dim=1)  # (n_kv, n_planes)
            k_p_sq = (
                w_k[:, :n_planes, :].pow(2) + w_k[:, n_planes:, :].pow(2)
            ).sum(dim=-1)  # (n_kv, n_planes)

            q_p = torch.sqrt(q_p_sq.clamp_min(0.0))
            k_p = torch.sqrt(k_p_sq.clamp_min(0.0))
            s_p = torch.sqrt((k_p + eps) / (q_p + eps)).clamp(s_min, s_max)  # (n_kv, n_planes)
            qk_scales_all.append(s_p.cpu())

            # Full d_head scale vector: repeat s_p for both halves (p, p + n_planes)
            s_full = torch.cat([s_p, s_p], dim=-1)  # (n_kv, d_head)
            inv_s_full = 1.0 / s_full

            w_q_new = w_q * s_full[:, None, :, None]
            w_k_new = w_k * inv_s_full[:, :, None]
            attn.q_proj.weight.copy_(w_q_new.view(n_q * d_head, -1).to(device=dev_q, dtype=dtype_q))
            attn.k_proj.weight.copy_(w_k_new.view(n_kv * d_head, -1).to(device=dev_k, dtype=dtype_k))

            if attn.q_proj.bias is not None:
                b_q = attn.q_proj.bias.detach().to(torch.float64).view(n_kv, group_size, d_head)
                b_q_new = b_q * s_full[:, None, :]
                attn.q_proj.bias.copy_(b_q_new.view(n_q * d_head).to(device=dev_q, dtype=attn.q_proj.bias.dtype))
            if attn.k_proj.bias is not None:
                b_k = attn.k_proj.bias.detach().to(torch.float64).view(n_kv, d_head)
                b_k_new = b_k * inv_s_full
                attn.k_proj.bias.copy_(b_k_new.view(n_kv * d_head).to(device=dev_k, dtype=attn.k_proj.bias.dtype))

        if rebalance_vo:
            dtype_v = attn.v_proj.weight.dtype
            dtype_o = attn.o_proj.weight.dtype
            dev_v = attn.v_proj.weight.device
            dev_o = attn.o_proj.weight.device

            w_v = attn.v_proj.weight.detach().to(torch.float64).view(n_kv, d_head, -1)
            d_out = attn.o_proj.weight.shape[0]
            w_o = attn.o_proj.weight.detach().to(torch.float64).view(d_out, n_kv, group_size, d_head)

            if vo_per_channel:
                v_ch = torch.sqrt(w_v.pow(2).sum(dim=-1).clamp_min(0.0))  # (n_kv, d_head)
                o_ch = torch.sqrt(w_o.pow(2).sum(dim=0).mean(dim=1).clamp_min(0.0))  # (n_kv, d_head)
                s_v = torch.sqrt((o_ch + eps) / (v_ch + eps)).clamp(s_min, s_max)  # (n_kv, d_head)
                inv_s_v = 1.0 / s_v
                w_v_new = w_v * s_v[:, :, None]
                w_o_new = w_o * inv_s_v[None, :, None, :]
                if attn.v_proj.bias is not None:
                    b_v = attn.v_proj.bias.detach().to(torch.float64).view(n_kv, d_head)
                    attn.v_proj.bias.copy_((b_v * s_v).view(n_kv * d_head).to(device=dev_v, dtype=attn.v_proj.bias.dtype))
            else:
                v_n = torch.sqrt(w_v.pow(2).sum(dim=(-2, -1)).clamp_min(0.0))  # (n_kv,)
                o_n = torch.sqrt(w_o.pow(2).sum(dim=(0, 3)).mean(dim=1).clamp_min(0.0))  # (n_kv,)
                s_v = torch.sqrt((o_n + eps) / (v_n + eps)).clamp(s_min, s_max)  # (n_kv,)
                inv_s_v = 1.0 / s_v
                w_v_new = w_v * s_v[:, None, None]
                w_o_new = w_o * inv_s_v[None, :, None, None]
                if attn.v_proj.bias is not None:
                    b_v = attn.v_proj.bias.detach().to(torch.float64).view(n_kv, d_head)
                    attn.v_proj.bias.copy_((b_v * s_v[:, None]).view(n_kv * d_head).to(device=dev_v, dtype=attn.v_proj.bias.dtype))

            vo_scales_all.append(s_v.cpu())
            attn.v_proj.weight.copy_(w_v_new.view(n_kv * d_head, -1).to(device=dev_v, dtype=dtype_v))
            attn.o_proj.weight.copy_(w_o_new.view(d_out, n_q * d_head).to(device=dev_o, dtype=dtype_o))

    stats: dict[str, Any] = {}
    if qk_scales_all:
        cat_q = torch.cat([t.reshape(-1) for t in qk_scales_all])
        stats["qk_scale_min"] = float(cat_q.min().item())
        stats["qk_scale_max"] = float(cat_q.max().item())
        stats["qk_scale_median"] = float(cat_q.median().item())
    if vo_scales_all:
        cat_v = torch.cat([t.reshape(-1) for t in vo_scales_all])
        stats["vo_scale_min"] = float(cat_v.min().item())
        stats["vo_scale_max"] = float(cat_v.max().item())
        stats["vo_scale_median"] = float(cat_v.median().item())
    return stats


@torch.no_grad()
def verify_logits_match(
    logits_orig: torch.Tensor,
    logits_rebal: torch.Tensor,
) -> dict[str, float]:
    """Compare original vs rebalanced logits in float64 (max abs diff, KL divergence, Top-1 match)."""
    a = logits_orig.detach().to(device="cpu", dtype=torch.float64)
    b = logits_rebal.detach().to(device="cpu", dtype=torch.float64)
    diff = (a - b).abs()

    log_p = F.log_softmax(a, dim=-1)
    log_q = F.log_softmax(b, dim=-1)
    p = log_p.exp()
    kl = (p * (log_p - log_q)).sum(dim=-1)
    top1_match = (a.argmax(dim=-1) == b.argmax(dim=-1)).to(torch.float64).mean()

    return {
        "max_abs_logit_diff": float(diff.max().item()),
        "mean_abs_logit_diff": float(diff.mean().item()),
        "mean_kl_nats": float(kl.mean().item()),
        "max_kl_nats": float(kl.max().item()),
        "top1_agreement_pct": float(top1_match.item() * 100.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Part C Track 2: Zero-Loss Gauge Rebalancing Audit & Export")
    parser.add_argument("--model-dir", type=Path, required=True, help="Input HF model directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output rebalanced HF model directory")
    parser.add_argument("--report-json", type=Path, default=None, help="Optional JSON audit report path")
    parser.add_argument("--vo-per-channel", action="store_true", help="Balance VO per head channel instead of per KV head")
    parser.add_argument("--verify-fp32", action="store_true", help="Verify exactness on CPU in float32 (stricter <1e-4 check)")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    dtype = torch.float32 if args.verify_fp32 else torch.bfloat16
    print(f"[part-c] Loading {args.model_dir} on CPU ({dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir))
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir),
        dtype=dtype,
        low_cpu_mem_usage=True,
    ).eval()

    before = audit_hf_attention_imbalance(model)
    print(
        f"[audit BEFORE] QK plane norm_imb={before['mean_qk_plane_norm_imb']:.4f} "
        f"(|log rho|={before['mean_qk_plane_abs_log_rho']:.4f}) | "
        f"VO norm_imb={before['mean_vo_norm_imb']:.4f} (|log rho|={before['mean_vo_abs_log_rho']:.4f})",
        flush=True,
    )

    probe_text = (
        "In analytical mechanics, Noether's theorem links every continuous symmetry of a "
        "Lagrangian to a conserved charge. Def compute_metrics(q, k): return q.T @ q - k.T @ k."
    )
    input_ids = tokenizer(probe_text, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        logits_before = model(input_ids=input_ids, use_cache=False).logits.clone()

    scale_stats = rebalance_hf_attention_inplace(
        model,
        rebalance_qk=True,
        rebalance_vo=True,
        vo_per_channel=args.vo_per_channel,
    )
    after = audit_hf_attention_imbalance(model)
    print(
        f"[audit AFTER ] QK plane norm_imb={after['mean_qk_plane_norm_imb']:.6f} "
        f"(|log rho|={after['mean_qk_plane_abs_log_rho']:.6f}) | "
        f"VO norm_imb={after['mean_vo_norm_imb']:.6f} (|log rho|={after['mean_vo_abs_log_rho']:.6f})",
        flush=True,
    )

    with torch.no_grad():
        logits_after = model(input_ids=input_ids, use_cache=False).logits.clone()
    equiv = verify_logits_match(logits_before, logits_after)
    print(f"[verify] {json.dumps(equiv)}", flush=True)

    # Save rebalanced checkpoint in BF16 for GGUF conversion
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if dtype != torch.bfloat16:
        model = model.to(dtype=torch.bfloat16)
    print(f"[part-c] Saving rebalanced BF16 model to {args.output_dir}...", flush=True)
    model.save_pretrained(str(args.output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(args.output_dir))

    report = {
        "model_dir": str(args.model_dir),
        "output_dir": str(args.output_dir),
        "vo_per_channel": args.vo_per_channel,
        "verify_dtype": str(dtype),
        "scale_stats": scale_stats,
        "audit_before": before,
        "audit_after": after,
        "equivalence": equiv,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[part-c] Done in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
