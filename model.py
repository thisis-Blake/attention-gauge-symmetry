"""Minimal ~30M-45M GPT with exact per-head O(d_head) / GL(d_head) gauge symmetry.

Default exact-symmetry configuration:
  - 6 layers, d_model=512, 8 heads, d_head=64, vocab_size=50257 (GPT-2), seq_len=256
  - Learned positional embeddings (use_rope=False)
  - Zero biases on Q, K, V, O projections (attn_bias=False)
  - Separate q_proj, k_proj, v_proj, o_proj Linear layers so each 2D weight matrix
    is cleanly exposed to both Noether/Routhian metrics and Muon orthogonalization
  - Identical init std on Q, K, V, O (eliminating GPT-NeoX's 3.8x VO init imbalance)

Row-vector attention convention (matching metrics.py):
  For head h, input row vector x in R^{1 x d_model}:
      q_h = x @ Q_h,   Q_h = q_proj.weight[h*d_head:(h+1)*d_head, :].T  (d_model, d_head)
      k_h = x @ K_h,   K_h = k_proj.weight[h*d_head:(h+1)*d_head, :].T  (d_model, d_head)
      v_h = x @ V_h,   V_h = v_proj.weight[h*d_head:(h+1)*d_head, :].T  (d_model, d_head)
      o_h = v_h @ O_h, O_h = o_proj.weight[:, h*d_head:(h+1)*d_head].T  (d_head, d_model)

Under use_rope=False and attn_bias=False:
  - Replacing (Q_h, K_h) -> (Q_h A, K_h A^{-T}) for any A in GL(d_head) leaves
    all attention logits Q_h K_h^T and the loss identically invariant.
  - Replacing (V_h, O_h) -> (V_h A, A^{-1} O_h) for any A in GL(d_head) leaves
    the head output V_h O_h and the loss identically invariant.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 50257
    seq_len: int = 256
    n_layer: int = 6
    n_head: int = 8
    d_model: int = 512
    mlp_ratio: int = 4
    use_rope: bool = False
    rope_theta: float = 10000.0
    attn_bias: bool = False
    mlp_bias: bool = False
    dropout: float = 0.0
    tie_weights: bool = True
    init_std: float = 0.02
    exact_math_attn: bool = False
    mlp_type: str = "gelu"  # "gelu" or "swiglu"
    mlp_hidden_dim: int | None = None
    norm_type: str = "layernorm"  # "layernorm" or "rmsnorm"
    freeze_norm: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})"
            )
        if self.use_rope and (self.d_head % 2 != 0):
            raise ValueError(f"d_head ({self.d_head}) must be even when use_rope=True")
        if self.mlp_type not in ("gelu", "swiglu"):
            raise ValueError(f"mlp_type must be 'gelu' or 'swiglu', got {self.mlp_type!r}")
        if self.norm_type not in ("layernorm", "rmsnorm"):
            raise ValueError(f"norm_type must be 'layernorm' or 'rmsnorm', got {self.norm_type!r}")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_head

    @property
    def d_ff(self) -> int:
        if self.mlp_hidden_dim is not None:
            return int(self.mlp_hidden_dim)
        if self.mlp_type == "swiglu":
            # Parameter-matched to 2-layer 4x GELU (8/3 * d_model rounded up to multiple of 8)
            raw = (2 * self.d_model * self.mlp_ratio) // 3
            return int(((raw + 7) // 8) * 8)
        return int(self.d_model * self.mlp_ratio)


def _build_rope_cache(
    seq_len: int,
    d_head: int,
    theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build cos/sin RoPE tables of shape (1, 1, seq_len, d_head) using rotate_half pairing."""
    half = d_head // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (seq_len, half)
    emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, d_head)
    cos = emb.cos().to(dtype=dtype).unsqueeze(0).unsqueeze(0)
    sin = emb.sin().to(dtype=dtype).unsqueeze(0).unsqueeze(0)
    return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class ExactSymmetryAttention(nn.Module):
    """Multi-head causal self-attention with separate zero-bias Q, K, V, O projections."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.d_model = config.d_model
        self.d_head = config.d_head
        self.use_rope = config.use_rope
        self.exact_math_attn = config.exact_math_attn
        self.scaling = 1.0 / math.sqrt(self.d_head)

        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=config.attn_bias)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=config.attn_bias)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=config.attn_bias)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=config.attn_bias)

        self.attn_dropout = config.dropout

    def forward(
        self,
        x: torch.Tensor,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        causal_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_head, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_head, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_head, self.d_head).transpose(1, 2)

        if self.use_rope:
            if rope_cos_sin is None:
                raise ValueError("rope_cos_sin must be provided when use_rope=True")
            cos, sin = rope_cos_sin
            q, k = _apply_rope(q, k, cos[:, :, :seq_len, :], sin[:, :, :seq_len, :])

        if self.exact_math_attn:
            logits = torch.matmul(q, k.transpose(-2, -1)) * self.scaling
            if causal_mask is None:
                mask = torch.triu(
                    torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool),
                    diagonal=1,
                )
            else:
                mask = causal_mask[:seq_len, :seq_len]
            logits = logits.masked_fill(mask, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            if self.attn_dropout > 0.0 and self.training:
                probs = F.dropout(probs, p=self.attn_dropout)
            y = torch.matmul(probs, v)
        else:
            drop_p = self.attn_dropout if self.training else 0.0
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=True
            )

        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(y)


class RMSNorm(nn.Module):
    """Exact RMSNorm with optional learnable gain gamma (O(d_model)-equivariant when gamma=1)."""

    def __init__(self, d_model: int, eps: float = 1e-5, freeze: bool = False) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(d_model), requires_grad=not freeze)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        # Compute RMS in fp32 for bf16/fp16 stability, preserve fp64 in double mode
        compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        xf = x.to(dtype=compute_dtype)
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = (xf * inv_rms).to(dtype=orig_dtype)
        return y * self.weight


def _make_norm(config: GPTConfig) -> nn.Module:
    if config.norm_type == "rmsnorm":
        return RMSNorm(config.d_model, eps=1e-5, freeze=config.freeze_norm)
    ln = nn.LayerNorm(config.d_model)
    if config.freeze_norm:
        ln.weight.requires_grad_(False)
        ln.bias.requires_grad_(False)
    return ln


class MLP(nn.Module):
    """Standard 2-layer GELU feed-forward block."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        hidden = config.d_ff
        self.fc1 = nn.Linear(config.d_model, hidden, bias=config.mlp_bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, config.d_model, bias=config.mlp_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class SwiGLUMLP(nn.Module):
    """Zero-bias SwiGLU feed-forward block with exact per-channel R_+^{d_ff} scaling gauge
    on (up_proj, down_proj):
        mlp(x) = down_proj(silu(gate_proj(x)) * up_proj(x))
    Under (up_proj[j, :], down_proj[:, j]) -> (s_j * up_proj[j, :], s_j^{-1} * down_proj[:, j])
    for any s_j > 0, the MLP output is identically invariant.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        hidden = config.d_ff
        self.gate_proj = nn.Linear(config.d_model, hidden, bias=config.mlp_bias)
        self.up_proj = nn.Linear(config.d_model, hidden, bias=config.mlp_bias)
        self.down_proj = nn.Linear(hidden, config.d_model, bias=config.mlp_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer block."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln1 = _make_norm(config)
        self.attn = ExactSymmetryAttention(config)
        self.ln2 = _make_norm(config)
        self.mlp: nn.Module = SwiGLUMLP(config) if config.mlp_type == "swiglu" else MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        causal_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), rope_cos_sin=rope_cos_sin, causal_mask=causal_mask)
        x = x + self.mlp(self.ln2(x))
        return x


class ExactSymmetryGPT(nn.Module):
    """Minimal nanoGPT-style causal language model for Part B/D controlled optimizer runs."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        self.wte = nn.Embedding(config.vocab_size, config.d_model)
        self.wpe = (
            None if config.use_rope else nn.Embedding(config.seq_len, config.d_model)
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layer)]
        )
        self.ln_f = _make_norm(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._init_weights)

        if config.tie_weights:
            self.lm_head.weight = self.wte.weight

        # Register causal mask buffer (upper-triangular True = masked)
        mask = torch.triu(
            torch.ones((config.seq_len, config.seq_len), dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("causal_mask", mask, persistent=False)

        if config.use_rope:
            cos, sin = _build_rope_cache(
                config.seq_len,
                config.d_head,
                config.rope_theta,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.rope_cos = None
            self.rope_sin = None

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def count_parameters(self, non_embedding: bool = False) -> int:
        seen: set[int] = set()
        total = 0
        for name, p in self.named_parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            if non_embedding and (name.startswith("wte.") or name.startswith("wpe.")):
                continue
            total += p.numel()
        return total

    def get_muon_and_adamw_param_groups(
        self,
        include_lm_head_in_muon: bool = False,
        include_wte_in_muon: bool = False,
    ) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Partition parameters into:
        - muon_params: all 2D hidden Linear weight matrices inside Transformer blocks
          (plus optionally untied lm_head / wte when explicitly requested)
        - adamw_params: remaining trainable embeddings, lm_head, LayerNorm/RMSNorms, and 1D params
        """
        muon_params: list[nn.Parameter] = []
        adamw_params: list[nn.Parameter] = []
        seen: set[int] = set()

        for name, p in self.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if name.startswith("blocks.") and p.ndim == 2:
                muon_params.append(p)
            elif include_lm_head_in_muon and name == "lm_head.weight" and p.ndim == 2:
                muon_params.append(p)
            elif include_wte_in_muon and name == "wte.weight" and p.ndim == 2:
                muon_params.append(p)
            else:
                adamw_params.append(p)
        return muon_params, adamw_params

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        return_residuals: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
        bsz, seq_len = input_ids.shape
        if seq_len > self.config.seq_len:
            raise ValueError(
                f"Input seq_len ({seq_len}) exceeds model max seq_len ({self.config.seq_len})"
            )

        x = self.wte(input_ids)
        if self.wpe is not None:
            pos = torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
            x = x + self.wpe(pos).unsqueeze(0)

        rope_cos_sin = None
        if self.config.use_rope:
            assert self.rope_cos is not None and self.rope_sin is not None
            rope_cos_sin = (self.rope_cos.to(dtype=x.dtype), self.rope_sin.to(dtype=x.dtype))

        residuals: dict[str, Any] | None = None
        if return_residuals:
            residuals = {"embed": x.detach(), "layers": []}

        for block in self.blocks:
            x = block(x, rope_cos_sin=rope_cos_sin, causal_mask=self.causal_mask)
            if residuals is not None:
                residuals["layers"].append(x.detach())

        x = self.ln_f(x)
        if residuals is not None:
            residuals["final_ln"] = x.detach()

        logits = self.lm_head(x)
        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

        if return_residuals:
            assert residuals is not None
            return logits, loss, residuals
        return logits, loss
