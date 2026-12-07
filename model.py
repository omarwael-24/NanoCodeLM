"""Modular GPT-2 and Llama-style causal language model implementations in PyTorch.

Supports two selectable architectures via `ModelConfig.arch`:
  - `gpt2`: Learned Positional Embeddings, Pre-LayerNorm, GELU MLP, Weight Tying, Causal SDPA.
  - `llama`: From-scratch RoPE, from-scratch RMSNorm, SwiGLU FFN, Weight Tying, Causal SDPA.

Both architectures use proper GPT-2/Llama weight initialization (`Normal(0, 0.02)` with
residual projection scaling `0.02 / sqrt(2 * n_layer)`), fixing the v1 bug where initial
cross-entropy loss started at ~191 instead of ~ln(vocab_size).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019), from scratch."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute RMS in fp32 for stability under mixed-precision (fp16) training.
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms).to(dtype=x.dtype) * self.weight


def precompute_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables for Rotary Position Embeddings (RoPE)."""
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires an even head_dim, got {head_dim}.")
    half_dim = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half_dim, device=device, dtype=torch.float32) / half_dim)
    )
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (T, head_dim // 2)
    cos = freqs.cos()[None, None, :, :]  # (1, 1, T, head_dim // 2)
    sin = freqs.sin()[None, None, :, :]  # (1, 1, T, head_dim // 2)
    return cos, sin


def apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE rotation to query and key tensors of shape (B, n_head, T, head_dim)."""
    seq_len = q.size(2)
    cos_t = cos[:, :, :seq_len, :]
    sin_t = sin[:, :, :seq_len, :]

    def _rotate(x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        x_even = x_fp32[..., 0::2]
        x_odd = x_fp32[..., 1::2]
        out_even = x_even * cos_t - x_odd * sin_t
        out_odd = x_even * sin_t + x_odd * cos_t
        # Interleave rotated even/odd pairs back to (..., head_dim).
        out = torch.stack((out_even, out_odd), dim=-1).flatten(-2)
        return out.to(dtype=x.dtype)

    return _rotate(q), _rotate(k)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention using PyTorch Flash/Memory-Efficient SDPA."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.use_rope = config.arch == "llama"
        bias = bool(config.bias)

        self.qkv_proj = nn.Linear(config.n_embd, 3 * config.n_embd, bias=bias)
        self.o_proj = nn.Linear(config.n_embd, config.n_embd, bias=bias)
        self.attn_dropout_p = config.dropout
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if self.use_rope:
            if rope_cos is None or rope_sin is None:
                raise RuntimeError("RoPE cos/sin caches must be supplied for Llama attention.")
            q, k = apply_rotary_emb(q, k, rope_cos, rope_sin)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.attn_dropout_p if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.o_proj(out))
        return out


class GELUFeedForward(nn.Module):
    """Standard GPT-2 2-layer feed-forward network with GELU activation."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden = int(config.ffn_hidden_dim or 4 * config.n_embd)
        bias = bool(config.bias)
        self.fc_in = nn.Linear(config.n_embd, hidden, bias=bias)
        self.out_proj = nn.Linear(hidden, config.n_embd, bias=bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.fc_in(x))
        return self.dropout(self.out_proj(x))


class SwiGLUFeedForward(nn.Module):
    """Modern Llama-style SwiGLU feed-forward network (Shazeer, 2020)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden = int(config.ffn_hidden_dim)
        bias = bool(config.bias)
        self.gate_proj = nn.Linear(config.n_embd, hidden, bias=bias)
        self.up_proj = nn.Linear(config.n_embd, hidden, bias=bias)
        self.down_proj = nn.Linear(hidden, config.n_embd, bias=bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.dropout(self.down_proj(gated))


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer block supporting both GPT-2 and Llama variants."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.arch == "gpt2":
            self.norm_1: nn.Module = nn.LayerNorm(config.n_embd, eps=config.norm_eps)
            self.norm_2: nn.Module = nn.LayerNorm(config.n_embd, eps=config.norm_eps)
            self.ffn: nn.Module = GELUFeedForward(config)
        else:
            self.norm_1 = RMSNorm(config.n_embd, eps=config.norm_eps)
            self.norm_2 = RMSNorm(config.n_embd, eps=config.norm_eps)
            self.ffn = SwiGLUFeedForward(config)

        self.attn = CausalSelfAttention(config)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm_1(x), rope_cos=rope_cos, rope_sin=rope_sin)
        x = x + self.ffn(self.norm_2(x))
        return x


class CausalLM(nn.Module):
    """Unified Causal Language Model supporting `--arch gpt2` and `--arch llama`."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.block_size = config.block_size

        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        if config.arch == "gpt2":
            self.pos_emb: nn.Embedding | None = nn.Embedding(config.block_size, config.n_embd)
            self.final_norm: nn.Module = nn.LayerNorm(config.n_embd, eps=config.norm_eps)
            self.register_buffer("rope_cos", None, persistent=False)
            self.register_buffer("rope_sin", None, persistent=False)
        else:
            self.pos_emb = None
            self.final_norm = RMSNorm(config.n_embd, eps=config.norm_eps)
            head_dim = config.n_embd // config.n_head
            cos, sin = precompute_rope_cache(
                seq_len=config.block_size,
                head_dim=head_dim,
                theta=config.rope_theta,
            )
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying between token embedding matrix and output LM head.
        self.lm_head.weight = self.tok_emb.weight

        # Initialize all weights properly so initial loss starts near ln(vocab_size).
        self.apply(self._init_weights)
        self._init_residual_projections()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def _init_residual_projections(self) -> None:
        """Apply GPT-2/Llama residual branch scaling 0.02 / sqrt(2 * n_layer)."""
        resid_std = 0.02 / math.sqrt(2.0 * self.config.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=resid_std)
            if isinstance(block.ffn, GELUFeedForward):
                nn.init.normal_(block.ffn.out_proj.weight, mean=0.0, std=resid_std)
            elif isinstance(block.ffn, SwiGLUFeedForward):
                nn.init.normal_(block.ffn.down_proj.weight, mean=0.0, std=resid_std)

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = token_ids.shape
        if T > self.block_size:
            raise ValueError(f"Sequence length {T} exceeds block_size {self.block_size}.")

        x = self.tok_emb(token_ids)
        if self.pos_emb is not None:
            positions = torch.arange(0, T, dtype=torch.long, device=token_ids.device)
            x = x + self.pos_emb(positions)
        x = self.drop(x)

        for block in self.blocks:
            x = block(x, rope_cos=self.rope_cos, rope_sin=self.rope_sin)

        x = self.final_norm(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
        else:
            logits = self.lm_head(x[:, [-1], :])
            loss = None

        return logits, loss

    def parameter_breakdown(self) -> dict[str, Any]:
        """Compute unique parameter counts separating embeddings vs. Transformer blocks."""
        seen_ids: set[int] = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen_ids:
                seen_ids.add(id(p))
                total += p.numel()

        tok_emb_params = self.tok_emb.weight.numel()
        pos_emb_params = self.pos_emb.weight.numel() if self.pos_emb is not None else 0
        embedding_params = tok_emb_params + pos_emb_params
        transformer_params = total - embedding_params

        return {
            "total_params": total,
            "total_params_m": round(total / 1e6, 3),
            "token_embedding_params": tok_emb_params,
            "pos_embedding_params": pos_emb_params,
            "embedding_params": embedding_params,
            "transformer_params": transformer_params,
            "embedding_pct": round(100.0 * embedding_params / max(1, total), 2),
            "transformer_pct": round(100.0 * transformer_params / max(1, total), 2),
        }

    def configure_optimizer_param_groups(
        self, weight_decay: float
    ) -> list[dict[str, Any]]:
        """Build AdamW param groups: decay 2D+ weight matrices, exclude 1D biases/norms."""
        decay_params: list[nn.Parameter] = []
        nodecay_params: list[nn.Parameter] = []
        seen: set[int] = set()

        for _, param in self.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            if param.dim() >= 2:
                decay_params.append(param)
            else:
                nodecay_params.append(param)

        return [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]

    @torch.no_grad()
    def generate(
        self,
        token_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Autoregressively sample `max_new_tokens` given prompt `token_ids` (B, T)."""
        was_training = self.training
        self.eval()
        try:
            out = token_ids
            finished = torch.zeros(out.size(0), dtype=torch.bool, device=out.device)

            for _ in range(max_new_tokens):
                cond = out if out.size(1) <= self.block_size else out[:, -self.block_size :]
                logits, _ = self(cond)
                next_logits = logits[:, -1, :]

                if temperature <= 0.0:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    scaled = next_logits / temperature
                    if top_k is not None and top_k > 0:
                        k = min(top_k, scaled.size(-1))
                        top_vals, _ = torch.topk(scaled, k)
                        scaled = scaled.masked_fill(scaled < top_vals[:, [-1]], float("-inf"))
                    probs = F.softmax(scaled, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                if eos_token_id is not None:
                    # Keep emitting eos_token_id for already-finished sequences.
                    next_token = torch.where(
                        finished.unsqueeze(1),
                        torch.full_like(next_token, eos_token_id),
                        next_token,
                    )
                    finished = finished | (next_token.squeeze(1) == eos_token_id)

                out = torch.cat((out, next_token), dim=1)
                if eos_token_id is not None and finished.all():
                    break
            return out
        finally:
            if was_training:
                self.train()


def build_model(config: ModelConfig) -> CausalLM:
    """Factory function constructing a CausalLM from `ModelConfig`."""
    return CausalLM(config)
