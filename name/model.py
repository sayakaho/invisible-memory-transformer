"""Shared model components for both Baseline and Invisible-token models."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


# ── RMSNorm ───────────────────────────────────────────────────────


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


# ── Rotary Position Embedding ─────────────────────────────────────


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_len: int = 8192, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)  # [seq_len, dim]
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.size(0):
            self._build_cache(seq_len)
        return self.cos_cached[:seq_len], self.sin_cached[:seq_len]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor | None = None
) -> torch.Tensor:
    """Apply RoPE to x.  x: [B, n_heads, S, head_dim].

    If positions is provided (shape [B, S] or [S]), index into cos/sin;
    otherwise assume positions = 0..S-1.
    """
    if positions is not None:
        cos = cos[positions]  # [B, S, dim] or [S, dim]
        sin = sin[positions]
        # ensure shape [B, 1, S, dim] for broadcasting over heads
        if cos.dim() == 2:
            cos = cos.unsqueeze(0).unsqueeze(0)
            sin = sin.unsqueeze(0).unsqueeze(0)
        else:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
    else:
        # cos/sin: [S, dim] -> [1, 1, S, dim]
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    return x * cos + _rotate_half(x) * sin


# ── Grouped Query Attention ───────────────────────────────────────


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads  # GQA repetition factor

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        kv_prefix: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, S, D]
            cos, sin: from RotaryEmbedding
            mask: [B, 1, S, S_kv] or broadcastable — additive mask (0 = attend, -inf = block)
            positions: [B, S] or [S] — position ids for RoPE
            kv_prefix: optional (K_pre, V_pre) each [B, n_kv_heads, S_pre, head_dim]
                        to prepend before visible KV (used for invisible KV concat)
            return_weights: if True, return (output, attn_weights) instead of just output.
                           Uses manual QK computation instead of SDPA.
        Returns:
            output [B, S, D], or (output, weights [B, n_heads, S, S_kv]) if return_weights=True.
        """
        B, S, _ = x.shape

        q = self.q_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # RoPE — only applied to visible tokens; invisible KV prefix has no positions
        q = apply_rotary_emb(q, cos, sin, positions)
        k = apply_rotary_emb(k, cos, sin, positions)

        # GQA: repeat KV heads to match Q heads
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # Prepend invisible KV if provided
        if kv_prefix is not None:
            k_pre, v_pre = kv_prefix
            if self.n_rep > 1:
                k_pre = k_pre.repeat_interleave(self.n_rep, dim=1)
                v_pre = v_pre.repeat_interleave(self.n_rep, dim=1)
            k = torch.cat([k_pre, k], dim=2)
            v = torch.cat([v_pre, v], dim=2)

        if return_weights:
            # Manual attention computation to return weights
            scale = self.head_dim ** -0.5
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # [B, n_heads, S, S_kv]
            if mask is not None:
                scores = scores + mask
            weights = F.softmax(scores, dim=-1)
            attn = torch.matmul(weights, v)
            attn = attn.transpose(1, 2).contiguous().view(B, S, -1)
            return self.o_proj(attn), weights

        # Scaled dot-product attention
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        attn = attn.transpose(1, 2).contiguous().view(B, S, -1)
        return self.o_proj(attn)


# ── SwiGLU Feed-Forward ──────────────────────────────────────────


class FeedForward(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden = cfg.d_model * cfg.mlp_ratio
        # SwiGLU: gate and up are separate projections
        self.gate_proj = nn.Linear(cfg.d_model, hidden, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ── Pre-norm Transformer Block ───────────────────────────────────


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = FeedForward(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        kv_prefix: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin, mask, positions, kv_prefix)
        x = x + self.ffn(self.ffn_norm(x))
        return x
