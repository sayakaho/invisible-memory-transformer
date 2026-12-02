"""Stateful incremental inference engines with online KV cache compression & eviction.

Provides:
- BaselineInferenceEngine: standard O(L * T) full KV cache for prefill + decode.
- InvisibleInferenceEngine: hierarchical streaming KV cache that compresses completed
  segments into discrete invisible tokens, commits their compact KV into high layers,
  and immediately evicts expired visible KV tokens.
"""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .baseline import Baseline
from .model import TransformerBlock, apply_rotary_emb
from .name import Name, _build_causal_mask


def _tensor_bytes(t: torch.Tensor | None) -> int:
    if t is None:
        return 0
    return t.numel() * t.element_size()


def _project_qkv(
    layer: TransformerBlock,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run pre-norm Q/K/V projections and apply RoPE at explicit positions."""
    h = layer.attn_norm(x)
    B, S, _ = h.shape
    attn = layer.attn
    q = attn.q_proj(h).view(B, S, attn.n_heads, attn.head_dim).transpose(1, 2)
    k = attn.k_proj(h).view(B, S, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    v = attn.v_proj(h).view(B, S, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    q = apply_rotary_emb(q, cos, sin, positions)
    k = apply_rotary_emb(k, cos, sin, positions)
    return q, k, v


def _sdpa_block_update(
    layer: TransformerBlock,
    x: torch.Tensor,
    q: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Finish TransformerBlock update (GQA repeat -> SDPA -> O-proj -> FFN)."""
    B, S, _ = x.shape
    attn = layer.attn
    if attn.n_rep > 1:
        k_all = k_all.repeat_interleave(attn.n_rep, dim=1)
        v_all = v_all.repeat_interleave(attn.n_rep, dim=1)
    out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask)
    out = out.transpose(1, 2).contiguous().view(B, S, -1)
    x = x + attn.o_proj(out)
    return x + layer.ffn(layer.ffn_norm(x))


@dataclass
class LayerKVCache:
    """Append-only (K, V) tensor pair of shape [B, n_kv_heads, T, head_dim]."""

    k: torch.Tensor | None = None
    v: torch.Tensor | None = None

    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.k is None:
            self.k = k_new
            self.v = v_new
        else:
            self.k = torch.cat([self.k, k_new], dim=2)
            self.v = torch.cat([self.v, v_new], dim=2)
        return self.k, self.v

    def trim_window(self, max_len: int) -> int:
        """Keep only the most recent max_len entries; return number of evicted tokens."""
        if self.k is None or self.k.size(2) <= max_len:
            return 0
        evicted = self.k.size(2) - max_len
        self.k = self.k[:, :, -max_len:, :].contiguous()
        self.v = self.v[:, :, -max_len:, :].contiguous()
        return evicted

    def clear(self) -> int:
        evicted = self.length
        self.k = None
        self.v = None
        return evicted

    @property
    def length(self) -> int:
        return 0 if self.k is None else self.k.size(2)

    @property
    def nbytes(self) -> int:
        return _tensor_bytes(self.k) + _tensor_bytes(self.v)


@dataclass
class KVMemoryStats:
    """Structured memory accounting for KV cache comparison benchmarks."""

    seq_len: int
    low_layer_kv_bytes: int
    high_visible_kv_bytes: int
    high_invisible_kv_bytes: int
    total_kv_bytes: int
    low_layer_kv_tokens: int
    high_visible_kv_tokens: int
    high_invisible_kv_tokens: int
    evicted_visible_tokens: int
    high_layer_compression_ratio: float
    total_compression_ratio: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "seq_len": self.seq_len,
            "low_layer_kv_mb": self.low_layer_kv_bytes / (1024 ** 2),
            "high_visible_kv_mb": self.high_visible_kv_bytes / (1024 ** 2),
            "high_invisible_kv_mb": self.high_invisible_kv_bytes / (1024 ** 2),
            "total_kv_mb": self.total_kv_bytes / (1024 ** 2),
            "low_layer_kv_tokens": self.low_layer_kv_tokens,
            "high_visible_kv_tokens": self.high_visible_kv_tokens,
            "high_invisible_kv_tokens": self.high_invisible_kv_tokens,
            "evicted_visible_tokens": self.evicted_visible_tokens,
            "high_layer_compression_ratio": self.high_layer_compression_ratio,
            "total_compression_ratio": self.total_compression_ratio,
        }


# ── Baseline Full-KV Inference Engine ────────────────────────────


class BaselineInferenceEngine:
    """Standard full-KV incremental inference engine for Baseline Transformer."""

    def __init__(self, model: Baseline, split_layer_idx: int | None = None):
        self.model = model
        self.cfg = model.cfg
        self.split_layer_idx = (
            split_layer_idx if split_layer_idx is not None else (self.cfg.n_layers // 2 - 1)
        )
        self.caches: list[LayerKVCache] = []
        self.seq_len: int = 0
        self.reset()

    def reset(self) -> None:
        self.caches = [LayerKVCache() for _ in range(self.cfg.n_layers)]
        self.seq_len = 0

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Prefill prompt [B, S] and return logits [B, S, vocab_size]."""
        self.reset()
        B, S = input_ids.shape
        device = input_ids.device
        x = self.model.token_embedding(input_ids)
        positions = torch.arange(S, device=device, dtype=torch.long)
        cos, sin = self.model.rope(max(self.cfg.context_length, S))
        causal_mask = _build_causal_mask(S, device, x.dtype)

        for idx, layer in enumerate(self.model.layers):
            q, k, v = _project_qkv(layer, x, cos, sin, positions)
            k_all, v_all = self.caches[idx].append(k, v)
            x = _sdpa_block_update(layer, x, q, k_all, v_all, attn_mask=causal_mask)

        self.seq_len = S
        return self.model.lm_head(self.model.norm(x))

    @torch.no_grad()
    def decode_step(self, next_token: torch.Tensor) -> torch.Tensor:
        """Decode one token [B, 1] using cached KV and return logits [B, 1, vocab_size]."""
        if next_token.dim() == 1:
            next_token = next_token.unsqueeze(1)
        device = next_token.device
        x = self.model.token_embedding(next_token)
        positions = torch.tensor([self.seq_len], device=device, dtype=torch.long)
        cos, sin = self.model.rope(max(self.cfg.context_length, self.seq_len + 1))

        for idx, layer in enumerate(self.model.layers):
            q, k, v = _project_qkv(layer, x, cos, sin, positions)
            k_all, v_all = self.caches[idx].append(k, v)
            x = _sdpa_block_update(layer, x, q, k_all, v_all, attn_mask=None)

        self.seq_len += 1
        return self.model.lm_head(self.model.norm(x))

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        """Greedy autoregressive generation for benchmarking and sanity checks."""
        logits = self.prefill(prompt_ids)
        if max_new_tokens <= 0:
            return prompt_ids
        next_tok = logits[:, -1:, :].argmax(dim=-1)
        generated = [prompt_ids, next_tok]
        for _ in range(max_new_tokens - 1):
            logits = self.decode_step(next_tok)
            next_tok = logits[:, -1:, :].argmax(dim=-1)
            generated.append(next_tok)
        return torch.cat(generated, dim=1)

    def kv_memory_stats(self) -> KVMemoryStats:
        low_bytes = sum(c.nbytes for c in self.caches[: self.split_layer_idx + 1])
        high_bytes = sum(c.nbytes for c in self.caches[self.split_layer_idx + 1 :])
        low_tok = self.caches[0].length if self.caches else 0
        high_tok = self.caches[-1].length if self.caches else 0
        total = low_bytes + high_bytes
        return KVMemoryStats(
            seq_len=self.seq_len,
            low_layer_kv_bytes=low_bytes,
            high_visible_kv_bytes=high_bytes,
            high_invisible_kv_bytes=0,
            total_kv_bytes=total,
            low_layer_kv_tokens=low_tok,
            high_visible_kv_tokens=high_tok,
            high_invisible_kv_tokens=0,
            evicted_visible_tokens=0,
            high_layer_compression_ratio=1.0,
            total_compression_ratio=1.0,
        )


# ── Invisible-Token Streaming KV Compression Engine ──────────────


@dataclass
class _PhaseMemoryState:
    """Streaming cache state for one hierarchical compression phase."""

    level: int
    layer_start: int
    layer_end: int
    inv_kv: list[LayerKVCache] = field(default_factory=list)
    active_vis_kv: list[LayerKVCache] = field(default_factory=list)
    pending_enc_states: list[torch.Tensor] = field(default_factory=list)
    inv_raw_states: torch.Tensor | None = None  # [B, n_inv, D] for routing queries
    n_inv: int = 0
    evicted_visible_tokens: int = 0


class InvisibleInferenceEngine:
    """Streaming Prefill + Decode engine with online segment compression & KV eviction.

    Lifecycle during decoding:
    1. Low layers (Phase 0) process visible tokens with full (or sliding-window) KV cache.
    2. High layers (Phase 1+) attend to:
         (a) compressed invisible memory KV (optionally Top-K filtered by SparseMemoryRouter), and
         (b) the active incomplete segment's visible KV (bounded by <= segment_size tokens).
    3. Whenever a segment completes (fixed stride or adaptive boundary), the engine
       immediately runs CausalSegmentSummarizer + Discretizer, commits the new invisible
       token's KV into high layers, and EVICTS all expired visible KV from that segment.
       Multi-level models cascade this compression upward across hierarchy levels.
    """

    def __init__(
        self,
        model: Name,
        low_layer_window: int | None = None,
    ):
        self.model = model
        self.cfg = model.cfg
        self.inv_cfg = model.inv_cfg
        self.low_layer_window = low_layer_window
        self.indices = self.inv_cfg.encoder_layer_indices
        self.first_idx = self.indices[0]
        self.low_kv: list[LayerKVCache] = []
        self.phases: list[_PhaseMemoryState] = []
        self.seq_len: int = 0
        self.low_evicted_tokens: int = 0
        self.reset()

    def reset(self) -> None:
        self.low_kv = [LayerKVCache() for _ in range(self.first_idx + 1)]
        self.phases = []
        for level, enc_idx in enumerate(self.indices):
            start = enc_idx + 1
            end = self.indices[level + 1] + 1 if level + 1 < len(self.indices) else self.cfg.n_layers
            n_phase_layers = end - start
            self.phases.append(
                _PhaseMemoryState(
                    level=level,
                    layer_start=start,
                    layer_end=end,
                    inv_kv=[LayerKVCache() for _ in range(n_phase_layers)],
                    active_vis_kv=[LayerKVCache() for _ in range(n_phase_layers)],
                )
            )
        self.seq_len = 0
        self.low_evicted_tokens = 0

    def _inv_step(self, level: int) -> int:
        effective_seg = self.inv_cfg.segment_size ** (level + 1)
        return max(1, int(effective_seg ** 0.5))

    def _commit_invisible_token(
        self,
        phase: _PhaseMemoryState,
        inv_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Commit one newly compressed invisible token [B, 1, D] into phase's inv_kv cache.

        In high layers, invisible tokens attend causally only to prior invisible tokens,
        matching _build_dense_memory_mask exactly. Returns transformed inv hidden [B, 1, D].
        """
        device = inv_emb.device
        inv_step = self._inv_step(phase.level)
        inv_pos = torch.tensor([phase.n_inv * inv_step], device=device, dtype=torch.long)
        cos, sin = self.model.rope(max(self.cfg.context_length, int(inv_pos.item()) + 1))

        if phase.inv_raw_states is None:
            phase.inv_raw_states = inv_emb
        else:
            phase.inv_raw_states = torch.cat([phase.inv_raw_states, inv_emb], dim=1)

        h = inv_emb
        for offset_l, layer_idx in enumerate(range(phase.layer_start, phase.layer_end)):
            layer = self.model.layers[layer_idx]
            q, k, v = _project_qkv(layer, h, cos, sin, inv_pos)
            k_all, v_all = phase.inv_kv[offset_l].append(k, v)
            h = _sdpa_block_update(layer, h, q, k_all, v_all, attn_mask=None)

        phase.n_inv += 1
        return h

    def _evict_phase_visible_kv(self, phase: _PhaseMemoryState) -> None:
        """Immediately evict completed segment's visible KV from every layer in phase."""
        evicted = 0
        for cache in phase.active_vis_kv:
            evicted = cache.clear()
        phase.evicted_visible_tokens += evicted

    def _select_routed_inv_kv(
        self,
        phase: _PhaseMemoryState,
        x_query: torch.Tensor,
    ) -> torch.Tensor | None:
        """Return Top-K memory slot indices [B, K] when SparseMemoryRouter is active."""
        if not self.model.memory_routers or phase.inv_raw_states is None:
            return None
        router = self.model.memory_routers[phase.level]
        if phase.n_inv <= router.top_k:
            return None
        return router.select_indices(x_query, phase.inv_raw_states)

    def _gather_kv_slots(
        self,
        k_inv: torch.Tensor,
        v_inv: torch.Tensor,
        slot_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather Top-K invisible KV slots [B, n_kv_heads, K, head_dim] per batch item."""
        B, H, _, D = k_inv.shape
        K = slot_idx.size(1)
        idx = slot_idx.view(B, 1, K, 1).expand(B, H, K, D)
        return k_inv.gather(2, idx), v_inv.gather(2, idx)

    def _should_complete_segment(self, phase: _PhaseMemoryState, h_enc: torch.Tensor) -> bool:
        buf_len = len(phase.pending_enc_states)
        inv_mod = self.model.inv_modules[phase.level]
        if inv_mod.boundary_controller is not None:
            emit = inv_mod.boundary_controller.should_emit_step(h_enc[:, 0, :], buf_len)
            return bool(emit.all().item())
        return buf_len >= self.inv_cfg.segment_size

    def _step_single_token(self, token_id: torch.Tensor) -> torch.Tensor:
        """Run one exact causal autoregressive step across all low + hierarchical phases."""
        if token_id.dim() == 1:
            token_id = token_id.unsqueeze(1)
        device = token_id.device

        # ── Phase 0: Low layers (visible backbone) ──
        x = self.model.token_embedding(token_id)
        low_pos = torch.tensor([self.seq_len], device=device, dtype=torch.long)
        cos_low, sin_low = self.model.rope(max(self.cfg.context_length, self.seq_len + 1))

        for l_idx in range(self.first_idx + 1):
            layer = self.model.layers[l_idx]
            q, k, v = _project_qkv(layer, x, cos_low, sin_low, low_pos)
            k_all, v_all = self.low_kv[l_idx].append(k, v)
            x = _sdpa_block_update(layer, x, q, k_all, v_all, attn_mask=None)
            if self.low_layer_window is not None:
                ev = self.low_kv[l_idx].trim_window(self.low_layer_window)
                if l_idx == 0:
                    self.low_evicted_tokens += ev

        enc_h = x  # [B, 1, D] encoder hidden state from layer first_idx

        # ── Phase 1+: High layers with active visible buffer + compressed invisible memory ──
        for phase in self.phases:
            inv_step = self._inv_step(phase.level)
            seg_offset = phase.active_vis_kv[0].length
            vis_pos = torch.tensor(
                [phase.n_inv * inv_step + seg_offset], device=device, dtype=torch.long
            )
            cos_h, sin_h = self.model.rope(max(self.cfg.context_length, int(vis_pos.item()) + 1))
            routed_idx = self._select_routed_inv_kv(phase, x)

            for offset_l, layer_idx in enumerate(range(phase.layer_start, phase.layer_end)):
                layer = self.model.layers[layer_idx]
                q, k_new, v_new = _project_qkv(layer, x, cos_h, sin_h, vis_pos)
                k_vis, v_vis = phase.active_vis_kv[offset_l].append(k_new, v_new)

                if phase.inv_kv[offset_l].length > 0:
                    k_inv = phase.inv_kv[offset_l].k
                    v_inv = phase.inv_kv[offset_l].v
                    if routed_idx is not None:
                        k_inv, v_inv = self._gather_kv_slots(k_inv, v_inv, routed_idx)
                    k_all = torch.cat([k_inv, k_vis], dim=2)
                    v_all = torch.cat([v_inv, v_vis], dim=2)
                else:
                    k_all, v_all = k_vis, v_vis

                x = _sdpa_block_update(layer, x, q, k_all, v_all, attn_mask=None)

        logits = self.model.lm_head(self.model.norm(x))

        # ── Online compression & eviction cascade after logits are produced ──
        self.phases[0].pending_enc_states.append(enc_h)
        if self._should_complete_segment(self.phases[0], enc_h):
            seg_tensor = torch.cat(self.phases[0].pending_enc_states, dim=1)  # [B, seg_len, D]
            inv_emb = self.model.inv_modules[0].encode_segments(seg_tensor).unsqueeze(1)
            inv_hidden = self._commit_invisible_token(self.phases[0], inv_emb)
            self.phases[0].pending_enc_states.clear()
            self._evict_phase_visible_kv(self.phases[0])

            # Cascade upward to higher hierarchy levels if configured
            for level in range(1, len(self.phases)):
                hi_phase = self.phases[level]
                hi_phase.pending_enc_states.append(inv_hidden)
                if len(hi_phase.pending_enc_states) >= self.inv_cfg.segment_size:
                    hi_seg = torch.cat(hi_phase.pending_enc_states, dim=1)
                    hi_inv_emb = self.model.inv_modules[level].encode_segments(hi_seg).unsqueeze(1)
                    inv_hidden = self._commit_invisible_token(hi_phase, hi_inv_emb)
                    hi_phase.pending_enc_states.clear()
                    self._evict_phase_visible_kv(hi_phase)
                else:
                    break

        self.seq_len += 1
        return logits

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        return_all_logits: bool = True,
    ) -> torch.Tensor:
        """Prefill prompt [B, S] with online segment compression & KV eviction.

        For fixed-stride single-level models without routing, uses a fast vectorized
        batch prefill for low layers and completed segments while maintaining exact
        equivalence with token-by-token decoding.
        """
        self.reset()
        B, S = input_ids.shape
        device = input_ids.device

        # Fast vectorized prefill path for fixed-stride single-level without routing
        use_fast_prefill = (
            self.inv_cfg.boundary_mode == "fixed"
            and len(self.phases) == 1
            and not self.model.memory_routers
            and self.low_layer_window is None
        )
        if not use_fast_prefill:
            all_logits = []
            last_logits = None
            for t in range(S):
                step_logits = self._step_single_token(input_ids[:, t : t + 1])
                if return_all_logits:
                    all_logits.append(step_logits)
                else:
                    last_logits = step_logits
            return torch.cat(all_logits, dim=1) if return_all_logits else last_logits

        # ── Fast vectorized Phase 0 prefill ──
        x = self.model.token_embedding(input_ids)
        low_pos = torch.arange(S, device=device, dtype=torch.long)
        cos_low, sin_low = self.model.rope(max(self.cfg.context_length, S))
        full_mask = _build_causal_mask(S, device, x.dtype)

        for l_idx in range(self.first_idx + 1):
            layer = self.model.layers[l_idx]
            q, k, v = _project_qkv(layer, x, cos_low, sin_low, low_pos)
            k_all, v_all = self.low_kv[l_idx].append(k, v)
            x = _sdpa_block_update(layer, x, q, k_all, v_all, attn_mask=full_mask)

        enc_states = x  # [B, S, D]
        phase = self.phases[0]
        seg_size = self.inv_cfg.segment_size
        n_complete = S // seg_size
        rem = S % seg_size

        # ── Fast vectorized Phase 1 prefill + immediate KV eviction of completed segments ──
        inv_emb = self.model.inv_modules[0](enc_states) if n_complete > 0 else None
        if inv_emb is not None:
            phase.inv_raw_states = inv_emb
            phase.n_inv = n_complete
            combined = torch.cat([inv_emb, enc_states], dim=1)
            mask = self.model._build_dense_memory_mask(S, n_complete, seg_size, device, x.dtype)
            positions = self.model._build_dense_memory_positions(S, n_complete, seg_size, device)
            max_pos = int(positions.max().item()) + 1
            cos_h, sin_h = self.model.rope(max(self.cfg.context_length, max_pos))

            for offset_l, layer_idx in enumerate(range(phase.layer_start, phase.layer_end)):
                layer = self.model.layers[layer_idx]
                q, k, v = _project_qkv(layer, combined, cos_h, sin_h, positions)
                # Persist only compressed invisible KV and the trailing incomplete segment's visible KV.
                phase.inv_kv[offset_l].append(k[:, :, :n_complete, :].contiguous(), v[:, :, :n_complete, :].contiguous())
                if rem > 0:
                    phase.active_vis_kv[offset_l].append(
                        k[:, :, -rem:, :].contiguous(), v[:, :, -rem:, :].contiguous()
                    )
                combined = _sdpa_block_update(layer, combined, q, k, v, attn_mask=mask)

            x_out = combined[:, n_complete:, :]
            phase.evicted_visible_tokens = n_complete * seg_size
        else:
            # Prompt shorter than one segment: keep all visible KV in active buffer.
            positions = torch.arange(S, device=device, dtype=torch.long)
            cos_h, sin_h = self.model.rope(max(self.cfg.context_length, S))
            h = enc_states
            for offset_l, layer_idx in enumerate(range(phase.layer_start, phase.layer_end)):
                layer = self.model.layers[layer_idx]
                q, k, v = _project_qkv(layer, h, cos_h, sin_h, positions)
                k_all, v_all = phase.active_vis_kv[offset_l].append(k, v)
                h = _sdpa_block_update(layer, h, q, k_all, v_all, attn_mask=full_mask)
            x_out = h

        if rem > 0:
            for r in range(rem):
                phase.pending_enc_states.append(enc_states[:, n_complete * seg_size + r : n_complete * seg_size + r + 1, :])

        self.seq_len = S
        if return_all_logits:
            return self.model.lm_head(self.model.norm(x_out))
        return self.model.lm_head(self.model.norm(x_out[:, -1:, :]))

    @torch.no_grad()
    def decode_step(self, next_token: torch.Tensor) -> torch.Tensor:
        """Decode one token [B, 1], triggering online compression & KV eviction on boundaries."""
        return self._step_single_token(next_token)

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        """Greedy autoregressive generation with streaming memory compression."""
        logits = self.prefill(prompt_ids, return_all_logits=False)
        if max_new_tokens <= 0:
            return prompt_ids
        next_tok = logits[:, -1:, :].argmax(dim=-1)
        generated = [prompt_ids, next_tok]
        for _ in range(max_new_tokens - 1):
            logits = self.decode_step(next_tok)
            next_tok = logits[:, -1:, :].argmax(dim=-1)
            generated.append(next_tok)
        return torch.cat(generated, dim=1)

    def kv_memory_stats(self) -> KVMemoryStats:
        low_bytes = sum(c.nbytes for c in self.low_kv)
        high_vis_bytes = sum(c.nbytes for p in self.phases for c in p.active_vis_kv)
        high_inv_bytes = sum(c.nbytes for p in self.phases for c in p.inv_kv)
        total_bytes = low_bytes + high_vis_bytes + high_inv_bytes

        low_tok = self.low_kv[0].length if self.low_kv else 0
        high_vis_tok = sum(p.active_vis_kv[0].length for p in self.phases if p.active_vis_kv)
        high_inv_tok = sum(p.inv_kv[0].length for p in self.phases if p.inv_kv)
        evicted_total = self.low_evicted_tokens + sum(p.evicted_visible_tokens for p in self.phases)

        # Compare against a full-KV baseline of identical seq_len and high-layer count.
        n_high_layers = self.cfg.n_layers - (self.first_idx + 1)
        ref_elem_bytes = self.low_kv[0].k.element_size() if self.low_kv and self.low_kv[0].k is not None else 4
        B = self.low_kv[0].k.size(0) if self.low_kv and self.low_kv[0].k is not None else 1
        head_dim = self.cfg.d_model // self.cfg.n_heads
        per_layer_full_bytes = 2 * B * self.cfg.n_kv_heads * self.seq_len * head_dim * ref_elem_bytes
        ref_high_bytes = n_high_layers * per_layer_full_bytes
        ref_total_bytes = self.cfg.n_layers * per_layer_full_bytes

        high_actual = max(high_vis_bytes + high_inv_bytes, 1)
        total_actual = max(total_bytes, 1)
        return KVMemoryStats(
            seq_len=self.seq_len,
            low_layer_kv_bytes=low_bytes,
            high_visible_kv_bytes=high_vis_bytes,
            high_invisible_kv_bytes=high_inv_bytes,
            total_kv_bytes=total_bytes,
            low_layer_kv_tokens=low_tok,
            high_visible_kv_tokens=high_vis_tok,
            high_invisible_kv_tokens=high_inv_tok,
            evicted_visible_tokens=evicted_total,
            high_layer_compression_ratio=ref_high_bytes / high_actual if ref_high_bytes > 0 else 1.0,
            total_compression_ratio=ref_total_bytes / total_actual if ref_total_bytes > 0 else 1.0,
        )
