"""Invisible-token experiment model.

Architecture (hierarchical multi-level compression):
    Given n_inv_modules=K and n_layers=N, backbone layers are split into K+1 phases
    at uniformly-spaced encoder indices: [N//(K+1) - 1, 2*N//(K+1) - 1, ...].

    Phase 0: layers[0 .. idx[0]] — full causal on visible tokens (S tokens)
    Level k (k = 0 .. K-1):
        InvModule[k] compresses source → inv_k tokens
            Level 0 source = visible tokens (n_seg = S / seg_size)
            Level k>0 source = previous level's inv tokens (further /seg_size)
        Layers[idx[k]+1 .. idx[k+1]-1] process visible tokens with interleaved memory.
    Final phase: norm(visible) → lm_head

    Example: n_layers=12, n_inv_modules=2, seg_size=4, S=2048
        Phase 0: layers 0-3, full causal, 2048 vis
        Level 0: compress 2048 → 512 inv; layers 4-7 process visible + L0 memory
        Level 1: compress 512 inv → 128 inv; layers 8-11 process visible + L0/L1 memory
        Final: 2048 vis → logits

"""


import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import InvisibleConfig, ModelConfig
from .memory_ops import (
    AdaptiveBoundaryController,
    BoundaryPlan,
    SparseMemoryRouter,
    compute_codebook_entropy_loss,
)
from .model import RMSNorm, RotaryEmbedding, TransformerBlock, apply_rotary_emb


# ── Causal Segment Summarizer ─────────────────────────────────────


class CausalSegmentSummarizer(nn.Module):
    """Lightweight causal transformer that reads a segment's hidden states
    and returns the last position as segment summary."""

    def __init__(self, cfg: ModelConfig, n_layers: int = 1, n_heads: int = 4):
        super().__init__()
        # Build a small config for the summarizer blocks
        sum_cfg = ModelConfig(
            d_model=cfg.d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            n_kv_heads=n_heads,  # no GQA in summarizer
            mlp_ratio=cfg.mlp_ratio,
            context_length=cfg.context_length,
            vocab_size=cfg.vocab_size,
            norm_eps=cfg.norm_eps,
        )
        self.layers = nn.ModuleList([TransformerBlock(sum_cfg) for _ in range(n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.rope = RotaryEmbedding(cfg.d_model // n_heads, max_len=1024)

    def forward(
        self,
        h_segments: torch.Tensor,
        return_sequence: bool = False,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            h_segments: [N, seg_size, D] — hidden states of each segment.
            return_sequence: if true, return all segment positions after causal summarization.
            key_padding_mask: optional [N, seg_size] bool mask (True = valid token, False = pad).
        Returns:
            summaries: [N, D] or [N, seg_size, D].
        """
        N, S, _ = h_segments.shape
        cos, sin = self.rope(S)

        # Causal mask within each segment
        causal = torch.tril(torch.ones((S, S), device=h_segments.device, dtype=torch.bool))
        if key_padding_mask is None:
            mask = torch.full((S, S), float("-inf"), device=h_segments.device, dtype=h_segments.dtype)
            mask = torch.triu(mask, diagonal=1).unsqueeze(0).unsqueeze(0)
        else:
            # Allow each valid position to attend to valid causal keys; keep diagonal open
            # for padded query rows so softmax never encounters all -inf.
            allowed = causal.unsqueeze(0) & key_padding_mask.unsqueeze(1)
            diag = torch.eye(S, device=h_segments.device, dtype=torch.bool).unsqueeze(0)
            allowed = allowed | diag
            mask = torch.zeros((N, S, S), device=h_segments.device, dtype=h_segments.dtype)
            mask = mask.masked_fill(~allowed, float("-inf")).unsqueeze(1)

        x = h_segments
        for layer in self.layers:
            x = layer(x, cos, sin, mask)
        x = self.norm(x)
        if key_padding_mask is not None:
            x = x * key_padding_mask.unsqueeze(-1).to(x.dtype)
        if return_sequence:
            return x
        if key_padding_mask is not None:
            last_idx = key_padding_mask.long().sum(dim=-1).clamp(min=1) - 1
            return x[torch.arange(N, device=x.device), last_idx, :]
        return x[:, -1, :]  # last position


# ── Invisible Vocabulary Modules ─────────────────────────────────


class STTop1InvisibleVocab(nn.Module):
    """Straight-Through Top-1 discrete code for invisible tokens.

    Forward: argmax selects the highest-scoring code -> lookup embedding.
    Backward: straight-through estimator passes gradients through soft logits.
    W_inv and E_inv share the same parameter (codebook).
    """

    def __init__(self, d_model: int, inv_vocab_size: int):
        super().__init__()
        self.codebook = nn.Parameter(torch.randn(inv_vocab_size, d_model) * 0.02)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            z: [N, D] — segment summaries.
        Returns:
            invisible_emb: [N, D] — embedding of selected code.
            codes: [N] — selected code indices (long tensor).
        """
        logits = F.normalize(z, dim=-1) @ F.normalize(self.codebook, dim=-1).T  # [N, V_inv]

        # Hard forward: argmax
        codes = logits.argmax(dim=-1)  # [N]
        hard_emb = self.codebook[codes]  # [N, D]

        # Soft forward for gradient: softmax mixture
        soft_emb = F.softmax(logits, dim=-1) @ self.codebook  # [N, D]

        # Straight-through: use hard in forward, soft gradient in backward
        invisible_emb = hard_emb + (soft_emb - soft_emb.detach())

        return invisible_emb, codes


class SoftInvisibleVocab(nn.Module):
    """Top-k sparse soft vocabulary for invisible token generation.

    W_inv and E_inv share the same parameter (codebook).
    """

    def __init__(self, d_model: int, inv_vocab_size: int, top_k: int):
        super().__init__()
        self.top_k = top_k
        self.codebook = nn.Parameter(torch.randn(inv_vocab_size, d_model) * 0.02)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            z: [N, D] — segment summaries.
        Returns:
            invisible_emb: [N, D] — weighted mixture of top-k codebook entries.
            weights: [N, V_inv] — sparse weight distribution (zeros except top-k).
        """
        logits = z @ self.codebook.T  # [N, V_inv]

        top_vals, top_idx = logits.topk(self.top_k, dim=-1)
        mask = torch.full_like(logits, float("-inf"))
        mask.scatter_(-1, top_idx, top_vals)

        weights = F.softmax(mask, dim=-1)  # [N, V_inv] — sparse
        invisible_emb = weights @ self.codebook  # [N, D]
        return invisible_emb, weights


class PQInvisibleVocab(nn.Module):
    """Product-quantized invisible token.

    A segment summary is split into independent slots. Each slot selects one
    discrete code, and the selected slot embeddings are concatenated back to D.
    """

    def __init__(self, d_model: int, n_heads: int, codebook_size: int):
        super().__init__()
        self.n_heads = n_heads
        self.codebook_size = codebook_size
        self.head_dim = d_model // n_heads
        self.codebook = nn.Parameter(torch.randn(n_heads, codebook_size, self.head_dim) * 0.02)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Args:
            z: [N, D] — segment summaries.
        Returns:
            invisible_emb: [N, D] — concatenated hard slot embeddings.
            aux: dict with 'codes' [N, H] and 'logits' [N, H, V].
        """
        z_heads = z.reshape(z.size(0), self.n_heads, self.head_dim)
        logits = torch.einsum(
            "nhd,hvd->nhv",
            F.normalize(z_heads, dim=-1),
            F.normalize(self.codebook, dim=-1),
        )
        codes = logits.argmax(dim=-1)
        hard = self.codebook[
            torch.arange(self.n_heads, device=z.device).unsqueeze(0),
            codes,
        ]
        soft = torch.einsum("nhv,hvd->nhd", F.softmax(logits, dim=-1), self.codebook)
        emb = hard + (soft - soft.detach())
        return emb.reshape(z.size(0), -1), {"codes": codes, "logits": logits}


# ── Causal Mask Utility ──────────────────────────────────────────


def _build_causal_mask(S: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Standard upper-triangular causal mask [1, 1, S, S]."""
    mask = torch.full((S, S), float("-inf"), device=device, dtype=dtype)
    return torch.triu(mask, diagonal=1).unsqueeze(0).unsqueeze(0)


# ── Invisible Tokens Module ─────────────────────────────────────


class InvisibleTokensModule(nn.Module):
    """Generates invisible token embeddings from encoder-layer hidden states.

    Owns segment_summarizer, optional adaptive boundary controller, and inv_vocab.
    Only responsible for producing inv_emb — high-layer forward logic lives in Name.
    """

    def __init__(self, model_cfg: ModelConfig, inv_cfg: InvisibleConfig, level: int = 0):
        super().__init__()
        self.inv_cfg = inv_cfg
        self.level = level
        self.inv_vocab_size = inv_cfg.inv_vocab_size // (2 ** level)

        self.segment_summarizer = CausalSegmentSummarizer(
            model_cfg, n_layers=inv_cfg.encoder_layers, n_heads=inv_cfg.encoder_heads
        )
        self.boundary_controller: AdaptiveBoundaryController | None = None
        if inv_cfg.boundary_mode == "adaptive" and level == 0:
            self.boundary_controller = AdaptiveBoundaryController(
                d_model=model_cfg.d_model,
                min_segment_size=inv_cfg.min_segment_size,
                max_segment_size=inv_cfg.max_segment_size,
                target_emit_rate=inv_cfg.target_emit_rate,
                threshold=inv_cfg.boundary_threshold,
                norm_eps=model_cfg.norm_eps,
            )
        if inv_cfg.inv_mode == "pq":
            self.inv_vocab = PQInvisibleVocab(
                model_cfg.d_model, inv_cfg.pq_heads, inv_cfg.pq_codebook_size
            )
        elif inv_cfg.inv_mode == "st_top1":
            self.inv_vocab = STTop1InvisibleVocab(model_cfg.d_model, self.inv_vocab_size)
        else:
            self.inv_vocab = SoftInvisibleVocab(
                model_cfg.d_model, self.inv_vocab_size, inv_cfg.top_k
            )
        self._last_inv_aux = None
        self._last_boundary_plan: BoundaryPlan | None = None

    def encode_segments(
        self,
        h_segments: torch.Tensor,
        token_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode pre-grouped segments [N, seg_len, D] into invisible embeddings [N, D]."""
        if self.inv_cfg.inv_mode == "pq":
            segment_states = self.segment_summarizer(
                h_segments, return_sequence=True, key_padding_mask=token_valid
            )
            summaries = segment_states.sum(dim=1)
        else:
            summaries = self.segment_summarizer(h_segments, key_padding_mask=token_valid)
        inv_emb, self._last_inv_aux = self.inv_vocab(summaries)
        return inv_emb

    def forward(self, h: torch.Tensor) -> torch.Tensor | None:
        """Generate invisible embeddings from hidden states.

        Args:
            h: [B, S, D] hidden states after encoder layer.
        Returns:
            inv_emb [B, n_seg, D], or None if no complete segments.
        """
        B, S, D = h.shape
        self._last_boundary_plan = None

        if self.boundary_controller is not None:
            plan = self.boundary_controller(h)
            self._last_boundary_plan = plan
            if plan is None:
                self._last_inv_aux = None
                return None
            max_n_seg = plan.packed_segments.size(1)
            max_len = plan.packed_segments.size(2)
            flat_segments = plan.packed_segments.reshape(B * max_n_seg, max_len, D)
            flat_valid = plan.token_valid.reshape(B * max_n_seg, max_len)
            inv_emb = self.encode_segments(flat_segments, token_valid=flat_valid)
            inv_emb = inv_emb.reshape(B, max_n_seg, D)
            inv_emb = inv_emb * plan.ste_gate.unsqueeze(-1).to(inv_emb.dtype)
            inv_emb = inv_emb * plan.seg_valid.unsqueeze(-1).to(inv_emb.dtype)
            return inv_emb

        seg_size = self.inv_cfg.segment_size
        n_seg = S // seg_size
        if n_seg == 0:
            self._last_inv_aux = None
            return None

        h_complete = h[:, : n_seg * seg_size, :].reshape(B * n_seg, seg_size, D)
        inv_emb = self.encode_segments(h_complete)
        return inv_emb.reshape(B, n_seg, D)

    @property
    def last_inv_aux(self):
        """Auxiliary output from last forward pass.

        For pq: dict with 'codes' [N, H] and 'logits' [N, H, V].
        For st_top1: code indices [N] (long).
        For soft_topk: weight distribution [N, V_inv].
        """
        return self._last_inv_aux

    @property
    def last_boundary_plan(self) -> BoundaryPlan | None:
        return self._last_boundary_plan


# ── Invisible-Token Model ───────────────────────────────────────


class Name(nn.Module):
    def __init__(self, model_cfg: ModelConfig, inv_cfg: InvisibleConfig):
        super().__init__()
        inv_cfg.resolve(model_cfg)

        self.cfg = model_cfg
        self.inv_cfg = inv_cfg

        # ── shared backbone ──
        self.token_embedding = nn.Embedding(model_cfg.vocab_size, model_cfg.d_model)
        self.rope = RotaryEmbedding(model_cfg.d_model // model_cfg.n_heads, model_cfg.context_length)
        self.layers = nn.ModuleList([TransformerBlock(model_cfg) for _ in range(model_cfg.n_layers)])
        self.norm = RMSNorm(model_cfg.d_model, model_cfg.norm_eps)
        self.lm_head = nn.Linear(model_cfg.d_model, model_cfg.vocab_size, bias=False)

        if model_cfg.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

        # ── invisible modules (one per compression level) ──
        self.inv_modules = nn.ModuleList([
            InvisibleTokensModule(model_cfg, inv_cfg, level=i)
            for i in range(inv_cfg.n_inv_modules)
        ])
        self.nip_heads = nn.ModuleList([
            nn.Linear(model_cfg.d_model, inv_cfg.pq_heads * inv_cfg.pq_codebook_size, bias=False)
            for _ in range(inv_cfg.n_inv_modules)
        ]) if inv_cfg.inv_mode == "pq" else nn.ModuleList()
        self.memory_routers = nn.ModuleList([
            SparseMemoryRouter(
                d_model=model_cfg.d_model,
                top_k=inv_cfg.retrieval_top_k,
                router_dim=inv_cfg.router_dim,
                norm_eps=model_cfg.norm_eps,
            )
            for _ in range(inv_cfg.n_inv_modules)
        ]) if inv_cfg.retrieval_top_k is not None else nn.ModuleList()

        self._last_nip_losses: list[torch.Tensor] = []
        self._last_budget_losses: list[torch.Tensor] = []
        self._last_entropy_losses: list[torch.Tensor] = []
        self._last_boundary_stats: dict[str, float] = {}
        self._last_router_stats: dict[str, float] = {}
        self._sparse_visible_plan_cache = {}

        self.apply(self._init_weights)
        # Preserve calibrated boundary gate bias after generic Linear initialization.
        for inv_mod in self.inv_modules:
            if inv_mod.boundary_controller is not None:
                inv_mod.boundary_controller.reset_gate_bias()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ── intervention ──

    @staticmethod
    def _apply_intervention(
        inv_emb: torch.Tensor, intervention: str | None, B: int, n_seg: int
    ) -> torch.Tensor:
        if intervention == "zero":
            return torch.zeros_like(inv_emb)
        elif intervention == "shuffle_sample":
            return inv_emb[torch.randperm(B, device=inv_emb.device)]
        elif intervention == "shuffle_time":
            return inv_emb[:, torch.randperm(n_seg, device=inv_emb.device), :]
        elif intervention == "detach":
            return inv_emb.detach()
        return inv_emb

    # ── hierarchical interleave helpers ──

    def _build_hier_interleave_layout(
        self, x: torch.Tensor, inv_levels: list[torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Layout visible tokens with completed memory tokens after each block."""
        B, S, D = x.shape
        seg_size = self.inv_cfg.segment_size
        pieces = []
        kinds = []
        visible_indices = []
        inv_levels_meta = []
        inv_indices = []
        n_base_blocks = (S + seg_size - 1) // seg_size

        for base_idx in range(n_base_blocks):
            start = base_idx * seg_size
            end = min(S, start + seg_size)
            pieces.append(x[:, start:end, :])
            for t in range(start, end):
                kinds.append(0)
                visible_indices.append(t)
                inv_levels_meta.append(-1)
                inv_indices.append(-1)

            if end - start == seg_size:
                for level, inv_emb in enumerate(inv_levels):
                    block_size = seg_size ** level
                    if (base_idx + 1) % block_size != 0:
                        continue
                    inv_idx = (base_idx + 1) // block_size - 1
                    if inv_idx >= inv_emb.size(1):
                        continue
                    pieces.append(inv_emb[:, inv_idx : inv_idx + 1, :])
                    kinds.append(1)
                    visible_indices.append(-1)
                    inv_levels_meta.append(level)
                    inv_indices.append(inv_idx)

        combined = torch.cat(pieces, dim=1)
        device = x.device
        meta = {
            "kind": torch.tensor(kinds, device=device, dtype=torch.long),
            "visible_index": torch.tensor(visible_indices, device=device, dtype=torch.long),
            "inv_level": torch.tensor(inv_levels_meta, device=device, dtype=torch.long),
            "inv_index": torch.tensor(inv_indices, device=device, dtype=torch.long),
        }
        return combined, meta

    def _hier_interleave_labels(self, meta: dict[str, torch.Tensor]) -> list[str]:
        labels = []
        for i in range(meta["kind"].numel()):
            if meta["kind"][i].item() == 0:
                labels.append(f"v{meta['visible_index'][i].item()}")
            else:
                labels.append(f"L{meta['inv_level'][i].item()}_{meta['inv_index'][i].item()}")
        return labels

    def _build_hier_interleave_mask(
        self, meta: dict[str, torch.Tensor], device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        seg_size = self.inv_cfg.segment_size
        L = meta["kind"].numel()
        max_level = int(meta["inv_level"].max().item()) if (meta["inv_level"] >= 0).any() else -1
        mask = torch.full((L, L), float("-inf"), device=device, dtype=dtype)

        kind_q = meta["kind"].unsqueeze(1)
        kind_k = meta["kind"].unsqueeze(0)
        vis_q = meta["visible_index"].unsqueeze(1)
        vis_k = meta["visible_index"].unsqueeze(0)
        inv_level_q = meta["inv_level"].unsqueeze(1)
        inv_level_k = meta["inv_level"].unsqueeze(0)
        inv_idx_q = meta["inv_index"].unsqueeze(1)
        inv_idx_k = meta["inv_index"].unsqueeze(0)

        base_q = torch.div(vis_q, seg_size, rounding_mode="floor")
        base_k = torch.div(vis_k, seg_size, rounding_mode="floor")
        visible_to_visible = (kind_q == 0) & (kind_k == 0) & (base_q == base_k) & (vis_k <= vis_q)

        visible_to_inv = torch.zeros((L, L), device=device, dtype=torch.bool)
        for level in range(max_level + 1):
            block_size = seg_size ** level
            start = inv_idx_k * block_size
            end = start + block_size
            allowed = (kind_q == 0) & (kind_k == 1) & (inv_level_k == level) & (end <= base_q)
            for higher in range(level + 1, max_level + 1):
                higher_size = seg_size ** higher
                higher_end = torch.div(start, higher_size, rounding_mode="floor") * higher_size
                higher_end = higher_end + higher_size
                allowed = allowed & (higher_end > base_q)
            visible_to_inv = visible_to_inv | allowed

        positions = torch.arange(L, device=device)
        self_attn = positions.unsqueeze(1) == positions.unsqueeze(0)
        inv0_to_visible = (
            (kind_q == 1)
            & (inv_level_q == 0)
            & (kind_k == 0)
            & (base_k == inv_idx_q)
        )
        child_start = inv_idx_q * seg_size
        child_end = child_start + seg_size
        inv_to_lower_inv = (
            (kind_q == 1)
            & (inv_level_q > 0)
            & (kind_k == 1)
            & (inv_level_k == inv_level_q - 1)
            & (child_start <= inv_idx_k)
            & (inv_idx_k < child_end)
        )

        allowed = visible_to_visible | visible_to_inv | self_attn | inv0_to_visible | inv_to_lower_inv
        mask[allowed] = 0.0
        return mask.unsqueeze(0).unsqueeze(0)

    def _build_hier_interleave_positions(self, meta: dict[str, torch.Tensor]) -> torch.Tensor:
        seg_size = self.inv_cfg.segment_size
        max_level = int(meta["inv_level"].max().item()) if (meta["inv_level"] >= 0).any() else 0
        max_visible = int(meta["visible_index"].max().item()) if (meta["visible_index"] >= 0).any() else 0
        n_base_blocks = max_visible // seg_size + 1
        prefix = [0] * (n_base_blocks + 1)
        memory_lengths = [
            max(1, int((seg_size ** (level + 1)) ** 0.5))
            for level in range(max_level + 1)
        ]
        for base_count in range(1, n_base_blocks + 1):
            for level in range(max_level, -1, -1):
                block_size = seg_size ** level
                if block_size <= base_count and base_count % block_size == 0:
                    prefix[base_count] = prefix[base_count - block_size] + memory_lengths[level]
                    break

        positions = torch.zeros_like(meta["kind"])
        for i in range(meta["kind"].numel()):
            if meta["kind"][i].item() == 0:
                t = meta["visible_index"][i].item()
                positions[i] = prefix[t // seg_size] + t % seg_size + 1
            else:
                level = meta["inv_level"][i].item()
                inv_idx = meta["inv_index"][i].item()
                block_size = seg_size ** level
                start = inv_idx * block_size
                positions[i] = prefix[start] + memory_lengths[level]
        return positions

    def _extract_hier_interleave(
        self, combined: torch.Tensor, meta: dict[str, torch.Tensor], n_levels: int
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        visible_pos = (meta["kind"] == 0).nonzero().flatten()
        x = combined[:, visible_pos, :]
        inv_levels = []
        for level in range(n_levels):
            inv_pos = ((meta["kind"] == 1) & (meta["inv_level"] == level)).nonzero().flatten()
            inv_levels.append(combined[:, inv_pos, :])
        return x, inv_levels

    @staticmethod
    def _build_dense_memory_mask(
        S: int, n_seg: int, seg_size: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        L = n_seg + S
        mask = torch.full((L, L), float("-inf"), device=device, dtype=dtype)

        if n_seg > 0:
            mask[:n_seg, :n_seg] = torch.triu(
                torch.full((n_seg, n_seg), float("-inf"), device=device, dtype=dtype),
                diagonal=1,
            )

        t_indices = torch.arange(S, device=device)
        seg_indices = t_indices // seg_size

        if n_seg > 0:
            inv_j = torch.arange(n_seg, device=device)
            vis_to_inv = torch.where(
                inv_j.unsqueeze(0) < seg_indices.unsqueeze(1),
                torch.tensor(0.0, device=device, dtype=dtype),
                torch.tensor(float("-inf"), device=device, dtype=dtype),
            )
            mask[n_seg:, :n_seg] = vis_to_inv

        same_seg = seg_indices.unsqueeze(1) == seg_indices.unsqueeze(0)
        causal = t_indices.unsqueeze(1) >= t_indices.unsqueeze(0)
        vis_to_vis = torch.where(
            same_seg & causal,
            torch.tensor(0.0, device=device, dtype=dtype),
            torch.tensor(float("-inf"), device=device, dtype=dtype),
        )
        mask[n_seg:, n_seg:] = vis_to_vis
        return mask.unsqueeze(0).unsqueeze(0)

    @staticmethod
    def _build_dense_memory_positions(
        S: int, n_seg: int, seg_size: int, device: torch.device
    ) -> torch.Tensor:
        inv_step = max(1, int(seg_size**0.5))
        positions = torch.zeros(n_seg + S, dtype=torch.long, device=device)

        if n_seg > 0:
            positions[:n_seg] = torch.arange(n_seg, device=device) * inv_step

        t_indices = torch.arange(S, device=device)
        positions[n_seg:] = (t_indices // seg_size) * inv_step + t_indices % seg_size
        return positions

    def _compressed_prefix(
        self, n_base_blocks: int, max_level: int, device: torch.device
    ) -> torch.Tensor:
        seg_size = self.inv_cfg.segment_size
        prefix = [0] * (n_base_blocks + 1)
        memory_lengths = [
            max(1, int((seg_size ** (level + 1)) ** 0.5))
            for level in range(max_level + 1)
        ]
        for base_count in range(1, n_base_blocks + 1):
            for level in range(max_level, -1, -1):
                block_size = seg_size ** level
                if block_size <= base_count and base_count % block_size == 0:
                    prefix[base_count] = prefix[base_count - block_size] + memory_lengths[level]
                    break
        return torch.tensor(prefix, device=device, dtype=torch.long)

    def _visible_positions(self, S: int, max_level: int, device: torch.device) -> torch.Tensor:
        seg_size = self.inv_cfg.segment_size
        n_base_blocks = (S + seg_size - 1) // seg_size
        prefix = self._compressed_prefix(n_base_blocks, max_level, device)
        base = torch.arange(n_base_blocks, device=device)
        offsets = torch.arange(seg_size, device=device)
        return prefix[base].unsqueeze(1) + offsets.unsqueeze(0) + 1

    def _inv_positions(
        self, n_inv: int, level: int, n_base_blocks: int, max_level: int, device: torch.device
    ) -> torch.Tensor:
        seg_size = self.inv_cfg.segment_size
        prefix = self._compressed_prefix(n_base_blocks, max_level, device)
        memory_length = max(1, int((seg_size ** (level + 1)) ** 0.5))
        starts = torch.arange(n_inv, device=device) * (seg_size ** level)
        return prefix[starts] + memory_length

    def _visible_memory_indices(
        self, n_base_blocks: int, level: int, max_level: int, n_inv: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seg_size = self.inv_cfg.segment_size
        block_size = seg_size ** level
        rows = []
        max_count = 0
        for base_idx in range(n_base_blocks):
            row = []
            for inv_idx in range(n_inv):
                start = inv_idx * block_size
                end = start + block_size
                if end > base_idx:
                    continue
                covered_by_higher = False
                for higher in range(level + 1, max_level + 1):
                    higher_size = seg_size ** higher
                    higher_end = (start // higher_size) * higher_size + higher_size
                    if higher_end <= base_idx:
                        covered_by_higher = True
                        break
                if not covered_by_higher:
                    row.append(inv_idx)
            rows.append(row)
            max_count = max(max_count, len(row))

        indices = torch.zeros((n_base_blocks, max_count), device=device, dtype=torch.long)
        valid = torch.zeros((n_base_blocks, max_count), device=device, dtype=torch.bool)
        for base_idx, row in enumerate(rows):
            if row:
                values = torch.tensor(row, device=device, dtype=torch.long)
                indices[base_idx, : len(row)] = values
                valid[base_idx, : len(row)] = True
        return indices, valid

    def _build_sparse_visible_plan(
        self, S: int, inv_levels: list[torch.Tensor]
    ) -> dict[str, object]:
        device = inv_levels[0].device
        seg_size = self.inv_cfg.segment_size
        n_base_blocks = (S + seg_size - 1) // seg_size
        max_level = len(inv_levels) - 1
        visible_positions = self._visible_positions(S, max_level, device)
        plan = {
            "visible_positions": visible_positions,
            "inv_indices": [],
            "inv_valid": [],
            "inv_positions": [],
            "inv_allowed": [],
            "all_inv_positions": [],
            "local_causal": torch.tril(
                torch.ones((seg_size, seg_size), device=device, dtype=torch.bool)
            ),
        }

        for level, inv in enumerate(inv_levels):
            indices, valid = self._visible_memory_indices(
                n_base_blocks, level, max_level, inv.size(1), device
            )
            positions = self._inv_positions(inv.size(1), level, n_base_blocks, max_level, device)
            allowed = torch.zeros((n_base_blocks, inv.size(1)), device=device, dtype=torch.bool)
            if indices.numel() > 0:
                allowed.scatter_(1, indices, valid)
            plan["inv_indices"].append(indices)
            plan["inv_valid"].append(valid)
            plan["inv_positions"].append(positions[indices])
            plan["inv_allowed"].append(allowed)
            plan["all_inv_positions"].append(positions)
        plan["inv_allowed"] = torch.cat(plan["inv_allowed"], dim=1)
        plan["all_inv_positions"] = torch.cat(plan["all_inv_positions"], dim=0)
        return plan

    def _get_sparse_visible_plan(
        self, S: int, inv_levels: list[torch.Tensor]
    ) -> dict[str, object]:
        key = (
            S,
            tuple(inv.size(1) for inv in inv_levels),
            inv_levels[0].device.type,
            inv_levels[0].device.index,
        )
        if key not in self._sparse_visible_plan_cache:
            self._sparse_visible_plan_cache[key] = self._build_sparse_visible_plan(S, inv_levels)
        return self._sparse_visible_plan_cache[key]

    def _query_layer(
        self,
        layer: TransformerBlock,
        q_state: torch.Tensor,
        kv_state: torch.Tensor,
        q_positions: torch.Tensor,
        kv_positions: torch.Tensor,
        allowed: torch.Tensor,
    ) -> torch.Tensor:
        q_norm = layer.attn_norm(q_state)
        kv_norm = layer.attn_norm(kv_state)
        B, Q, _ = q_norm.shape
        K = kv_norm.size(1)
        attn = layer.attn

        q = attn.q_proj(q_norm).view(B, Q, attn.n_heads, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(kv_norm).view(B, K, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        v = attn.v_proj(kv_norm).view(B, K, attn.n_kv_heads, attn.head_dim).transpose(1, 2)

        cos, sin = self.rope(self.cfg.context_length)
        q = apply_rotary_emb(q, cos, sin, q_positions)
        k = apply_rotary_emb(k, cos, sin, kv_positions)

        if attn.n_rep > 1:
            k = k.repeat_interleave(attn.n_rep, dim=1)
            v = v.repeat_interleave(attn.n_rep, dim=1)

        if allowed.size(0) == 1 and B > 1:
            allowed = allowed.expand(B, -1, -1)
        mask = torch.zeros((B, Q, K), device=q_state.device, dtype=q_state.dtype)
        mask = mask.masked_fill(~allowed, float("-inf")).unsqueeze(1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).contiguous().view(B, Q, -1)
        q_state = q_state + attn.o_proj(out)
        return q_state + layer.ffn(layer.ffn_norm(q_state))

    def _forward_sparse_visible_layer(
        self,
        layer: TransformerBlock,
        x: torch.Tensor,
        inv_levels: list[torch.Tensor],
        plan: dict[str, object],
        routed_inv_allowed: torch.Tensor | None = None,
        route_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, S, D = x.shape
        seg_size = self.inv_cfg.segment_size
        n_base_blocks = (S + seg_size - 1) // seg_size
        S_pad = n_base_blocks * seg_size
        if S_pad > S:
            x_padded = F.pad(x, (0, 0, 0, S_pad - S))
        else:
            x_padded = x

        attn = layer.attn
        x_norm = layer.attn_norm(x_padded)
        inv = torch.cat(inv_levels, dim=1)
        inv_norm = layer.attn_norm(inv)

        q = attn.q_proj(x_norm).view(B, S_pad, attn.n_heads, attn.head_dim).transpose(1, 2)
        k_local = attn.k_proj(x_norm).view(B, S_pad, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        v_local = attn.v_proj(x_norm).view(B, S_pad, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        k_inv = attn.k_proj(inv_norm).view(B, inv.size(1), attn.n_kv_heads, attn.head_dim)
        v_inv = attn.v_proj(inv_norm).view(B, inv.size(1), attn.n_kv_heads, attn.head_dim)
        k_inv = k_inv.transpose(1, 2)
        v_inv = v_inv.transpose(1, 2)

        visible_positions = plan["visible_positions"]
        q_pos = visible_positions.reshape(-1).unsqueeze(0).expand(B, -1)
        inv_pos = plan["all_inv_positions"].unsqueeze(0).expand(B, -1)
        max_pos = max(int(q_pos.max().item()), int(inv_pos.max().item())) + 1
        cos, sin = self.rope(max(self.cfg.context_length, max_pos))
        q = apply_rotary_emb(q, cos, sin, q_pos)
        k_local = apply_rotary_emb(k_local, cos, sin, q_pos)
        k_inv = apply_rotary_emb(k_inv, cos, sin, inv_pos)

        if attn.n_rep > 1:
            k_local = k_local.repeat_interleave(attn.n_rep, dim=1)
            v_local = v_local.repeat_interleave(attn.n_rep, dim=1)
            k_inv = k_inv.repeat_interleave(attn.n_rep, dim=1)
            v_inv = v_inv.repeat_interleave(attn.n_rep, dim=1)

        q = q.reshape(B, attn.n_heads, n_base_blocks, seg_size, attn.head_dim)
        k_local = k_local.reshape(B, attn.n_heads, n_base_blocks, seg_size, attn.head_dim)
        v_local = v_local.reshape(B, attn.n_heads, n_base_blocks, seg_size, attn.head_dim)
        scale = attn.head_dim ** -0.5
        scores_inv = torch.einsum("bhnqd,bhkd->bhnqk", q, k_inv) * scale
        scores_local = torch.einsum("bhnqd,bhnkd->bhnqk", q, k_local) * scale

        if routed_inv_allowed is not None:
            inv_allowed = routed_inv_allowed.unsqueeze(1)  # [B, 1, N, seg_size, K]
        else:
            inv_allowed = plan["inv_allowed"].unsqueeze(0).unsqueeze(0).unsqueeze(3)
        if route_bias is not None:
            scores_inv = scores_inv + route_bias.unsqueeze(1).to(scores_inv.dtype)
        scores_inv = scores_inv.masked_fill(~inv_allowed, float("-inf"))
        local_allowed = plan["local_causal"].unsqueeze(0).unsqueeze(0).unsqueeze(0)
        scores_local = scores_local.masked_fill(~local_allowed, float("-inf"))

        weights = F.softmax(torch.cat([scores_inv, scores_local], dim=-1), dim=-1)
        inv_weights = weights[..., : inv.size(1)]
        local_weights = weights[..., inv.size(1) :]
        inv_out = torch.einsum("bhnqk,bhkd->bhnqd", inv_weights, v_inv)
        local_out = torch.einsum("bhnqk,bhnkd->bhnqd", local_weights, v_local)
        out = inv_out + local_out
        out = out.reshape(B, attn.n_heads, S_pad, attn.head_dim)
        out = out.transpose(1, 2).contiguous().view(B, S_pad, D)[:, :S, :]
        x = x + attn.o_proj(out)
        return x + layer.ffn(layer.ffn_norm(x))

    def _forward_sparse_inv_layer(
        self,
        layer: TransformerBlock,
        inv: torch.Tensor,
        child: torch.Tensor,
        level: int,
        S: int,
        max_level: int,
    ) -> torch.Tensor:
        B, n_inv, _ = inv.shape
        seg_size = self.inv_cfg.segment_size
        n_base_blocks = (S + seg_size - 1) // seg_size
        attn = layer.attn
        child = child[:, : n_inv * seg_size, :]
        same_positions = self._inv_positions(n_inv, level, n_base_blocks, max_level, inv.device)
        if level == 0:
            child_positions = self._visible_positions(S, max_level, inv.device)[:n_inv]
        else:
            child_positions = self._inv_positions(
                child.size(1), level - 1, n_base_blocks, max_level, inv.device
            ).reshape(n_inv, seg_size)

        inv_norm = layer.attn_norm(inv)
        child_blocks = child.reshape(B, n_inv, seg_size, -1)
        child_norm = layer.attn_norm(child_blocks)

        q = attn.q_proj(inv_norm).view(B, n_inv, attn.n_heads, attn.head_dim).transpose(1, 2)
        k_same = attn.k_proj(inv_norm).view(B, n_inv, attn.n_kv_heads, attn.head_dim)
        v_same = attn.v_proj(inv_norm).view(B, n_inv, attn.n_kv_heads, attn.head_dim)
        k_same = k_same.transpose(1, 2)
        v_same = v_same.transpose(1, 2)
        k_child = attn.k_proj(child_norm).view(
            B, n_inv, seg_size, attn.n_kv_heads, attn.head_dim
        )
        v_child = attn.v_proj(child_norm).view(
            B, n_inv, seg_size, attn.n_kv_heads, attn.head_dim
        )
        k_child = k_child.permute(0, 3, 1, 2, 4)
        v_child = v_child.permute(0, 3, 1, 2, 4)

        max_pos = max(int(same_positions.max().item()), int(child_positions.max().item())) + 1
        cos, sin = self.rope(max(self.cfg.context_length, max_pos))
        same_pos = same_positions.unsqueeze(0).expand(B, -1)
        child_pos = child_positions.reshape(-1).unsqueeze(0).expand(B, -1)
        q = apply_rotary_emb(q, cos, sin, same_pos)
        k_same = apply_rotary_emb(k_same, cos, sin, same_pos)
        k_child = k_child.reshape(B, attn.n_kv_heads, n_inv * seg_size, attn.head_dim)
        k_child = apply_rotary_emb(k_child, cos, sin, child_pos)
        k_child = k_child.reshape(B, attn.n_kv_heads, n_inv, seg_size, attn.head_dim)

        if attn.n_rep > 1:
            k_same = k_same.repeat_interleave(attn.n_rep, dim=1)
            v_same = v_same.repeat_interleave(attn.n_rep, dim=1)
            k_child = k_child.repeat_interleave(attn.n_rep, dim=1)
            v_child = v_child.repeat_interleave(attn.n_rep, dim=1)

        scale = attn.head_dim ** -0.5
        scores_same = torch.matmul(q, k_same.transpose(-2, -1)) * scale
        causal = torch.tril(torch.ones((n_inv, n_inv), device=inv.device, dtype=torch.bool))
        scores_same = scores_same.masked_fill(~causal, float("-inf"))
        scores_child = torch.einsum("bhnd,bhnmd->bhnm", q, k_child) * scale
        weights = F.softmax(torch.cat([scores_same, scores_child], dim=-1), dim=-1)
        same_weights = weights[..., :n_inv]
        child_weights = weights[..., n_inv:]
        same_out = torch.matmul(same_weights, v_same)
        child_out = torch.einsum("bhnm,bhnmd->bhnd", child_weights, v_child)
        out = same_out + child_out
        out = out.transpose(1, 2).contiguous().view(B, n_inv, -1)
        inv = inv + attn.o_proj(out)
        return inv + layer.ffn(layer.ffn_norm(inv))

    # ── forward ──

    def _build_adaptive_memory_mask_and_positions(
        self,
        plan: BoundaryPlan,
        S: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build per-sample causal mask [B, 1, M+S, M+S], compressed positions [B, M+S],
        and visible-to-invisible reachability mask [B, S, M] for variable-length segments."""
        B, M = plan.seg_valid.shape
        L = M + S
        mask = torch.full((B, L, L), float("-inf"), device=device, dtype=dtype)

        # 1. inv -> inv: causal over valid memory slots (keep diagonal open for padded rows)
        j_idx = torch.arange(M, device=device)
        inv_causal = j_idx.unsqueeze(1) >= j_idx.unsqueeze(0)  # [M, M]
        inv_allowed = inv_causal.unsqueeze(0) & plan.seg_valid.unsqueeze(1)  # [B, M, M]
        inv_diag = torch.eye(M, device=device, dtype=torch.bool).unsqueeze(0)
        inv_allowed = inv_allowed | inv_diag
        mask[:, :M, :M] = torch.where(
            inv_allowed,
            torch.tensor(0.0, device=device, dtype=dtype),
            torch.tensor(float("-inf"), device=device, dtype=dtype),
        )

        # 2. vis -> inv: strictly completed earlier segments that are valid
        vis_to_inv = (
            (j_idx.view(1, 1, M) < plan.token_seg_id.unsqueeze(-1))
            & plan.seg_valid.unsqueeze(1)
        )  # [B, S, M]
        mask[:, M:, :M] = torch.where(
            vis_to_inv,
            torch.tensor(0.0, device=device, dtype=dtype),
            torch.tensor(float("-inf"), device=device, dtype=dtype),
        )

        # 3. vis -> vis: causal within the same adaptive segment
        t_idx = torch.arange(S, device=device)
        vis_causal = (t_idx.unsqueeze(1) >= t_idx.unsqueeze(0)).unsqueeze(0)  # [1, S, S]
        same_seg = plan.token_seg_id.unsqueeze(2) == plan.token_seg_id.unsqueeze(1)  # [B, S, S]
        vis_to_vis = same_seg & vis_causal
        mask[:, M:, M:] = torch.where(
            vis_to_vis,
            torch.tensor(0.0, device=device, dtype=dtype),
            torch.tensor(float("-inf"), device=device, dtype=dtype),
        )

        # 4. Compressed timeline positions [B, M+S]
        inv_step = max(1, int(self.inv_cfg.segment_size ** 0.5))
        positions = torch.zeros((B, L), dtype=torch.long, device=device)
        positions[:, :M] = j_idx.unsqueeze(0) * inv_step
        positions[:, M:] = plan.token_seg_id * inv_step + plan.token_offset
        return mask.unsqueeze(1), positions, vis_to_inv

    def _apply_dense_routing(
        self,
        level: int,
        x: torch.Tensor,
        inv_emb: torch.Tensor,
        mask: torch.Tensor,
        vis_to_inv_allowed: torch.Tensor,
    ) -> torch.Tensor:
        """Apply optional Top-K SparseMemoryRouter to visible->invisible attention slice."""
        if not self.memory_routers:
            return mask
        B = x.size(0)
        n_seg = inv_emb.size(1)
        routed_allowed, route_bias = self.memory_routers[level].route(
            x, inv_emb, vis_to_inv_allowed
        )
        self._last_router_stats = {
            f"router/L{level}/{k}": v for k, v in self.memory_routers[level].last_stats.items()
        }
        if mask.size(0) == 1 and B > 1:
            mask = mask.expand(B, -1, -1, -1).clone()
        else:
            mask = mask.clone()
        routed_slice = torch.where(
            routed_allowed,
            route_bias.to(mask.dtype),
            torch.tensor(float("-inf"), device=mask.device, dtype=mask.dtype),
        )
        mask[:, 0, n_seg:, :n_seg] = routed_slice
        return mask

    def _forward_dense_memory_multi(
        self, x: torch.Tensor, B: int, S: int, intervention: str | None
    ) -> torch.Tensor:
        indices = self.inv_cfg.encoder_layer_indices
        seg_size = self.inv_cfg.segment_size
        full_mask = _build_causal_mask(S, x.device, x.dtype)
        cos_full, sin_full = self.rope(S)
        compress_source = x

        for level in range(len(indices)):
            inv_emb = self.inv_modules[level](compress_source)

            if inv_emb is None:
                for i in range(indices[level] + 1, self.cfg.n_layers):
                    x = self.layers[i](x, cos_full, sin_full, full_mask)
                return x

            n_seg = inv_emb.size(1)
            inv_emb = self._apply_intervention(inv_emb, intervention, B, n_seg)
            start = indices[level] + 1
            end = indices[level + 1] + 1 if level + 1 < len(indices) else self.cfg.n_layers
            effective_seg = seg_size ** (level + 1)
            combined = torch.cat([inv_emb, x], dim=1)
            mask = self._build_dense_memory_mask(S, n_seg, effective_seg, x.device, x.dtype)
            if self.memory_routers:
                vis_to_inv = torch.isfinite(mask[:, 0, n_seg:, :n_seg])
                mask = self._apply_dense_routing(level, x, inv_emb, mask, vis_to_inv)
            positions = self._build_dense_memory_positions(S, n_seg, effective_seg, x.device)
            max_pos = int(positions.max().item()) + 1
            cos_h, sin_h = self.rope(max(self.cfg.context_length, max_pos))

            for i in range(start, end):
                combined = self.layers[i](combined, cos_h, sin_h, mask, positions=positions)

            compress_source = combined[:, :n_seg, :]
            x = combined[:, n_seg:, :]
            self._record_nip_loss(level, compress_source, B)
            self._record_codebook_entropy_loss(level)

        return x

    def _forward_adaptive_memory(
        self, x: torch.Tensor, B: int, S: int, intervention: str | None
    ) -> torch.Tensor:
        """Forward path with learned adaptive causal segmentation at level 0
        (plus optional higher fixed-stride hierarchical compression levels)."""
        indices = self.inv_cfg.encoder_layer_indices
        full_mask = _build_causal_mask(S, x.device, x.dtype)
        cos_full, sin_full = self.rope(S)

        inv_emb = self.inv_modules[0](x)
        plan = self.inv_modules[0].last_boundary_plan
        if plan is not None:
            self._last_budget_losses.append(plan.budget_loss)
            self._last_boundary_stats = {
                "boundary/mean_segment_len": plan.mean_segment_len,
                "boundary/emit_rate": plan.emit_rate,
            }

        if inv_emb is None or plan is None:
            for i in range(indices[0] + 1, self.cfg.n_layers):
                x = self.layers[i](x, cos_full, sin_full, full_mask)
            return x

        M = inv_emb.size(1)
        inv_emb = self._apply_intervention(inv_emb, intervention, B, M)
        inv_emb = inv_emb * plan.seg_valid.unsqueeze(-1).to(inv_emb.dtype)

        start = indices[0] + 1
        end = indices[1] + 1 if len(indices) > 1 else self.cfg.n_layers
        combined = torch.cat([inv_emb, x], dim=1)
        mask, positions, vis_to_inv = self._build_adaptive_memory_mask_and_positions(
            plan, S, x.device, x.dtype
        )
        if self.memory_routers:
            mask = self._apply_dense_routing(0, x, inv_emb, mask, vis_to_inv)

        max_pos = int(positions.max().item()) + 1
        cos_h, sin_h = self.rope(max(self.cfg.context_length, max_pos))

        for i in range(start, end):
            combined = self.layers[i](combined, cos_h, sin_h, mask, positions=positions)

        compress_source = combined[:, :M, :]
        x = combined[:, M:, :]
        self._record_nip_loss(0, compress_source, B, valid_mask=plan.seg_valid)
        self._record_codebook_entropy_loss(0)

        # Optional higher hierarchical levels compress the sequence of L0 invisible states.
        seg_size = self.inv_cfg.segment_size
        for level in range(1, len(indices)):
            higher_inv = self.inv_modules[level](compress_source)
            if higher_inv is None:
                for i in range(indices[level] + 1, self.cfg.n_layers):
                    x = self.layers[i](x, cos_full, sin_full, full_mask)
                return x

            n_hi = higher_inv.size(1)
            higher_inv = self._apply_intervention(higher_inv, intervention, B, n_hi)
            l_start = indices[level] + 1
            l_end = indices[level + 1] + 1 if level + 1 < len(indices) else self.cfg.n_layers

            # Map each visible token to its higher-level block via level-0 token_seg_id.
            hi_factor = seg_size ** level
            hi_seg_id = torch.div(plan.token_seg_id, hi_factor, rounding_mode="floor")
            hi_valid = torch.ones((B, n_hi), device=x.device, dtype=torch.bool)
            hi_plan = BoundaryPlan(
                packed_segments=higher_inv.new_zeros((B, 1, 1, 1)),
                token_valid=hi_valid.unsqueeze(-1),
                seg_valid=hi_valid,
                seg_lengths=torch.full((B, n_hi), hi_factor, device=x.device, dtype=torch.long),
                token_seg_id=hi_seg_id,
                token_offset=plan.token_offset,
                ste_gate=higher_inv.new_ones((B, n_hi)),
                emit_probs=plan.emit_probs,
                emit_mask=plan.emit_mask,
                budget_loss=plan.budget_loss,
                mean_segment_len=plan.mean_segment_len,
                emit_rate=plan.emit_rate,
            )
            hi_combined = torch.cat([higher_inv, x], dim=1)
            hi_mask, hi_pos, hi_vis_to_inv = self._build_adaptive_memory_mask_and_positions(
                hi_plan, S, x.device, x.dtype
            )
            if self.memory_routers:
                hi_mask = self._apply_dense_routing(level, x, higher_inv, hi_mask, hi_vis_to_inv)
            max_p = int(hi_pos.max().item()) + 1
            cos_hi, sin_hi = self.rope(max(self.cfg.context_length, max_p))
            for i in range(l_start, l_end):
                hi_combined = self.layers[i](hi_combined, cos_hi, sin_hi, hi_mask, positions=hi_pos)
            compress_source = hi_combined[:, :n_hi, :]
            x = hi_combined[:, n_hi:, :]
            self._record_nip_loss(level, compress_source, B)
            self._record_codebook_entropy_loss(level)

        return x

    def _forward_hier_interleave_multi(
        self, x: torch.Tensor, B: int, S: int, intervention: str | None
    ) -> torch.Tensor:
        indices = self.inv_cfg.encoder_layer_indices
        seg_size = self.inv_cfg.segment_size
        full_mask = _build_causal_mask(S, x.device, x.dtype)
        cos_full, sin_full = self.rope(S)
        inv_levels = []
        compress_source = x

        for level in range(len(indices)):
            inv_emb = self.inv_modules[level](compress_source)

            if inv_emb is None:
                for i in range(indices[level] + 1, self.cfg.n_layers):
                    x = self.layers[i](x, cos_full, sin_full, full_mask)
                return x

            inv_emb = self._apply_intervention(inv_emb, intervention, B, inv_emb.size(1))
            inv_levels.append(inv_emb)

            start = indices[level] + 1
            end = indices[level + 1] + 1 if level + 1 < len(indices) else self.cfg.n_layers
            visible_plan = self._get_sparse_visible_plan(S, inv_levels)

            routed_inv_allowed = None
            route_bias = None
            if self.memory_routers:
                n_base_blocks = (S + seg_size - 1) // seg_size
                S_pad = n_base_blocks * seg_size
                x_q = F.pad(x, (0, 0, 0, S_pad - S)) if S_pad > S else x
                all_inv = torch.cat(inv_levels, dim=1)
                # Expand per-block reachability [N, K] to per-token [1, S_pad, K] strictly causally.
                tok_allowed = (
                    visible_plan["inv_allowed"]
                    .unsqueeze(1)
                    .expand(n_base_blocks, seg_size, -1)
                    .reshape(1, S_pad, -1)
                )
                r_allowed, r_bias = self.memory_routers[level].route(x_q, all_inv, tok_allowed)
                self._last_router_stats = {
                    f"router/L{level}/{k}": v
                    for k, v in self.memory_routers[level].last_stats.items()
                }
                routed_inv_allowed = r_allowed.reshape(B, n_base_blocks, seg_size, -1)
                route_bias = r_bias.reshape(B, n_base_blocks, seg_size, -1)

            for i in range(start, end):
                layer = self.layers[i]
                old_x = x
                old_inv_levels = list(inv_levels)
                child = old_x if level == 0 else old_inv_levels[level - 1]
                inv_levels[level] = self._forward_sparse_inv_layer(
                    layer, old_inv_levels[level], child, level, S, len(inv_levels) - 1
                )
                x = self._forward_sparse_visible_layer(
                    layer,
                    old_x,
                    old_inv_levels,
                    visible_plan,
                    routed_inv_allowed=routed_inv_allowed,
                    route_bias=route_bias,
                )

            self._record_nip_loss(level, inv_levels[level], B)
            self._record_codebook_entropy_loss(level)
            compress_source = inv_levels[-1]

        return x

    def _record_nip_loss(
        self,
        level: int,
        inv_hidden: torch.Tensor,
        B: int,
        valid_mask: torch.Tensor | None = None,
    ) -> None:
        if self.inv_cfg.inv_mode != "pq" or inv_hidden.size(1) < 2:
            return

        aux = self.inv_modules[level].last_inv_aux
        target = aux["codes"].reshape(B, inv_hidden.size(1), self.inv_cfg.pq_heads)
        logits = self.nip_heads[level](inv_hidden[:, :-1, :])
        logits = logits.reshape(
            B,
            inv_hidden.size(1) - 1,
            self.inv_cfg.pq_heads,
            self.inv_cfg.pq_codebook_size,
        )
        if valid_mask is not None:
            pair_valid = valid_mask[:, :-1] & valid_mask[:, 1:]
            if not pair_valid.any():
                return
            logits = logits[pair_valid]
            target_next = target[:, 1:, :][pair_valid]
            loss = F.cross_entropy(
                logits.reshape(-1, self.inv_cfg.pq_codebook_size),
                target_next.reshape(-1),
            )
        else:
            loss = F.cross_entropy(
                logits.reshape(-1, self.inv_cfg.pq_codebook_size),
                target[:, 1:, :].reshape(-1),
            )
        self._last_nip_losses.append(loss)

    def _record_codebook_entropy_loss(self, level: int) -> None:
        if self.inv_cfg.codebook_entropy_weight <= 0.0:
            return
        ent_loss = compute_codebook_entropy_loss(
            self.inv_modules[level].last_inv_aux, self.inv_cfg.inv_mode
        )
        if ent_loss is not None:
            self._last_entropy_losses.append(ent_loss)

    def forward(self, input_ids: torch.Tensor, intervention: str | None = None) -> torch.Tensor:
        """
        Args:
            input_ids: [B, S] token ids.
            intervention: optional causal intervention on invisible tokens.
        Returns:
            logits: [B, S, vocab_size]
        """
        B, S = input_ids.shape
        self._last_nip_losses = []
        self._last_budget_losses = []
        self._last_entropy_losses = []
        self._last_boundary_stats = {}
        self._last_router_stats = {}

        x = self.token_embedding(input_ids)
        cos, sin = self.rope(S)

        # Phase 0: layers 0 .. first_encoder_idx (inclusive) — full causal
        first_idx = self.inv_cfg.encoder_layer_indices[0]
        full_mask = _build_causal_mask(S, x.device, x.dtype)
        for i in range(first_idx + 1):
            x = self.layers[i](x, cos, sin, full_mask)

        # Phase 1+: invisible-token compression
        if self.inv_cfg.boundary_mode == "adaptive":
            x = self._forward_adaptive_memory(x, B, S, intervention)
        elif self.inv_cfg.memory_backend == "sparse_hier":
            x = self._forward_hier_interleave_multi(x, B, S, intervention)
        else:
            x = self._forward_dense_memory_multi(x, B, S, intervention)

        x = self.norm(x)
        return self.lm_head(x)

    @property
    def last_inv_aux(self) -> list:
        """Auxiliary outputs from all inv modules (one per level)."""
        return [m.last_inv_aux for m in self.inv_modules]

    @property
    def last_nip_losses(self) -> list[torch.Tensor]:
        return self._last_nip_losses

    @property
    def last_budget_losses(self) -> list[torch.Tensor]:
        return self._last_budget_losses

    @property
    def last_entropy_losses(self) -> list[torch.Tensor]:
        return self._last_entropy_losses

    @property
    def last_boundary_stats(self) -> dict[str, float]:
        return self._last_boundary_stats

    @property
    def last_router_stats(self) -> dict[str, float]:
        return self._last_router_stats
