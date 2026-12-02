"""Adaptive boundary control, sparse memory routing, and codebook regularization."""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import RMSNorm


@dataclass
class BoundaryPlan:
    """Batch-level variable-length segmentation plan produced by AdaptiveBoundaryController."""

    packed_segments: torch.Tensor  # [B, max_n_seg, max_seg_len, D]
    token_valid: torch.Tensor  # [B, max_n_seg, max_seg_len] bool
    seg_valid: torch.Tensor  # [B, max_n_seg] bool
    seg_lengths: torch.Tensor  # [B, max_n_seg] long
    token_seg_id: torch.Tensor  # [B, S] long — segment index owning each visible token
    token_offset: torch.Tensor  # [B, S] long — 0-based position within its segment
    ste_gate: torch.Tensor  # [B, max_n_seg] float — straight-through gate at segment boundary
    emit_probs: torch.Tensor  # [B, S] float — per-token boundary probability
    emit_mask: torch.Tensor  # [B, S] bool — hard boundary indicator after min/max constraints
    budget_loss: torch.Tensor  # scalar tensor
    mean_segment_len: float
    emit_rate: float


class AdaptiveBoundaryController(nn.Module):
    """Causal boundary predictor with length constraints and straight-through gradient flow.

    Predicts emission probability p_emit(t) = sigmoid(W_b RMSNorm(h_t)) for each token.
    Enforces [min_segment_size, max_segment_size] causally left-to-right and packs
    completed segments into a padded tensor for parallel CausalSegmentSummarizer execution.
    """

    def __init__(
        self,
        d_model: int,
        min_segment_size: int = 2,
        max_segment_size: int = 8,
        target_emit_rate: float = 0.25,
        threshold: float = 0.5,
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.min_segment_size = min_segment_size
        self.max_segment_size = max_segment_size
        self.target_emit_rate = target_emit_rate
        self.threshold = threshold
        self.norm = RMSNorm(d_model, norm_eps)
        self.gate_proj = nn.Linear(d_model, 1, bias=True)
        self.reset_gate_bias()

    def reset_gate_bias(self) -> None:
        """Initialize bias near logit(target_emit_rate) so early training tracks target rate."""
        init_bias = torch.logit(torch.tensor(self.target_emit_rate).clamp(1e-4, 1.0 - 1e-4)).item()
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, init_bias)

    def predict_probs(self, h: torch.Tensor) -> torch.Tensor:
        """Compute per-token boundary emission probabilities [B, S]."""
        logits = self.gate_proj(self.norm(h)).squeeze(-1)
        return torch.sigmoid(logits)

    def should_emit_step(self, h_step: torch.Tensor, current_len: int) -> torch.Tensor:
        """Causal single-step emission decision for incremental decoding.

        Args:
            h_step: [B, D] hidden state at the current token.
            current_len: number of tokens accumulated in the active segment (including current).
        Returns:
            emit: [B] bool tensor indicating whether the segment completes at this token.
        """
        if current_len < self.min_segment_size:
            return torch.zeros(h_step.size(0), device=h_step.device, dtype=torch.bool)
        if current_len >= self.max_segment_size:
            return torch.ones(h_step.size(0), device=h_step.device, dtype=torch.bool)
        probs = torch.sigmoid(self.gate_proj(self.norm(h_step)).squeeze(-1))
        return probs >= self.threshold

    def forward(self, h: torch.Tensor) -> BoundaryPlan | None:
        """Segment sequence h: [B, S, D] causally into variable-length completed segments."""
        B, S, D = h.shape
        device = h.device
        emit_probs = self.predict_probs(h)  # [B, S]
        budget_loss = (emit_probs.mean() - self.target_emit_rate) ** 2

        probs_cpu = emit_probs.detach().cpu().tolist()
        batch_segments: list[list[tuple[int, int]]] = []
        emit_mask = torch.zeros((B, S), device=device, dtype=torch.bool)
        token_seg_id = torch.zeros((B, S), device=device, dtype=torch.long)
        token_offset = torch.zeros((B, S), device=device, dtype=torch.long)

        max_n_seg = 0
        max_len = 0
        total_seg_tokens = 0
        total_segs = 0

        for b in range(B):
            segs: list[tuple[int, int]] = []
            seg_start = 0
            seg_idx = 0
            row_probs = probs_cpu[b]
            for t in range(S):
                token_seg_id[b, t] = seg_idx
                token_offset[b, t] = t - seg_start
                cur_len = t - seg_start + 1
                must_emit = cur_len >= self.max_segment_size
                can_emit = cur_len >= self.min_segment_size and row_probs[t] >= self.threshold
                if must_emit or can_emit:
                    emit_mask[b, t] = True
                    segs.append((seg_start, t + 1))
                    max_len = max(max_len, cur_len)
                    total_seg_tokens += cur_len
                    total_segs += 1
                    seg_start = t + 1
                    seg_idx += 1
            batch_segments.append(segs)
            max_n_seg = max(max_n_seg, len(segs))

        if max_n_seg == 0:
            return None

        packed = h.new_zeros((B, max_n_seg, max_len, D))
        token_valid = torch.zeros((B, max_n_seg, max_len), device=device, dtype=torch.bool)
        seg_valid = torch.zeros((B, max_n_seg), device=device, dtype=torch.bool)
        seg_lengths = torch.zeros((B, max_n_seg), device=device, dtype=torch.long)
        ste_gate = h.new_zeros((B, max_n_seg))

        for b, segs in enumerate(batch_segments):
            for j, (start, end) in enumerate(segs):
                length = end - start
                packed[b, j, :length, :] = h[b, start:end, :]
                token_valid[b, j, :length] = True
                seg_valid[b, j] = True
                seg_lengths[b, j] = length
                p_end = emit_probs[b, end - 1]
                # Straight-through gate: forward value is 1.0, backward routes gradient to p_end.
                ste_gate[b, j] = 1.0 + (p_end - p_end.detach())

        return BoundaryPlan(
            packed_segments=packed,
            token_valid=token_valid,
            seg_valid=seg_valid,
            seg_lengths=seg_lengths,
            token_seg_id=token_seg_id,
            token_offset=token_offset,
            ste_gate=ste_gate,
            emit_probs=emit_probs,
            emit_mask=emit_mask,
            budget_loss=budget_loss,
            mean_segment_len=total_seg_tokens / max(total_segs, 1),
            emit_rate=total_segs / max(B * S, 1),
        )


class SparseMemoryRouter(nn.Module):
    """Top-K causal memory router for long-context invisible memory selection.

    Projects queries and invisible memory vectors into a compact routing subspace,
    scores causally accessible memory slots, and selects Top-K slots with a
    straight-through additive logit bias so routing parameters train end-to-end.
    """

    def __init__(self, d_model: int, top_k: int, router_dim: int = 128, norm_eps: float = 1e-6):
        super().__init__()
        self.top_k = top_k
        self.router_dim = min(d_model, router_dim)
        self.scale = self.router_dim ** -0.5
        self.q_norm = RMSNorm(d_model, norm_eps)
        self.k_norm = RMSNorm(d_model, norm_eps)
        self.q_proj = nn.Linear(d_model, self.router_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.router_dim, bias=False)
        self._last_stats: dict[str, float] = {}

    def route(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        causal_allowed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select Top-K causally allowed memory slots per query.

        Args:
            query: [B, Q, D] query representations (tokens or segment summaries).
            memory: [B, M, D] invisible memory states.
            causal_allowed: [B, Q, M] or [1, Q, M] bool mask of causally reachable memory.
        Returns:
            routed_allowed: [B, Q, M] bool mask keeping at most top_k slots per query.
            route_bias: [B, Q, M] differentiable additive bias for attention logits.
        """
        B, Q, _ = query.shape
        M = memory.size(1)
        if causal_allowed.size(0) == 1 and B > 1:
            causal_allowed = causal_allowed.expand(B, -1, -1)

        q_r = self.q_proj(self.q_norm(query))  # [B, Q, R]
        k_r = self.k_proj(self.k_norm(memory))  # [B, M, R]
        scores = torch.matmul(q_r, k_r.transpose(-2, -1)) * self.scale  # [B, Q, M]
        masked_scores = scores.masked_fill(~causal_allowed, float("-inf"))

        k = min(self.top_k, M)
        _, top_idx = masked_scores.topk(k, dim=-1)
        selected = torch.zeros_like(causal_allowed)
        selected.scatter_(-1, top_idx, True)
        routed_allowed = selected & causal_allowed

        # Normalize router scores over allowed keys to create a bounded, zero-centered
        # differentiable bias so q_proj/k_proj receive gradients without destabilizing SDPA.
        safe_scores = masked_scores.masked_fill(~routed_allowed, float("-inf"))
        has_any = routed_allowed.any(dim=-1, keepdim=True)
        probs = torch.where(
            has_any,
            F.softmax(safe_scores.masked_fill(~has_any, 0.0), dim=-1),
            torch.zeros_like(scores),
        )
        route_bias = torch.where(
            routed_allowed,
            torch.log(probs.clamp(min=1e-6)),
            torch.zeros_like(scores),
        )

        with torch.no_grad():
            avail = causal_allowed.float().sum(dim=-1).mean().item()
            kept = routed_allowed.float().sum(dim=-1).mean().item()
            self._last_stats = {
                "available_memory_mean": avail,
                "selected_memory_mean": kept,
                "pruning_ratio": 1.0 - (kept / max(avail, 1e-6)) if avail > 0 else 0.0,
            }
        return routed_allowed, route_bias

    @torch.no_grad()
    def select_indices(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Select Top-K memory slot indices [B, K] for single-step decoding."""
        B, M, _ = memory.shape
        q_r = self.q_proj(self.q_norm(query))  # [B, 1, R]
        k_r = self.k_proj(self.k_norm(memory))  # [B, M, R]
        scores = torch.matmul(q_r, k_r.transpose(-2, -1)).squeeze(1) * self.scale  # [B, M]
        if valid_mask is not None:
            scores = scores.masked_fill(~valid_mask, float("-inf"))
        k = min(self.top_k, M)
        return scores.topk(k, dim=-1).indices

    @property
    def last_stats(self) -> dict[str, float]:
        return self._last_stats


def compute_codebook_entropy_loss(aux, inv_mode: str) -> torch.Tensor | None:
    """Negative entropy of batch-average soft code usage to prevent codebook collapse.

    Minimizing this loss pushes marginal codebook utilization toward uniform distribution
    while keeping individual assignments sharp.
    """
    if aux is None:
        return None
    if inv_mode == "pq":
        logits = aux["logits"]  # [N, H, V]
        probs = F.softmax(logits, dim=-1).mean(dim=0)  # [H, V]
        max_ent = torch.log(torch.tensor(float(probs.size(-1)), device=probs.device))
        ent = -(probs * torch.log(probs.clamp(min=1e-8))).sum(dim=-1).mean()
        return (max_ent - ent).clamp(min=0.0)
    if inv_mode == "soft_topk":
        probs = aux.mean(dim=0)  # [V]
        max_ent = torch.log(torch.tensor(float(probs.size(-1)), device=probs.device))
        ent = -(probs * torch.log(probs.clamp(min=1e-8))).sum()
        return (max_ent - ent).clamp(min=0.0)
    return None
