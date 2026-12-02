"""Tests for adaptive boundary control, sparse memory routing, and sparse_hier backend."""

import torch

from name.config import InvisibleConfig, ModelConfig
from name.main import compute_attn_invisible_mass, compute_training_loss, count_params_breakdown
from name.memory_ops import (
    AdaptiveBoundaryController,
    SparseMemoryRouter,
    compute_codebook_entropy_loss,
)
from name.name import Name


def _cfg(n_layers: int = 6) -> ModelConfig:
    return ModelConfig(
        d_model=64,
        n_layers=n_layers,
        n_heads=4,
        n_kv_heads=2,
        mlp_ratio=2,
        context_length=128,
        vocab_size=256,
    )


class TestAdaptiveBoundary:
    def test_segment_length_bounds_and_causality(self):
        ctrl = AdaptiveBoundaryController(
            d_model=64, min_segment_size=2, max_segment_size=5, target_emit_rate=0.25
        )
        torch.manual_seed(0)
        h = torch.randn(2, 20, 64)
        plan = ctrl(h)

        assert plan is not None
        valid_lens = plan.seg_lengths[plan.seg_valid]
        assert (valid_lens >= 2).all()
        assert (valid_lens <= 5).all()

        # Perturbing token 12 must not affect boundary decisions on tokens 0..11.
        h_pert = h.clone()
        h_pert[:, 12:, :] += 5.0
        plan_pert = ctrl(h_pert)
        assert plan_pert is not None
        assert torch.allclose(plan.emit_probs[:, :12], plan_pert.emit_probs[:, :12], atol=1e-6)
        assert torch.equal(plan.emit_mask[:, :12], plan_pert.emit_mask[:, :12])

    def test_adaptive_model_forward_causality_and_gradients(self):
        cfg = _cfg(n_layers=4)
        inv_cfg = InvisibleConfig(
            inv_mode="pq",
            boundary_mode="adaptive",
            min_segment_size=2,
            max_segment_size=6,
            target_emit_rate=0.25,
            budget_loss_weight=0.05,
            codebook_entropy_weight=0.01,
            encoder_layers=1,
            encoder_heads=2,
            pq_heads=4,
            pq_codebook_size=16,
            n_inv_modules=1,
        )
        model = Name(cfg, inv_cfg)
        x = torch.randint(0, cfg.vocab_size, (2, 18))

        # Check end-to-end gradient flow into boundary controller, codebook, and NIP head.
        logits = model(x)
        assert logits.shape == (2, 18, cfg.vocab_size)
        lm_loss = logits.pow(2).mean()
        total_loss, losses = compute_training_loss(model, inv_cfg, lm_loss)
        assert "budget_loss" in losses
        assert "codebook_entropy_loss" in losses
        total_loss.backward()

        bc = model.inv_modules[0].boundary_controller
        assert bc is not None
        assert bc.gate_proj.weight.grad is not None
        assert bc.gate_proj.bias.grad is not None
        assert model.last_boundary_stats["boundary/mean_segment_len"] >= 2.0

        # Check strict causality in eval mode.
        model.eval()
        with torch.no_grad():
            out_orig = model(x)
            x_pert = x.clone()
            x_pert[:, -1] = (x_pert[:, -1] + 1) % cfg.vocab_size
            out_pert = model(x_pert)
        assert torch.allclose(out_orig[:, :-1], out_pert[:, :-1], atol=1e-5)

    def test_adaptive_attention_mass_helper(self):
        cfg = _cfg(n_layers=4)
        inv_cfg = InvisibleConfig(
            inv_mode="pq",
            boundary_mode="adaptive",
            min_segment_size=2,
            max_segment_size=5,
            encoder_layers=1,
            encoder_heads=2,
            pq_heads=4,
            pq_codebook_size=16,
        )
        model = Name(cfg, inv_cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (2, 16))
        metrics = compute_attn_invisible_mass(model, x)
        assert "attn/invisible_mass_mean" in metrics
        assert 0.0 <= metrics["attn/invisible_mass_mean"] <= 1.0


class TestSparseMemoryRouter:
    def test_router_topk_bound_empty_history_and_gradients(self):
        router = SparseMemoryRouter(d_model=64, top_k=2, router_dim=32)
        q = torch.randn(2, 6, 64, requires_grad=True)
        mem = torch.randn(2, 5, 64, requires_grad=True)
        # Query 0 has no causally reachable memory; queries 1..5 have 1..5 slots.
        causal = torch.zeros(1, 6, 5, dtype=torch.bool)
        for i in range(1, 6):
            causal[0, i, :i] = True

        routed, bias = router.route(q, mem, causal)
        assert routed.shape == (2, 6, 5)
        assert torch.isfinite(bias).all()
        assert not routed[:, 0, :].any()
        assert (routed.sum(dim=-1) <= 2).all()
        assert (routed & ~causal.expand(2, -1, -1)).sum().item() == 0

        bias.sum().backward()
        assert router.q_proj.weight.grad is not None
        assert router.k_proj.weight.grad is not None
        assert router.q_proj.weight.grad.abs().sum() > 0

    def test_dense_and_adaptive_with_retrieval_routing_are_causal(self):
        cfg = _cfg(n_layers=4)
        for boundary_mode in ("fixed", "adaptive"):
            inv_cfg = InvisibleConfig(
                segment_size=4,
                inv_mode="pq",
                boundary_mode=boundary_mode,
                retrieval_top_k=2,
                router_dim=32,
                encoder_layers=1,
                encoder_heads=2,
                pq_heads=4,
                pq_codebook_size=16,
            )
            model = Name(cfg, inv_cfg).eval()
            breakdown = count_params_breakdown(model)
            assert breakdown["invisible_module_params"] > 0

            x = torch.randint(0, cfg.vocab_size, (2, 20))
            with torch.no_grad():
                orig = model(x)
                x_pert = x.clone()
                x_pert[:, 15] = (x_pert[:, 15] + 1) % cfg.vocab_size
                pert = model(x_pert)
            assert torch.allclose(orig[:, :15], pert[:, :15], atol=1e-5)
            assert "router/L0/selected_memory_mean" in model.last_router_stats


class TestSparseHierBackend:
    def test_sparse_hier_arbitrary_length_and_causality(self):
        cfg = _cfg(n_layers=6)
        inv_cfg = InvisibleConfig(
            segment_size=4,
            inv_mode="pq",
            memory_backend="sparse_hier",
            retrieval_top_k=2,
            router_dim=32,
            n_inv_modules=2,
            encoder_layers=1,
            encoder_heads=2,
            pq_heads=4,
            pq_codebook_size=16,
        )
        model = Name(cfg, inv_cfg).eval()
        # Non-divisible length 26 exercises tail padding + slicing in sparse_hier.
        x = torch.randint(0, cfg.vocab_size, (2, 26))
        with torch.no_grad():
            orig = model(x)
            assert orig.shape == (2, 26, cfg.vocab_size)
            assert torch.isfinite(orig).all()

            # Perturbing last token in segment 1 (pos 7) must not affect pos 4..6.
            x_pert = x.clone()
            x_pert[:, 7] = (x_pert[:, 7] + 1) % cfg.vocab_size
            pert = model(x_pert)
            assert torch.allclose(orig[:, :7], pert[:, :7], atol=1e-5)

    def test_codebook_entropy_loss_for_pq(self):
        logits = torch.randn(12, 4, 16)
        loss = compute_codebook_entropy_loss({"logits": logits}, "pq")
        assert loss is not None
        assert loss.item() >= 0.0
        assert torch.isfinite(loss)
