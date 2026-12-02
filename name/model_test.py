"""Tests for model shape, causality, and parameter counting."""

import torch
import pytest

from name.config import ModelConfig, InvisibleConfig
from name.baseline import Baseline
from name.name import (
    Name,
    InvisibleTokensModule,
    PQInvisibleVocab,
    SoftInvisibleVocab,
    STTop1InvisibleVocab,
)
from name.model import RMSNorm


# ── Small config for fast tests ───────────────────────────────────

def _small_cfg() -> ModelConfig:
    return ModelConfig(
        d_model=64, n_layers=4, n_heads=4, n_kv_heads=2,
        mlp_ratio=2, context_length=128, vocab_size=256,
    )


def _small_inv_cfg(inv_mode: str = "st_top1", n_inv_modules: int = 1) -> InvisibleConfig:
    return InvisibleConfig(
        segment_size=4, inv_vocab_size=32, top_k=4,
        inv_mode=inv_mode,
        encoder_layers=1, encoder_heads=2, n_inv_modules=n_inv_modules,
    )


def _multi_cfg() -> ModelConfig:
    """Config with enough layers for 2-level compression (6 layers, indices [1,3])."""
    return ModelConfig(
        d_model=64, n_layers=6, n_heads=4, n_kv_heads=2,
        mlp_ratio=2, context_length=128, vocab_size=256,
    )


# ── Shape tests ───────────────────────────────────────────────────


class TestShapes:
    def test_baseline_output_shape(self):
        cfg = _small_cfg()
        model = Baseline(cfg)
        x = torch.randint(0, cfg.vocab_size, (2, 16))
        logits = model(x)
        assert logits.shape == (2, 16, cfg.vocab_size)

    def test_st_top1_output_shape(self):
        """ST Top-1 model: correct output shape."""
        cfg = _small_cfg()
        model = Name(cfg, _small_inv_cfg())
        x = torch.randint(0, cfg.vocab_size, (2, 16))
        assert model(x).shape == (2, 16, cfg.vocab_size)

    def test_soft_topk_output_shape(self):
        cfg = _small_cfg()
        model = Name(cfg, _small_inv_cfg("soft_topk"))
        x = torch.randint(0, cfg.vocab_size, (2, 16))
        assert model(x).shape == (2, 16, cfg.vocab_size)

    def test_st_top1_vocab_discrete(self):
        """ST Top-1 produces discrete code indices and valid embeddings."""
        vocab = STTop1InvisibleVocab(64, 32)
        z = torch.randn(6, 64)
        emb, codes = vocab(z)
        assert emb.shape == (6, 64)
        assert codes.shape == (6,)
        assert codes.dtype == torch.long
        # Each code should be in [0, 32)
        assert (codes >= 0).all() and (codes < 32).all()
        # Embedding should match codebook lookup
        expected = vocab.codebook[codes]
        assert torch.allclose(emb, expected, atol=1e-5)

    def test_st_top1_vocab_gradient_flows(self):
        """ST Top-1: gradients flow through straight-through estimator."""
        vocab = STTop1InvisibleVocab(64, 32)
        z = torch.randn(4, 64, requires_grad=True)
        emb, codes = vocab(z)
        loss = emb.sum()
        loss.backward()
        # z should have gradients (straight-through)
        assert z.grad is not None
        assert z.grad.abs().sum() > 0
        # codebook should have gradients
        assert vocab.codebook.grad is not None
        assert vocab.codebook.grad.abs().sum() > 0

    def test_st_top1_vocab_selects_by_normalized_similarity(self):
        """ST Top-1 selects codes by direction, not codebook row norm."""
        vocab = STTop1InvisibleVocab(2, 2)
        with torch.no_grad():
            vocab.codebook.copy_(torch.tensor([[100.0, 0.0], [0.0, 1.0]]))

        z = torch.tensor([[1.0, 2.0]])
        emb, codes = vocab(z)

        assert codes.tolist() == [1]
        assert torch.allclose(emb, vocab.codebook[codes], atol=1e-5)

    def test_soft_inv_vocab_shape(self):
        vocab = SoftInvisibleVocab(64, 32, top_k=4)
        z = torch.randn(6, 64)
        emb, weights = vocab(z)
        assert emb.shape == (6, 64)
        assert weights.shape == (6, 32)
        # Weights should be sparse: only top-4 nonzero per row
        nonzero_per_row = (weights > 0).sum(dim=-1)
        assert (nonzero_per_row == 4).all()

    def test_rmsnorm_shape(self):
        norm = RMSNorm(64)
        x = torch.randn(2, 8, 64)
        assert norm(x).shape == (2, 8, 64)

    def test_pq_vocab_discrete_slots(self):
        vocab = PQInvisibleVocab(64, 4, 16)
        z = torch.randn(6, 64)
        emb, aux = vocab(z)

        assert emb.shape == (6, 64)
        assert aux["codes"].shape == (6, 4)
        assert aux["codes"].dtype == torch.long
        assert (aux["codes"] >= 0).all() and (aux["codes"] < 16).all()

    def test_pq_invisible_module_sums_segment_states_into_slots(self):
        cfg = _small_cfg()
        inv_cfg = _small_inv_cfg(inv_mode="pq")
        module = InvisibleTokensModule(cfg, inv_cfg)
        h = torch.randn(2, 16, cfg.d_model)

        inv = module(h)

        assert inv.shape == (2, 4, cfg.d_model)
        assert module.last_inv_aux["codes"].shape == (2 * 4, 4)

    def test_multi_level_output_shape(self):
        """2-level hierarchical compression: correct output shape."""
        cfg = _multi_cfg()  # 6 layers → indices [1, 3]
        inv_cfg = _small_inv_cfg(inv_mode="pq", n_inv_modules=2)
        model = Name(cfg, inv_cfg)
        x = torch.randint(0, cfg.vocab_size, (2, 16))
        assert model(x).shape == (2, 16, cfg.vocab_size)

    def test_hier_interleave_output_shape(self):
        cfg = _multi_cfg()
        inv_cfg = _small_inv_cfg(n_inv_modules=2)
        model = Name(cfg, inv_cfg)
        x = torch.randint(0, cfg.vocab_size, (2, 24))

        assert model(x).shape == (2, 24, cfg.vocab_size)

    def test_forward_does_not_use_sparse_visible_plan_by_default(self):
        cfg = _multi_cfg()
        inv_cfg = _small_inv_cfg(n_inv_modules=2)
        model = Name(cfg, inv_cfg)
        x = torch.randint(0, cfg.vocab_size, (2, 24))

        def fail_sparse_plan(*args, **kwargs):
            raise AssertionError("sparse visible plan should not run in default forward")

        model._get_sparse_visible_plan = fail_sparse_plan

        assert model(x).shape == (2, 24, cfg.vocab_size)

    def test_multi_level_aux_list(self):
        """2-level model returns aux list with one entry per level."""
        cfg = _multi_cfg()
        inv_cfg = _small_inv_cfg(inv_mode="pq", n_inv_modules=2)
        model = Name(cfg, inv_cfg)
        model.eval()
        x = torch.randint(0, cfg.vocab_size, (2, 16))
        model(x)
        aux = model.last_inv_aux
        assert len(aux) == 2
        # Level 0: 16/4 = 4 segments → 4 codes per batch item
        assert aux[0]["codes"].shape == (2 * 4, 4)
        # Level 1: 4/4 = 1 segment → 1 code per batch item
        assert aux[1]["codes"].shape == (2 * 1, 4)

    def test_multi_level_pq_codebook_shape(self):
        """Each level keeps product-quantized slot codebooks."""
        cfg = _multi_cfg()
        inv_cfg = _small_inv_cfg(inv_mode="pq", n_inv_modules=2)
        model = Name(cfg, inv_cfg)
        assert model.inv_modules[0].inv_vocab.codebook.shape == (4, 64, 16)
        assert model.inv_modules[1].inv_vocab.codebook.shape == (4, 64, 16)

    def test_invisible_module_accepts_non_contiguous_hierarchical_source(self):
        cfg = _multi_cfg()
        inv_cfg = _small_inv_cfg(inv_mode="pq", n_inv_modules=2)
        inv_cfg.resolve(cfg)
        module = InvisibleTokensModule(cfg, inv_cfg, level=1)
        combined = torch.randn(2, 640, cfg.d_model)
        h = combined[:, :512, :]

        assert not h.is_contiguous()
        assert module(h).shape == (2, 128, cfg.d_model)

    def test_vq_inv_mode_rejected(self):
        cfg = _small_cfg()
        inv_cfg = _small_inv_cfg(inv_mode="vq")

        with pytest.raises(ValueError):
            inv_cfg.resolve(cfg)

    def test_high_layer_mode_option_removed(self):
        with pytest.raises(TypeError):
            InvisibleConfig(high_layer_mode="interleave")

    def test_hier_interleave_mask_visible_uses_memory_frontier(self):
        cfg = _multi_cfg()
        inv_cfg = _small_inv_cfg(n_inv_modules=2)
        model = Name(cfg, inv_cfg)
        x = torch.zeros(1, 24, cfg.d_model)
        inv0 = torch.zeros(1, 6, cfg.d_model)
        inv1 = torch.zeros(1, 1, cfg.d_model)

        _, meta = model._build_hier_interleave_layout(x, [inv0, inv1])
        mask = model._build_hier_interleave_mask(meta, x.device, x.dtype)[0, 0]
        allowed = torch.isfinite(mask)

        labels = model._hier_interleave_labels(meta)
        q = labels.index("v21")
        got = [labels[i] for i in allowed[q].nonzero().flatten().tolist()]

        assert got == ["L1_0", "L0_4", "v20", "v21"]

    def test_sparse_visible_plan_uses_memory_frontier(self):
        cfg = _multi_cfg()
        inv_cfg = _small_inv_cfg(n_inv_modules=2)
        model = Name(cfg, inv_cfg)
        inv0 = torch.zeros(1, 6, cfg.d_model)
        inv1 = torch.zeros(1, 1, cfg.d_model)

        plan = model._build_sparse_visible_plan(24, [inv0, inv1])
        allowed = plan["inv_allowed"][5].nonzero().flatten().tolist()

        assert allowed == [4, 6]

    def test_sparse_visible_plan_is_cached_by_shape(self):
        cfg = _multi_cfg()
        inv_cfg = _small_inv_cfg(n_inv_modules=2)
        model = Name(cfg, inv_cfg)
        inv0 = torch.zeros(1, 6, cfg.d_model)
        inv1 = torch.zeros(1, 1, cfg.d_model)

        plan1 = model._get_sparse_visible_plan(24, [inv0, inv1])
        plan2 = model._get_sparse_visible_plan(24, [inv0.clone(), inv1.clone()])

        assert plan1 is plan2

    def test_hier_interleave_mask_higher_inv_uses_lower_inv_children(self):
        cfg = _multi_cfg()
        inv_cfg = _small_inv_cfg(n_inv_modules=2)
        model = Name(cfg, inv_cfg)
        x = torch.zeros(1, 24, cfg.d_model)
        inv0 = torch.zeros(1, 6, cfg.d_model)
        inv1 = torch.zeros(1, 1, cfg.d_model)

        _, meta = model._build_hier_interleave_layout(x, [inv0, inv1])
        mask = model._build_hier_interleave_mask(meta, x.device, x.dtype)[0, 0]
        allowed = torch.isfinite(mask)

        labels = model._hier_interleave_labels(meta)
        q = labels.index("L1_0")
        got = [labels[i] for i in allowed[q].nonzero().flatten().tolist()]

        assert got == ["L0_0", "L0_1", "L0_2", "L0_3", "L1_0"]

    def test_hier_interleave_positions_use_compressed_timeline(self):
        cfg = _multi_cfg()
        inv_cfg = _small_inv_cfg(n_inv_modules=2)
        model = Name(cfg, inv_cfg)
        x = torch.zeros(1, 26, cfg.d_model)
        inv0 = torch.zeros(1, 6, cfg.d_model)
        inv1 = torch.zeros(1, 1, cfg.d_model)

        _, meta = model._build_hier_interleave_layout(x, [inv0, inv1])
        positions = model._build_hier_interleave_positions(meta)
        labels = model._hier_interleave_labels(meta)
        selected = ["L1_0", "L0_4", "L0_5", "v24", "v25"]

        assert [positions[labels.index(label)].item() for label in selected] == [4, 6, 8, 9, 10]


# ── Causality tests ──────────────────────────────────────────────


class TestCausality:
    def test_baseline_causal(self):
        """Perturbing token t+1 should not affect logits at token t."""
        cfg = _small_cfg()
        model = Baseline(cfg)
        model.eval()

        x = torch.randint(0, cfg.vocab_size, (1, 16))
        logits_orig = model(x).detach()

        # Perturb token at position 10
        x_pert = x.clone()
        x_pert[0, 10] = (x_pert[0, 10] + 1) % cfg.vocab_size

        logits_pert = model(x_pert).detach()

        # Positions 0-9 should be unchanged
        assert torch.allclose(logits_orig[0, :10], logits_pert[0, :10], atol=1e-5)
        # Position 10+ may differ
        assert not torch.allclose(logits_orig[0, 10:], logits_pert[0, 10:], atol=1e-5)

    def test_name_causal_hier_interleave(self):
        """Hierarchical interleave mode: perturbing last segment should not affect earlier segments."""
        cfg = _small_cfg()
        model = Name(cfg, _small_inv_cfg())
        model.eval()

        x = torch.randint(0, cfg.vocab_size, (1, 16))
        logits_orig = model(x).detach()

        x_pert = x.clone()
        x_pert[0, -1] = (x_pert[0, -1] + 1) % cfg.vocab_size

        logits_pert = model(x_pert).detach()
        # Segments 0-2 (positions 0-11) should be unchanged
        assert torch.allclose(logits_orig[0, :12], logits_pert[0, :12], atol=1e-5)

    def test_hier_interleave_within_segment_causal(self):
        """Hierarchical interleave mode: within a segment, tokens must not see future tokens.

        Perturb position 7 (last in segment 1); position 4 (first in segment 1)
        should be unaffected since it cannot attend to future positions.
        """
        cfg = _small_cfg()
        model = Name(cfg, _small_inv_cfg())
        model.eval()

        x = torch.randint(0, cfg.vocab_size, (1, 16))
        logits_orig = model(x).detach()

        x_pert = x.clone()
        x_pert[0, 7] = (x_pert[0, 7] + 1) % cfg.vocab_size

        logits_pert = model(x_pert).detach()
        # Position 4 (first in segment 1) should not see position 7
        assert torch.allclose(logits_orig[0, 4], logits_pert[0, 4], atol=1e-5)
        # Position 6 should not see position 7
        assert torch.allclose(logits_orig[0, 6], logits_pert[0, 6], atol=1e-5)


# ── Parameter counting ───────────────────────────────────────────


class TestParams:
    def test_baseline_param_count(self):
        cfg = _small_cfg()
        model = Baseline(cfg)
        n = sum(p.numel() for p in model.parameters())
        assert n > 0

    def test_name_has_more_params_than_backbone(self):
        cfg = _small_cfg()
        inv_cfg = _small_inv_cfg()

        baseline = Baseline(cfg)
        name_model = Name(cfg, inv_cfg)

        from name.main import count_params, count_params_breakdown
        baseline_n = count_params(baseline)
        breakdown = count_params_breakdown(name_model)

        assert breakdown["total_params"] > baseline_n
        assert breakdown["backbone_params"] == baseline_n
        assert breakdown["invisible_module_params"] > 0

    def test_name_params_both_modes(self):
        """Both inv_mode should report identical backbone params."""
        cfg = _small_cfg()
        from name.main import count_params_breakdown

        m1 = Name(cfg, _small_inv_cfg("st_top1"))
        m2 = Name(cfg, _small_inv_cfg("soft_topk"))
        b1 = count_params_breakdown(m1)
        b2 = count_params_breakdown(m2)
        assert b1["backbone_params"] == b2["backbone_params"]

    def test_tied_embeddings(self):
        cfg = _small_cfg()
        cfg.tie_embeddings = True
        model = Baseline(cfg)
        assert model.lm_head.weight is model.token_embedding.weight
