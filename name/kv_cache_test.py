"""Tests for incremental KV cache inference, numerical equivalence, and KV eviction."""

import torch

from name.baseline import Baseline
from name.config import InvisibleConfig, ModelConfig
from name.kv_cache import BaselineInferenceEngine, InvisibleInferenceEngine
from name.name import Name


def _small_cfg(n_layers: int = 4) -> ModelConfig:
    return ModelConfig(
        d_model=64,
        n_layers=n_layers,
        n_heads=4,
        n_kv_heads=2,
        mlp_ratio=2,
        context_length=128,
        vocab_size=256,
    )


class TestInferenceEquivalence:
    def test_baseline_prefill_and_decode_matches_full_forward(self):
        torch.manual_seed(7)
        cfg = _small_cfg(n_layers=4)
        model = Baseline(cfg).eval()
        engine = BaselineInferenceEngine(model)

        x = torch.randint(0, cfg.vocab_size, (2, 18))
        with torch.no_grad():
            ref_logits = model(x)
            prefill_logits = engine.prefill(x[:, :10])
            step_logits = [prefill_logits]
            for t in range(10, 18):
                step_logits.append(engine.decode_step(x[:, t : t + 1]))
            inc_logits = torch.cat(step_logits, dim=1)

        assert torch.allclose(ref_logits, inc_logits, atol=1e-4, rtol=1e-4)

    def test_invisible_single_level_prefill_decode_matches_full_forward(self):
        """Crossing multiple segment boundaries during decode must match Name.forward exactly."""
        torch.manual_seed(11)
        cfg = _small_cfg(n_layers=4)
        inv_cfg = InvisibleConfig(
            segment_size=4,
            inv_mode="pq",
            encoder_layers=1,
            encoder_heads=2,
            pq_heads=4,
            pq_codebook_size=16,
            n_inv_modules=1,
        )
        model = Name(cfg, inv_cfg).eval()
        engine = InvisibleInferenceEngine(model)

        # Prompt length 10 (non-multiple of segment_size=4) + 11 decode steps = 21 tokens.
        x = torch.randint(0, cfg.vocab_size, (2, 21))
        with torch.no_grad():
            ref_logits = model(x)
            prefill_logits = engine.prefill(x[:, :10], return_all_logits=True)
            step_logits = [prefill_logits]
            for t in range(10, 21):
                step_logits.append(engine.decode_step(x[:, t : t + 1]))
            inc_logits = torch.cat(step_logits, dim=1)

        assert torch.allclose(ref_logits, inc_logits, atol=1e-4, rtol=1e-4)

    def test_invisible_multi_level_decode_matches_full_forward(self):
        """2-level hierarchical streaming compression (seg=4, L1=16) matches Name.forward."""
        torch.manual_seed(19)
        cfg = _small_cfg(n_layers=6)
        inv_cfg = InvisibleConfig(
            segment_size=4,
            inv_mode="pq",
            encoder_layers=1,
            encoder_heads=2,
            pq_heads=4,
            pq_codebook_size=16,
            n_inv_modules=2,
        )
        model = Name(cfg, inv_cfg).eval()
        engine = InvisibleInferenceEngine(model)

        # 35 tokens spans two complete L1 segments (16 * 2 = 32) plus tail.
        x = torch.randint(0, cfg.vocab_size, (1, 35))
        with torch.no_grad():
            ref_logits = model(x)
            prefill_logits = engine.prefill(x[:, :18], return_all_logits=True)
            step_logits = [prefill_logits]
            for t in range(18, 35):
                step_logits.append(engine.decode_step(x[:, t : t + 1]))
            inc_logits = torch.cat(step_logits, dim=1)

        assert torch.allclose(ref_logits, inc_logits, atol=1e-4, rtol=1e-4)


class TestKVEvictionAndRouting:
    def test_kv_eviction_bounds_high_layer_memory(self):
        cfg = _small_cfg(n_layers=4)
        inv_cfg = InvisibleConfig(
            segment_size=4,
            inv_mode="pq",
            encoder_layers=1,
            encoder_heads=2,
            pq_heads=4,
            pq_codebook_size=16,
            n_inv_modules=1,
        )
        model = Name(cfg, inv_cfg).eval()
        engine = InvisibleInferenceEngine(model)

        prompt = torch.randint(0, cfg.vocab_size, (1, 48))
        engine.prefill(prompt, return_all_logits=False)
        for _ in range(16):
            engine.decode_step(torch.randint(0, cfg.vocab_size, (1, 1)))

        stats = engine.kv_memory_stats()
        assert stats.seq_len == 64
        # At exact multiple of segment_size=4, active visible KV buffer has just been evicted.
        assert stats.high_visible_kv_tokens == 0
        assert stats.high_invisible_kv_tokens == 16
        assert stats.evicted_visible_tokens == 64
        assert stats.high_layer_compression_ratio >= 3.9

    def test_sliding_window_plus_eviction_compresses_total_kv(self):
        cfg = _small_cfg(n_layers=4)
        inv_cfg = InvisibleConfig(
            segment_size=4,
            inv_mode="pq",
            encoder_layers=1,
            encoder_heads=2,
            pq_heads=4,
            pq_codebook_size=16,
        )
        model = Name(cfg, inv_cfg).eval()
        engine = InvisibleInferenceEngine(model, low_layer_window=16)

        x = torch.randint(0, cfg.vocab_size, (1, 64))
        engine.prefill(x, return_all_logits=False)
        stats = engine.kv_memory_stats()

        assert stats.low_layer_kv_tokens == 16
        assert stats.total_compression_ratio >= 3.5

    def test_adaptive_boundary_and_topk_router_streaming_generate(self):
        cfg = _small_cfg(n_layers=4)
        inv_cfg = InvisibleConfig(
            segment_size=4,
            inv_mode="pq",
            boundary_mode="adaptive",
            min_segment_size=2,
            max_segment_size=5,
            retrieval_top_k=3,
            router_dim=32,
            encoder_layers=1,
            encoder_heads=2,
            pq_heads=4,
            pq_codebook_size=16,
        )
        model = Name(cfg, inv_cfg).eval()
        engine = InvisibleInferenceEngine(model)

        prompt = torch.randint(0, cfg.vocab_size, (1, 20))
        out = engine.generate(prompt, max_new_tokens=10)
        stats = engine.kv_memory_stats()

        assert out.shape == (1, 30)
        assert stats.seq_len == 29  # prefill 20 + 9 decode steps produce 10 new tokens
        assert stats.high_invisible_kv_tokens >= 4
        assert stats.evicted_visible_tokens > 0
