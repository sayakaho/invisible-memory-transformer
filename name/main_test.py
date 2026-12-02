import torch

from name.config import (
    DataConfig,
    InvisibleConfig,
    ModelConfig,
    TrainingConfig,
    final_config,
    main_config,
    pilot_config,
    smoke_config,
)
from name.main import (
    autocast_dtype_for_device,
    compute_attn_invisible_mass,
    compute_inv_metrics,
    compute_training_loss,
)
from name.name import Name


def test_bf16_autocast_is_enabled_for_cuda_device():
    cfg = TrainingConfig(precision="bf16")

    assert autocast_dtype_for_device(torch.device("cuda"), cfg) is torch.bfloat16


def test_bf16_autocast_is_disabled_for_cpu_device():
    cfg = TrainingConfig(precision="bf16")

    assert autocast_dtype_for_device(torch.device("cpu"), cfg) is None


def test_smoke_config_trains_at_least_loaded_token_budget():
    _, _, train_cfg, data_cfg = smoke_config()

    assert train_cfg.max_steps * train_cfg.batch_size * data_cfg.max_seq_len >= data_cfg.max_train_tokens


def test_preset_name_configs_use_one_invisible_module():
    for factory in (smoke_config, pilot_config, main_config, final_config):
        _, inv_cfg, _, _ = factory()

        assert inv_cfg.n_inv_modules == 1
        assert inv_cfg.nip_loss_weight == 0.1


def test_inv_metrics_include_codebook_norm_breakdown():
    model_cfg = ModelConfig(
        d_model=2, n_layers=4, n_heads=2, n_kv_heads=1,
        mlp_ratio=2, context_length=16, vocab_size=32,
    )
    inv_cfg = InvisibleConfig(
        segment_size=4, inv_vocab_size=4, inv_mode="st_top1",
        encoder_layers=1, encoder_heads=1, n_inv_modules=1,
    )
    model = Name(model_cfg, inv_cfg)
    with torch.no_grad():
        model.inv_modules[0].inv_vocab.codebook.copy_(
            torch.tensor([[3.0, 4.0], [0.0, 2.0], [8.0, 6.0], [0.0, 1.0]])
        )
    model.inv_modules[0]._last_inv_aux = torch.tensor([0, 2, 2])

    metrics = compute_inv_metrics(model, DataConfig(max_seq_len=16))

    assert metrics["inv/L0/codebook_row_norm_mean"] == torch.tensor([5.0, 2.0, 10.0, 1.0]).mean().item()


def test_training_loss_includes_pq_nip_loss():
    model_cfg = ModelConfig(
        d_model=16, n_layers=6, n_heads=2, n_kv_heads=1,
        mlp_ratio=2, context_length=32, vocab_size=32,
    )
    inv_cfg = InvisibleConfig(
        segment_size=4, inv_vocab_size=8, inv_mode="pq",
        encoder_layers=1,
        encoder_heads=1, n_inv_modules=2, pq_heads=4, pq_codebook_size=8,
    )
    model = Name(model_cfg, inv_cfg)
    input_ids = torch.randint(0, model_cfg.vocab_size, (2, 32))
    model(input_ids)
    lm_loss = torch.tensor(5.0)

    loss, losses = compute_training_loss(model, inv_cfg, lm_loss)

    assert "nip_loss" in losses
    assert "nip_loss_L0" in losses
    assert "nip_loss_L1" in losses
    assert loss > lm_loss


def test_hier_interleave_attention_mass_uses_new_layout():
    model_cfg = ModelConfig(
        d_model=16, n_layers=6, n_heads=2, n_kv_heads=1,
        mlp_ratio=2, context_length=32, vocab_size=32,
    )
    inv_cfg = InvisibleConfig(
        segment_size=4, inv_vocab_size=8, inv_mode="st_top1",
        encoder_layers=1,
        encoder_heads=1, n_inv_modules=2,
    )
    model = Name(model_cfg, inv_cfg)
    input_ids = torch.randint(0, model_cfg.vocab_size, (2, 24))

    metrics = compute_attn_invisible_mass(model, input_ids)

    assert "attn/invisible_mass_mean" in metrics
    assert metrics["attn/invisible_mass_mean"] >= 0.0
