import math
from dataclasses import dataclass


@dataclass
class ModelConfig:
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    n_kv_heads: int = 4
    mlp_ratio: int = 4
    context_length: int = 2048
    vocab_size: int = 49152  # SmolLM2 tokenizer
    tie_embeddings: bool = True
    norm_eps: float = 1e-6


@dataclass
class InvisibleConfig:
    segment_size: int = 4
    inv_vocab_size: int = 4096
    top_k: int = 4  # only used when inv_mode == "soft_topk"
    inv_mode: str = "pq"  # "pq" | "st_top1" | "soft_topk"
    memory_backend: str = "dense"  # "dense" | "sparse_hier"
    boundary_mode: str = "fixed"  # "fixed" | "adaptive"
    min_segment_size: int = 2
    max_segment_size: int = 8
    target_emit_rate: float = 0.25
    boundary_threshold: float = 0.5
    budget_loss_weight: float = 0.05
    retrieval_top_k: int | None = None
    router_dim: int = 128
    codebook_entropy_weight: float = 0.0
    encoder_layers: int = 1
    encoder_heads: int = 4
    pq_heads: int = 4  # product-quantized invisible code slots
    pq_codebook_size: int = 64  # codes per PQ slot
    nip_loss_weight: float = 0.1  # weight of next invisible prediction loss
    n_inv_modules: int = 1  # number of hierarchical compression levels
    encoder_layer_idx: int | None = None  # deprecated, use n_inv_modules
    encoder_layer_indices: list[int] | None = None  # computed in resolve()

    def resolve(self, model_cfg: ModelConfig) -> None:
        """Fill defaults that depend on ModelConfig and validate invariants."""
        if self.encoder_layer_indices is None:
            stride = model_cfg.n_layers // (self.n_inv_modules + 1)
            self.encoder_layer_indices = [stride * (i + 1) - 1 for i in range(self.n_inv_modules)]
        # Keep encoder_layer_idx for backward compat (first module's layer)
        if self.encoder_layer_idx is None:
            self.encoder_layer_idx = self.encoder_layer_indices[0]
        if self.inv_mode not in ("pq", "st_top1", "soft_topk"):
            raise ValueError(f"Unknown inv_mode: {self.inv_mode!r}")
        if self.memory_backend not in ("dense", "sparse_hier"):
            raise ValueError(f"Unknown memory_backend: {self.memory_backend!r}")
        if self.boundary_mode not in ("fixed", "adaptive"):
            raise ValueError(f"Unknown boundary_mode: {self.boundary_mode!r}")
        if self.inv_mode == "pq" and model_cfg.d_model % self.pq_heads != 0:
            raise ValueError("d_model must be divisible by pq_heads")
        if self.segment_size < 1:
            raise ValueError("segment_size must be >= 1")
        if self.min_segment_size < 1 or self.max_segment_size < self.min_segment_size:
            raise ValueError("Invalid adaptive segment size bounds")
        if not (0.0 < self.target_emit_rate <= 1.0):
            raise ValueError("target_emit_rate must be in (0, 1]")
        if self.retrieval_top_k is not None and self.retrieval_top_k < 1:
            raise ValueError("retrieval_top_k must be >= 1")
        if self.router_dim < 1:
            raise ValueError("router_dim must be >= 1")


@dataclass
class DataConfig:
    dataset_name: str = "allenai/olmo-mix-1124"
    subset: str = "wiki"
    tokenizer_name: str = "HuggingFaceTB/SmolLM2-135M"
    max_seq_len: int = 2048
    train_ratio: float = 0.9
    val_ratio: float = 0.05
    # test_ratio is implicit: 1 - train - val
    max_train_tokens: int | None = None  # None = load until streaming exhausted
    max_val_tokens: int | None = None
    use_streaming: bool = False


@dataclass
class TrainingConfig:
    batch_size: int = 32
    lr: float = 3e-4
    warmup_ratio: float = 0.05
    max_steps: int = 50000
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 500
    log_interval: int = 5
    save_interval: int = 5000
    seed: int = 42
    precision: str = "bf16"
    allow_tf32: bool = True

    @property
    def warmup_steps(self) -> int:
        return max(1, math.ceil(self.max_steps * self.warmup_ratio))


# ── preset factories ──────────────────────────────────────────────


def _steps_for_tokens(total_tokens: int, batch_size: int, seq_len: int = 2048) -> int:
    return (total_tokens + batch_size * seq_len - 1) // (batch_size * seq_len)


def smoke_config() -> tuple[ModelConfig, InvisibleConfig, TrainingConfig, DataConfig]:
    """~10M tokens, quick sanity check."""
    batch_size = 4
    total_tokens = 10_000_000
    return (
        ModelConfig(),
        InvisibleConfig(),
        TrainingConfig(
            max_steps=_steps_for_tokens(total_tokens, batch_size),
            eval_interval=500,
            save_interval=2000,
            batch_size=batch_size,
        ),
        DataConfig(max_train_tokens=total_tokens, max_val_tokens=1_000_000),
    )


def pilot_config() -> tuple[ModelConfig, InvisibleConfig, TrainingConfig, DataConfig]:
    """~100M tokens."""
    batch_size = 4
    total_tokens = 100_000_000
    return (
        ModelConfig(),
        InvisibleConfig(),
        TrainingConfig(
            max_steps=_steps_for_tokens(total_tokens, batch_size),
            eval_interval=2000,
            save_interval=10000,
            batch_size=batch_size,
        ),
        DataConfig(max_train_tokens=total_tokens, max_val_tokens=2_000_000),
    )


def main_config() -> tuple[ModelConfig, InvisibleConfig, TrainingConfig, DataConfig]:
    """~300M tokens."""
    batch_size = 4
    total_tokens = 300_000_000
    return (
        ModelConfig(),
        InvisibleConfig(),
        TrainingConfig(
            max_steps=_steps_for_tokens(total_tokens, batch_size),
            eval_interval=5000,
            save_interval=20000,
            batch_size=batch_size,
        ),
        DataConfig(max_train_tokens=total_tokens, max_val_tokens=5_000_000),
    )


def final_config() -> tuple[ModelConfig, InvisibleConfig, TrainingConfig, DataConfig]:
    """~900M tokens."""
    batch_size = 4
    total_tokens = 900_000_000
    return (
        ModelConfig(),
        InvisibleConfig(),
        TrainingConfig(
            max_steps=_steps_for_tokens(total_tokens, batch_size),
            eval_interval=10000,
            save_interval=50000,
            batch_size=batch_size,
        ),
        DataConfig(max_train_tokens=total_tokens, max_val_tokens=10_000_000),
    )
