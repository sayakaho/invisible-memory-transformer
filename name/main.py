"""Training entry point for baseline and invisible-token models."""

import argparse
from contextlib import nullcontext
import json
import math
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from .baseline import Baseline
from .config import (
    DataConfig,
    InvisibleConfig,
    ModelConfig,
    TrainingConfig,
    final_config,
    main_config,
    pilot_config,
    smoke_config,
)
from .data import load_data
from .name import Name, _build_causal_mask


# ── Parameter counting ───────────────────────────────────────────


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_params_breakdown(model: Name) -> dict[str, int]:
    """Report parameter breakdown for invisible model."""
    inv_modules = {"inv_modules", "nip_heads", "memory_routers"}
    backbone_params = 0
    invisible_params = 0
    for name, p in model.named_parameters():
        module_root = name.split(".")[0]
        if module_root in inv_modules:
            invisible_params += p.numel()
        else:
            backbone_params += p.numel()
    return {
        "backbone_params": backbone_params,
        "invisible_module_params": invisible_params,
        "total_params": backbone_params + invisible_params,
    }


# ── Learning rate schedule ───────────────────────────────────────


def get_lr(step: int, cfg: TrainingConfig) -> float:
    """Cosine decay with linear warmup."""
    if step < cfg.warmup_steps:
        return cfg.lr * step / cfg.warmup_steps
    decay_ratio = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return cfg.lr * max(coeff, 0.1)  # floor at 10% of peak lr


# ── Precision setup ──────────────────────────────────────────────


def autocast_dtype_for_device(device: torch.device, cfg: TrainingConfig) -> torch.dtype | None:
    if cfg.precision == "fp32":
        return None
    if cfg.precision == "bf16" and device.type == "cuda":
        return torch.bfloat16
    if cfg.precision == "bf16" and device.type == "cpu":
        return None
    raise ValueError(f"Unsupported precision: {cfg.precision}")


def autocast_context(device: torch.device, dtype: torch.dtype | None):
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def configure_cuda_for_training(device: torch.device, cfg: TrainingConfig) -> None:
    if device.type != "cuda":
        return
    if cfg.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def synchronize_for_timing(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# ── Invisible module metrics ────────────────────────────────────


def _compute_usage_from_aux(aux, inv_mode: str, inv_vocab_size: int) -> torch.Tensor:
    """Compute code usage distribution from a single level's aux output."""
    if inv_mode == "pq":
        codes = aux["codes"]
        offsets = torch.arange(codes.size(1), device=codes.device).unsqueeze(0) * inv_vocab_size
        codes = (codes + offsets).reshape(-1)
        inv_vocab_size = inv_vocab_size * aux["codes"].size(1)
    elif inv_mode == "st_top1":
        codes = aux
    else:
        usage = aux.sum(dim=0)
        return usage / usage.sum().clamp(min=1e-8)
    usage = torch.zeros(inv_vocab_size, device=codes.device)
    usage.scatter_add_(0, codes, torch.ones_like(codes, dtype=usage.dtype))
    return usage / usage.sum().clamp(min=1e-8)


def compute_inv_metrics(
    model: Name, data_cfg: DataConfig
) -> dict[str, float]:
    """Compute invisible module metrics from last forward pass (all levels)."""
    aux_list = model.last_inv_aux
    seg_size = model.inv_cfg.segment_size
    seq_len = data_cfg.max_seq_len
    metrics = {}

    for level, aux in enumerate(aux_list):
        if aux is None:
            continue
        prefix = f"inv/L{level}"
        n_seg = seq_len // (seg_size ** (level + 1))
        codebook = model.inv_modules[level].inv_vocab.codebook.data
        if model.inv_cfg.inv_mode == "pq":
            level_vocab_size = model.inv_modules[level].inv_vocab.codebook_size
            codebook = codebook.reshape(-1, codebook.size(-1))
        else:
            level_vocab_size = model.inv_modules[level].inv_vocab_size
        codebook_row_norm = codebook.norm(dim=-1)
        usage = _compute_usage_from_aux(aux, model.inv_cfg.inv_mode, level_vocab_size)

        log_usage = torch.log(usage + 1e-10)
        code_entropy = -(usage * log_usage).sum().item()

        active_mask = usage > 0
        metrics.update({
            f"{prefix}/n_segments": float(n_seg),
            f"{prefix}/code_entropy": code_entropy,
            f"{prefix}/code_perplexity": math.exp(code_entropy),
            f"{prefix}/dead_code_ratio": 1.0 - active_mask.float().mean().item(),
            f"{prefix}/top1_code_frequency": usage.max().item(),
            f"{prefix}/codebook_row_norm_mean": codebook_row_norm.mean().item(),
            f"{prefix}/codebook_row_norm_std": codebook_row_norm.std().item(),
        })

    return metrics


def compute_training_loss(
    model: nn.Module,
    inv_cfg: InvisibleConfig,
    lm_loss: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    losses = {"lm_loss": lm_loss}
    loss = lm_loss
    if isinstance(model, Name):
        if inv_cfg.inv_mode == "pq" and model.last_nip_losses:
            total_nip = torch.tensor(0.0, device=lm_loss.device)
            for level, nip in enumerate(model.last_nip_losses):
                losses[f"nip_loss_L{level}"] = nip
                total_nip = total_nip + nip
            losses["nip_loss"] = total_nip
            loss = loss + inv_cfg.nip_loss_weight * total_nip
        if inv_cfg.boundary_mode == "adaptive" and model.last_budget_losses:
            total_budget = sum(model.last_budget_losses)
            losses["budget_loss"] = total_budget
            loss = loss + inv_cfg.budget_loss_weight * total_budget
        if inv_cfg.codebook_entropy_weight > 0.0 and model.last_entropy_losses:
            total_ent = sum(model.last_entropy_losses)
            losses["codebook_entropy_loss"] = total_ent
            loss = loss + inv_cfg.codebook_entropy_weight * total_ent
    return loss, losses


# ── Attention mass computation ──────────────────────────────────


@torch.no_grad()
def compute_attn_invisible_mass(
    model: Name, input_ids: torch.Tensor
) -> dict[str, float]:
    """Compute mean attention mass on invisible tokens for high layers.

    Runs a full forward pass and collects attention weights on invisible
    positions. Supports hierarchical interleave mode.
    This is expensive — call only during eval with small batches.
    """
    B, S = input_ids.shape
    x = model.token_embedding(input_ids)
    cos, sin = model.rope(S)
    indices = model.inv_cfg.encoder_layer_indices

    # Phase 0: full causal layers
    full_mask = _build_causal_mask(S, x.device, x.dtype)
    for i in range(indices[0] + 1):
        x = model.layers[i](x, cos, sin, full_mask)

    mass_per_layer = {}
    compress_source = x

    for level in range(len(indices)):
        inv_emb = model.inv_modules[level](compress_source)
        if inv_emb is None:
            break

        n_seg = inv_emb.size(1)
        start = indices[level] + 1
        end = indices[level + 1] + 1 if level + 1 < len(indices) else model.cfg.n_layers
        combined = torch.cat([inv_emb, x], dim=1)

        plan = model.inv_modules[level].last_boundary_plan
        if plan is not None:
            high_mask, positions, vis_to_inv = model._build_adaptive_memory_mask_and_positions(
                plan, S, x.device, x.dtype
            )
            if model.memory_routers:
                high_mask = model._apply_dense_routing(level, x, inv_emb, high_mask, vis_to_inv)
        else:
            effective_seg = model.inv_cfg.segment_size ** (level + 1)
            high_mask = model._build_dense_memory_mask(S, n_seg, effective_seg, x.device, x.dtype)
            if model.memory_routers:
                vis_to_inv = torch.isfinite(high_mask[:, 0, n_seg:, :n_seg])
                high_mask = model._apply_dense_routing(level, x, inv_emb, high_mask, vis_to_inv)
            positions = model._build_dense_memory_positions(S, n_seg, effective_seg, x.device)

        max_pos = int(positions.max().item()) + 1
        cos_h, sin_h = model.rope(max(model.cfg.context_length, max_pos))
        inv_idx = torch.arange(n_seg, device=x.device)

        for i in range(start, end):
            layer = model.layers[i]
            h_normed = layer.attn_norm(combined)
            attn_out, weights = layer.attn(
                h_normed, cos_h, sin_h, high_mask, positions=positions, return_weights=True
            )
            combined = combined + attn_out
            combined = combined + layer.ffn(layer.ffn_norm(combined))

            inv_mass = weights[:, :, n_seg:, inv_idx].sum(dim=-1).mean().item()
            mass_per_layer[f"attn/invisible_mass_layer_{i}"] = inv_mass

        compress_source = combined[:, :n_seg, :]
        x = combined[:, n_seg:, :]

    mean_mass = sum(mass_per_layer.values()) / max(len(mass_per_layer), 1)
    mass_per_layer["attn/invisible_mass_mean"] = mean_mass
    return mass_per_layer


# ── Evaluation ───────────────────────────────────────────────────


@torch.no_grad()
def evaluate(
    model: nn.Module, val_loader: DataLoader, device: torch.device,
    max_batches: int = 50, intervention: str | None = None,
    amp_dtype: torch.dtype | None = None,
) -> float:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    is_name = isinstance(model, Name)
    for input_ids, targets in val_loader:
        if n_batches >= max_batches:
            break
        input_ids = input_ids.to(device)
        targets = targets.to(device)
        with autocast_context(device, amp_dtype):
            if is_name and intervention is not None:
                logits = model(input_ids, intervention=intervention)
            else:
                logits = model(input_ids)
            loss = nn.functional.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))
        total_loss += loss.item()
        n_batches += 1
    model.train()
    return total_loss / max(n_batches, 1)


# ── Experiment metadata ─────────────────────────────────────────


def build_hparams(
    model_type: str,
    model_cfg: ModelConfig,
    inv_cfg: InvisibleConfig,
    train_cfg: TrainingConfig,
    data_cfg: DataConfig,
) -> dict[str, object]:
    hparams = {
        "model_type": model_type,
        "tokenizer_name": data_cfg.tokenizer_name,
        "dataset_name": f"{data_cfg.dataset_name}/{data_cfg.subset}",
        "data_split_rule": "document_hash",
        "vocab_size": model_cfg.vocab_size,
        "context_length": model_cfg.context_length,
        "d_model": model_cfg.d_model,
        "n_layers": model_cfg.n_layers,
        "n_heads": model_cfg.n_heads,
        "n_kv_heads": model_cfg.n_kv_heads,
        "mlp_ratio": model_cfg.mlp_ratio,
        "norm": "RMSNorm",
        "block_type": "pre_norm",
        "precision": train_cfg.precision,
        "allow_tf32": train_cfg.allow_tf32,
        "train_tokens_target": data_cfg.max_train_tokens or -1,
        "seed": train_cfg.seed,
    }
    if model_type == "name":
        hparams.update({
            "segment_size": inv_cfg.segment_size,
            "n_inv_modules": inv_cfg.n_inv_modules,
            "encoder_layer_indices": str(inv_cfg.encoder_layer_indices),
            "inv_vocab_size": inv_cfg.inv_vocab_size,
            "inv_mode": inv_cfg.inv_mode,
            "memory_backend": inv_cfg.memory_backend,
            "boundary_mode": inv_cfg.boundary_mode,
            "min_segment_size": inv_cfg.min_segment_size,
            "max_segment_size": inv_cfg.max_segment_size,
            "target_emit_rate": inv_cfg.target_emit_rate,
            "budget_loss_weight": inv_cfg.budget_loss_weight,
            "retrieval_top_k": inv_cfg.retrieval_top_k if inv_cfg.retrieval_top_k is not None else -1,
            "router_dim": inv_cfg.router_dim,
            "codebook_entropy_weight": inv_cfg.codebook_entropy_weight,
            "pq_heads": inv_cfg.pq_heads,
            "pq_codebook_size": inv_cfg.pq_codebook_size,
            "nip_loss_weight": inv_cfg.nip_loss_weight,
            "segment_encoder": "CausalSegmentSummarizer",
            "attention_integration": (
                "SparseHierarchicalAttention"
                if inv_cfg.memory_backend == "sparse_hier"
                else "ConcatenatedAttention"
            ),
        })
    return hparams


# ── Training ─────────────────────────────────────────────────────


def train(
    model_type: str,
    scale: str,
    device: str = "cuda",
    seed: int = 42,
    checkpoint_dir: str = "checkpoints",
    log_dir: str = "runs",
    inv_overrides: dict[str, object] | None = None,
) -> None:
    # Select config
    factory = {
        "smoke": smoke_config, "pilot": pilot_config,
        "main": main_config, "final": final_config,
    }[scale]
    model_cfg, inv_cfg, train_cfg, data_cfg = factory()
    train_cfg.seed = seed
    if inv_overrides:
        for k, v in inv_overrides.items():
            if v is not None:
                setattr(inv_cfg, k, v)

    torch.manual_seed(train_cfg.seed)
    dev = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    configure_cuda_for_training(dev, train_cfg)
    amp_dtype = autocast_dtype_for_device(dev, train_cfg)
    precision_name = "fp32" if amp_dtype is None else str(amp_dtype).replace("torch.", "")
    print(f"Device: {dev} | precision: {precision_name} | tf32: {train_cfg.allow_tf32 and dev.type == 'cuda'}")

    # Build model
    is_name = model_type == "name"
    if not is_name:
        model = Baseline(model_cfg).to(dev)
        print(f"Baseline total params: {count_params(model):,}")
    else:
        model = Name(model_cfg, inv_cfg).to(dev)
        breakdown = count_params_breakdown(model)
        print(f"Invisible model backbone params: {breakdown['backbone_params']:,}")
        print(f"Invisible module params:         {breakdown['invisible_module_params']:,}")
        print(f"Invisible model total params:    {breakdown['total_params']:,}")

    # Data
    print("Loading training data...")
    train_dataset, tokenizer = load_data(data_cfg, split="train")
    print(f"Training samples: {len(train_dataset)}")

    print("Loading validation data...")
    val_dataset, _ = load_data(data_cfg, split="val")
    print(f"Validation samples: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset, batch_size=train_cfg.batch_size, shuffle=True, drop_last=True, num_workers=2
    )
    val_loader = DataLoader(
        val_dataset, batch_size=train_cfg.batch_size, shuffle=False, drop_last=True, num_workers=2
    )

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay, betas=(0.9, 0.95)
    )

    # ── TensorBoard & logging setup ──
    run_id = f"{model_type}_{scale}_s{seed}_{int(time.time())}"
    tb_dir = os.path.join(log_dir, run_id)
    writer = SummaryWriter(tb_dir)

    hparams = build_hparams(model_type, model_cfg, inv_cfg, train_cfg, data_cfg)
    # Save config as JSON
    os.makedirs(tb_dir, exist_ok=True)
    with open(os.path.join(tb_dir, "config.json"), "w") as f:
        json.dump(hparams, f, indent=2)
    # Write hparams to TensorBoard
    writer.add_text("hparams", json.dumps(hparams, indent=2), 0)

    # Structured eval log
    metrics_path = os.path.join(tb_dir, "metrics.jsonl")

    # Training loop
    os.makedirs(checkpoint_dir, exist_ok=True)
    model.train()
    step = 0
    tokens_seen = 0
    train_iter = iter(train_loader)
    synchronize_for_timing(dev)
    step_t0 = time.perf_counter()

    progress = tqdm(total=train_cfg.max_steps, desc=f"{model_type}/{scale}", dynamic_ncols=True)
    while step < train_cfg.max_steps:
        # Get batch
        try:
            input_ids, targets = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            input_ids, targets = next(train_iter)

        input_ids = input_ids.to(dev)
        targets = targets.to(dev)

        # LR schedule
        lr = get_lr(step, train_cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # Forward
        with autocast_context(dev, amp_dtype):
            logits = model(input_ids)
            lm_loss = nn.functional.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))
            loss, losses = compute_training_loss(model, inv_cfg, lm_loss)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip).item()
        optimizer.step()

        # Token counting
        batch_tokens = input_ids.numel()
        tokens_seen += batch_tokens
        synchronize_for_timing(dev)
        step_time = time.perf_counter() - step_t0

        # ── Logging ──
        if step % train_cfg.log_interval == 0:
            ppl = math.exp(min(lm_loss.item(), 20))
            tokens_per_sec = batch_tokens / max(step_time, 1e-6)

            progress.set_postfix({
                "loss": f"{loss.item():.4f}",
                "ppl": f"{ppl:.2f}",
                "lr": f"{lr:.2e}",
                "tok/s": f"{tokens_per_sec:.0f}",
                "tokens": f"{tokens_seen:,}",
            })

            # TensorBoard — basic training metrics
            writer.add_scalar("train/loss", loss.item(), step)
            writer.add_scalar("train/lm_loss", lm_loss.item(), step)
            writer.add_scalar("train/ppl", ppl, step)
            writer.add_scalar("train/lr", lr, step)
            writer.add_scalar("train/grad_norm", grad_norm, step)
            writer.add_scalar("train/tokens_seen", tokens_seen, step)
            writer.add_scalar("train/tokens_per_sec", tokens_per_sec, step)
            writer.add_scalar("train/step_time_sec", step_time, step)

            # Efficiency metrics
            if torch.cuda.is_available():
                max_mem = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)  # MB
                writer.add_scalar("efficiency/max_memory_allocated", max_mem, step)
            writer.add_scalar("efficiency/tokens_per_sec", tokens_per_sec, step)
            writer.add_scalar("efficiency/step_time_sec", step_time, step)

            # Invisible module metrics
            if is_name:
                for key, val in losses.items():
                    if key != "lm_loss":
                        writer.add_scalar(f"train/{key}", val.item(), step)
                inv_metrics = compute_inv_metrics(model, data_cfg)
                for tag, val in inv_metrics.items():
                    writer.add_scalar(tag, val, step)
                for tag, val in model.last_boundary_stats.items():
                    writer.add_scalar(tag, val, step)
                for tag, val in model.last_router_stats.items():
                    writer.add_scalar(tag, val, step)

        # ── Evaluation ──
        if step > 0 and step % train_cfg.eval_interval == 0:
            val_loss = evaluate(model, val_loader, dev, amp_dtype=amp_dtype)
            val_ppl = math.exp(min(val_loss, 20))
            progress.write(f"val step {step} | loss {val_loss:.4f} | ppl {val_ppl:.2f}")

            writer.add_scalar("eval/wiki_loss", val_loss, step)
            writer.add_scalar("eval/wiki_ppl", val_ppl, step)

            eval_record = {
                "run_id": run_id,
                "model_type": model_type,
                "seed": seed,
                "step": step,
                "tokens_seen": tokens_seen,
                "eval/wiki_loss": val_loss,
                "eval/wiki_ppl": val_ppl,
            }

            # Intervention evaluation (invisible model only)
            if is_name:
                interventions = {
                    "zero": "zero_invisible",
                    "shuffle_sample": "shuffle_invisible_sample",
                    "shuffle_time": "shuffle_invisible_time",
                }
                for intv_key, intv_name in interventions.items():
                    intv_loss = evaluate(model, val_loader, dev, intervention=intv_key, amp_dtype=amp_dtype)
                    delta = intv_loss - val_loss
                    tag_loss = f"eval/{intv_name}_loss"
                    # Canonical tag names from 实验数据记录.md
                    delta_tags = {
                        "zero": "intervention/zero_delta",
                        "shuffle_sample": "intervention/shuffle_sample_delta",
                        "shuffle_time": "intervention/shuffle_time_delta",
                    }

                    writer.add_scalar(tag_loss, intv_loss, step)
                    writer.add_scalar(delta_tags[intv_key], delta, step)
                    eval_record[tag_loss] = intv_loss
                    eval_record[delta_tags[intv_key]] = delta
                    progress.write(f"{intv_name} step {step} | loss {intv_loss:.4f} | delta {delta:+.4f}")

                # Attention mass (small batch)
                sample_batch = next(iter(val_loader))[0][:4].to(dev)
                attn_metrics = compute_attn_invisible_mass(model, sample_batch)
                for tag, val in attn_metrics.items():
                    writer.add_scalar(tag, val, step)
                    eval_record[tag] = val

            # Write structured eval record
            with open(metrics_path, "a") as f:
                f.write(json.dumps(eval_record) + "\n")

        # Checkpoint
        if step > 0 and step % train_cfg.save_interval == 0:
            path = os.path.join(checkpoint_dir, f"{model_type}_{scale}_step{step}.pt")
            torch.save({"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)
            progress.write(f"saved checkpoint: {path}")

        step += 1
        progress.update(1)
        synchronize_for_timing(dev)
        step_t0 = time.perf_counter()

    progress.close()

    # Final eval
    val_loss = evaluate(model, val_loader, dev, amp_dtype=amp_dtype)
    val_ppl = math.exp(min(val_loss, 20))
    print(f"\nFinal val loss {val_loss:.4f} | val ppl {val_ppl:.2f}")
    writer.add_scalar("eval/wiki_loss", val_loss, step)
    writer.add_scalar("eval/wiki_ppl", val_ppl, step)

    # Save final
    path = os.path.join(checkpoint_dir, f"{model_type}_{scale}_final.pt")
    torch.save({"step": step, "model": model.state_dict()}, path)
    print(f"Saved final checkpoint: {path}")

    writer.close()


# ── CLI ──────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline or invisible-token model")
    parser.add_argument("--model", choices=["baseline", "name"], default="baseline")
    parser.add_argument("--scale", choices=["smoke", "pilot", "main", "final"], default="smoke")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--log-dir", default="runs")
    # Ablation flags for invisible-token architecture
    parser.add_argument("--inv-mode", choices=["pq", "st_top1", "soft_topk"], default=None)
    parser.add_argument("--memory-backend", choices=["dense", "sparse_hier"], default=None)
    parser.add_argument("--boundary-mode", choices=["fixed", "adaptive"], default=None)
    parser.add_argument("--n-inv-modules", type=int, default=None)
    parser.add_argument("--segment-size", type=int, default=None)
    parser.add_argument("--retrieval-top-k", type=int, default=None)
    parser.add_argument("--nip-loss-weight", type=float, default=None)
    parser.add_argument("--budget-loss-weight", type=float, default=None)
    parser.add_argument("--codebook-entropy-weight", type=float, default=None)
    args = parser.parse_args()
    inv_overrides = {
        "inv_mode": args.inv_mode,
        "memory_backend": args.memory_backend,
        "boundary_mode": args.boundary_mode,
        "n_inv_modules": args.n_inv_modules,
        "segment_size": args.segment_size,
        "retrieval_top_k": args.retrieval_top_k,
        "nip_loss_weight": args.nip_loss_weight,
        "budget_loss_weight": args.budget_loss_weight,
        "codebook_entropy_weight": args.codebook_entropy_weight,
    }
    train(
        args.model,
        args.scale,
        args.device,
        args.seed,
        args.checkpoint_dir,
        args.log_dir,
        inv_overrides=inv_overrides,
    )


if __name__ == "__main__":
    main()
