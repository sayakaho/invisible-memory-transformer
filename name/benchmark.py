"""Long-context KV cache memory & decode latency benchmark suite.

Usage:
    uv run python -m name.benchmark --device cpu --seq-lens 256 1024 2048 --decode-steps 32
    uv run python -m name.benchmark --device cuda --dtype bf16 --seq-lens 512 2048 4096 8192 --decode-steps 64
"""

import argparse
from dataclasses import asdict, dataclass
import json
import time

import torch

from .baseline import Baseline
from .config import InvisibleConfig, ModelConfig
from .kv_cache import BaselineInferenceEngine, InvisibleInferenceEngine
from .name import Name


@dataclass
class BenchmarkRow:
    variant: str
    seq_len: int
    decode_steps: int
    prefill_ms: float
    decode_ms_per_tok: float
    decode_tok_per_sec: float
    high_kv_mb: float
    total_kv_mb: float
    evicted_tokens: int
    high_compression_ratio: float
    total_compression_ratio: float


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _run_variant(
    variant_name: str,
    engine: BaselineInferenceEngine | InvisibleInferenceEngine,
    prompt_ids: torch.Tensor,
    decode_steps: int,
    device: torch.device,
) -> BenchmarkRow:
    # Warmup once on a short prefix to remove first-call kernel compilation overhead.
    warm_ids = prompt_ids[:, : min(16, prompt_ids.size(1))]
    engine.prefill(warm_ids)
    engine.decode_step(prompt_ids[:, :1])
    _sync(device)

    t0 = time.perf_counter()
    if isinstance(engine, InvisibleInferenceEngine):
        logits = engine.prefill(prompt_ids, return_all_logits=False)
    else:
        logits = engine.prefill(prompt_ids)
    _sync(device)
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    next_tok = logits[:, -1:, :].argmax(dim=-1)
    t1 = time.perf_counter()
    for _ in range(decode_steps):
        step_logits = engine.decode_step(next_tok)
        next_tok = step_logits[:, -1:, :].argmax(dim=-1)
    _sync(device)
    decode_elapsed_s = max(time.perf_counter() - t1, 1e-9)

    stats = engine.kv_memory_stats()
    return BenchmarkRow(
        variant=variant_name,
        seq_len=stats.seq_len,
        decode_steps=decode_steps,
        prefill_ms=prefill_ms,
        decode_ms_per_tok=(decode_elapsed_s * 1000.0) / max(decode_steps, 1),
        decode_tok_per_sec=decode_steps / decode_elapsed_s,
        high_kv_mb=(stats.high_visible_kv_bytes + stats.high_invisible_kv_bytes) / (1024 ** 2),
        total_kv_mb=stats.total_kv_bytes / (1024 ** 2),
        evicted_tokens=stats.evicted_visible_tokens,
        high_compression_ratio=stats.high_layer_compression_ratio,
        total_compression_ratio=stats.total_compression_ratio,
    )


def build_benchmark_variants(
    model_cfg: ModelConfig,
    device: torch.device,
    dtype: torch.dtype,
    segment_size: int = 4,
    retrieval_top_k: int = 32,
    low_window: int = 256,
) -> list[tuple[str, BaselineInferenceEngine | InvisibleInferenceEngine]]:
    baseline = Baseline(model_cfg).to(device=device, dtype=dtype).eval()

    cfg_l1 = InvisibleConfig(
        segment_size=segment_size, inv_mode="pq", n_inv_modules=1
    )
    model_l1 = Name(model_cfg, cfg_l1).to(device=device, dtype=dtype).eval()

    cfg_l2 = InvisibleConfig(
        segment_size=segment_size, inv_mode="pq", n_inv_modules=2
    )
    model_l2 = Name(model_cfg, cfg_l2).to(device=device, dtype=dtype).eval()

    cfg_routed = InvisibleConfig(
        segment_size=segment_size,
        inv_mode="pq",
        n_inv_modules=1,
        retrieval_top_k=retrieval_top_k,
    )
    model_routed = Name(model_cfg, cfg_routed).to(device=device, dtype=dtype).eval()

    return [
        ("Baseline (Full KV)", BaselineInferenceEngine(baseline)),
        (f"Name-PQ-L1 (seg={segment_size})", InvisibleInferenceEngine(model_l1)),
        (
            f"Name-PQ-L1 + Win{low_window}",
            InvisibleInferenceEngine(model_l1, low_layer_window=low_window),
        ),
        (f"Name-PQ-L2 (Hier {segment_size}/{segment_size**2})", InvisibleInferenceEngine(model_l2)),
        (f"Name-PQ-L1 + TopK({retrieval_top_k})", InvisibleInferenceEngine(model_routed)),
    ]


def format_markdown_table(rows: list[BenchmarkRow]) -> str:
    header = (
        "| Variant | Final Len | Prefill (ms) | Decode (ms/tok) | Decode (tok/s) "
        "| High KV (MB) | Total KV (MB) | Evicted Toks | High KV Comp. | Total KV Comp. |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r.variant} | {r.seq_len} | {r.prefill_ms:.1f} | {r.decode_ms_per_tok:.2f} "
            f"| {r.decode_tok_per_sec:.1f} | {r.high_kv_mb:.3f} | {r.total_kv_mb:.3f} "
            f"| {r.evicted_tokens} | {r.high_compression_ratio:.2f}x | {r.total_compression_ratio:.2f}x |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark KV cache compression & decode latency")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="fp32")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[256, 1024, 2048])
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--segment-size", type=int, default=4)
    parser.add_argument("--retrieval-top-k", type=int, default=32)
    parser.add_argument("--low-window", type=int, default=256)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
    max_ctx = max(max(args.seq_lens) + args.decode_steps + 64, 2048)
    model_cfg = ModelConfig(context_length=max_ctx)

    variants = build_benchmark_variants(
        model_cfg,
        device=device,
        dtype=dtype,
        segment_size=args.segment_size,
        retrieval_top_k=args.retrieval_top_k,
        low_window=args.low_window,
    )

    torch.manual_seed(42)
    rows: list[BenchmarkRow] = []
    for seq_len in args.seq_lens:
        prompt = torch.randint(0, model_cfg.vocab_size, (args.batch_size, seq_len), device=device)
        for name, engine in variants:
            row = _run_variant(name, engine, prompt, args.decode_steps, device)
            rows.append(row)

    print(format_markdown_table(rows))
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in rows], f, indent=2)
        print(f"\nSaved benchmark report to {args.output_json}")


if __name__ == "__main__":
    main()
