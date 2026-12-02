"""Analyze training runs under runs/ and diagnose memory bypass / causal intervention sensitivity.

Usage:
    uv run python -m name.analyze_runs --runs-dir runs
"""

import argparse
from dataclasses import dataclass
import glob
import json
import os


@dataclass
class RunSummary:
    group: str
    run_id: str
    model_type: str
    inv_mode: str
    n_inv_modules: int
    tokens_seen: int
    val_loss: float
    val_ppl: float
    zero_delta: float | None
    shuffle_sample_delta: float | None
    shuffle_time_delta: float | None
    inv_attn_mass: float | None
    diagnosis: str


def diagnose_memory_utilization(
    model_type: str,
    inv_attn_mass: float | None,
    zero_delta: float | None,
    shuffle_sample_delta: float | None,
) -> str:
    """Detect attention-sink / memory-bypass behavior vs genuine causal information usage."""
    if model_type != "name":
        return "Reference Baseline"
    if inv_attn_mass is None or zero_delta is None or shuffle_sample_delta is None:
        return "Incomplete Intervention Telemetry"
    if inv_attn_mass >= 0.4 and abs(shuffle_sample_delta) < 0.0005:
        return "Attention-Sink / Content-Bypass (high mass, near-zero content sensitivity)"
    if shuffle_sample_delta >= 0.005 and zero_delta >= 0.015:
        return "Active Causal Utilization (content-sensitive memory)"
    if zero_delta >= 0.01:
        return "Emerging Utilization (positive zero-ablation, weak content specificity)"
    return "Under-Utilized Memory Route"


def load_run_summaries(runs_dir: str) -> list[RunSummary]:
    pattern = os.path.join(runs_dir, "*", "*", "metrics.jsonl")
    summaries: list[RunSummary] = []
    for metrics_path in sorted(glob.glob(pattern)):
        run_dir = os.path.dirname(metrics_path)
        group = os.path.basename(os.path.dirname(run_dir))
        run_id = os.path.basename(run_dir)

        with open(metrics_path, encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        if not lines:
            continue
        last = json.loads(lines[-1])

        cfg_path = os.path.join(run_dir, "config.json")
        cfg = json.load(open(cfg_path, encoding="utf-8")) if os.path.exists(cfg_path) else {}

        model_type = str(cfg.get("model_type", last.get("model_type", "unknown")))
        inv_mode = str(cfg.get("inv_mode", "-")) if model_type == "name" else "-"
        n_inv = int(cfg.get("n_inv_modules", 1)) if model_type == "name" else 0
        zero_d = last.get("intervention/zero_delta")
        shuf_s = last.get("intervention/shuffle_sample_delta")
        shuf_t = last.get("intervention/shuffle_time_delta")
        attn_m = last.get("attn/invisible_mass_mean")

        summaries.append(
            RunSummary(
                group=group,
                run_id=run_id,
                model_type=model_type,
                inv_mode=inv_mode,
                n_inv_modules=n_inv,
                tokens_seen=int(last.get("tokens_seen", 0)),
                val_loss=float(last.get("eval/wiki_loss", 0.0)),
                val_ppl=float(last.get("eval/wiki_ppl", 0.0)),
                zero_delta=None if zero_d is None else float(zero_d),
                shuffle_sample_delta=None if shuf_s is None else float(shuf_s),
                shuffle_time_delta=None if shuf_t is None else float(shuf_t),
                inv_attn_mass=None if attn_m is None else float(attn_m),
                diagnosis=diagnose_memory_utilization(model_type, attn_m, zero_d, shuf_s),
            )
        )
    return summaries


def format_report(summaries: list[RunSummary]) -> str:
    def _fmt(v: float | None, signed: bool = False) -> str:
        if v is None:
            return "-"
        return f"{v:+.4f}" if signed else f"{v:.4f}"

    lines = [
        "| Group | Run ID | Mode | Levels | Tokens (M) | Val Loss | Val PPL | Zero Δ | Shuf-Sample Δ | Shuf-Time Δ | Inv Attn Mass | Diagnosis |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in summaries:
        lines.append(
            f"| {s.group} | `{s.run_id}` | {s.inv_mode} | {s.n_inv_modules} "
            f"| {s.tokens_seen / 1e6:.1f} | {s.val_loss:.4f} | {s.val_ppl:.2f} "
            f"| {_fmt(s.zero_delta, True)} | {_fmt(s.shuffle_sample_delta, True)} "
            f"| {_fmt(s.shuffle_time_delta, True)} | {_fmt(s.inv_attn_mass)} | {s.diagnosis} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize training runs and causal intervention telemetry")
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args()
    summaries = load_run_summaries(args.runs_dir)
    if not summaries:
        print(f"No runs found under {args.runs_dir}")
        return
    print(format_report(summaries))


if __name__ == "__main__":
    main()
