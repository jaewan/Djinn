#!/usr/bin/env python3
"""Extract reported evaluation metrics from Paper/Texts/Sec6_Evaluation.tex.

The parser intentionally uses narrow regular expressions tied to the paper's
metric prose. If the paper text changes, a missing metric is safer than a
silently wrong extraction.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


LOWER_IS_BETTER = "lower_is_better"
HIGHER_IS_BETTER = "higher_is_better"
INFO = "info"


def clean_number(value: str) -> float:
    return float(value.replace(",", "").replace("~", "").strip())


def line_for(text: str, pattern: str) -> int | None:
    regex = re.compile(pattern, re.IGNORECASE | re.DOTALL)
    match = regex.search(text)
    if not match:
        return None
    return text[: match.start()].count("\n") + 1


def first_float(text: str, pattern: str) -> float | None:
    match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    return clean_number(match.group(1))


def first_groups(text: str, pattern: str) -> tuple[str, ...] | None:
    match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    return tuple(match.groups())


def add_metric(
    metrics: dict[str, dict[str, Any]],
    text: str,
    name: str,
    value: float | int | str | list[int],
    unit: str = "",
    direction: str = INFO,
    hardware: str | None = None,
    pattern: str | None = None,
    note: str | None = None,
) -> None:
    entry: dict[str, Any] = {
        "value": value,
        "unit": unit,
        "direction": direction,
    }
    if hardware:
        entry["reported_hardware"] = hardware
    if pattern:
        entry["line"] = line_for(text, pattern)
    if note:
        entry["note"] = note
    metrics[name] = entry


def parse_metrics(text: str) -> dict[str, dict[str, Any]]:
    metrics: dict[str, dict[str, Any]] = {}

    # Experiment 1: multi-model switching.
    pattern = r"issue\s+([0-9,]+)\s+sequential requests"
    if (value := first_float(text, pattern)) is not None:
        add_metric(metrics, text, "exp1.workload.requests", int(value), "requests", INFO, "H100", pattern)

    pattern = r"(\d+(?:\.\d+)?)GB ring buffer"
    if (value := first_float(text, pattern)) is not None:
        add_metric(metrics, text, "exp1.config.ring_buffer_gb", value, "GB", INFO, "H100", pattern)

    pattern = r"median latency of\s+([0-9,]+)ms"
    if (value := first_float(text, pattern)) is not None:
        add_metric(metrics, text, "exp1.djinn.p50_total_latency_ms", value, "ms", LOWER_IS_BETTER, "H100", pattern)

    pattern = r"PyTorch Pinned\s+\(([0-9,]+)ms\)"
    if (value := first_float(text, pattern)) is not None:
        add_metric(metrics, text, "exp1.pytorch_pinned.p50_total_latency_ms", value, "ms", LOWER_IS_BETTER, "H100", pattern)

    pattern = r"PyTorch Pageable\s+\(([0-9,]+)ms\)"
    if (value := first_float(text, pattern)) is not None:
        add_metric(metrics, text, "exp1.pytorch_pageable.p50_total_latency_ms", value, "ms", LOWER_IS_BETTER, "H100", pattern)

    for metric_name, pattern, direction in [
        ("exp1.djinn.cache_hit_percent", r"(\d+(?:\.\d+)?)\\% of requests .*?under 2 seconds", HIGHER_IS_BETTER),
        ("exp1.djinn.normal_swap_percent", r"additional\s+(\d+(?:\.\d+)?)\\% of requests complete in 2--4\.5 seconds", INFO),
        ("exp1.djinn.cold_start_percent", r"Only\s+(\d+(?:\.\d+)?)\\% of requests experience cold-start", LOWER_IS_BETTER),
    ]:
        if (value := first_float(text, pattern)) is not None:
            add_metric(metrics, text, metric_name, value, "%", direction, "H100", pattern)

    pattern = r"P99 latency\s+\(([0-9,]+)ms\)"
    if (value := first_float(text, pattern)) is not None:
        add_metric(metrics, text, "exp1.djinn.p99_total_latency_ms", value, "ms", LOWER_IS_BETTER, "H100", pattern)

    pattern = r"mean latency of\s+([0-9,]+)ms"
    if (value := first_float(text, pattern)) is not None:
        add_metric(metrics, text, "exp1.djinn.mean_total_latency_ms", value, "ms", LOWER_IS_BETTER, "H100", pattern)

    pattern = r"throughput\s+\(([0-9.]+)\s+vs\s+([0-9.]+)\s+agents/sec\)"
    if (groups := first_groups(text, pattern)) is not None:
        add_metric(metrics, text, "exp1.djinn.throughput_agents_per_sec", clean_number(groups[0]), "agents/sec", HIGHER_IS_BETTER, "H100", pattern)
        add_metric(metrics, text, "exp1.pytorch_pinned.throughput_agents_per_sec", clean_number(groups[1]), "agents/sec", HIGHER_IS_BETTER, "H100", pattern)

    pattern = r"measured at\s+([0-9.]+)~GB/s for restoration"
    if (value := first_float(text, pattern)) is not None:
        add_metric(metrics, text, "exp1.djinn.restore_bandwidth_gbps", value, "GB/s", HIGHER_IS_BETTER, "H100", pattern)

    pattern = r"GPU\$\\rightarrow\$CPU at\s+([0-9.]+)~GB/s"
    if (value := first_float(text, pattern)) is not None:
        add_metric(metrics, text, "exp1.djinn.evict_bandwidth_gbps", value, "GB/s", HIGHER_IS_BETTER, "H100", pattern)

    pattern = r"maintaining\s+100\\%\s+availability"
    if re.search(pattern, text, re.IGNORECASE):
        add_metric(metrics, text, "exp1.djinn.reliability_percent", 100.0, "%", HIGHER_IS_BETTER, "H100", pattern)

    # Experiment 2: memory virtualization table.
    pattern = r"Llama-2-70B\s+\(([0-9.]+)~GB FP16\).*?L4\s+\((\d+)~GB\).*?([0-9.]+)\\times"
    if (groups := first_groups(text, pattern)) is not None:
        add_metric(metrics, text, "exp2.model.size_gb", clean_number(groups[0]), "GB", INFO, "L4", pattern)
        add_metric(metrics, text, "exp2.hardware.vram_gb", clean_number(groups[1]), "GB", INFO, "L4", pattern)
        add_metric(metrics, text, "exp2.workload.oversubscription_x", clean_number(groups[2]), "x", INFO, "L4", pattern)

    pattern = r"TTFT\s*&\s*([0-9,]+)\s*ms\s*&\s*\\textbf\{([0-9,]+)\s*ms\}"
    if (groups := first_groups(text, pattern)) is not None:
        add_metric(metrics, text, "exp2.hf_accelerate.ttft_ms", clean_number(groups[0]), "ms", LOWER_IS_BETTER, "L4", pattern)
        add_metric(metrics, text, "exp2.djinn.ttft_ms", clean_number(groups[1]), "ms", LOWER_IS_BETTER, "L4", pattern)

    pattern = r"Decode Latency\s*&\s*--\s*&\s*([0-9,]+)\s*ms/tok"
    if (value := first_float(text, pattern)) is not None:
        add_metric(metrics, text, "exp2.djinn.decode_latency_ms_per_token", value, "ms/token", LOWER_IS_BETTER, "L4", pattern)

    pattern = r"E2E \(50 tokens\)\s*&\s*--\s*&\s*([0-9,]+)\s*s"
    if (value := first_float(text, pattern)) is not None:
        add_metric(metrics, text, "exp2.djinn.e2e_s", value, "s", LOWER_IS_BETTER, "L4", pattern)

    pattern = r"PCIe Bandwidth\s*&\s*.*?([0-9.]+)\s*GB/s\s*&\s*\\textbf\{([0-9.]+)\s*GB/s\}"
    if (groups := first_groups(text, pattern)) is not None:
        add_metric(metrics, text, "exp2.hf_accelerate.pcie_bandwidth_gbps", clean_number(groups[0]), "GB/s", HIGHER_IS_BETTER, "L4", pattern)
        add_metric(metrics, text, "exp2.djinn.pcie_bandwidth_gbps", clean_number(groups[1]), "GB/s", HIGHER_IS_BETTER, "L4", pattern)

    pattern = r"Speedup\s*\}?\s*&\s*--\s*&\s*\\textbf\{([0-9.]+)\$\\times\$"
    if (value := first_float(text, pattern)) is not None:
        add_metric(metrics, text, "exp2.djinn.speedup_vs_hf_ttft", value, "x", HIGHER_IS_BETTER, "L4", pattern)

    pattern = r"pins\s+([0-9.]+)\\% of weights \(([0-9.]+)~GB\).*?remaining\s+([0-9.]+)~GB"
    if (groups := first_groups(text, pattern)) is not None:
        add_metric(metrics, text, "exp2.djinn.resident_weight_percent", clean_number(groups[0]), "%", INFO, "L4", pattern)
        add_metric(metrics, text, "exp2.djinn.resident_weight_gb", clean_number(groups[1]), "GB", INFO, "L4", pattern)
        add_metric(metrics, text, "exp2.djinn.streamed_weight_gb", clean_number(groups[2]), "GB", INFO, "L4", pattern)

    # Experiment 3: resume latency.
    pattern = r"Layers\s+1,\s+10,\s+20,\s+30,\s+and\s+39"
    if re.search(pattern, text, re.IGNORECASE):
        add_metric(metrics, text, "exp3.config.layers", [1, 10, 20, 30, 39], "layers", INFO, "H100", pattern)

    pattern = r"mean over\s+(\d+)\s+runs after\s+(\d+)\s+warmup"
    if (groups := first_groups(text, pattern)) is not None:
        add_metric(metrics, text, "exp3.config.measurement_runs", int(groups[0]), "runs", INFO, "H100", pattern)
        add_metric(metrics, text, "exp3.config.warmup_runs", int(groups[1]), "runs", INFO, "H100", pattern)

    pattern = r"\\sys .*?bounded latency \(([0-9.]+)--([0-9.]+)ms\)"
    if (groups := first_groups(text, pattern)) is not None:
        add_metric(metrics, text, "exp3.djinn.resume_latency_min_ms", clean_number(groups[0]), "ms", LOWER_IS_BETTER, "H100", pattern)
        add_metric(metrics, text, "exp3.djinn.resume_latency_max_ms", clean_number(groups[1]), "ms", LOWER_IS_BETTER, "H100", pattern)

    pattern = r"Layer 30\s+\(([0-9.]+)ms vs ([0-9.]+)ms\)"
    if (groups := first_groups(text, pattern)) is not None:
        add_metric(metrics, text, "exp3.djinn.layer30_resume_latency_ms", clean_number(groups[0]), "ms", LOWER_IS_BETTER, "H100", pattern)
        add_metric(metrics, text, "exp3.recompute.layer30_resume_latency_ms", clean_number(groups[1]), "ms", LOWER_IS_BETTER, "H100", pattern)

    pattern = r"Manual Offload achieves .*?([0-9.]+)ms"
    if (value := first_float(text, pattern)) is not None:
        add_metric(metrics, text, "exp3.manual_offload.resume_latency_ms", value, "ms", LOWER_IS_BETTER, "H100", pattern)

    pattern = r"All latencies remain below the\s+([0-9.]+)ms"
    if (value := first_float(text, pattern)) is not None:
        add_metric(metrics, text, "exp3.djinn.interactive_threshold_ms", value, "ms", LOWER_IS_BETTER, "H100", pattern)

    # Ablation study metrics. These are currently in a commented LaTeX table.
    row_re = re.compile(
        r"%?\s*(GPT-2 \(124M\)|Phi-2 \(2\.7B\)|Llama-2-7B)\s*&\s*"
        r"([0-9.]+)\s*ms\s*&\s*([0-9.]+)\s*ms\s*&\s*"
        r"([0-9.]+)\s*ms\s*&\s*([0-9.]+)\\%",
        re.IGNORECASE,
    )
    model_key = {
        "GPT-2 (124M)": "gpt2",
        "Phi-2 (2.7B)": "phi2",
        "Llama-2-7B": "llama2_7b",
    }
    for match in row_re.finditer(text):
        label, native_ms, djinn_ms, overhead_ms, overhead_percent = match.groups()
        key = model_key[label]
        line = text[: match.start()].count("\n") + 1
        for suffix, value, direction in [
            ("native_forward_ms", native_ms, LOWER_IS_BETTER),
            ("djinn_forward_ms", djinn_ms, LOWER_IS_BETTER),
            ("absolute_overhead_ms", overhead_ms, LOWER_IS_BETTER),
            ("relative_overhead_percent", overhead_percent, LOWER_IS_BETTER),
        ]:
            metrics[f"ablation.os_tax.{key}.{suffix}"] = {
                "value": clean_number(value),
                "unit": "ms" if suffix.endswith("_ms") else "%",
                "direction": direction,
                "reported_hardware": "H100",
                "line": line,
            }

    pattern = r"cache achieves a\s+([0-9.]+)\\% hit rate"
    if (value := first_float(text, pattern)) is not None:
        add_metric(metrics, text, "ablation.plan_cache.hit_rate_percent", value, "%", HIGHER_IS_BETTER, "H100", pattern)

    pattern = r"Cold requests .*? average\s+([0-9.]+)ms; warm requests .*? average\s+([0-9.]+)ms"
    if (groups := first_groups(text, pattern)) is not None:
        add_metric(metrics, text, "ablation.plan_cache.cold_request_ms", clean_number(groups[0]), "ms", LOWER_IS_BETTER, "H100", pattern)
        add_metric(metrics, text, "ablation.plan_cache.warm_request_ms", clean_number(groups[1]), "ms", LOWER_IS_BETTER, "H100", pattern)

    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("latex", nargs="?", default="Paper/Texts/Sec6_Evaluation.tex")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--hardware", default="A100", help="Local hardware target to record in the output metadata")
    parser.add_argument("--require-hardware-in-paper", action="store_true")
    parser.add_argument("--min-metrics", type=int, default=20)
    args = parser.parse_args()

    latex_path = Path(args.latex)
    text = latex_path.read_text()
    metrics = parse_metrics(text)
    hardware_mentions = sorted(set(re.findall(r"\b(?:A100|H100|L4)\b", text)))
    warnings: list[str] = []

    if args.hardware not in hardware_mentions:
        warnings.append(
            f"{args.hardware} is not explicitly reported in {latex_path}; "
            f"reported hardware mentions are: {', '.join(hardware_mentions) or 'none'}."
        )
        if args.require_hardware_in_paper:
            print(warnings[-1], file=sys.stderr)
            return 2

    if len(metrics) < args.min_metrics:
        print(
            f"Only extracted {len(metrics)} metrics, below --min-metrics={args.min_metrics}",
            file=sys.stderr,
        )
        return 3

    payload = {
        "source": str(latex_path),
        "local_target_hardware": args.hardware,
        "reported_hardware_mentions": hardware_mentions,
        "warnings": warnings,
        "metrics": metrics,
    }

    serialized = json.dumps(payload, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n")
    else:
        print(serialized)

    print(
        f"Extracted {len(metrics)} metrics from {latex_path}"
        + (f"; wrote {args.output}" if args.output else ""),
        file=sys.stderr,
    )
    for warning in warnings:
        print(f"Warning: {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
