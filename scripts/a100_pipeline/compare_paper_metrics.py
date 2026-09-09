#!/usr/bin/env python3
"""Compare live evaluation JSON files against parsed paper metrics."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable


LOWER_IS_BETTER = "lower_is_better"
HIGHER_IS_BETTER = "higher_is_better"
INFO = "info"


def load_json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def json_paths(paths: Iterable[Path]) -> list[Path]:
    out: list[Path] = []
    for path in paths:
        if path.is_dir():
            out.extend(sorted(path.rglob("*.json")))
        elif path.is_file():
            out.append(path)
    return out


def percentile_nearest(values: list[float], q: float) -> float:
    if not values:
        raise ValueError("empty values")
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(len(ordered) * q))
    return float(ordered[index])


def emit(live: dict[str, dict[str, Any]], name: str, value: Any, source: Path) -> None:
    if value is None:
        return
    live[name] = {"value": value, "source": str(source)}


def normalize_exp1(data: dict[str, Any], source: Path, live: dict[str, dict[str, Any]]) -> None:
    stats = data.get("stats")
    results = data.get("results")
    if not isinstance(stats, dict) or not isinstance(results, list):
        return

    if "p50_total_latency_ms" in stats:
        emit(live, "exp1.djinn.p50_total_latency_ms", float(stats["p50_total_latency_ms"]), source)
    if "p99_total_latency_ms" in stats:
        emit(live, "exp1.djinn.p99_total_latency_ms", float(stats["p99_total_latency_ms"]), source)

    successful = [item for item in results if isinstance(item, dict) and item.get("success")]
    all_count = len([item for item in results if isinstance(item, dict)])
    latencies = [
        float(item["total_latency_ms"])
        for item in successful
        if isinstance(item.get("total_latency_ms"), (int, float))
    ]
    if latencies:
        emit(live, "exp1.djinn.mean_total_latency_ms", statistics.mean(latencies), source)
        emit(live, "exp1.djinn.p50_total_latency_ms", percentile_nearest(latencies, 0.50), source)
        emit(live, "exp1.djinn.p99_total_latency_ms", percentile_nearest(latencies, 0.99), source)
        emit(live, "exp1.djinn.cache_hit_percent", 100.0 * sum(v < 2000.0 for v in latencies) / len(latencies), source)
        emit(live, "exp1.djinn.normal_swap_percent", 100.0 * sum(2000.0 <= v <= 4500.0 for v in latencies) / len(latencies), source)
        emit(live, "exp1.djinn.cold_start_percent", 100.0 * sum(v > 4500.0 for v in latencies) / len(latencies), source)

    if all_count:
        emit(live, "exp1.djinn.reliability_percent", 100.0 * len(successful) / all_count, source)

    duration = stats.get("experiment_duration_s")
    if isinstance(duration, (int, float)) and duration > 0:
        emit(live, "exp1.djinn.throughput_agents_per_sec", len(successful) / float(duration), source)


def normalize_exp2(data: dict[str, Any], source: Path, live: dict[str, dict[str, Any]]) -> None:
    measurements = data.get("measurements")
    if not isinstance(measurements, dict):
        return

    source_name = source.name.lower()
    baseline = str(data.get("baseline", "")).lower()
    if "hf" in baseline or "hf_accelerate" in source_name:
        prefix = "exp2.hf_accelerate"
    elif "sync" in baseline or "synchronous" in source_name:
        prefix = "exp2.synchronous_offload"
    elif "djinn" in baseline or "djinn" in source_name or "ring_buffer" in source_name:
        prefix = "exp2.djinn"
    else:
        prefix = f"exp2.{source.stem}"

    ttft = measurements.get("ttft", {})
    decode = measurements.get("decode", {})
    e2e = measurements.get("e2e", {})
    if isinstance(ttft, dict):
        emit(live, f"{prefix}.ttft_ms", ttft.get("average_ms"), source)
    if isinstance(decode, dict):
        emit(live, f"{prefix}.decode_latency_ms_per_token", decode.get("average_ms_per_token"), source)
    if isinstance(e2e, dict):
        avg_ms = e2e.get("average_ms")
        if isinstance(avg_ms, (int, float)):
            emit(live, f"{prefix}.e2e_s", float(avg_ms) / 1000.0, source)
        emit(live, f"{prefix}.throughput_tokens_per_sec", e2e.get("avg_tokens_per_second"), source)

    for key, metric_name in [
        ("model_size_gb", f"{prefix}.model_size_gb"),
        ("ring_buffer_gb", f"{prefix}.ring_buffer_gb"),
        ("resident_fraction", f"{prefix}.resident_fraction"),
        ("streaming_delta_gb", f"{prefix}.streaming_delta_gb"),
    ]:
        emit(live, metric_name, data.get(key), source)

    hf_ttft = live.get("exp2.hf_accelerate.ttft_ms", {}).get("value")
    djinn_ttft = live.get("exp2.djinn.ttft_ms", {}).get("value")
    if isinstance(hf_ttft, (int, float)) and isinstance(djinn_ttft, (int, float)) and djinn_ttft > 0:
        emit(live, "exp2.djinn.speedup_vs_hf_ttft", hf_ttft / djinn_ttft, source)


def normalize_resume_results(
    data: dict[str, Any],
    source: Path,
    live: dict[str, dict[str, Any]],
    prefix: str,
) -> None:
    results = data.get("results")
    if not isinstance(results, list):
        return
    latencies = []
    by_layer: dict[int, float] = {}
    for item in results:
        if not isinstance(item, dict):
            continue
        layer = item.get("layer")
        latency = item.get("resume_latency_ms")
        if isinstance(layer, int) and isinstance(latency, (int, float)):
            by_layer[layer] = float(latency)
            latencies.append(float(latency))
    if not latencies:
        return
    emit(live, f"{prefix}.resume_latency_min_ms", min(latencies), source)
    emit(live, f"{prefix}.resume_latency_max_ms", max(latencies), source)
    emit(live, f"{prefix}.resume_latency_mean_ms", statistics.mean(latencies), source)
    for layer, latency in by_layer.items():
        emit(live, f"{prefix}.layer{layer}_resume_latency_ms", latency, source)


def normalize_exp3(data: dict[str, Any], source: Path, live: dict[str, dict[str, Any]]) -> None:
    name = source.name.lower()
    if name == "resume_latency_combined.json" and isinstance(data.get("results"), dict):
        for key, nested in data["results"].items():
            if isinstance(nested, dict):
                normalize_resume_results(nested, source, live, f"exp3.{key}")
        return
    if "djinn_resume" in name:
        normalize_resume_results(data, source, live, "exp3.djinn")
    elif "recompute" in name:
        normalize_resume_results(data, source, live, "exp3.recompute")
    elif "manual_offload" in name:
        normalize_resume_results(data, source, live, "exp3.manual_offload")
    elif name == "djinn_breakpoint_results.json":
        token_accuracy = data.get("token_accuracy", {})
        if isinstance(token_accuracy, dict):
            emit(live, "exp3.djinn.token_accuracy_percent", token_accuracy.get("token_accuracy_mean"), source)
            emit(live, "exp3.djinn.breakpoint_latency_mean_ms", token_accuracy.get("latency_mean_ms"), source)


def model_key(model_id: str, model_name: str) -> str | None:
    joined = f"{model_id} {model_name}".lower()
    if "gpt2" in joined or "gpt-2" in joined:
        return "gpt2"
    if "phi-2" in joined or "phi2" in joined:
        return "phi2"
    if "7b" in joined and "llama" in joined:
        return "llama2_7b"
    return None


def normalize_ablation(data: dict[str, Any], source: Path, live: dict[str, dict[str, Any]]) -> None:
    if data.get("ablation") == "os_tax":
        config = data.get("config", {})
        overhead = data.get("overhead", {})
        key = model_key(str(config.get("model_id", "")), str(config.get("model_name", "")))
        if key and isinstance(overhead, dict):
            emit(live, f"ablation.os_tax.{key}.native_forward_ms", overhead.get("native_model_ms"), source)
            emit(live, f"ablation.os_tax.{key}.djinn_forward_ms", overhead.get("djinn_model_ms"), source)
            emit(live, f"ablation.os_tax.{key}.absolute_overhead_ms", overhead.get("overhead_ms"), source)
            emit(live, f"ablation.os_tax.{key}.relative_overhead_percent", overhead.get("overhead_percent"), source)
    elif data.get("ablation") == "plan_cache":
        uniform = data.get("uniform_workload", {})
        cache = data.get("cache_stats", {}).get("effectiveness", {})
        if isinstance(cache, dict):
            emit(live, "ablation.plan_cache.hit_rate_percent", cache.get("hit_rate_percent"), source)
        if isinstance(uniform, dict):
            cold = uniform.get("cold", {})
            warm = uniform.get("warm", {})
            if isinstance(cold, dict):
                emit(live, "ablation.plan_cache.cold_request_ms", cold.get("mean_ms"), source)
            if isinstance(warm, dict):
                emit(live, "ablation.plan_cache.warm_request_ms", warm.get("mean_ms"), source)


def collect_live_metrics(paths: list[Path]) -> dict[str, dict[str, Any]]:
    live: dict[str, dict[str, Any]] = {}
    for path in json_paths(paths):
        try:
            data = load_json(path)
        except Exception as exc:
            live[f"_unreadable.{path}"] = {"error": str(exc), "source": str(path)}
            continue
        if not isinstance(data, dict):
            continue
        normalize_exp1(data, path, live)
        normalize_exp2(data, path, live)
        normalize_exp3(data, path, live)
        normalize_ablation(data, path, live)
    return live


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def compare_numeric(
    baseline: float,
    live: float,
    direction: str,
    mode: str,
    tolerance_pct: float,
    absolute_tolerance: float,
) -> tuple[bool, str]:
    allowed = abs(baseline) * tolerance_pct / 100.0 + absolute_tolerance
    if mode == "exact":
        delta = abs(live - baseline)
        return delta <= allowed, f"abs_delta={delta:.6g}, allowed={allowed:.6g}"
    if direction == LOWER_IS_BETTER:
        limit = baseline + allowed
        return live <= limit, f"live={live:.6g} <= limit={limit:.6g}"
    if direction == HIGHER_IS_BETTER:
        limit = baseline - allowed
        return live >= limit, f"live={live:.6g} >= limit={limit:.6g}"
    return True, "informational metric skipped in no-regression mode"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path, nargs="+")
    parser.add_argument("--mode", choices=["no-regression", "exact"], default="no-regression")
    parser.add_argument("--tolerance-pct", type=float, default=0.0)
    parser.add_argument("--absolute-tolerance", type=float, default=0.0)
    parser.add_argument("--require", action="append", default=[], help="Metric that must be present and pass")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--print-live", action="store_true")
    args = parser.parse_args()

    baseline_payload = load_json(args.baseline)
    baseline_metrics = baseline_payload.get("metrics", {})
    live_metrics = collect_live_metrics(args.results)
    required = set(args.require)

    comparisons = []
    failures = []
    warnings = []

    metric_names = set(baseline_metrics).intersection(live_metrics)
    metric_names.update(required)

    for name in sorted(metric_names):
        baseline_entry = baseline_metrics.get(name)
        live_entry = live_metrics.get(name)
        if baseline_entry is None:
            if name in required:
                failures.append({"metric": name, "reason": "required metric is not in baseline"})
            continue
        if live_entry is None:
            message = {"metric": name, "reason": "missing live metric"}
            if name in required:
                failures.append(message)
            else:
                warnings.append(message)
            continue

        baseline_value = baseline_entry.get("value")
        live_value = live_entry.get("value")
        direction = baseline_entry.get("direction", INFO)

        if args.mode == "no-regression" and direction == INFO and name not in required:
            continue

        if is_number(baseline_value) and is_number(live_value):
            passed, detail = compare_numeric(
                float(baseline_value),
                float(live_value),
                direction,
                args.mode,
                args.tolerance_pct,
                args.absolute_tolerance,
            )
        else:
            passed = baseline_value == live_value
            detail = "non-numeric equality" if passed else f"{live_value!r} != {baseline_value!r}"

        record = {
            "metric": name,
            "passed": passed,
            "mode": args.mode,
            "direction": direction,
            "baseline": baseline_value,
            "live": live_value,
            "unit": baseline_entry.get("unit", ""),
            "source": live_entry.get("source"),
            "detail": detail,
        }
        comparisons.append(record)
        if not passed:
            failures.append(record)

    payload = {
        "mode": args.mode,
        "tolerance_pct": args.tolerance_pct,
        "absolute_tolerance": args.absolute_tolerance,
        "baseline": str(args.baseline),
        "result_inputs": [str(path) for path in args.results],
        "live_metrics": live_metrics,
        "comparisons": comparisons,
        "warnings": warnings,
        "failures": failures,
        "passed": not failures,
    }

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    if args.print_live:
        print(json.dumps(live_metrics, indent=2, sort_keys=True))

    for record in comparisons:
        status = "PASS" if record["passed"] else "FAIL"
        print(
            f"{status} {record['metric']}: live={record['live']} "
            f"baseline={record['baseline']} {record['unit']} ({record['detail']})"
        )

    for warning in warnings:
        print(f"WARN {warning['metric']}: {warning['reason']}", file=sys.stderr)
    for failure in failures:
        print(f"FAIL {failure.get('metric')}: {failure.get('reason', failure.get('detail'))}", file=sys.stderr)

    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())

