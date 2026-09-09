"""Repeatable profile of the continuation round trip.

Exists because a question — "did the bundle hardening make the transport
slower?" — could not be answered from the F10 gate's numbers. F10 reports
single-run medians of one ten-boundary chain on a shared machine, and its
native-arm median moved 34.5→41.1 ms between two runs whose native code was
identical. Numbers like that cannot separate a real 25% change from noise, so
they must not be used to detect one.

This profiler is the reliable answer instead: fixed synthetic shapes, warm-up
discarded, many repeats, and dispersion reported alongside the median so a
change is only called a change when it clears the spread. It measures the
transport, not any workload, and it is deliberately not a Djinn performance
claim — DDR §4 requires a frozen comparison protocol for that.
"""

from __future__ import annotations

import argparse
import json
import statistics as stats
import sys
import time
from pathlib import Path
from typing import Callable

import torch

from djinn.core.continuation_bundle import build_continuation, restore_continuation
from djinn.server.registered_transition import join_continuation, split_continuation

# Sized to the measured Emformer continuation: ~5 MiB over 144 storages.
DEFAULT_STORAGES = 144
DEFAULT_ELEMENTS = 9100
WARMUP = 3


def _time(call: Callable[[], object], repeats: int, cuda: bool) -> tuple[list[float], object]:
    for _ in range(WARMUP):
        result = call()
    samples: list[float] = []
    for _ in range(repeats):
        if cuda:
            torch.cuda.synchronize()
        started = time.perf_counter_ns()
        result = call()
        if cuda:
            torch.cuda.synchronize()
        samples.append((time.perf_counter_ns() - started) / 1e6)
    return samples, result


def _summary(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    quarter = max(1, len(ordered) // 4)
    return {
        "median_ms": round(stats.median(ordered), 3),
        "p25_ms": round(ordered[quarter - 1], 3),
        "p75_ms": round(ordered[-quarter], 3),
        "min_ms": round(ordered[0], 3),
        "iqr_ms": round(ordered[-quarter] - ordered[quarter - 1], 3),
        "samples": len(ordered),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--storages", type=int, default=DEFAULT_STORAGES)
    parser.add_argument("--elements", type=int, default=DEFAULT_ELEMENTS)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--baseline", type=Path, help="prior JSON to compare against, dispersion-aware"
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    cuda = device.type == "cuda"
    tensors = {
        f"t{i}": torch.randn(args.elements, device=device) for i in range(args.storages)
    }

    build_samples, bundle = _time(
        lambda: build_continuation(session_id="s", continuation_id="c", tensors=tensors),
        args.repeats, cuda,
    )
    split_samples, parts = _time(lambda: split_continuation(bundle), args.repeats, cuda)
    join_samples, _ = _time(lambda: join_continuation(*parts), args.repeats, cuda)
    restore_samples, _ = _time(
        lambda: restore_continuation(bundle, device=device), args.repeats, cuda
    )

    stages = {
        "build": _summary(build_samples),
        "split": _summary(split_samples),
        "join": _summary(join_samples),
        "restore": _summary(restore_samples),
    }
    total = sum(stage["median_ms"] for stage in stages.values())
    report = {
        "schema": "djinn-continuation-roundtrip-profile-v1",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "torch": torch.__version__,
        "storages": args.storages,
        "charged_bytes": bundle.charged_bytes,
        "charged_mib": round(bundle.charged_bytes / 2**20, 3),
        "repeats": args.repeats,
        "stages": stages,
        "round_trip_median_ms": round(total, 3),
        "note": (
            "transport profile only; not a Djinn performance claim and not "
            "comparable to any workload arm"
        ),
    }

    print(f"{report['charged_mib']} MiB over {args.storages} storages, {args.repeats} repeats")
    for name, stage in stages.items():
        print(
            f"  {name:8} median {stage['median_ms']:7.2f} ms   "
            f"IQR {stage['iqr_ms']:6.2f}   min {stage['min_ms']:7.2f}"
        )
    print(f"  {'total':8} median {total:7.2f} ms")

    if args.baseline and args.baseline.is_file():
        prior = json.loads(args.baseline.read_text())
        print("\n  vs baseline:")
        regressed = False
        for name, stage in stages.items():
            before = prior["stages"][name]["median_ms"]
            now = stage["median_ms"]
            # A change must clear BOTH the observed spread and a relative floor.
            # Spread alone is not enough: these stages are stable enough that an
            # 0.08 ms drift would otherwise be reported as a real improvement,
            # which is crying wolf in the other direction.
            spread = max(
                stage["iqr_ms"], prior["stages"][name]["iqr_ms"], 0.05, 0.02 * before
            )
            delta = now - before
            verdict = "regressed" if delta > spread else "improved" if -delta > spread else "noise"
            regressed = regressed or verdict == "regressed"
            print(f"    {name:8} {before:7.2f} -> {now:7.2f}  ({delta:+6.2f}, spread {spread:5.2f})  {verdict}")
        report["regressed_vs_baseline"] = regressed

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
