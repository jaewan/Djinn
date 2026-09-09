#!/usr/bin/env python3
"""Strict reducer for the frozen equal-information Ray P2 comparison."""

from __future__ import annotations

import argparse
import glob
import json
import statistics
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(glob.glob(str(args.artifact / "raw" / "*.json")))
    if len(paths) != 10:
        raise SystemExit(f"expected 10 process runs, found {len(paths)}")
    runs = [json.loads(Path(path).read_text()) for path in paths]
    accepted = True
    cells = {}
    for size in (512, 1024):
        selected = [run for run in runs if run["size"] == size]
        if len(selected) != 5 or sorted(run["seed"] for run in selected) != list(range(20260850, 20260855)):
            raise SystemExit(f"incomplete frozen cell {size}")
        for run in selected:
            client = run["client"]
            accepted &= (
                all(run["correct"].values()) and run["distinct_processes"]
                and client["cuda_visible_devices"] == ""
                and client["cuda_device_count"] == 0
                and client["cuda_initialized"] is False
                and run["djinn_worker"]["device"] == "cuda:0"
                and run["ray_actor"]["device"] == "cuda:0"
                and bool(run["ray_actor"]["ray_accelerator_ids"].get("GPU"))
            )
            for arm in ("djinn", "ray"):
                rows = [row for row in client["raw"] if row["arm"] == arm]
                if len(rows) != 30 or not all(row["tensor_payload_bytes"] == 0 for row in rows):
                    accepted = False
            expected_base_bytes = size * size * 4
            accepted &= all(
                row["detail"]["staged_unique_bytes"] == expected_base_bytes
                and row["detail"]["hashed_unique_bytes"] == expected_base_bytes
                and row["detail"]["authority_device"] == "cpu"
                for row in client["raw"] if row["arm"] == "djinn"
            )
            accepted &= all(
                len(row["detail"]["declared_writable_handles"]) == 1
                for row in client["raw"] if row["arm"] == "ray"
            )
        ratios = [run["ray_over_djinn"] for run in selected]
        cells[str(size)] = {
            "run_ratios_ray_over_djinn": ratios,
            "median_ratio": statistics.median(ratios),
            "ray_slower_runs": sum(value > 1 for value in ratios),
        }
    medians = [cells[str(size)]["median_ratio"] for size in (512, 1024)]
    if not accepted:
        verdict = "INDETERMINATE_BASELINE"
    elif all(.9 <= value <= 1.1 for value in medians):
        verdict = "RAY_MATCHES"
    elif all(value > 1.1 for value in medians) and all(
            cells[str(size)]["ray_slower_runs"] >= 4 for size in (512, 1024)):
        verdict = "DJINN_FASTER"
    elif all(value < .9 for value in medians) and all(
            cells[str(size)]["ray_slower_runs"] <= 1 for size in (512, 1024)):
        verdict = "RAY_FASTER"
    else:
        verdict = "PRACTICALLY_INCONCLUSIVE"
    result = {
        "schema": "djinn.equal-information-ray-p2/result-v1",
        "acceptance_gate": accepted, "cells": cells, "verdict": verdict,
        "scope": "single-host separate-process A40; no physical-network or application claim",
    }
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
