#!/usr/bin/env python3
"""Strict reducer for the frozen storage-native causal ablation."""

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
    if len(paths) != 20:
        raise SystemExit(f"expected 20 raw runs, found {len(paths)}")
    runs = [json.loads(Path(path).read_text()) for path in paths]
    cells = {}
    correctness = True
    for device in ("cpu", "cuda:0"):
        for size in (512, 1024):
            selected = [r for r in runs if r["device"] == device and r["size"] == size]
            if len(selected) != 5 or sorted(r["seed"] for r in selected) != list(range(20260830, 20260835)):
                raise SystemExit(f"incomplete frozen cell {device}/{size}")
            for run in selected:
                correctness &= all(run[key] for key in (
                    "values_equal", "storage_digests_equal",
                    "logical_versions_equal", "commit_digests_distinct"))
                legacy = [row for row in run["raw"] if row["arm"] == "legacy"]
                optimized = [row for row in run["raw"] if row["arm"] == "optimized"]
                if len(legacy) != 30 or len(optimized) != 30:
                    raise SystemExit("run does not contain 30 paired boundaries")
                if not all(row["authority_validations"] == 2 and
                           row["digest_primitive"] == "full_continuation_bundle"
                           for row in legacy):
                    raise SystemExit("legacy mechanism plant failed")
                if not all(row["authority_validations"] == 1 and
                           row["digest_primitive"] == "digest_tensor_storages"
                           for row in optimized):
                    raise SystemExit("optimized mechanism plant failed")
                correctness &= all(row["output_payload_bytes"] == 0 for row in run["raw"])
            reductions = [r["optimized_reduction_fraction"] for r in selected]
            legacy_p95 = statistics.median(r["summaries"]["legacy"]["p95_ns"] for r in selected)
            optimized_p95 = statistics.median(r["summaries"]["optimized"]["p95_ns"] for r in selected)
            cells[f"{device}/{size}"] = {
                "run_reductions": reductions,
                "median_reduction": statistics.median(reductions),
                "positive_runs": sum(value > 0 for value in reductions),
                "median_run_p95_legacy_ns": int(legacy_p95),
                "median_run_p95_optimized_ns": int(optimized_p95),
                "p95_regression_fraction": optimized_p95 / legacy_p95 - 1,
            }
    gpu = [cells[f"cuda:0/{size}"] for size in (512, 1024)]
    passed = (correctness and all(cell["median_reduction"] >= .05 and
                                  cell["positive_runs"] >= 4 and
                                  cell["p95_regression_fraction"] <= .10
                                  for cell in gpu))
    if not correctness:
        verdict = "INDETERMINATE_CORRECTNESS"
    elif passed:
        verdict = "CAUSAL_TRANSACTION_IMPROVEMENT"
    elif all(cell["median_reduction"] > 0 for cell in gpu):
        verdict = "MEASURABLE_BUT_NARROW"
    else:
        verdict = "NO_CAUSAL_TRANSACTION_IMPROVEMENT"
    result = {
        "schema": "djinn.storage-native-causal-ablation/result-v1",
        "verdict": verdict,
        "correctness_gate": correctness, "cells": cells,
        "interpretation": (
            "Causal only for digest-only hashing plus one authority snapshot on frozen P2; "
            "not an application or Ray advantage."
        ),
    }
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
