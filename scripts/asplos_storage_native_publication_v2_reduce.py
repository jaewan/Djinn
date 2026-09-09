#!/usr/bin/env python3
"""Strict reducer for the prospectively frozen storage-native v2 campaign."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


SEEDS = tuple(range(20260820, 20260825))
SIZES = {
    "112": (4, 5, 40),
    "1m": (512, 512, 30),
    "4m": (1024, 1024, 30),
}
DEVICES = {"cpu": "cpu", "cuda_0": "cuda:0"}
PHASE_FIELDS = {
    "native_authority_ns", "native_clone_ns", "native_execution_ns",
    "native_digest_ns", "native_output_ns", "state_staging_ns",
    "state_publication_ns",
}


def _load(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _median(values):
    return float(statistics.median(values))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    problems: list[str] = []
    primary: dict[tuple[str, str], list[dict]] = {}
    material: dict[tuple[str, str], list[dict]] = {}
    for device_label, expected_device in DEVICES.items():
        for size_label, (rows, cols, trials) in SIZES.items():
            for kind, target in (("primary", primary), ("material", material)):
                runs = []
                for seed in SEEDS:
                    path = args.artifact / f"{kind}_{device_label}_{size_label}_seed{seed}.json"
                    if not path.is_file():
                        problems.append(f"missing:{path.name}")
                        continue
                    run = _load(path)
                    runs.append(run)
                    prefix = path.name
                    if run.get("device") != expected_device:
                        problems.append(f"{prefix}:device")
                    if run.get("seed") != seed:
                        problems.append(f"{prefix}:seed")
                    if run.get("shape", {}).get("rows") != rows or run.get("shape", {}).get("cols") != cols:
                        problems.append(f"{prefix}:shape")
                    if run.get("measured_pairs") != trials:
                        problems.append(f"{prefix}:trials")
                    if run.get("materialization_campaign") != (kind == "material"):
                        problems.append(f"{prefix}:campaign")
                    if run.get("arms_match_native_after_run") is not True:
                        problems.append(f"{prefix}:native_oracle")
                    if kind == "primary" and run.get("arms_equal_after_run") is not True:
                        problems.append(f"{prefix}:arm_equality")
                    raw = run.get("raw", [])
                    expected_rows = trials if kind == "material" else 2 * trials
                    if len(raw) != expected_rows:
                        problems.append(f"{prefix}:raw_count")
                    for row in raw:
                        if row.get("replayed") is not False:
                            problems.append(f"{prefix}:unexpected_replay")
                        if row.get("output_manifest_bytes") != 0 or row.get("output_payload_bytes") != 0:
                            problems.append(f"{prefix}:resident_payload")
                        if row.get("arm") == "storage_native":
                            metrics = row.get("metrics", {})
                            if not PHASE_FIELDS <= set(metrics):
                                problems.append(f"{prefix}:phase_fields")
                            if any(not isinstance(metrics.get(field), int) or metrics[field] < 0
                                   for field in PHASE_FIELDS if field in metrics):
                                problems.append(f"{prefix}:phase_values")
                            writable_bytes = rows * cols * 4
                            if metrics.get("staged_unique_bytes") != writable_bytes:
                                problems.append(f"{prefix}:staged_bytes")
                            if metrics.get("hashed_unique_bytes") != writable_bytes:
                                problems.append(f"{prefix}:hashed_bytes")
                target[(expected_device, size_label)] = runs

    summaries = {}
    for key, runs in sorted(primary.items()):
        device, size = key
        reductions = [float(run["native_reduction_fraction"]) for run in runs]
        canonical = [int(run["summaries"]["canonical"]["median_ns"]) for run in runs]
        native = [int(run["summaries"]["storage_native"]["median_ns"]) for run in runs]
        canonical_p95 = [int(run["summaries"]["canonical"]["p95_ns"]) for run in runs]
        native_p95 = [int(run["summaries"]["storage_native"]["p95_ns"]) for run in runs]
        material_ns = [
            int(run["summaries"]["storage_native"]["materialize"]["median_ns"])
            for run in material[key]
        ]
        summaries[f"{device}:{size}"] = {
            "run_reduction_fractions": reductions,
            "median_run_reduction_fraction": _median(reductions),
            "runs_at_or_above_40_percent": sum(value >= 0.40 for value in reductions),
            "median_canonical_boundary_ns": int(_median(canonical)),
            "median_native_boundary_ns": int(_median(native)),
            "median_canonical_p95_ns": int(_median(canonical_p95)),
            "median_native_p95_ns": int(_median(native_p95)),
            "median_materialize_ns": int(_median(material_ns)),
        }

    correctness_pass = not problems
    size_passes = []
    for size in ("1m", "4m"):
        row = summaries.get(f"cuda:0:{size}", {})
        size_passes.append(
            row.get("median_run_reduction_fraction", -1) >= 0.40
            and row.get("runs_at_or_above_40_percent", 0) >= 4
        )
    small = summaries.get("cuda:0:112", {})
    small_p95_pass = (
        small.get("median_native_p95_ns", float("inf"))
        <= 1.10 * small.get("median_canonical_p95_ns", 0)
    )
    performance_pass = correctness_pass and all(size_passes) and small_p95_pass
    result = {
        "schema": "djinn.storage-native-publication-v2/result-v1",
        "protocol_commit": "4f5d466",
        "implementation_commit": "8cf1525",
        "complete_harness_commit": "dbcdbf7",
        "correctness_and_nonvacuity": (
            "PASS" if correctness_pass else "INDETERMINATE_CORRECTNESS"
        ),
        "verdict": (
            "PASS_V2_PERFORMANCE" if performance_pass
            else ("FAIL_V2_PERFORMANCE" if correctness_pass
                  else "INDETERMINATE_CORRECTNESS")
        ),
        "small_p95_pass": bool(small_p95_pass),
        "problems": sorted(set(problems)),
        "summaries": summaries,
        "raw_files": 60,
        "scope": "single-host persistent loopback P2 mechanism result",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0 if correctness_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
