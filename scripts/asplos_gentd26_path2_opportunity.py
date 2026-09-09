#!/usr/bin/env python3
"""Mechanical GenTD26 Path-2 cache/semantic opportunity screen."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from collections import OrderedDict, defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Iterable

SOURCE_COMMIT = "0d0f3f1efdbf1add6a7bcc63676eafbd1eb11f71"
CAPACITIES = (1, 2, 4, 8, 16, 32)
CACHE_ABS_THRESHOLD = 0.05
CACHE_REL_THRESHOLD = 0.10
ACTION_THRESHOLD = 0.05


def lru_misses(keys: Iterable[str], capacity: int) -> int:
    cache: OrderedDict[str, None] = OrderedDict()
    misses = 0
    for key in keys:
        if key in cache:
            cache.move_to_end(key)
            continue
        misses += 1
        if len(cache) == capacity:
            cache.popitem(last=False)
        cache[key] = None
    return misses


def belady_misses(keys: list[str], capacity: int) -> int:
    future: dict[str, deque[int]] = defaultdict(deque)
    for pos, key in enumerate(keys):
        future[key].append(pos)
    cache: set[str] = set()
    misses = 0
    infinity = len(keys) + 1
    for pos, key in enumerate(keys):
        assert future[key].popleft() == pos
        if key in cache:
            continue
        misses += 1
        if len(cache) == capacity:
            victim = max(cache, key=lambda item: future[item][0] if future[item] else infinity)
            cache.remove(victim)
        cache.add(key)
    return misses


def cache_metrics(keys: list[str], capacities: Iterable[int] = CAPACITIES) -> list[dict]:
    rows = []
    for capacity in capacities:
        lru = lru_misses(keys, capacity)
        oracle = belady_misses(keys, capacity)
        n = len(keys)
        absolute = (lru - oracle) / n if n else 0.0
        relative = (lru - oracle) / lru if lru else 0.0
        rows.append(
            {
                "capacity_logical_bases": capacity,
                "lru_misses": lru,
                "lru_miss_fraction": lru / n if n else 0.0,
                "belady_misses": oracle,
                "belady_miss_fraction": oracle / n if n else 0.0,
                "absolute_reduction_fraction": absolute,
                "relative_reduction_fraction": relative,
                "cache_dynamics_threshold_met": absolute >= CACHE_ABS_THRESHOLD
                and relative >= CACHE_REL_THRESHOLD,
            }
        )
    return rows


def classify(
    metrics: list[dict],
    *,
    observed_semantic_field: bool,
    semantic_action_fraction: float,
    exclusion_fraction: float = 0.0,
    ordering_ok: bool = True,
    source_revision_ok: bool = True,
    claimed_partition_joinable: bool = True,
) -> str:
    if (
        exclusion_fraction > 0.01
        or not ordering_ok
        or not source_revision_ok
        or (observed_semantic_field and not claimed_partition_joinable)
    ):
        return "INDETERMINATE_TRACE"
    consequential = any(row["cache_dynamics_threshold_met"] for row in metrics)
    if not consequential:
        return "NO_CONSEQUENTIAL_CACHE_DYNAMICS"
    if observed_semantic_field and semantic_action_fraction >= ACTION_THRESHOLD:
        return "SEMANTIC_ACTION_CANDIDATE"
    return "EXPLICIT_CACHE_ONLY"


def _git_revision(trace_root: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(trace_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load_requests(path: Path) -> tuple[list[tuple[datetime, int, str]], dict[str, int], str]:
    raw = path.read_bytes()
    reasons: dict[str, int] = defaultdict(int)
    admitted = []
    for row_number, row in enumerate(csv.DictReader(raw.decode("utf-8-sig").splitlines())):
        try:
            timestamp = datetime.fromisoformat(row["gmt_create"])
        except (KeyError, TypeError, ValueError):
            reasons["unparseable_timestamp"] += 1
            continue
        key = (row.get("checkpoint_model_version_id") or "").strip()
        if not key:
            reasons["missing_base_identity"] += 1
            continue
        try:
            count = int(row["num_lora"])
            if count < 0:
                raise ValueError
        except (KeyError, TypeError, ValueError):
            reasons["invalid_lora_count"] += 1
            continue
        admitted.append((timestamp, row_number, key))
    admitted.sort(key=lambda item: (item[0], item[1]))
    return admitted, dict(sorted(reasons.items())), hashlib.sha256(raw).hexdigest()


def run(trace_root: Path) -> dict:
    request_path = trace_root / "lora_request_trace.csv"
    requests, exclusions, source_sha256 = load_requests(request_path)
    source_rows = len(requests) + sum(exclusions.values())
    labels = sorted({item[2] for item in requests})
    mapping = {label: f"base/{rank:04d}" for rank, label in enumerate(labels)}
    keys = [mapping[item[2]] for item in requests]
    metrics = cache_metrics(keys)
    revision = _git_revision(trace_root)
    revision_ok = revision == SOURCE_COMMIT
    exclusion_fraction = sum(exclusions.values()) / source_rows if source_rows else 1.0

    # The released timestamped decision unit has no storage, version, or guard
    # field. Therefore no eligible semantic partition or differential is observed.
    observed = False
    semantic_action_fraction = 0.0
    verdict = classify(
        metrics,
        observed_semantic_field=observed,
        semantic_action_fraction=semantic_action_fraction,
        exclusion_fraction=exclusion_fraction,
        ordering_ok=True,
        source_revision_ok=revision_ok,
        claimed_partition_joinable=True,
    )
    return {
        "schema": "djinn-gentd26-path2-opportunity/v1",
        "source": {
            "name": "Alibaba GenTD26",
            "trace_root": str(trace_root),
            "expected_commit": SOURCE_COMMIT,
            "observed_commit": revision,
            "revision_ok": revision_ok,
            "request_file": "lora_request_trace.csv",
            "request_file_sha256": source_sha256,
        },
        "population": {
            "source_rows": source_rows,
            "admitted_requests": len(requests),
            "exclusions": exclusions,
            "exclusion_fraction": exclusion_fraction,
            "distinct_base_models": len(labels),
            "first_timestamp": requests[0][0].isoformat(sep=" ") if requests else None,
            "last_timestamp": requests[-1][0].isoformat(sep=" ") if requests else None,
            "duration_seconds": (requests[-1][0] - requests[0][0]).total_seconds()
            if requests else None,
        },
        "mapping": {
            "rule": "lexicographic anonymized base label -> zero-padded logical rank",
            "component_size_units": 1,
            "component_load_cost_units": 1,
            "mapping_sha256": hashlib.sha256(
                json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        },
        "field_inventory_on_timestamped_decision_unit": {
            "component_identity": True,
            "component_size": False,
            "component_load_cost": False,
            "storage_view_topology": False,
            "effect_or_storage_version": False,
            "execution_guard_identity": False,
            "request_to_component_action_join": False,
            "lora_identity": False,
            "lora_count_only": True,
        },
        "thresholds": {
            "cache_absolute_reduction_fraction": CACHE_ABS_THRESHOLD,
            "cache_relative_reduction_fraction": CACHE_REL_THRESHOLD,
            "semantic_action_fraction": ACTION_THRESHOLD,
        },
        "cache_metrics": metrics,
        "cache_dynamics_threshold_met_any_capacity": any(
            row["cache_dynamics_threshold_met"] for row in metrics
        ),
        "observed_semantic_partition": observed,
        "semantic_action_fraction": semantic_action_fraction,
        "verdict": verdict,
        "interpretation": (
            "The trace contains consequential cache dynamics, but every measurable "
            "residency opportunity in the timestamped request stream is reducible to "
            "explicit component identity and history. It supplies no joined storage, "
            "effect/version, or guard fact that can select a different physical action."
            if verdict == "EXPLICIT_CACHE_ONLY"
            else "See verdict and protocol stop rule."
        ),
        "claim_boundary": (
            "This is a normalized analytical reconstruction screen, not Alibaba "
            "semantic validation or an absolute performance result."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args.trace_root.resolve())
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    else:
        print(rendered, end="")
    return 0 if result["verdict"] != "INDETERMINATE_TRACE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
