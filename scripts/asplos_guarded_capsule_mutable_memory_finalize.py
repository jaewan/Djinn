#!/usr/bin/env python3
"""Strict validator/finalizer for committed v1.1 raw memory records."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from pathlib import Path
from typing import Any, Iterable

SCHEMA = "djinn.mutable-memory.raw/v1"
PROTOCOL_COMMIT = "5331a9a"
REPETITIONS = 5
WARMUPS = 2
BOUNDARIES = 20
ARMS = ("native", "capsule_clear", "capsule_retain")
BASE_PROTOCOL_COMMIT = "9963008"
ARM_ORDERS = (
    ("capsule_clear", "capsule_retain", "native"),
    ("capsule_retain", "native", "capsule_clear"),
    ("native", "capsule_clear", "capsule_retain"),
)


def _load(paths: Iterable[Path]) -> list[dict[str, Any]]:
    records = []
    for path in paths:
        value = json.loads(path.read_text(), parse_constant=lambda value: (_ for _ in ()).throw(
            ValueError(f"non-finite JSON constant {value}")
        ))
        value["_source"] = str(path)
        records.append(value)
    return records


def _assert_finite(value: Any, path: str = "root") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite number at {path}")
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_finite(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_finite(item, f"{path}[{index}]")


def _expected_position(repetition: int, arm: str) -> int:
    return ARM_ORDERS[repetition % len(ARM_ORDERS)].index(arm)


def _expected_launch_sequence() -> list[tuple[str, int, int]]:
    sequence = [("word_lm_effect_gate", 0, 0)]
    for repetition in range(REPETITIONS):
        for position, arm in enumerate(ARM_ORDERS[repetition % len(ARM_ORDERS)]):
            sequence.append(({
                "native": "word_lm_memory",
                "capsule_clear": "word_lm_memory",
                "capsule_retain": "word_lm_memory",
            }[arm], repetition, position))
    sequence.extend(
        ("resnet18_effect_gate", repetition, 0)
        for repetition in range(REPETITIONS)
    )
    return sequence


def _validate_metadata(record: dict[str, Any]) -> None:
    for key in (
        "run_uuid", "pid", "process_start_ticks", "environment", "gpu",
        "gpu_lock", "campaign", "base_protocol_commit",
    ):
        if key not in record:
            raise ValueError(f"missing {key}: {record.get('_source')}")
    if not record["gpu_lock"].get("held_for_complete_cuda_lifetime", False):
        raise ValueError("GPU lock was not held for complete CUDA lifetime")
    if record["gpu"].get("other_compute_processes"):
        raise ValueError("competing GPU compute process observed")
    if not record["environment"].get("distribution_digest"):
        raise ValueError("environment digest absent")
    if not record["environment"].get("git_head"):
        raise ValueError("implementation commit absent")
    if record["base_protocol_commit"] != BASE_PROTOCOL_COMMIT:
        raise ValueError("base protocol binding mismatch")


def _validate_memory_record(record: dict[str, Any]) -> None:
    if record.get("warmups") != WARMUPS or record.get("measured_boundaries") != BOUNDARIES:
        raise ValueError("warm-up/boundary count drift")
    if len(record.get("boundaries", [])) != BOUNDARIES:
        raise ValueError("raw boundary count drift")
    if len(record.get("input_digests", [])) != BOUNDARIES:
        raise ValueError("input digest coverage drift")
    phases = {item.get("phase") for item in record.get("snapshots", [])}
    required = {
        "before_construction", "after_construction",
        "after_construction_peak_reset", "after_warmup_before_peak_reset",
        "after_warmup_peak_reset", "after_replay_probe_receipts_retained",
    }
    if not required <= phases or record.get("after_destruction", {}).get("phase") != "after_destruction":
        raise ValueError("required allocator/NVML phase missing")
    for snapshot in [*record["snapshots"], record["after_destruction"]]:
        for field in ("allocated", "max_allocated", "reserved", "max_reserved"):
            if field not in snapshot:
                raise ValueError(f"CUDA allocator field {field} missing")
        nvml = snapshot.get("nvml", {})
        if not nvml.get("available") or not {
            "device_total", "device_used", "process_used"
        } <= set(nvml):
            raise ValueError("NVML process/device memory snapshot unavailable")
        observation = snapshot.get("nvml_process_observation")
        if observation is None or observation.get("other_compute_processes"):
            raise ValueError("per-phase NVML competing-process observation absent or failed")
        if snapshot.get("pinned_memory") != "UNAVAILABLE_NO_PUBLIC_PROCESS_COUNTER":
            raise ValueError("pinned-memory availability must be explicit")
        if "rss_current_bytes" not in snapshot or "rss_peak_bytes" not in snapshot:
            raise ValueError("RSS snapshot missing")
    replay = record.get("replay", {})
    if record["arm"] == "native":
        if replay.get("supported") is not False:
            raise ValueError("native replay field mislabeled")
    else:
        if not (replay.get("replayed") and replay.get("output_equal")):
            raise ValueError("capsule replay check failed")
        if replay.get("disposition") != "NO_ACK_CLEANUP_API_RECEIPTS_RETAINED":
            raise ValueError("receipt retention/cleanup disposition omitted")
    for boundary in record["boundaries"]:
        after = boundary["after"]
        expected_peak = after["max_allocated"] - next(
            item["allocated"] for item in record["snapshots"]
            if item["phase"] == "after_warmup_peak_reset"
        )
        if boundary["peak_incremental_allocated"] != expected_peak:
            raise ValueError("peak incremental accounting mismatch")
        expected_residual = (
            boundary["peak_incremental_allocated"]
            - boundary["accounted_incremental_union_bytes"]
        )
        if boundary["residual_bytes"] != expected_residual:
            raise ValueError("residual accounting mismatch")
        denominator = after["max_allocated"]
        expected_fraction = abs(expected_residual) / denominator if denominator else 0.0
        if not math.isclose(
            boundary["absolute_residual_fraction_of_max_allocated"], expected_fraction,
            rel_tol=0.0, abs_tol=1e-15,
        ):
            raise ValueError("residual denominator mismatch")
        inventory = boundary["retained"]["inventory"]
        if inventory.get("unique_storage_count") != len(inventory.get("storages", [])):
            raise ValueError("physical-storage union inventory is inconsistent")


def validate_records(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    if not records:
        raise ValueError("no raw records")
    run_ids = []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        _assert_finite(record)
        if record.get("schema") != SCHEMA or record.get("protocol_commit") != PROTOCOL_COMMIT:
            raise ValueError(f"schema/protocol mismatch: {record.get('_source')}")
        _validate_metadata(record)
        run_ids.append(record["run_uuid"])
        grouped.setdefault(record["record_type"], []).append(record)
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("run UUID reused; processes are not independent records")
    process_identities = [
        (record["pid"], record["process_start_ticks"]) for record in records
    ]
    if len(process_identities) != len(set(process_identities)):
        raise ValueError("PID+process-start identity reused across fresh-process records")
    campaigns = {
        json.dumps({
            "uuid": item["campaign"]["uuid"],
            "start": item["campaign"]["start_utc"],
            "parent_pid": item["campaign"]["parent_pid"],
            "parent_ticks": item["campaign"]["parent_process_start_ticks"],
            "word_python": item["campaign"]["word_python"],
            "resnet_python": item["campaign"]["resnet_python"],
        }, sort_keys=True) for item in records
    }
    if len(campaigns) != 1:
        raise ValueError("records do not belong to one orchestrated campaign")
    indices = [item["campaign"]["launch_index"] for item in records]
    if sorted(indices) != list(range(len(records))):
        raise ValueError("campaign launch indices are missing or duplicated")
    actual_sequence = []
    for item in sorted(records, key=lambda row: row["campaign"]["launch_index"]):
        actual_sequence.append((
            item["record_type"], int(item.get("repetition", 0)),
            int(item.get("order_position", 0)),
        ))
    if actual_sequence != _expected_launch_sequence():
        raise ValueError("raw records do not follow the frozen actual launch sequence")
    if len(grouped.get("word_lm_effect_gate", [])) != 1:
        raise ValueError("exactly one dense word-LM observed-closure record is required")
    resnet = grouped.get("resnet18_effect_gate", [])
    if len(resnet) != REPETITIONS or sorted(item["repetition"] for item in resnet) != list(range(REPETITIONS)):
        raise ValueError("ResNet closure requires five fresh processes")
    for record in resnet:
        if len(record.get("warmup_audits", [])) != WARMUPS or len(record.get("audits", [])) != BOUNDARIES:
            raise ValueError("ResNet closure boundary coverage drift")
        if not record.get("body_source_digest") or not record.get("capsule_identity"):
            raise ValueError("ResNet code/capsule identity binding absent")
    memory = grouped.get("word_lm_memory", [])
    for arm in ARMS:
        arm_records = [record for record in memory if record.get("arm") == arm]
        if len(arm_records) != REPETITIONS:
            raise ValueError(f"{arm} requires {REPETITIONS} fresh processes")
        if sorted(record["repetition"] for record in arm_records) != list(range(REPETITIONS)):
            raise ValueError(f"{arm} repetitions must be 0..{REPETITIONS - 1}")
        for record in arm_records:
            if record.get("order_position") != _expected_position(record["repetition"], arm):
                raise ValueError("arm order does not alternate")
            _validate_memory_record(record)
    for population in (memory, resnet):
        if len({item["environment"]["distribution_digest"] for item in population}) != 1:
            raise ValueError("environment drift within application population")
        if len({item["environment"]["git_head"] for item in population}) != 1:
            raise ValueError("implementation drift within application population")
        if len({item["gpu"]["uuid"] for item in population}) != 1:
            raise ValueError("GPU identity drift within application population")
    word_population = [*memory, grouped["word_lm_effect_gate"][0]]
    if len({item["environment"]["distribution_digest"] for item in word_population}) != 1:
        raise ValueError("word effect/memory environment mismatch")
    if len({item["environment"]["git_head"] for item in word_population}) != 1:
        raise ValueError("word effect/memory implementation mismatch")
    if len({item["gpu"]["uuid"] for item in word_population}) != 1:
        raise ValueError("word effect/memory GPU mismatch")
    campaign = records[0]["campaign"]
    if any(
        str(Path(item["environment"]["executable"]).resolve()) != campaign["word_python"]
        for item in word_population
    ):
        raise ValueError("word records did not use the declared word Python")
    if any(
        str(Path(item["environment"]["executable"]).resolve()) != campaign["resnet_python"]
        for item in resnet
    ):
        raise ValueError("ResNet records did not use the isolated declared Python")
    return grouped


def _process_median(record, function):
    return statistics.median(function(item) for item in record["boundaries"])


def finalize(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped = validate_records(records)
    memory = grouped["word_lm_memory"]
    arms = {arm: [item for item in memory if item["arm"] == arm] for arm in ARMS}
    # Identical seeds/inputs require exact final values and topology across all arms/runs.
    oracles = {json.dumps(record["oracle"], sort_keys=True) for record in memory}
    if len(oracles) != 1:
        raise ValueError("native/clear/retain state oracle disagreement")
    input_sequences = {json.dumps(record["input_digests"], sort_keys=True) for record in memory}
    if len(input_sequences) != 1:
        raise ValueError("arm input content disagreement")
    loss_sequences = {json.dumps(record["losses"], sort_keys=True) for record in memory}
    if len(loss_sequences) != 1:
        raise ValueError("native/clear/retain loss trajectory disagreement")
    application_binds = {
        json.dumps(record["application_binds"], sort_keys=True) for record in memory
    }
    if len(application_binds) != 1:
        raise ValueError("word-LM application identity drift")
    capsule_effect_sequences = {
        json.dumps([{
            "guard": row["guard_digest"], "effect": row["effect_signature"],
            "changed": row["changed"],
        } for row in record["boundaries"]], sort_keys=True)
        for arm in ("capsule_clear", "capsule_retain")
        for record in arms[arm]
    }
    if len(capsule_effect_sequences) != 1:
        raise ValueError("capsule effect/guard sequence drift")

    effect = grouped["word_lm_effect_gate"][0]["characterization"]["observed_closure"]
    if effect.get("scope") != "OBSERVED_LOWER_BOUND_NOT_MAY_WRITE_PROOF":
        raise ValueError("word-LM D_obs mislabeled")
    parameter_bytes = statistics.median(
        record["boundaries"][0]["retained"]["inventory"]["category_unique_bytes"]["active_parameter"]
        for record in arms["capsule_clear"]
    )
    paired_differences = []
    for repetition in range(REPETITIONS):
        clear = next(item for item in arms["capsule_clear"] if item["repetition"] == repetition)
        retain = next(item for item in arms["capsule_retain"] if item["repetition"] == repetition)
        paired_differences.append(
            _process_median(retain, lambda row: row["after"]["allocated"])
            - _process_median(clear, lambda row: row["after"]["allocated"])
        )
    clear_inactive = [
        max(row["retained"]["inventory"]["category_unique_bytes"].get("inactive_grad", 0)
            for row in record["boundaries"])
        for record in arms["capsule_clear"]
    ]
    retain_inactive = [
        min(row["retained"]["inventory"]["category_unique_bytes"].get("inactive_grad", 0)
            for row in record["boundaries"])
        for record in arms["capsule_retain"]
    ]
    gradient_pass = bool(
        max(clear_inactive) == 0 and min(retain_inactive) > 0
        and statistics.median(paired_differences) >= 0.8 * parameter_bytes
    )
    residual_fractions = [
        row["absolute_residual_fraction_of_max_allocated"]
        for record in memory for row in record["boundaries"]
    ]
    detailed_breakdown = "PASS" if max(residual_fractions) <= 0.05 else "INDETERMINATE_RESIDUAL"
    cleanup_observations = []
    for record in memory:
        before = next(
            item for item in record["snapshots"] if item["phase"] == "before_construction"
        )
        after = record["after_destruction"]
        cleanup_observations.append({
            "arm": record["arm"], "repetition": record["repetition"],
            "allocated_delta": after["allocated"] - before["allocated"],
            "reserved_delta": after["reserved"] - before["reserved"],
            "nvml_process_delta": after["nvml"]["process_used"] - before["nvml"]["process_used"],
        })

    resnet_records = grouped["resnet18_effect_gate"]
    observed = [
        audit["characterization"]["observed_closure"]
        for record in resnet_records for audit in record["audits"]
    ]
    closure_identities = {
        json.dumps({
            "writes": item["logical_writes"], "schema": item["schema_writes"],
            "byte_only": item["byte_oracle_only_writes"],
            "D_obs": item["D_obs_bytes"], "S": item["S_bytes"],
        }, sort_keys=True) for item in observed
    }
    observed_stable = len(closure_identities) == 1 and all(
        record.get("closure_stable") for record in resnet_records
    )
    last = observed[-1]
    capsule_refusals = [record["capsule_probe"] for record in resnet_records]
    blockers = [
        "copy-all capsule cannot establish closure because training-mode BatchNorm is refused",
        "non-vacuity plant results are not bound into raw campaign records",
        "selective execution/fallback mechanism is intentionally not implemented",
    ]
    return {
        "status": "CONFIRMATORY_SUMMARY",
        "protocol_commit": PROTOCOL_COMMIT,
        "word_lm": {
            "D_obs_bytes": effect["D_obs_bytes"], "S_bytes": effect["S_bytes"],
            "D_obs_over_S": effect["D_obs_over_S"],
            # A large observed set is a valid lower bound on the may-write set.
            "dense_observed_lower_bound": effect["D_obs_over_S"] >= 0.95,
            "oracle_equal": True, "parameter_set_bytes": parameter_bytes,
            "inactive_grad_clear_bytes_per_process": clear_inactive,
            "inactive_grad_retain_bytes_per_process": retain_inactive,
            "paired_steady_allocated_difference_bytes": paired_differences,
            "inactive_gradient_release_pass": gradient_pass,
            "detailed_breakdown": detailed_breakdown,
            "maximum_residual_fraction": max(residual_fractions),
            "cleanup": {
                "status": "INDETERMINATE_NO_PROSPECTIVE_TOLERANCE",
                "snapshot_validation": "PASS",
                "observations": cleanup_observations,
            },
        },
        "resnet18": {
            "interpretation": "OBSERVED_LOWER_BOUND",
            "observed_closure_stable": observed_stable,
            "D_obs_over_S": last["D_obs_over_S"],
            "capsule_refusals": capsule_refusals,
            "selective_slot_authorized": False,
            "authorization_blockers": blockers,
            "random_init_mechanism_only": True,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = finalize(_load(args.raw))
    if args.output is None:
        print(json.dumps(result, sort_keys=True, indent=2))
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(
            args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644,
        )
        with os.fdopen(descriptor, "w") as stream:
            json.dump(result, stream, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
