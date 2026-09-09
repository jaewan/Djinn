#!/usr/bin/env python3
"""Strict offline finalizer for binary transport protocol v1.2.

This program validates a complete raw campaign before calculating frozen
endpoints.  Request samples are never pooled across process runs: all reported
medians use the paired process run as the replication unit.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.asplos_guarded_capsule_binary_transport_benchmark import (
    ARMS,
    MIN_MEASURED_TRANSFERS,
    PAYLOAD_SIZES,
    PHASE_TIMINGS,
    PROTOCOL_COMMIT,
    _request_id,
    atomic_write_new,
    paired_arm_order,
)


RUN_SCHEMA = "djinn.guarded-capsule-binary-transport/process-run-v1.2"
FINAL_SCHEMA = "djinn.guarded-capsule-binary-transport/final-v1.2"
CORRECTNESS_SCHEMA = "djinn.guarded-capsule-binary-transport/correctness-v1.2"
REQUIRED_RUNS = 5
WIRE_LIMIT = 1.05
CPU_BINARY_LIMIT_FRACTION = 0.75
THRESHOLD_SIZES = tuple(size for size in PAYLOAD_SIZES if size >= 1024**2)
CORRECTNESS_PLANTS = (
    "cpu_tree_round_trip",
    "alias_stride_offset_round_trip",
    "empty_request_id_refusal",
    "replay_and_changed_content_refusal",
    "unknown_capsule_refusal",
    "partial_storage_consent",
    "malformed_and_truncated_frames",
    "zero_quota_pre_body_refusal",
    "disconnect_after_commit_replay",
)


class CampaignValidationError(ValueError):
    """Raw campaign structure or arithmetic is not scientifically admissible."""


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise CampaignValidationError(f"{path} must be an object")
    return value


def _list(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise CampaignValidationError(f"{path} must be a list")
    return value


def _integer(value: Any, path: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CampaignValidationError(f"{path} must be an integer")
    if value < (1 if positive else 0):
        raise CampaignValidationError(f"{path} is outside its non-negative bound")
    return value


def _finite_number(value: Any, path: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CampaignValidationError(f"{path} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < (0.0 if not positive else 1e-300):
        raise CampaignValidationError(f"{path} must be finite and bounded")
    return result


def _uuid(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise CampaignValidationError(f"{path} must be a UUID string")
    try:
        parsed = uuid.UUID(value)
    except ValueError as exc:
        raise CampaignValidationError(f"{path} is not a UUID") from exc
    if str(parsed) != value:
        raise CampaignValidationError(f"{path} is not canonical")
    return value


def validate_correctness_evidence(value: Mapping[str, Any]) -> dict[str, bool | None]:
    if value.get("schema") != CORRECTNESS_SCHEMA:
        raise CampaignValidationError("correctness evidence schema mismatch")
    if value.get("protocol_commit") != PROTOCOL_COMMIT:
        raise CampaignValidationError("correctness evidence protocol mismatch")
    plants = _mapping(value.get("plants"), "correctness.plants")
    if set(plants) != set(CORRECTNESS_PLANTS):
        raise CampaignValidationError("correctness evidence plant set is not exact")
    result: dict[str, bool | None] = {}
    for name in CORRECTNESS_PLANTS:
        status = plants[name]
        if status not in (True, False, None):
            raise CampaignValidationError(f"correctness plant {name} has invalid status")
        result[name] = status
    return result


def _validate_sample(
    sample: Mapping[str, Any], *, path: str,
) -> dict[str, float]:
    if sample.get("correct") is not True:
        raise CampaignValidationError(f"{path}.correct must be true")
    if sample.get("receipt_replayed") is not False:
        raise CampaignValidationError(f"{path} entered replay")
    request = _mapping(sample.get("request"), f"{path}.request")
    reply = _mapping(sample.get("reply"), f"{path}.reply")
    combined = _mapping(sample.get("combined"), f"{path}.combined")
    values = {}
    for label, direction in (("request", request), ("reply", reply)):
        raw = _integer(direction.get("raw_tensor_bytes"), f"{path}.{label}.raw")
        manifest = _integer(
            direction.get("manifest_bytes"), f"{path}.{label}.manifest",
            positive=True,
        )
        denominator = _integer(
            direction.get("denominator_bytes"), f"{path}.{label}.denominator",
            positive=True,
        )
        framed = _integer(
            direction.get("framed_bytes"), f"{path}.{label}.framed", positive=True,
        )
        if denominator != raw + manifest:
            raise CampaignValidationError(f"{path}.{label} denominator arithmetic failed")
        values[f"{label}_ratio"] = framed / denominator
    combined_denominator = _integer(
        combined.get("denominator_bytes"), f"{path}.combined.denominator", positive=True,
    )
    combined_framed = _integer(
        combined.get("framed_bytes"), f"{path}.combined.framed", positive=True,
    )
    if combined_denominator != (
        request["denominator_bytes"] + reply["denominator_bytes"]
    ):
        raise CampaignValidationError(f"{path} used a one-way combined denominator")
    if combined_framed != request["framed_bytes"] + reply["framed_bytes"]:
        raise CampaignValidationError(f"{path} combined framed-byte arithmetic failed")
    values["combined_ratio"] = combined_framed / combined_denominator
    values["latency_ns"] = _finite_number(
        sample.get("wall_latency_ns"), f"{path}.wall_latency_ns", positive=True,
    )
    values["execute_cpu_ns"] = _finite_number(
        sample.get("execute_interval_process_cpu_ns"),
        f"{path}.execute_interval_process_cpu_ns",
    )
    phases = _mapping(sample.get("internal_phase_timings"), f"{path}.phases")
    if set(phases) != set(PHASE_TIMINGS) or set(phases.values()) != {"UNAVAILABLE"}:
        raise CampaignValidationError(f"{path} relabels unavailable internal phases")
    if not isinstance(sample.get("request_id"), str) or not sample["request_id"]:
        raise CampaignValidationError(f"{path}.request_id is missing")
    return values


def _validate_arm(
    arm: Mapping[str, Any], *, payload_bytes: int, run_index: int, arm_name: str,
    expected_transfers: int,
) -> dict[str, Any]:
    path = f"run[{payload_bytes},{run_index}].{arm_name}"
    if arm.get("arm") != arm_name or arm.get("payload_bytes") != payload_bytes:
        raise CampaignValidationError(f"{path} arm/payload identity mismatch")
    if arm.get("run_index") != run_index:
        raise CampaignValidationError(f"{path} run identity mismatch")
    if arm.get("client_server_pids_distinct") is not True:
        raise CampaignValidationError(f"{path} client/server PIDs are not distinct")
    if arm.get("client_server_uuids_distinct") is not True:
        raise CampaignValidationError(f"{path} client/server UUIDs are not distinct")
    client_pid = _integer(arm.get("client_pid"), f"{path}.client_pid", positive=True)
    server_pid = _integer(arm.get("server_pid"), f"{path}.server_pid", positive=True)
    if client_pid == server_pid:
        raise CampaignValidationError(f"{path} reused an endpoint PID")
    client_uuid = _uuid(arm.get("client_process_uuid"), f"{path}.client_uuid")
    server_uuid = _uuid(arm.get("server_process_uuid"), f"{path}.server_uuid")
    if client_uuid == server_uuid:
        raise CampaignValidationError(f"{path} reused an endpoint UUID")
    if _integer(arm.get("client_connection_count"), f"{path}.connections") != 1:
        raise CampaignValidationError(f"{path} did not use one persistent connection")
    if arm.get("listener_closed_after_stop") is not True:
        raise CampaignValidationError(f"{path} listener remained open")
    shutdown = _mapping(arm.get("server_shutdown"), f"{path}.shutdown")
    if _integer(shutdown.get("active_connections_after_close"), f"{path}.active") != 0:
        raise CampaignValidationError(f"{path} leaked an active connection")
    if _integer(shutdown.get("inflight_raw_bytes_after_close"), f"{path}.inflight") != 0:
        raise CampaignValidationError(f"{path} leaked in-flight bytes")
    client_threads_before = _integer(
        arm.get("thread_count_before"), f"{path}.client_threads_before", positive=True,
    )
    client_threads_after = _integer(
        arm.get("thread_count_after"), f"{path}.client_threads_after", positive=True,
    )
    server_threads_before = _integer(
        shutdown.get("thread_count_before"), f"{path}.server_threads_before", positive=True,
    )
    server_threads_after = _integer(
        shutdown.get("thread_count_after_close"),
        f"{path}.server_threads_after", positive=True,
    )
    if client_threads_after > client_threads_before or server_threads_after > server_threads_before:
        raise CampaignValidationError(f"{path} leaked endpoint threads")
    client_rss_before = _integer(
        arm.get("rss_before_measured_bytes"), f"{path}.client_rss_before", positive=True,
    )
    client_rss_after = _integer(
        arm.get("rss_after_measured_bytes"), f"{path}.client_rss_after", positive=True,
    )
    server_rss_before = _integer(
        shutdown.get("measurement_rss_before_bytes"),
        f"{path}.server_rss_before", positive=True,
    )
    server_rss_after = _integer(
        shutdown.get("measurement_rss_after_bytes"),
        f"{path}.server_rss_after", positive=True,
    )
    for label, before, after in (
        ("client", client_rss_before, client_rss_after),
        ("server", server_rss_before, server_rss_after),
    ):
        allowance = max(16 * 1024 * 1024, int(0.05 * before))
        if after - before > allowance:
            raise CampaignValidationError(
                f"{path} {label} endpoint RSS growth exceeded bounded allowance"
            )
    client_hwm = _integer(
        arm.get("process_high_water_rss_bytes"), f"{path}.client_hwm", positive=True,
    )
    server_hwm = _integer(
        arm.get("server_process_high_water_rss_bytes"),
        f"{path}.server_hwm", positive=True,
    )
    if client_hwm < max(client_rss_before, client_rss_after):
        raise CampaignValidationError(f"{path} client RSS high-water is inconsistent")
    if server_hwm < max(server_rss_before, server_rss_after):
        raise CampaignValidationError(f"{path} server RSS high-water is inconsistent")
    if _integer(arm.get("pinned_host_bytes"), f"{path}.pinned") != 0:
        raise CampaignValidationError(f"{path} CPU codec run used pinned bytes")
    if arm.get("pinned_host_bytes_basis") != "CPU_CODEC_RUN_NO_PINNED_ALLOCATION":
        raise CampaignValidationError(f"{path} pinned-memory basis is missing")
    cuda = _mapping(arm.get("cuda_metrics"), f"{path}.cuda")
    if (
        cuda.get("basis") != "CPU_CODEC_RUN_CUDA_HIDDEN"
        or _integer(cuda.get("allocated_bytes"), f"{path}.cuda_allocated") != 0
        or _integer(cuda.get("reserved_bytes"), f"{path}.cuda_reserved") != 0
    ):
        raise CampaignValidationError(f"{path} is not a CUDA-hidden CPU codec run")
    cpu = _mapping(arm.get("endpoint_process_cpu_ns"), f"{path}.cpu")
    client_cpu = _integer(cpu.get("client"), f"{path}.client_cpu", positive=True)
    server_cpu = _integer(cpu.get("server"), f"{path}.server_cpu", positive=True)
    summed_cpu = _integer(cpu.get("summed"), f"{path}.summed_cpu", positive=True)
    if summed_cpu != client_cpu + server_cpu:
        raise CampaignValidationError(f"{path} endpoint CPU does not sum")
    if shutdown.get("measurement_process_cpu_ns") != server_cpu:
        raise CampaignValidationError(f"{path} server CPU record disagrees")
    if shutdown.get("process_uuid") != server_uuid:
        raise CampaignValidationError(f"{path} server shutdown UUID disagrees")
    unavailable_network = arm.get("unavailable_network_metrics")
    if unavailable_network != [
        "tcp_ip_bytes", "retransmission_bytes", "kernel_stack_bytes",
    ]:
        raise CampaignValidationError(f"{path} network non-claims drifted")
    samples = _list(arm.get("samples"), f"{path}.samples")
    if len(samples) != expected_transfers:
        raise CampaignValidationError(f"{path} measured-transfer count disagrees")
    ids: set[str] = set()
    sample_metrics = []
    directional_identity = None
    for index, raw_sample in enumerate(samples):
        sample = _mapping(raw_sample, f"{path}.samples[{index}]")
        metrics = _validate_sample(sample, path=f"{path}.samples[{index}]")
        request_id = str(sample["request_id"])
        if request_id != _request_id(run_index, index):
            raise CampaignValidationError(f"{path} request ID width/order drifted")
        if request_id in ids:
            raise CampaignValidationError(f"{path} reused a measured request ID")
        ids.add(request_id)
        identity = tuple(
            int(sample[direction][field])
            for direction in ("request", "reply")
            for field in (
                "raw_tensor_bytes", "manifest_bytes", "denominator_bytes",
            )
        )
        if identity[0] != payload_bytes or identity[3] != payload_bytes:
            raise CampaignValidationError(f"{path} raw payload size drifted")
        if directional_identity is None:
            directional_identity = identity
        elif identity != directional_identity:
            raise CampaignValidationError(
                f"{path} representative directional denominator drifted"
            )
        sample_metrics.append(metrics)
    primary_client_cpu = sum(int(item["execute_cpu_ns"]) for item in sample_metrics)
    if primary_client_cpu != client_cpu:
        raise CampaignValidationError(f"{path} primary client CPU includes oracle work")
    block_cpu = _integer(
        arm.get("client_block_process_cpu_ns"), f"{path}.client_block_cpu", positive=True,
    )
    if block_cpu < client_cpu:
        raise CampaignValidationError(f"{path} block CPU is below execute-interval CPU")
    return {
        "client_uuid": client_uuid,
        "cpu_ns": summed_cpu,
        "latency_run_median_ns": statistics.median(
            item["latency_ns"] for item in sample_metrics
        ),
        "ratios": {
            label: [item[f"{label}_ratio"] for item in sample_metrics]
            for label in ("request", "reply", "combined")
        },
        "server_uuid": server_uuid,
    }


def validate_campaign(records: Sequence[Mapping[str, Any]]) -> dict[int, dict[int, Any]]:
    if len(records) != len(PAYLOAD_SIZES) * REQUIRED_RUNS:
        raise CampaignValidationError("campaign must contain exactly 5 runs per size")
    by_size: dict[int, dict[int, Any]] = {size: {} for size in PAYLOAD_SIZES}
    environment_identity = None
    run_uuids: set[str] = set()
    process_uuids: set[str] = set()
    for record in records:
        if record.get("schema") != RUN_SCHEMA:
            raise CampaignValidationError("run schema mismatch")
        if record.get("protocol_commit") != PROTOCOL_COMMIT:
            raise CampaignValidationError("run protocol mismatch")
        if record.get("interpretation") != "RAW_PROSPECTIVE_RECORD_NO_COMPARATIVE_VERDICT":
            raise CampaignValidationError("run interpretation marker mismatch")
        payload_bytes = _integer(record.get("payload_bytes"), "payload_bytes", positive=True)
        run_index = _integer(record.get("run_index"), "run_index")
        if payload_bytes not in by_size or run_index not in range(REQUIRED_RUNS):
            raise CampaignValidationError("unexpected payload size or run index")
        if run_index in by_size[payload_bytes]:
            raise CampaignValidationError("duplicate size/run record")
        transfers = _integer(record.get("transfers"), "transfers")
        if transfers < MIN_MEASURED_TRANSFERS:
            raise CampaignValidationError("run has too few transfers")
        _integer(record.get("warmups"), "warmups", positive=True)
        run_uuid = _uuid(record.get("run_uuid"), "run_uuid")
        if run_uuid in run_uuids:
            raise CampaignValidationError("campaign reused a run UUID")
        run_uuids.add(run_uuid)
        provenance = _mapping(record.get("provenance"), "provenance")
        for key in ("hostname", "python_executable"):
            if not isinstance(provenance.get(key), str) or not provenance[key]:
                raise CampaignValidationError(f"provenance.{key} is missing")
        _integer(provenance.get("pid"), "provenance.pid", positive=True)
        environment = _mapping(record.get("environment"), "environment")
        identity = (
            environment.get("placement"), environment.get("python"),
            environment.get("torch"), provenance.get("hostname"),
            provenance.get("python_executable"), record.get("transfers"),
            record.get("warmups"),
        )
        if identity[0] != "SEPARATE_FRESH_PROCESSES_LOOPBACK":
            raise CampaignValidationError("campaign placement is not loopback processes")
        if environment_identity is None:
            environment_identity = identity
        elif identity != environment_identity:
            raise CampaignValidationError("campaign environment/configuration drifted")
        expected_order = list(paired_arm_order(run_index))
        if record.get("arm_order") != expected_order:
            raise CampaignValidationError("paired arm order did not alternate")
        arms = _list(record.get("arms"), "arms")
        if [arm.get("arm") for arm in arms if isinstance(arm, Mapping)] != expected_order:
            raise CampaignValidationError("arm records do not follow declared order")
        if len(arms) != len(ARMS):
            raise CampaignValidationError("run must contain exactly two arms")
        validated_arms = {}
        for raw_arm in arms:
            arm = _mapping(raw_arm, "arm")
            arm_name = arm.get("arm")
            if arm_name not in ARMS or arm_name in validated_arms:
                raise CampaignValidationError("duplicate or unknown arm")
            validated = _validate_arm(
                arm, payload_bytes=payload_bytes, run_index=run_index,
                arm_name=str(arm_name), expected_transfers=transfers,
            )
            for process_uuid in (validated["client_uuid"], validated["server_uuid"]):
                if process_uuid in process_uuids:
                    raise CampaignValidationError("campaign reused a process UUID")
                process_uuids.add(process_uuid)
            validated_arms[str(arm_name)] = validated
        by_size[payload_bytes][run_index] = validated_arms
    for size, runs in by_size.items():
        if set(runs) != set(range(REQUIRED_RUNS)):
            raise CampaignValidationError(f"payload size {size} lacks exact run indices")
    return by_size


def finalize_campaign(
    records: Sequence[Mapping[str, Any]], correctness: Mapping[str, Any],
) -> dict[str, Any]:
    plants = validate_correctness_evidence(correctness)
    validated = validate_campaign(records)
    size_results = {}
    any_threshold_failure = False
    any_indeterminate = any(value is None for value in plants.values())
    if any(value is False for value in plants.values()):
        any_threshold_failure = True
    for size in PAYLOAD_SIZES:
        runs = validated[size]
        per_run = []
        for run_index in range(REQUIRED_RUNS):
            binary = runs[run_index]["binary"]
            control = runs[run_index]["json_base64"]
            per_run.append({
                "binary_cpu_ns": binary["cpu_ns"],
                "binary_latency_median_ns": binary["latency_run_median_ns"],
                "binary_wire_ratio_medians": {
                    key: statistics.median(values)
                    for key, values in binary["ratios"].items()
                },
                "json_cpu_ns": control["cpu_ns"],
                "json_latency_median_ns": control["latency_run_median_ns"],
                "run_index": run_index,
            })
        binary_cpu_values = [item["binary_cpu_ns"] for item in per_run]
        json_cpu_values = [item["json_cpu_ns"] for item in per_run]
        binary_cpu_median = statistics.median(binary_cpu_values)
        json_cpu_median = statistics.median(json_cpu_values)
        wire_pass = all(
            ratio <= WIRE_LIMIT
            for run in runs.values()
            for values in run["binary"]["ratios"].values()
            for ratio in values
        )
        cpu_pass = (
            binary_cpu_median <= CPU_BINARY_LIMIT_FRACTION * json_cpu_median
            and all(binary_cpu_values[index] < json_cpu_values[index]
                    for index in range(REQUIRED_RUNS))
        )
        threshold_applicable = size in THRESHOLD_SIZES
        if threshold_applicable and not (wire_pass and cpu_pass):
            any_threshold_failure = True
        size_results[str(size)] = {
            "binary_cpu_process_run_median_ns": binary_cpu_median,
            "cpu_binary_fraction_of_json": binary_cpu_median / json_cpu_median,
            "cpu_pass": cpu_pass if threshold_applicable else "NOT_APPLICABLE",
            "json_cpu_process_run_median_ns": json_cpu_median,
            "latency_binary_process_run_median_ns": statistics.median(
                item["binary_latency_median_ns"] for item in per_run
            ),
            "latency_json_process_run_median_ns": statistics.median(
                item["json_latency_median_ns"] for item in per_run
            ),
            "latency_threshold": "UNAVAILABLE",
            "per_process_run": per_run,
            "threshold_applicable": threshold_applicable,
            "wire_pass": wire_pass if threshold_applicable else "NOT_APPLICABLE",
        }
    if any_threshold_failure:
        verdict = "FAIL"
    elif any_indeterminate:
        verdict = "INDETERMINATE"
    else:
        verdict = "PASS"
    return {
        "correctness_plants": plants,
        "decision": verdict,
        "interpretation": "LOOPBACK_CODEC_ONLY_NO_APPLICATION_OR_NETWORK_CLAIM",
        "protocol_commit": PROTOCOL_COMMIT,
        "replication_unit": "PAIRED_PROCESS_RUN",
        "schema": FINAL_SCHEMA,
        "sizes": size_results,
        "thresholds": {
            "cpu_binary_fraction_of_json_max": CPU_BINARY_LIMIT_FRACTION,
            "paired_cpu_requires_binary_below_json_in_all_runs": True,
            "wire_ratio_max": WIRE_LIMIT,
        },
    }


def load_records(input_dir: Path) -> list[Mapping[str, Any]]:
    paths = sorted(input_dir.glob("raw_*_run_*.json"))
    return [json.loads(path.read_text()) for path in paths]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--correctness-evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = load_records(args.input_dir)
    correctness = json.loads(args.correctness_evidence.read_text())
    result = finalize_campaign(records, correctness)
    atomic_write_new(args.output, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
