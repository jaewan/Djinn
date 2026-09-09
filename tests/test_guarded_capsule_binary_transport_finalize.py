"""Synthetic decision and invalidity plants for the v1.2 finalizer."""

from __future__ import annotations

import copy
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from scripts.asplos_guarded_capsule_binary_transport_benchmark import (
    PAYLOAD_SIZES,
    PHASE_TIMINGS,
    PROTOCOL_COMMIT,
    _request_id,
    paired_arm_order,
)
from scripts.asplos_guarded_capsule_binary_transport_finalize import (
    CORRECTNESS_PLANTS,
    CORRECTNESS_SCHEMA,
    RUN_SCHEMA,
    CampaignValidationError,
    finalize_campaign,
)


NAMESPACE = uuid.UUID("4bbcb4d3-977b-4dfd-a0d4-940ae743ce2b")


def test_finalizer_direct_cli_is_importable():
    script = Path(__file__).resolve().parents[1] / "scripts" / (
        "asplos_guarded_capsule_binary_transport_finalize.py"
    )
    completed = subprocess.run(
        [sys.executable, str(script), "--help"],
        text=True, capture_output=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr


def _uuid(token: str) -> str:
    return str(uuid.uuid5(NAMESPACE, token))


def _sample(*, size: int, run: int, index: int, arm: str):
    denominator = size + 100
    ratio = 1.02 if arm == "binary" else 1.35
    framed = int(denominator * ratio)
    return {
        "combined": {
            "denominator_bytes": 2 * denominator,
            "framed_bytes": 2 * framed,
        },
        "correct": True,
        "execute_interval_process_cpu_ns": 10,
        "internal_phase_timings": {key: "UNAVAILABLE" for key in PHASE_TIMINGS},
        "reply": {
            "denominator_bytes": denominator, "framed_bytes": framed,
            "manifest_bytes": 100, "raw_tensor_bytes": size,
        },
        "receipt_replayed": False,
        "request": {
            "denominator_bytes": denominator, "framed_bytes": framed,
            "manifest_bytes": 100, "raw_tensor_bytes": size,
        },
        "request_id": _request_id(run, index),
        "wall_latency_ns": 100 if arm == "binary" else 120,
    }


def _arm(*, size: int, run: int, arm: str, ordinal: int):
    client_cpu = 200
    server_cpu = 500 if arm == "binary" else 800
    client_pid = 10_000 + size // 1024 + run * 10 + ordinal * 2
    server_pid = client_pid + 1
    client_uuid = _uuid(f"client-{size}-{run}-{arm}")
    server_uuid = _uuid(f"server-{size}-{run}-{arm}")
    return {
        "arm": arm,
        "client_block_process_cpu_ns": 300,
        "client_connection_count": 1,
        "client_execute_process_cpu_ns": client_cpu,
        "client_pid": client_pid,
        "client_process_uuid": client_uuid,
        "client_server_pids_distinct": True,
        "client_server_uuids_distinct": True,
        "cuda_metrics": {
            "allocated_bytes": 0, "basis": "CPU_CODEC_RUN_CUDA_HIDDEN",
            "reserved_bytes": 0,
        },
        "endpoint_process_cpu_ns": {
            "client": client_cpu, "server": server_cpu,
            "summed": client_cpu + server_cpu,
        },
        "listener_closed_after_stop": True,
        "payload_bytes": size,
        "pinned_host_bytes": 0,
        "pinned_host_bytes_basis": "CPU_CODEC_RUN_NO_PINNED_ALLOCATION",
        "process_high_water_rss_bytes": 1_100_000,
        "rss_after_measured_bytes": 1_000_000,
        "rss_before_measured_bytes": 1_000_000,
        "run_index": run,
        "samples": [
            _sample(size=size, run=run, index=index, arm=arm)
            for index in range(20)
        ],
        "server_pid": server_pid,
        "server_process_high_water_rss_bytes": 1_100_000,
        "server_process_uuid": server_uuid,
        "server_shutdown": {
            "active_connections_after_close": 0,
            "inflight_raw_bytes_after_close": 0,
            "measurement_process_cpu_ns": server_cpu,
            "measurement_rss_after_bytes": 1_000_000,
            "measurement_rss_before_bytes": 1_000_000,
            "process_uuid": server_uuid,
            "thread_count_after_close": 1,
            "thread_count_before": 1,
        },
        "thread_count_after": 1,
        "thread_count_before": 1,
        "unavailable_network_metrics": [
            "tcp_ip_bytes", "retransmission_bytes", "kernel_stack_bytes",
        ],
    }


def _records():
    records = []
    for size in PAYLOAD_SIZES:
        for run in range(5):
            order = paired_arm_order(run)
            arms_by_name = {
                arm: _arm(size=size, run=run, arm=arm, ordinal=index)
                for index, arm in enumerate(order)
            }
            records.append({
                "arm_order": list(order),
                "arms": [arms_by_name[arm] for arm in order],
                "environment": {
                    "placement": "SEPARATE_FRESH_PROCESSES_LOOPBACK",
                    "python": "3.11.synthetic", "torch": "2.8.synthetic",
                },
                "interpretation": "RAW_PROSPECTIVE_RECORD_NO_COMPARATIVE_VERDICT",
                "payload_bytes": size,
                "protocol_commit": PROTOCOL_COMMIT,
                "provenance": {
                    "hostname": "synthetic-host", "pid": 9000 + run,
                    "python_executable": "/synthetic/python",
                },
                "run_index": run,
                "run_uuid": _uuid(f"run-{size}-{run}"),
                "schema": RUN_SCHEMA,
                "transfers": 20,
                "warmups": 3,
            })
    return records


def _correctness(value=True):
    return {
        "schema": CORRECTNESS_SCHEMA,
        "protocol_commit": PROTOCOL_COMMIT,
        "plants": {name: value for name in CORRECTNESS_PLANTS},
    }


def test_synthetic_positive_uses_process_run_medians_and_passes():
    result = finalize_campaign(_records(), _correctness())
    assert result["decision"] == "PASS"
    assert result["replication_unit"] == "PAIRED_PROCESS_RUN"
    assert result["sizes"][str(1024)]["cpu_pass"] == "NOT_APPLICABLE"
    assert result["sizes"][str(1024**2)]["cpu_binary_fraction_of_json"] == 0.7
    assert len(result["sizes"][str(1024**2)]["per_process_run"]) == 5


def test_synthetic_threshold_failure_is_fail_not_indeterminate():
    records = _records()
    target = next(record for record in records if record["payload_bytes"] == 1024**2)
    binary = next(arm for arm in target["arms"] if arm["arm"] == "binary")
    # The across-run median still passes, but one paired run does not favor
    # binary. The frozen all-five condition must independently fail.
    binary["endpoint_process_cpu_ns"]["server"] = 900
    binary["endpoint_process_cpu_ns"]["summed"] = 1100
    binary["server_shutdown"]["measurement_process_cpu_ns"] = 900
    assert finalize_campaign(records, _correctness())["decision"] == "FAIL"


def test_synthetic_unresolved_correctness_plant_is_indeterminate():
    evidence = _correctness()
    evidence["plants"][CORRECTNESS_PLANTS[0]] = None
    assert finalize_campaign(_records(), evidence)["decision"] == "INDETERMINATE"


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda records: records.pop(), "exactly 5 runs"),
        (
            lambda records: records[0]["arms"][0]["samples"][0]["combined"].update(
                denominator_bytes=1
            ),
            "one-way combined denominator",
        ),
        (
            lambda records: records[0]["arms"][0].update(
                client_server_pids_distinct=False
            ),
            "PIDs are not distinct",
        ),
        (
            lambda records: records[0]["arms"][0]["server_shutdown"].update(
                inflight_raw_bytes_after_close=1
            ),
            "in-flight bytes",
        ),
        (
            lambda records: records[0]["arms"][0]["samples"][1].update(
                request_id=records[0]["arms"][0]["samples"][0]["request_id"]
            ),
            "width/order drifted",
        ),
    ],
)
def test_strict_campaign_gate_rejects_invalid_records(mutate, match):
    records = _records()
    mutate(records)
    with pytest.raises(CampaignValidationError, match=match):
        finalize_campaign(records, _correctness())


def test_rss_growth_and_nonfinite_latency_are_rejected():
    records = _records()
    records[0]["arms"][0]["rss_after_measured_bytes"] += 32 * 1024 * 1024
    with pytest.raises(CampaignValidationError, match="RSS growth exceeded"):
        finalize_campaign(records, _correctness())
    records = _records()
    records[0]["arms"][0]["samples"][0]["wall_latency_ns"] = float("nan")
    with pytest.raises(CampaignValidationError, match="finite"):
        finalize_campaign(records, _correctness())
