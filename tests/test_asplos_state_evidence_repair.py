"""Regression tests for the repaired explicit-state experiment oracle."""

import importlib.util
import json
from pathlib import Path

import torch

from djinn.wire.traffic_accounting import (
    classify_message,
    frame_payload_sha256,
    record_application_frame,
    tensor_payload_bytes,
)
from djinn.wire.transport.protocol import MessageType


_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "asplos_state_baselines.py"
_SPEC = importlib.util.spec_from_file_location("asplos_state_baselines", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


def test_state_program_frames_are_state_management_traffic():
    assert classify_message(
        int(MessageType.EXECUTE_STATE_PROGRAM), direction="client_to_server"
    ) == "state_management"


def test_complete_checkpoint_detects_corruption_after_legacy_prefix():
    expected = torch.full((2_048,), 6.0, dtype=torch.float32)
    corrupted = expected.clone()
    corrupted[1_024] = 7.0

    receipt = _MODULE.exact_tensor_checkpoint(corrupted, expected)

    assert receipt["torch_equal_native_reference"] is False
    assert receipt["digest_matches_expected"] is False
    assert receipt["complete"] is False


def test_frame_digest_is_content_exact_and_chunk_boundary_safe():
    assert frame_payload_sha256(b"ab", b"c") == frame_payload_sha256(b"ab", b"c")
    assert frame_payload_sha256(b"ab", b"c") != frame_payload_sha256(b"a", b"bc")
    assert frame_payload_sha256(b"payload") != frame_payload_sha256(b"payloae")


def test_complete_checkpoint_records_canonical_metadata():
    expected = torch.full((32,), 6.0, dtype=torch.float32)

    receipt = _MODULE.exact_tensor_checkpoint(expected.clone(), expected)

    assert receipt["complete"] is True
    assert receipt["shape"] == [32]
    assert receipt["dtype"] == "torch.float32"
    assert receipt["stride"] == [1]
    assert receipt["layout"] == "torch.strided"
    assert receipt["element_count"] == 32


def test_traffic_reconciliation_rejects_one_sided_or_double_counted_frame():
    receipt = {
        "endpoint": "client",
        "direction": "client_to_server",
        "category": "state_management",
        "serialized_frame_bytes": 123,
        "logical_tensor_payload_bytes": 64,
    }
    server_receipt = {**receipt, "endpoint": "server"}

    reconciled = _MODULE.reconcile_traffic([receipt], [server_receipt])
    assert reconciled["reconciled"] is False  # response direction is missing

    complete_client = [receipt, {**receipt, "direction": "server_to_client"}]
    complete_server = [server_receipt, {**server_receipt, "direction": "server_to_client"}]
    assert _MODULE.reconcile_traffic(complete_client, complete_server)["reconciled"] is True

    double_counted_server = complete_server + [{**server_receipt}]
    assert _MODULE.reconcile_traffic(complete_client, double_counted_server)["reconciled"] is False


def test_control_payload_is_zero_even_when_decoded_graph_contains_tensor(
    monkeypatch, tmp_path
):
    """Reproduce v2: a worker-local resolved tensor is not request traffic."""
    receipt_path = tmp_path / "traffic.jsonl"
    monkeypatch.setenv("DJINN_TRAFFIC_RECEIPTS_PATH", str(receipt_path))
    decoded_internal = {"resolved_worker_state": torch.ones(16)}
    decoded_bytes = tensor_payload_bytes(decoded_internal)
    assert decoded_bytes == 64

    record_application_frame(
        endpoint="server",
        direction="client_to_server",
        message_type=0x03,
        serialized_frame_bytes=123,
        logical_tensor_payload_bytes=decoded_bytes,
        category="control",
        request_id="control-with-reference",
    )
    record_application_frame(
        endpoint="server",
        direction="client_to_server",
        message_type=0x13,
        serialized_frame_bytes=123,
        logical_tensor_payload_bytes=decoded_bytes,
        category="state_management",
        request_id="state-with-tensor-field",
    )

    records = [json.loads(line) for line in receipt_path.read_text().splitlines()]
    assert records[0]["logical_tensor_payload_bytes"] == 0
    assert records[1]["logical_tensor_payload_bytes"] == decoded_bytes


def test_traffic_reconciliation_requires_category_parity_and_unique_receipts():
    client_send = {
        "endpoint": "client",
        "direction": "client_to_server",
        "category": "control",
        "serialized_frame_bytes": 123,
        "logical_tensor_payload_bytes": 0,
        "timestamp_monotonic_ns": 1,
    }
    server_receive = {**client_send, "endpoint": "server"}
    server_send = {
        **server_receive,
        "direction": "server_to_client",
        "timestamp_monotonic_ns": 2,
    }
    client_receive = {**server_send, "endpoint": "client"}

    assert _MODULE.reconcile_traffic(
        [client_send, client_receive], [server_receive, server_send]
    )["reconciled"] is True

    wrong_category = {**server_receive, "category": "state_management"}
    assert _MODULE.reconcile_traffic(
        [client_send, client_receive], [wrong_category, server_send]
    )["reconciled"] is False

    duplicate_client = [client_send, client_receive, dict(client_send)]
    result = _MODULE.reconcile_traffic(
        duplicate_client, [server_receive, server_send]
    )
    assert result["reconciled"] is False
    assert result["duplicate_receipts"]["client"] == [client_send]


def test_traffic_reconciliation_rejects_equal_totals_with_different_frames():
    """Per-frame pairing catches aggregate collisions such as 10+20 == 15+15."""
    def receipt(endpoint, direction, size, request_id):
        return {
            "endpoint": endpoint,
            "direction": direction,
            "message_type": 19,
            "category": "state_management",
            "serialized_frame_bytes": size,
            "logical_tensor_payload_bytes": size,
            "request_id": request_id,
            "attempt_id": request_id,
        }

    client = [
        receipt("client", "client_to_server", 10, "a"),
        receipt("client", "client_to_server", 20, "b"),
        receipt("client", "server_to_client", 7, "response"),
    ]
    server = [
        receipt("server", "client_to_server", 15, "a"),
        receipt("server", "client_to_server", 15, "b"),
        receipt("server", "server_to_client", 7, "response"),
    ]

    result = _MODULE.reconcile_traffic(client, server)

    assert result["client_sent"]["serialized_frame_bytes"] == 30
    assert result["server_received"]["serialized_frame_bytes"] == 30
    assert result["matches"]["client_sent_server_received"] is False
    assert result["reconciled"] is False
    mismatch = result["frame_mismatches"]["client_sent_server_received"]
    assert len(mismatch["missing_from_right"]) == 2
    assert len(mismatch["extra_on_right"]) == 2


def test_traffic_duplicate_detection_ignores_observation_timestamp():
    first = {
        "endpoint": "client",
        "direction": "client_to_server",
        "message_type": 19,
        "category": "state_management",
        "serialized_frame_bytes": 10,
        "logical_tensor_payload_bytes": 4,
        "request_id": "stable-request",
        "attempt_id": "stable-attempt",
        "timestamp_monotonic_ns": 1,
    }
    duplicate = {**first, "timestamp_monotonic_ns": 2}

    result = _MODULE.reconcile_traffic([first, duplicate], [])

    assert result["duplicate_receipts"]["client"] == [duplicate]


def test_fixed_function_actor_baseline_is_part_of_the_frozen_harness():
    assert "server_local_pinned_host" in _MODULE.ARMS
    compile(_MODULE.SERVER_CODE, "<state-baseline-server>", "exec")
    compile(_MODULE.CLIENT_CODE, "<state-baseline-client>", "exec")
