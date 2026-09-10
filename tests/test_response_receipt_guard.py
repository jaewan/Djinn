"""Control-channel receipt regressions; model sockets are tested in test_owned_response_adversarial."""

import asyncio
import hashlib
import json
import struct
from unittest.mock import AsyncMock, Mock

import pytest

from djinn.core.coordinator import DjinnCoordinator
from djinn.core.secure_serializer import SecureSerializer
from djinn.wire import traffic_accounting
from djinn.wire.transport.protocol import MessageType


_RECEIPT_ENV = "DJINN_TRAFFIC_RECEIPTS_PATH"
_MAX_FAKE_FRAME = 64 * 1024


class _BoundedWriter:
    """A small buffered stream double with observable cleanup and failures."""

    def __init__(self, *, drain_error=None, close_error=None):
        self.writes = []
        self.events = []
        self.closed = False
        self.drain_error = drain_error
        self.close_error = close_error

    def write(self, data):
        assert sum(map(len, self.writes)) + len(data) <= _MAX_FAKE_FRAME
        self.events.append("write")
        self.writes.append(bytes(data))

    async def drain(self):
        self.events.append("drain")
        if self.drain_error is not None:
            raise self.drain_error

    def is_closing(self):
        return self.closed

    def close(self):
        self.events.append("close")
        self.closed = True

    async def wait_closed(self):
        self.events.append("wait_closed")
        if self.close_error is not None:
            raise self.close_error


def _frame(message_type, payload, *, declared_length=None):
    length = len(payload) if declared_length is None else declared_length
    return struct.pack("B", int(message_type)) + struct.pack(">Q", length) + payload


def _connect(monkeypatch, frame, *, drain_error=None, close_error=None):
    assert len(frame) <= _MAX_FAKE_FRAME
    # The production StreamReader exercises actual readexactly/EOF semantics.
    reader = asyncio.StreamReader(limit=_MAX_FAKE_FRAME)
    for offset in range(0, len(frame), 3):
        reader.feed_data(frame[offset:offset + 3])
    reader.feed_eof()
    writer = _BoundedWriter(drain_error=drain_error, close_error=close_error)
    open_connection = AsyncMock(return_value=(reader, writer))
    monkeypatch.setattr(asyncio, "open_connection", open_connection)
    return reader, writer, open_connection


async def _send(message_type, payload):
    # This transport method needs no initialized coordinator, scheduler or GPU.
    coordinator = object.__new__(DjinnCoordinator)
    return await coordinator._send_tcp_request(
        "worker:5556", int(message_type), payload
    )


def _forbid_accounting(monkeypatch):
    digest = Mock(side_effect=AssertionError("disabled accounting hashed a frame"))
    sink = Mock(side_effect=AssertionError("disabled accounting called the sink"))
    decoder = Mock(side_effect=AssertionError("disabled accounting decoded a request"))
    monkeypatch.setattr(traffic_accounting, "frame_payload_sha256", digest)
    monkeypatch.setattr(traffic_accounting, "record_application_frame", sink)
    monkeypatch.setattr(SecureSerializer, "deserialize_request", decoder)
    return digest, sink, decoder


def _assert_closed(writer):
    assert writer.closed
    assert writer.events[-2:] == ["close", "wait_closed"]
    assert writer.events.count("close") == 1
    assert writer.events.count("wait_closed") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", [None, ""])
async def test_disabled_receipts_skip_construction_without_changing_wire(
    monkeypatch, setting
):
    if setting is None:
        monkeypatch.delenv(_RECEIPT_ENV, raising=False)
    else:
        monkeypatch.setenv(_RECEIPT_ENV, setting)
    assert not traffic_accounting.traffic_receipts_enabled()
    request = b"\x02binary-model-request"
    response = bytes(range(256)) * 8
    message_type = MessageType.GET_CAPABILITIES
    reader, writer, connect = _connect(monkeypatch, _frame(message_type, response))
    accounting = _forbid_accounting(monkeypatch)

    result = await _send(message_type, request)

    assert result == (int(message_type), response)
    assert b"".join(writer.writes) == _frame(message_type, request)
    assert writer.events[:4] == ["write", "write", "write", "drain"]
    assert reader.at_eof()
    connect.assert_awaited_once_with("worker", 5556)
    _assert_closed(writer)
    for observer in accounting:
        observer.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("request_kind", ["identified", "unidentified", "binary"])
@pytest.mark.parametrize("response_type", [MessageType.GET_CAPABILITIES, MessageType.ERROR])
async def test_enabled_receipts_preserve_canonical_fields_and_single_chunk_digests(
    monkeypatch, tmp_path, request_kind, response_type
):
    if request_kind == "binary":
        message_type = MessageType.GET_CAPABILITIES
        request = b"\x02binary-model-request"
        request_id = f"transport:{int(message_type)}"
    else:
        message_type = MessageType.GET_CAPABILITIES
        request_fields = {"type": "GET_CAPABILITIES"}
        if request_kind == "identified":
            request_fields["_request_id"] = "receipt-regression-17"
        request = SecureSerializer.serialize_request(request_fields)
        request_id = request_fields.get("_request_id", f"transport:{int(message_type)}")
    response = b"complete response, including an error response when requested"
    receipt_path = tmp_path / "receipts.jsonl"
    monkeypatch.setenv(_RECEIPT_ENV, str(receipt_path))
    assert traffic_accounting.traffic_receipts_enabled()
    monkeypatch.setattr(traffic_accounting.time, "monotonic_ns", lambda: 123456789)
    digest = Mock(wraps=traffic_accounting.frame_payload_sha256)
    sink = Mock(wraps=traffic_accounting.record_application_frame)
    monkeypatch.setattr(traffic_accounting, "frame_payload_sha256", digest)
    monkeypatch.setattr(traffic_accounting, "record_application_frame", sink)
    reader, writer, connect = _connect(monkeypatch, _frame(response_type, response))

    result = await _send(message_type, request)

    assert result == (int(response_type), response)
    assert b"".join(writer.writes) == _frame(message_type, request)
    assert reader.at_eof()
    connect.assert_awaited_once_with("worker", 5556)
    _assert_closed(writer)
    assert [call.args for call in digest.call_args_list] == [(request,), (response,)]
    assert sink.call_count == 2
    receipts = [json.loads(line) for line in receipt_path.read_text().splitlines()]
    expected = []
    for direction, payload in (
        ("client_to_server", request), ("server_to_client", response)
    ):
        expected.append({
            "schema_version": 1,
            "timestamp_monotonic_ns": 123456789,
            "endpoint": "client",
            "direction": direction,
            # Existing control receipts identify the original request type.
            "message_type": int(message_type),
            "category": "control",
            "logical_tensor_payload_bytes": 0,
            "serialized_frame_bytes": 9 + len(payload),
            "request_id": request_id,
            "attempt_id": request_id,
            "status": "attempted",
            "frame_sha256": hashlib.sha256(
                len(payload).to_bytes(8, "big") + payload
            ).hexdigest(),
        })
    assert receipts == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("message_type", [0x03, 0x10, 0x13, 0x14, 0x15, 0x16, 0x1C])
async def test_richer_accounted_paths_do_not_receive_duplicate_generic_receipts(
    monkeypatch, tmp_path, message_type
):
    monkeypatch.setenv(_RECEIPT_ENV, str(tmp_path / "unused.jsonl"))
    request, response = b"state request", b"state response"
    _, writer, _ = _connect(monkeypatch, _frame(message_type, response))
    accounting = _forbid_accounting(monkeypatch)

    assert await _send(message_type, request) == (message_type, response)

    _assert_closed(writer)
    for observer in accounting:
        observer.assert_not_called()
    assert not (tmp_path / "unused.jsonl").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("failure", ["drain", "truncated_body", "oversized_body"])
async def test_transport_failures_preserve_error_and_cleanup_and_receipt_boundary(
    monkeypatch, tmp_path, enabled, failure
):
    receipt_path = tmp_path / "failure.jsonl"
    if enabled:
        monkeypatch.setenv(_RECEIPT_ENV, str(receipt_path))
    else:
        monkeypatch.delenv(_RECEIPT_ENV, raising=False)
    message_type = MessageType.GET_CAPABILITIES
    request, response = b"\x02request", b"short"
    drain_error = None
    if failure == "drain":
        drain_error = ConnectionResetError("request drain failed")
        frame = _frame(message_type, response)
        expected_error = ConnectionResetError
        expected_match = "request drain failed"
    elif failure == "truncated_body":
        frame = _frame(message_type, response, declared_length=len(response) + 1)
        expected_error = asyncio.IncompleteReadError
        expected_match = "5 bytes read on a total of 6 expected bytes"
    else:
        frame = _frame(message_type, b"", declared_length=1024 ** 3 + 1)
        expected_error = RuntimeError
        expected_match = "Invalid response length: 1073741825"
    _, writer, connect = _connect(monkeypatch, frame, drain_error=drain_error)
    if not enabled:
        accounting = _forbid_accounting(monkeypatch)

    with pytest.raises(expected_error, match=expected_match) as caught:
        await _send(message_type, request)

    if drain_error is not None:
        assert caught.value is drain_error
    connect.assert_awaited_once()
    _assert_closed(writer)
    if enabled and failure != "drain":
        receipts = [json.loads(line) for line in receipt_path.read_text().splitlines()]
        assert len(receipts) == 1
        assert receipts[0]["direction"] == "client_to_server"
        assert receipts[0]["serialized_frame_bytes"] == 9 + len(request)
    else:
        assert not receipt_path.exists()
    if not enabled:
        for observer in accounting:
            observer.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_at", ["request", "response"])
async def test_enabled_receipt_failures_still_propagate_and_close_stream(
    monkeypatch, tmp_path, failure_at
):
    monkeypatch.setenv(_RECEIPT_ENV, str(tmp_path / "unused.jsonl"))
    message_type = MessageType.GET_CAPABILITIES
    response = b"complete response"
    _, writer, _ = _connect(monkeypatch, _frame(message_type, response))
    failure = OSError("receipt destination is unavailable")
    sink = Mock(side_effect=[failure] if failure_at == "request" else [None, failure])
    monkeypatch.setattr(traffic_accounting, "record_application_frame", sink)

    with pytest.raises(OSError, match="receipt destination is unavailable") as caught:
        await _send(message_type, b"\x02request")

    assert caught.value is failure
    assert sink.call_count == (1 if failure_at == "request" else 2)
    _assert_closed(writer)


@pytest.mark.asyncio
async def test_close_failure_does_not_replace_successful_response(monkeypatch):
    monkeypatch.delenv(_RECEIPT_ENV, raising=False)
    message_type = MessageType.GET_CAPABILITIES
    _, writer, _ = _connect(
        monkeypatch, _frame(message_type, b"response"),
        close_error=ConnectionResetError("peer closed"),
    )
    accounting = _forbid_accounting(monkeypatch)

    assert await _send(message_type, b"request") == (int(message_type), b"response")

    _assert_closed(writer)
    for observer in accounting:
        observer.assert_not_called()


@pytest.mark.asyncio
async def test_connection_failure_is_not_retried_or_replaced(monkeypatch):
    monkeypatch.delenv(_RECEIPT_ENV, raising=False)
    failure = ConnectionRefusedError("worker unavailable")
    connect = AsyncMock(side_effect=failure)
    monkeypatch.setattr(asyncio, "open_connection", connect)
    accounting = _forbid_accounting(monkeypatch)

    with pytest.raises(ConnectionRefusedError, match="worker unavailable") as caught:
        await _send(MessageType.GET_CAPABILITIES, b"request")

    assert caught.value is failure
    connect.assert_awaited_once_with("worker", 5556)
    for observer in accounting:
        observer.assert_not_called()
