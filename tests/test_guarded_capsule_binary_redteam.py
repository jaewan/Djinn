"""Black-box adversarial plants for the guarded-capsule binary transport."""

from __future__ import annotations

import json
import socket
import struct
import time
from contextlib import contextmanager

import pytest
import torch

from djinn.core.continuation_bundle import build_continuation
from djinn.server.guarded_capsule_binary_rpc import (
    GuardedCapsuleBinaryRPCClient,
    GuardedCapsuleBinaryRPCError,
    GuardedCapsuleBinaryRPCServer,
    MAGIC,
    MAX_CONTROL_HEADER_BYTES,
    MAX_RAW_PAYLOAD_BYTES,
    PREFIX_BYTES,
    PREFIX_STRUCT,
    VERSION,
)
from djinn.server.guarded_capsule_rpc import GuardedCapsuleRPCError
from djinn.server.guarded_semantic_capsule import GuardedSemanticCapsule
from djinn.server.registered_transition import split_continuation


class _ScalarModule(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value * self.weight


def _increment(module, state, value):
    state["count"].add_(1)
    return module(value)


def _capsule(example: torch.Tensor | None = None) -> GuardedSemanticCapsule:
    if example is None:
        example = torch.ones(2)
    return GuardedSemanticCapsule(
        module=_ScalarModule(),
        persistent_state={"count": torch.zeros(())},
        body=_increment,
        example_inputs=(example,),
        certified_no_external_effects=True,
        allow_guard_variants=False,
    )


@contextmanager
def _running_server(*, capsule_example=None, **kwargs):
    capsule = _capsule(capsule_example)
    server = GuardedCapsuleBinaryRPCServer({"capsule": capsule}, **kwargs)
    server.start()
    try:
        yield server, capsule
    finally:
        server.close()


def _canonical(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        chunk = sock.recv(size - len(chunks))
        if not chunk:
            raise EOFError("peer closed a truncated response")
        chunks.extend(chunk)
    return bytes(chunks)


def _recv_frame(sock: socket.socket) -> tuple[dict, bytes]:
    prefix = _recv_exact(sock, PREFIX_BYTES)
    magic, version, header_length, raw_length = PREFIX_STRUCT.unpack(prefix)
    assert magic == MAGIC
    assert version == VERSION
    header = json.loads(_recv_exact(sock, header_length))
    payload = _recv_exact(sock, raw_length)
    return header, payload


def _send_raw(address, prefix: bytes, remainder: bytes = b"") -> tuple[dict, bytes]:
    with socket.create_connection(address, timeout=1) as sock:
        sock.settimeout(1)
        sock.sendall(prefix + remainder)
        return _recv_frame(sock)


def _input_frame(value: torch.Tensor, request_id: str = "raw-request"):
    bundle = build_continuation(
        session_id="binary-redteam",
        continuation_id=f"input-{request_id}",
        tensors={"tensor.0": value},
    )
    manifest, payload = split_continuation(bundle)
    header = {
        "capsule": "capsule",
        "input_manifest": json.loads(manifest),
        "input_tree": {
            "kind": "tuple",
            "items": [{"kind": "tensor", "name": "tensor.0"}],
        },
        "op": "execute",
        "request_id": request_id,
        "whole_storage_upload_authorized": False,
    }
    return header, payload


def _assert_refusal(response: dict, *needles: str) -> None:
    assert response["ok"] is False
    assert response["close"] is True
    message = response["error"].lower()
    assert all(needle in message for needle in needles)


@pytest.mark.parametrize(
    "prefix,remainder,needles",
    [
        (
            PREFIX_STRUCT.pack(b"NOTDJINN", VERSION, 0, 0), b"",
            ("magic",),
        ),
        (
            PREFIX_STRUCT.pack(MAGIC, VERSION + 1, 0, 0), b"",
            ("version",),
        ),
        (
            PREFIX_STRUCT.pack(MAGIC, VERSION, MAX_CONTROL_HEADER_BYTES + 1, 0),
            b"", ("header", "bound"),
        ),
        (
            PREFIX_STRUCT.pack(MAGIC, VERSION, 0, MAX_RAW_PAYLOAD_BYTES + 1),
            b"", ("raw", "bound"),
        ),
        (
            PREFIX_STRUCT.pack(MAGIC, VERSION, 1, 0), b"{",
            ("malformed", "json"),
        ),
        (
            PREFIX_STRUCT.pack(MAGIC, VERSION, len(b'{"op": "describe"}'), 0),
            b'{"op": "describe"}', ("canonical",),
        ),
    ],
    ids=("magic", "version", "header-length", "raw-length", "json", "canonical"),
)
def test_malformed_frames_fail_closed(prefix, remainder, needles):
    with _running_server() as (server, capsule):
        response, payload = _send_raw(server.address, prefix, remainder)
        _assert_refusal(response, *needles)
        assert payload == b""
        assert capsule.persistent_state["count"].item() == 0
        assert _wait_for(lambda: server.active_connections == 0)


def test_nonzero_reserved_prefix_bytes_fail_closed():
    # Bytes 9..11 are specified as reserved zero bytes. Accepting them makes a
    # future extension indistinguishable from a corrupted v1 frame.
    encoded = _canonical({"op": "describe"})
    prefix = MAGIC + bytes([VERSION]) + b"\x01\x00\x00" + struct.pack(
        "!IQ", len(encoded), 0,
    )
    with _running_server() as (server, capsule):
        response, payload = _send_raw(server.address, prefix, encoded)
        _assert_refusal(response, "reserved")
        assert payload == b""
        assert capsule.persistent_state["count"].item() == 0


@pytest.mark.parametrize("cut", (1, PREFIX_BYTES - 1))
def test_truncated_prefix_closes_without_execution(cut):
    prefix = PREFIX_STRUCT.pack(MAGIC, VERSION, 0, 0)
    with _running_server(socket_timeout_secs=0.2) as (server, capsule):
        with socket.create_connection(server.address, timeout=1) as sock:
            sock.settimeout(1)
            sock.sendall(prefix[:cut])
            sock.shutdown(socket.SHUT_WR)
            response, payload = _recv_frame(sock)
            _assert_refusal(response, "closed", "frame")
            assert payload == b""
        assert capsule.persistent_state["count"].item() == 0


def test_truncated_control_header_closes_without_execution():
    encoded = _canonical({"op": "describe"})
    prefix = PREFIX_STRUCT.pack(MAGIC, VERSION, len(encoded), 0)
    with _running_server(socket_timeout_secs=0.2) as (server, capsule):
        with socket.create_connection(server.address, timeout=1) as sock:
            sock.settimeout(1)
            sock.sendall(prefix + encoded[:-1])
            sock.shutdown(socket.SHUT_WR)
            response, payload = _recv_frame(sock)
            _assert_refusal(response, "closed", "frame")
            assert payload == b""
        assert capsule.persistent_state["count"].item() == 0


def test_manifest_length_mismatch_refuses_before_body_receive():
    header, payload = _input_frame(torch.ones(2), "length-mismatch")
    encoded = _canonical(header)
    prefix = PREFIX_STRUCT.pack(MAGIC, VERSION, len(encoded), len(payload) + 1)
    with _running_server() as (server, capsule):
        response, _ = _send_raw(server.address, prefix, encoded)
        _assert_refusal(response, "declared", "disagree")
        assert capsule.persistent_state["count"].item() == 0


def test_truncated_raw_payload_returns_error_and_does_not_execute():
    header, payload = _input_frame(torch.ones(2), "truncated-body")
    encoded = _canonical(header)
    prefix = PREFIX_STRUCT.pack(MAGIC, VERSION, len(encoded), len(payload))
    with _running_server() as (server, capsule):
        with socket.create_connection(server.address, timeout=1) as sock:
            sock.settimeout(1)
            sock.sendall(prefix + encoded)
            ready, ready_payload = _recv_frame(sock)
            assert ready == {"ok": True, "phase": "ready"}
            assert ready_payload == b""
            sock.sendall(payload[:-1])
            sock.shutdown(socket.SHUT_WR)
            response, response_payload = _recv_frame(sock)
        _assert_refusal(response, "closed", "frame")
        assert response_payload == b""
        assert capsule.persistent_state["count"].item() == 0
        assert server.inflight_raw_bytes == 0


def test_corrupt_raw_payload_is_digest_refused_without_execution():
    header, payload = _input_frame(torch.ones(2), "corrupt-body")
    corrupted = bytes([payload[0] ^ 1]) + payload[1:]
    encoded = _canonical(header)
    prefix = PREFIX_STRUCT.pack(MAGIC, VERSION, len(encoded), len(corrupted))
    with _running_server() as (server, capsule):
        with socket.create_connection(server.address, timeout=1) as sock:
            sock.settimeout(1)
            sock.sendall(prefix + encoded)
            ready, ready_payload = _recv_frame(sock)
            assert ready == {"ok": True, "phase": "ready"}
            assert ready_payload == b""
            sock.sendall(corrupted)
            response, response_payload = _recv_frame(sock)
        assert response["ok"] is False and response["close"] is True
        assert response_payload == b""
        assert capsule.persistent_state["count"].item() == 0
        assert server.inflight_raw_bytes == 0


def test_quota_refuses_after_manifest_but_before_first_raw_byte():
    header, payload = _input_frame(torch.ones(2), "quota")
    encoded = _canonical(header)
    prefix = PREFIX_STRUCT.pack(MAGIC, VERSION, len(encoded), len(payload))
    with _running_server(max_inflight_raw_bytes=0) as (server, capsule):
        # Deliberately send no tensor bytes. A prompt response proves admission
        # happened before raw receive and therefore before device materialization.
        response, response_payload = _send_raw(server.address, prefix, encoded)
        _assert_refusal(response, "quota")
        assert response_payload == b""
        assert capsule.persistent_state["count"].item() == 0
        assert server.inflight_raw_bytes == 0


def test_retry_replays_but_same_identity_different_content_conflicts():
    with _running_server() as (server, capsule):
        with GuardedCapsuleBinaryRPCClient(
            *server.address, persistent=True,
        ) as client:
            first, first_receipt = client.execute(
                "capsule", (torch.ones(2),), request_id="identity",
            )
            replay, replay_receipt = client.execute(
                "capsule", (torch.ones(2),), request_id="identity",
            )
            assert torch.equal(first, replay)
            assert first_receipt["replayed"] is False
            assert replay_receipt["replayed"] is True
            with pytest.raises(GuardedCapsuleBinaryRPCError, match="identity|content"):
                client.execute(
                    "capsule", (torch.zeros(2),), request_id="identity",
                )
        assert capsule.persistent_state["count"].item() == 1


def test_partial_storage_requires_explicit_consent_and_preserves_value():
    backing = torch.arange(4096.0)
    small_view = backing[7:9]
    with _running_server(capsule_example=small_view) as (server, capsule):
        client = GuardedCapsuleBinaryRPCClient(*server.address)
        with pytest.raises(GuardedCapsuleRPCError, match="whole.storage|whole_storage"):
            client.execute("capsule", (small_view,), request_id="no-consent")
        assert client.connection_count == 0
        output, _ = client.execute(
            "capsule", (small_view,), request_id="consent",
            allow_whole_storage_upload=True,
        )
        assert torch.equal(output, small_view)
        assert capsule.persistent_state["count"].item() == 1


def _wait_for(predicate, timeout: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_connection_limit_refuses_excess_and_releases_slot_on_disconnect():
    with _running_server(
        max_active_connections=1, socket_timeout_secs=0.5,
    ) as (server, capsule):
        blocker = socket.create_connection(server.address, timeout=1)
        blocker.settimeout(1)
        try:
            assert _wait_for(lambda: server.active_connections == 1)
            encoded = _canonical({"op": "describe"})
            prefix = PREFIX_STRUCT.pack(MAGIC, VERSION, len(encoded), 0)
            response, _ = _send_raw(server.address, prefix, encoded)
            _assert_refusal(response, "connection", "limit")
        finally:
            blocker.close()
        assert _wait_for(lambda: server.active_connections == 0)
        with GuardedCapsuleBinaryRPCClient(*server.address) as client:
            assert "capsule" in client.describe()["capsules"]
        assert capsule.persistent_state["count"].item() == 0
