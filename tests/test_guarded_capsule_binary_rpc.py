"""Correctness and refusal plants for guarded-capsule binary transport v1."""

from __future__ import annotations

import hashlib
import socket
from dataclasses import dataclass

import pytest
import torch

import djinn.server.guarded_capsule_binary_rpc as binary_rpc
from djinn.server.guarded_capsule_binary_rpc import (
    GuardedCapsuleBinaryRPCClient,
    GuardedCapsuleBinaryRPCError,
    GuardedCapsuleBinaryRPCServer,
)
from djinn.server.guarded_capsule_rpc import _bundle_tree
from djinn.server.guarded_compiled_capsule import GuardedCompiledReadOnlyCapsule


class _ViewModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.arange(12.0).reshape(3, 4))

    def forward(self, x):
        value = x.mm(self.weight)
        return {"scalar": 7, "tensors": (value, value.t().narrow(0, 1, 2))}


@dataclass(frozen=True)
class _Receipt:
    request_id: str
    replayed: bool


class _ReplayEchoCapsule:
    program_digest = "replay-echo-program"
    runtime_digest = "replay-echo-runtime"
    device = torch.device("cpu")

    def __init__(self):
        self.execution_count = 0
        self._receipts = {}

    def execute(self, value, *, request_id):
        digest = hashlib.sha256(value.numpy().tobytes()).hexdigest()
        previous = self._receipts.get(request_id)
        if previous is not None:
            if previous != digest:
                raise ValueError("request identity reused with different content")
            return value + 1, _Receipt(request_id, replayed=True)
        self.execution_count += 1
        self._receipts[request_id] = digest
        return value + 1, _Receipt(request_id, replayed=False)


def _capsule_and_input():
    inputs = (torch.ones(2, 3),)
    return GuardedCompiledReadOnlyCapsule(
        module=_ViewModule(), example_inputs=inputs,
        certified_no_external_effects=True,
    ), inputs


def _recv_error(sock):
    header, raw_length, _ = binary_rpc._recv_control(
        sock, max_raw_payload_bytes=binary_rpc.MAX_RAW_PAYLOAD_BYTES,
    )
    assert raw_length == 0
    assert header["ok"] is False
    return header


def _recv_ready(sock):
    header, raw_length, _ = binary_rpc._recv_control(
        sock, max_raw_payload_bytes=0,
    )
    assert header == {"ok": True, "phase": "ready"}
    assert raw_length == 0


def test_binary_round_trip_tree_aliases_replay_and_exact_byte_accounting():
    capsule, inputs = _capsule_and_input()
    server = GuardedCapsuleBinaryRPCServer({"view": capsule})
    server.start()
    try:
        with GuardedCapsuleBinaryRPCClient(
            *server.address, persistent=True,
        ) as client:
            assert client.describe()["capsules"]["view"]["program_digest"] == (
                capsule.program_digest
            )
            output, receipt = client.execute("view", inputs, request_id="binary-view")
            base, view = output["tensors"]
            assert output["scalar"] == 7
            assert base.untyped_storage()._cdata == view.untyped_storage()._cdata
            assert view.stride() == (1, 4)
            assert view.storage_offset() == 1
            replay, replay_receipt = client.execute(
                "view", inputs, request_id="binary-view",
            )
            assert replay_receipt["replayed"] is True
            assert torch.equal(replay["tensors"][0], base)
            assert client.connection_count == 1
            assert client.wire_request_bytes > inputs[0].untyped_storage().nbytes()
            assert client.wire_reply_bytes > base.untyped_storage().nbytes()
    finally:
        server.close()


def test_binary_identity_unknown_capsule_and_empty_request_refuse():
    capsule, inputs = _capsule_and_input()
    server = GuardedCapsuleBinaryRPCServer({"view": capsule})
    server.start()
    try:
        with GuardedCapsuleBinaryRPCClient(*server.address) as client:
            with pytest.raises(ValueError, match="non-empty request_id"):
                client.execute("view", inputs, request_id="")
            with pytest.raises(GuardedCapsuleBinaryRPCError, match="unknown registered"):
                client.execute("absent", inputs, request_id="unknown")
            client.execute("view", inputs, request_id="changed")
            with pytest.raises(GuardedCapsuleBinaryRPCError, match="different content"):
                client.execute(
                    "view", (torch.zeros(2, 3),), request_id="changed",
                )
    finally:
        server.close()


def test_binary_partial_storage_needs_consent_and_authorized_view_succeeds():
    capsule = _ReplayEchoCapsule()
    server = GuardedCapsuleBinaryRPCServer({"echo": capsule})
    server.start()
    base = torch.arange(10.0)
    view = base[2:5]
    try:
        with GuardedCapsuleBinaryRPCClient(*server.address) as client:
            with pytest.raises(
                GuardedCapsuleBinaryRPCError,
                match="allow_whole_storage_upload=True",
            ):
                client.execute("echo", (view,), request_id="view-no-consent")
            output, _ = client.execute(
                "echo", (view,), request_id="view-consent",
                allow_whole_storage_upload=True,
            )
            assert torch.equal(output, view + 1)
    finally:
        server.close()


@pytest.mark.parametrize(
    ("prefix", "tail", "match"),
    [
        (
            binary_rpc.PREFIX_STRUCT.pack(
                b"BADMAGIC", binary_rpc.VERSION, 0, 0,
            ),
            b"",
            "magic",
        ),
        (
            binary_rpc.PREFIX_STRUCT.pack(binary_rpc.MAGIC, 99, 0, 0),
            b"",
            "version",
        ),
        (
            binary_rpc.PREFIX_STRUCT.pack(
                binary_rpc.MAGIC, binary_rpc.VERSION, 0, 0,
            )[:9] + b"\0\x01\0" + binary_rpc.PREFIX_STRUCT.pack(
                binary_rpc.MAGIC, binary_rpc.VERSION, 0, 0,
            )[12:],
            b"",
            "reserved prefix bytes",
        ),
        (
            binary_rpc.PREFIX_STRUCT.pack(
                binary_rpc.MAGIC, binary_rpc.VERSION,
                binary_rpc.MAX_CONTROL_HEADER_BYTES + 1, 0,
            ),
            b"",
            "header exceeds bound",
        ),
        (
            binary_rpc.PREFIX_STRUCT.pack(
                binary_rpc.MAGIC, binary_rpc.VERSION, 0,
                binary_rpc.MAX_RAW_PAYLOAD_BYTES + 1,
            ),
            b"",
            "raw payload exceeds bound",
        ),
        (
            binary_rpc.PREFIX_STRUCT.pack(binary_rpc.MAGIC, binary_rpc.VERSION, 4, 0),
            b"nope",
            "malformed binary control JSON",
        ),
    ],
)
def test_binary_bad_prefix_and_header_plants_refuse(prefix, tail, match):
    capsule = _ReplayEchoCapsule()
    server = GuardedCapsuleBinaryRPCServer({"echo": capsule})
    server.start()
    try:
        with socket.create_connection(server.address, timeout=1) as sock:
            sock.sendall(prefix + tail)
            error = _recv_error(sock)
            assert match in error["error"]
        assert capsule.execution_count == 0
    finally:
        server.close()


def test_binary_truncated_header_refuses_without_execution():
    capsule = _ReplayEchoCapsule()
    server = GuardedCapsuleBinaryRPCServer({"echo": capsule})
    server.start()
    try:
        with socket.create_connection(server.address, timeout=1) as sock:
            sock.sendall(binary_rpc.PREFIX_STRUCT.pack(
                binary_rpc.MAGIC, binary_rpc.VERSION, 10, 0,
            ) + b"{")
            sock.shutdown(socket.SHUT_WR)
            assert "closed during binary frame" in _recv_error(sock)["error"]
        assert capsule.execution_count == 0
    finally:
        server.close()


def _echo_frame(value, *, request_id="raw", consent=False):
    tree, manifest, payload = _bundle_tree(
        (value,), continuation_id=f"raw-{request_id}",
        allow_whole_storage_upload=consent,
    )
    header = {
        "capsule": "echo",
        "input_manifest": binary_rpc._manifest_object(manifest),
        "input_tree": tree,
        "op": "execute",
        "request_id": request_id,
        "whole_storage_upload_authorized": consent,
    }
    encoded = binary_rpc._canonical_json(header)
    return header, encoded, payload


def test_binary_payload_length_mismatch_refuses_before_body_reception():
    capsule = _ReplayEchoCapsule()
    server = GuardedCapsuleBinaryRPCServer({"echo": capsule})
    server.start()
    _, encoded, payload = _echo_frame(torch.ones(1))
    try:
        with socket.create_connection(server.address, timeout=1) as sock:
            sock.sendall(binary_rpc.PREFIX_STRUCT.pack(
                binary_rpc.MAGIC, binary_rpc.VERSION, len(encoded), len(payload) + 1,
            ) + encoded)
            assert "disagree" in _recv_error(sock)["error"]
        assert capsule.execution_count == 0
    finally:
        server.close()


def test_binary_zero_quota_refuses_before_raw_payload_is_sent():
    capsule = _ReplayEchoCapsule()
    server = GuardedCapsuleBinaryRPCServer(
        {"echo": capsule}, max_inflight_raw_bytes=0,
    )
    server.start()
    _, encoded, payload = _echo_frame(torch.ones(1))
    try:
        with socket.create_connection(server.address, timeout=1) as sock:
            # Send only prefix+header. A response proves admission did not wait
            # for, receive, hash or materialize the declared raw plane.
            sock.sendall(binary_rpc.PREFIX_STRUCT.pack(
                binary_rpc.MAGIC, binary_rpc.VERSION, len(encoded), len(payload),
            ) + encoded)
            assert "quota exceeded" in _recv_error(sock)["error"]
        assert server.inflight_raw_bytes == 0
        assert capsule.execution_count == 0
    finally:
        server.close()


def test_binary_large_zero_quota_client_sends_no_raw_bytes(monkeypatch):
    capsule = _ReplayEchoCapsule()
    server = GuardedCapsuleBinaryRPCServer(
        {"echo": capsule}, max_inflight_raw_bytes=0,
    )
    server.start()
    positive_raw_sends = []
    original = binary_rpc._send_raw

    def counted_send_raw(sock, payload):
        if payload:
            positive_raw_sends.append(len(payload))
        return original(sock, payload)

    monkeypatch.setattr(binary_rpc, "_send_raw", counted_send_raw)
    try:
        with GuardedCapsuleBinaryRPCClient(
            *server.address, timeout=1,
        ) as client:
            with pytest.raises(
                GuardedCapsuleBinaryRPCError, match="quota exceeded",
            ):
                client.execute(
                    "echo", (torch.ones(4 * 1024 * 1024),),
                    request_id="large-over-quota",
                )
            assert client.wire_request_raw_bytes == 0
        assert positive_raw_sends == []
        assert capsule.execution_count == 0
    finally:
        server.close()


def test_binary_truncated_and_corrupted_payloads_refuse_and_release_quota():
    capsule = _ReplayEchoCapsule()
    server = GuardedCapsuleBinaryRPCServer({"echo": capsule})
    server.start()
    _, encoded, payload = _echo_frame(torch.ones(2))
    prefix = binary_rpc.PREFIX_STRUCT.pack(
        binary_rpc.MAGIC, binary_rpc.VERSION, len(encoded), len(payload),
    )
    try:
        with socket.create_connection(server.address, timeout=1) as sock:
            sock.sendall(prefix + encoded + payload[:-1])
            sock.shutdown(socket.SHUT_WR)
            _recv_ready(sock)
            assert "closed during binary frame" in _recv_error(sock)["error"]
        assert server.inflight_raw_bytes == 0

        corrupted = bytearray(payload)
        corrupted[0] ^= 0xFF
        with socket.create_connection(server.address, timeout=1) as sock:
            sock.sendall(prefix + encoded + corrupted)
            _recv_ready(sock)
            assert "failed its checksum" in _recv_error(sock)["error"]
        assert server.inflight_raw_bytes == 0
        assert capsule.execution_count == 0
    finally:
        server.close()


def test_disconnect_after_commit_retries_once_and_replays(monkeypatch):
    capsule = _ReplayEchoCapsule()
    server = GuardedCapsuleBinaryRPCServer({"echo": capsule})
    original = binary_rpc._BinaryHandler._send_response
    dropped = False

    def drop_first_committed_reply(handler, header, payload):
        nonlocal dropped
        result = header.get("result")
        if (
            not dropped and header.get("ok") is True
            and isinstance(result, dict)
            and result.get("receipt", {}).get("request_id") == "lost-reply"
        ):
            dropped = True
            handler.request.shutdown(socket.SHUT_RDWR)
            handler.request.close()
            return
        original(handler, header, payload)

    monkeypatch.setattr(
        binary_rpc._BinaryHandler, "_send_response", drop_first_committed_reply,
    )
    server.start()
    try:
        with GuardedCapsuleBinaryRPCClient(*server.address, timeout=1) as client:
            output, receipt = client.execute(
                "echo", (torch.tensor([2.0]),), request_id="lost-reply",
            )
            assert torch.equal(output, torch.tensor([3.0]))
            assert receipt["replayed"] is True
        assert dropped is True
        assert capsule.execution_count == 1
    finally:
        server.close()
