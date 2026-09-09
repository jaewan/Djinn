"""Bounded TCP transport tests for pre-registered guarded capsules."""

from __future__ import annotations

import socket
import threading
import time
from dataclasses import dataclass

import pytest
import torch

import djinn.server.guarded_capsule_rpc as guarded_rpc
from djinn.server.guarded_capsule_rpc import (
    GuardedCapsuleRPCClient,
    GuardedCapsuleRPCError,
    GuardedCapsuleRPCServer,
)
from djinn.server.guarded_compiled_capsule import GuardedCompiledReadOnlyCapsule
from djinn.server.storage_graph_m0_rpc import StorageGraphRPCError


class ViewModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.arange(12.0).reshape(3, 4))

    def forward(self, x):
        value = x.mm(self.weight)
        return value, value.t().narrow(0, 1, 2)


@dataclass(frozen=True)
class _Receipt:
    request_id: str
    replayed: bool = False


class _EchoCapsule:
    program_digest = "echo-program"
    runtime_digest = "echo-runtime"
    device = torch.device("cpu")

    def __init__(self, *, entered=None, release=None):
        self.calls = 0
        self.entered = entered
        self.release = release

    def execute(self, *inputs, request_id):
        self.calls += 1
        if self.entered is not None:
            self.entered.set()
        if self.release is not None:
            assert self.release.wait(timeout=5)
        return inputs, _Receipt(request_id=request_id)


def test_tcp_round_trip_preserves_output_tree_aliases_and_replay():
    inputs = (torch.ones(2, 3),)
    capsule = GuardedCompiledReadOnlyCapsule(
        module=ViewModule(), example_inputs=inputs,
        certified_no_external_effects=True,
    )
    server = GuardedCapsuleRPCServer({"view": capsule})
    server.start()
    try:
        with GuardedCapsuleRPCClient(*server.address, persistent=True) as client:
            description = client.describe()
            assert description["capsules"]["view"]["program_digest"] == capsule.program_digest
            output, receipt = client.execute(
                "view", inputs, request_id="rpc-view",
            )
            base, view = output
            assert receipt["evidence_class"] == "STATIC_GRAPH"
            assert base.untyped_storage()._cdata == view.untyped_storage()._cdata
            assert view.stride() == (1, 4)
            assert view.storage_offset() == 1
            replay, replay_receipt = client.execute(
                "view", inputs, request_id="rpc-view",
            )
            assert replay_receipt["replayed"] is True
            assert torch.equal(replay[0], base)
            assert client.wire_request_bytes > 0
            assert client.wire_reply_bytes > 0
    finally:
        server.close()


def test_unknown_capsule_and_changed_retry_fail_closed():
    inputs = (torch.ones(2, 3),)
    capsule = GuardedCompiledReadOnlyCapsule(
        module=ViewModule(), example_inputs=inputs,
        certified_no_external_effects=True,
    )
    server = GuardedCapsuleRPCServer({"view": capsule})
    server.start()
    try:
        with GuardedCapsuleRPCClient(*server.address) as client:
            with pytest.raises(StorageGraphRPCError, match="unknown registered"):
                client.execute("absent", inputs, request_id="unknown")
            client.execute("view", inputs, request_id="conflict")
            with pytest.raises(StorageGraphRPCError, match="different content"):
                client.execute(
                    "view", (torch.zeros(2, 3),), request_id="conflict",
                )
    finally:
        server.close()


def test_empty_and_missing_request_ids_are_rejected_before_execution():
    capsule = _EchoCapsule()
    server = GuardedCapsuleRPCServer({"echo": capsule})
    server.start()
    try:
        with GuardedCapsuleRPCClient(*server.address) as client:
            with pytest.raises(ValueError, match="non-empty request_id"):
                client.execute("echo", (torch.ones(1),), request_id="")
            with pytest.raises(StorageGraphRPCError, match="non-empty request_id"):
                client._call({
                    "op": "execute",
                    "capsule": "echo",
                    "input_tree": {"kind": "tuple", "items": []},
                })
        assert capsule.calls == 0
    finally:
        server.close()


def test_partial_view_requires_explicit_whole_storage_upload_opt_in():
    capsule = _EchoCapsule()
    server = GuardedCapsuleRPCServer({"echo": capsule})
    server.start()
    base = torch.arange(10.0)
    view = base[2:5]
    try:
        with GuardedCapsuleRPCClient(*server.address) as client:
            with pytest.raises(
                GuardedCapsuleRPCError, match="allow_whole_storage_upload=True",
            ):
                client.execute("echo", (view,), request_id="view-refused")
            assert capsule.calls == 0

            output, _ = client.execute(
                "echo", (view,), request_id="view-authorized",
                allow_whole_storage_upload=True,
            )
            assert torch.equal(output[0], view)

            # Naming a complete base makes upload non-surprising without an opt-in.
            output, _ = client.execute(
                "echo", (base, view), request_id="base-and-view",
            )
            assert torch.equal(output[0], base)
            assert output[0].untyped_storage()._cdata == output[1].untyped_storage()._cdata
    finally:
        server.close()


def test_server_refuses_client_that_bypasses_whole_storage_consent():
    capsule = _EchoCapsule()
    server = GuardedCapsuleRPCServer({"echo": capsule})
    server.start()
    base = torch.arange(10.0)
    view = base[2:5]
    tree, manifest, payload = guarded_rpc._bundle_tree(
        (view,), continuation_id="bypass", allow_whole_storage_upload=True,
    )
    try:
        with GuardedCapsuleRPCClient(*server.address) as client:
            with pytest.raises(
                StorageGraphRPCError, match="allow_whole_storage_upload=True",
            ):
                client._call({
                    "op": "execute", "capsule": "echo", "request_id": "bypass",
                    "input_tree": tree, "input_manifest": manifest,
                    "input_payload": payload,
                    "whole_storage_upload_authorized": False,
                })
        assert capsule.calls == 0
    finally:
        server.close()


def test_raw_byte_quota_refuses_before_materialization(monkeypatch):
    capsule = _EchoCapsule()
    materialize_calls = 0
    original = guarded_rpc.materialize_continuation

    def counted_materialize(*args, **kwargs):
        nonlocal materialize_calls
        materialize_calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(guarded_rpc, "materialize_continuation", counted_materialize)
    server = GuardedCapsuleRPCServer(
        {"echo": capsule}, max_inflight_raw_bytes=0,
    )
    server.start()
    try:
        with GuardedCapsuleRPCClient(*server.address) as client:
            with pytest.raises(StorageGraphRPCError, match="raw-byte quota exceeded"):
                client.execute("echo", (torch.ones(1),), request_id="over-quota")
        assert materialize_calls == 0
        assert capsule.calls == 0
        assert server.inflight_raw_bytes == 0
    finally:
        server.close()


def test_raw_byte_quota_is_global_across_concurrent_requests():
    entered = threading.Event()
    release = threading.Event()
    capsule = _EchoCapsule(entered=entered, release=release)
    server = GuardedCapsuleRPCServer(
        {"echo": capsule}, max_inflight_raw_bytes=4,
    )
    server.start()
    first_result = []

    def first_request():
        try:
            with GuardedCapsuleRPCClient(*server.address) as client:
                first_result.append(client.execute(
                    "echo", (torch.ones(1),), request_id="quota-first",
                ))
        except BaseException as exc:  # surfaced in the assertion below
            first_result.append(exc)

    thread = threading.Thread(target=first_request)
    thread.start()
    try:
        assert entered.wait(timeout=5)
        assert server.inflight_raw_bytes == 4
        with GuardedCapsuleRPCClient(*server.address) as client:
            with pytest.raises(StorageGraphRPCError, match="raw-byte quota exceeded"):
                client.execute("echo", (torch.ones(1),), request_id="quota-second")
        assert capsule.calls == 1
    finally:
        release.set()
        thread.join(timeout=5)
        server.close()
    assert len(first_result) == 1
    assert not isinstance(first_result[0], BaseException)
    assert server.inflight_raw_bytes == 0


def test_connection_limit_and_deadline_release_idle_connection():
    capsule = _EchoCapsule()
    server = GuardedCapsuleRPCServer(
        {"echo": capsule}, max_active_connections=1, socket_timeout_secs=0.15,
    )
    server.start()
    idle = socket.create_connection(server.address, timeout=1)
    try:
        deadline = time.monotonic() + 2
        while server.active_connections != 1 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert server.active_connections == 1
        with GuardedCapsuleRPCClient(*server.address, timeout=1) as client:
            with pytest.raises(StorageGraphRPCError, match="connection limit reached"):
                client.describe()

        deadline = time.monotonic() + 2
        while server.active_connections != 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server.active_connections == 0
    finally:
        idle.close()
        server.close()
