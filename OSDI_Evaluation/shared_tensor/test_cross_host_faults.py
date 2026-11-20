"""Fault controls must witness the failure they claim to qualify."""
import asyncio
import socket
import threading
import time

import pytest
import torch

from djinn.core.remote_tensor_contract import SCHEMA
from djinn.core.secure_serializer import SecureSerializer
from djinn.frontend.core.remote_tensor_rpc import _exchange
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from OSDI_Evaluation.shared_tensor import cross_host_faults as faults
from tests.test_remote_tensor_rpc import worker  # noqa: F401


def test_proxy_counts_every_upstream_attempt_and_only_one_injection(worker):
    # Both requests get real pre-execution worker refusals. Counting only the
    # selected injection would conceal the second upstream request.
    body = SecureSerializer.serialize_request(dict(
        schema=SCHEMA, op="group", session_id="absent", epoch=1, sequence=1))
    with faults.OneShotFaultProxy(worker.address, "group", "drop") as proxy:
        with pytest.raises(EOFError):
            _exchange(proxy.address, body, 2)
        response, _, _ = _exchange(proxy.address, body, 2)
        assert response["status"] == "error"
        observed = proxy.traffic_snapshot()
    assert observed["upstream_attempts"]["group"] == 2
    assert observed["selected_requests"] == 1
    assert observed["response_headers_seen"]["group"] == 2
    assert len(observed["dropped_outcomes"]) == 1
    assert observed["dropped_outcomes"][0]["commit_state"] == "uncommitted"


def test_slow_control_waits_for_actual_response_header(worker, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    server = worker.transport.server
    original = server._write_ingress_response

    async def gated(*args, **kwargs):
        entered.set()
        assert await asyncio.to_thread(release.wait, 3)
        return await original(*args, **kwargs)

    monkeypatch.setattr(server, "_write_ingress_response", gated)
    body = SecureSerializer.serialize_request(dict(
        schema=SCHEMA, op="materialize", session_id="absent", epoch=1, sequence=1))
    results = []
    with faults.OneShotFaultProxy(worker.address, "materialize", "slow", .01) as proxy:
        def request():
            try:
                results.append(_exchange(proxy.address, body, 3))
            except BaseException as error:
                results.append(error)

        thread = threading.Thread(target=request)
        thread.start()
        try:
            assert entered.wait(2)
            assert not proxy.triggered.is_set()
            release.set()
            assert proxy.triggered.wait(2)
        finally:
            release.set()
            thread.join(3)
        assert not thread.is_alive()
        assert len(results) == 1 and not isinstance(results[0], BaseException)


def test_proxy_closes_unfinished_owned_request(worker):
    proxy = faults.OneShotFaultProxy(worker.address, "group", "drop")
    host, port = proxy.address.rsplit(":", 1)
    with socket.create_connection((host, int(port)), timeout=2) as client:
        client.sendall(b"\x20")
        deadline = time.monotonic() + 1
        while not proxy.active_sockets and time.monotonic() < deadline:
            time.sleep(.005)
        assert proxy.active_sockets
        proxy.close()
    assert not any(thread.is_alive() for thread in proxy.threads)


def test_committed_loss_witnesses_one_execution_and_refuses_followups(worker):
    report = faults.ambiguous_group(worker.address, worker.runtime.max_bytes,
                                    expected_profile="compatibility")
    assert report["passed"] and report["committed_reply_loss_witnessed"]
    assert report["upstream_group_attempts"] == report["injected_responses"] == 1
    assert report["upstream_execute_attempts"] == 0
    assert report["followup_locally_refused"] and not report["replayed"]
    assert report["followup_error"] and report["eager_followup_error"]
    assert report["remaining_tensor_bytes"] == 0


def test_fault_control_refuses_a_different_negotiated_profile(worker):
    with pytest.raises(RemoteTensorV2Error, match="profile mismatch"):
        faults.ambiguous_group(worker.address, worker.runtime.max_bytes,
                               expected_profile="managed-tensor-v1")
    assert not worker.runtime.sessions


def test_lost_refusal_is_not_evidence_of_lost_committed_mutation(worker, monkeypatch):
    from djinn.server import remote_tensor_groups

    def refuse(*args, **kwargs):
        raise ValueError("injected refusal before launch")

    monkeypatch.setattr(remote_tensor_groups, "prepare_group", refuse)
    with pytest.raises(AssertionError, match="committed response loss was not witnessed"):
        faults.ambiguous_group(worker.address, worker.runtime.max_bytes)
    assert worker.runtime.stats()["unique_tensor_bytes"] == 0


def test_orphan_expiry_has_positive_live_backing_witness(worker):
    manager = worker.manager
    manager._stop_monitor.set()
    manager.monitor_thread.join(timeout=2)
    assert not manager.monitor_thread.is_alive()
    manager._stop_monitor.clear()
    manager.heartbeat_timeout_secs = .6
    manager.monitor_interval_secs = .05
    manager.monitor_thread = threading.Thread(target=manager._monitor_loop, daemon=True)
    manager.monitor_thread.start()
    report = faults.orphan_expiry(worker.address, worker.runtime.max_bytes, .6, 5)
    assert report["live_backing_witnessed"]
    assert report["initial_unique_tensor_bytes"] == 4096
    assert report["samples"][-1]["unique_tensor_bytes"] == 0
    assert report["identity"]["cuda_initialized"] is False


def test_zero_backing_cannot_pass_orphan_expiry(worker, monkeypatch):
    monkeypatch.setattr(faults, "observer_bytes", lambda *args: 0)
    with pytest.raises(AssertionError, match="orphan live backing was not witnessed"):
        faults.orphan_expiry(worker.address, worker.runtime.max_bytes, .6, 5)


def _slow_delivery(monkeypatch, *, failure=None, corrupt=False):
    import djinn.frontend.core.remote_tensor_rpc as rpc

    class Proxy:
        def __init__(self, *args):
            self.address = "fake:1"
            self.triggered = threading.Event()
            self.triggered.set()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    class Value:
        def materialize(self):
            if failure is not None:
                raise failure
            return torch.zeros(2048, 2048) if corrupt else torch.ones(2048, 2048)

    class Session:
        def __init__(self, *args, **kwargs):
            pass

        def tensor(self, value):
            return Value()

        def close(self):
            pass

    monkeypatch.setattr(faults, "OneShotFaultProxy", Proxy)
    monkeypatch.setattr(faults, "observer_bytes", lambda *args: 0)
    monkeypatch.setattr(rpc, "RemoteTensorSession", Session)


def test_slow_consumer_reports_transport_loss_as_liveness_only(monkeypatch):
    _slow_delivery(monkeypatch, failure=EOFError("delivery abandoned"))
    report = faults.slow_consumer("fake:1", 16 * 1024**2, .01)
    assert report["qualification"] == "control_liveness_only"
    assert report["control_liveness"] and not report["delivered"]
    assert report["delivery_correct"] is None
    assert report["client_error"]["category"] == "transport_failure"


@pytest.mark.parametrize("failure,corrupt,match", [
    (RuntimeError("unexpected decoder defect"), False, "unexpected slow-consumer"),
    (None, True, "incorrect output"),
])
def test_slow_consumer_does_not_hide_unexpected_error_or_corruption(
        monkeypatch, failure, corrupt, match):
    _slow_delivery(monkeypatch, failure=failure, corrupt=corrupt)
    with pytest.raises((RuntimeError, AssertionError), match=match):
        faults.slow_consumer("fake:1", 16 * 1024**2, .01)


def test_strict_delivery_rejects_malformed_policy_and_changed_pause():
    for policy in (1, "true", None):
        with pytest.raises(ValueError, match="boolean"):
            faults.slow_consumer("unused:1", 16 * 1024**2, 3, require_delivery=policy)
    with pytest.raises(ValueError, match="three-second"):
        faults.slow_consumer("unused:1", 16 * 1024**2, .01, require_delivery=True)


def test_strict_cpu_delivery_records_actual_receipt_and_owner_cleanup(worker):
    report = faults.slow_consumer(worker.address, worker.runtime.max_bytes, 3,
                                  expected_profile="compatibility", require_delivery=True)
    assert report["passed"] and report["cleanup_confirmed"]
    assert report["require_delivery"] and report["delivery_correct"]
    proxy, client = report["proxy_delivery"], report["client_receipt"]
    assert proxy["upstream_body_bytes"] == proxy["downstream_body_bytes"] == client["body_bytes"]
    assert client["body_bytes"] > 16 * 1024**2
    assert proxy["proxy_header_monotonic"] <= proxy["pause_started_monotonic"]
    assert proxy["pause_started_monotonic"] <= report["control_started_monotonic"]
    assert report["control_ended_monotonic"] <= proxy["pause_ended_monotonic"]
    assert client["client_header_monotonic"] <= client["client_full_body_monotonic"]
    assert report["worker_epoch_before"] == report["worker_epoch_after"]
    assert not worker.runtime.sessions


def test_slow_proxy_streams_header_before_complete_upstream_body():
    import struct
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    release = threading.Event()
    errors = []
    def upstream():
        try:
            conn, _ = listener.accept()
            with conn:
                header = faults._exact(conn, 9)
                faults._exact(conn, struct.unpack(">Q", header[1:])[0])
                conn.sendall(b"\x20" + struct.pack(">Q", 2) + b"a")
                assert release.wait(2)
                conn.sendall(b"b")
        except BaseException as error:
            errors.append(error)
    thread = threading.Thread(target=upstream)
    thread.start()
    proxy = faults.OneShotFaultProxy("%s:%s" % listener.getsockname(), "materialize", "slow", .01)
    try:
        body = SecureSerializer.serialize_request({"op": "materialize"})
        host, port = proxy.address.rsplit(":", 1)
        with socket.create_connection((host, int(port)), timeout=2) as client:
            client.sendall(b"\x20" + struct.pack(">Q", len(body)) + body)
            assert faults._exact(client, 9) == b"\x20" + struct.pack(">Q", 2)
            assert faults._exact(client, 1) == b"a"
            release.set()
            assert faults._exact(client, 1) == b"b"
    finally:
        release.set()
        proxy.close()
        listener.close()
        thread.join(2)
    assert not errors and not thread.is_alive()
    assert proxy.delivery["upstream_body_bytes"] == proxy.delivery["downstream_body_bytes"] == 2


def test_strict_transport_failure_cannot_pass_as_liveness(worker, monkeypatch):
    server = worker.transport.server
    original_write = server._write_ingress_response
    async def lost_materialization(writer, kind, body):
        from djinn.wire.result_segments import ResultSegments
        if isinstance(body, ResultSegments) and len(body) > 16 * 1024**2:
            writer.write(bytes([kind]) + len(body).to_bytes(8, "big"))
            await writer.drain()
            writer.close()
            return
        return await original_write(writer, kind, body)
    monkeypatch.setattr(server, "_write_ingress_response", lost_materialization)
    with pytest.raises(AssertionError, match="not delivered") as caught:
        faults.slow_consumer(worker.address, worker.runtime.max_bytes, 3, require_delivery=True)
    report = caught.value.delivery_report
    assert not report["passed"]
    assert report["proxy_delivery"]["exception_side"] == "upstream_body"
    assert report["proxy_delivery"]["upstream_body_bytes"] == 0
    assert report["client_receipt"]["exception_type"] == "EOFError"


@pytest.mark.parametrize("defect,match", [
    ("corrupt", "incorrect output"),
    ("missing_receipt", "telemetry changed"),
    ("epoch", "incarnation changed"),
])
def test_strict_delivery_refuses_corruption_missing_receipt_and_worker_change(worker, monkeypatch, defect, match):
    if defect == "corrupt":
        original = torch.equal
        monkeypatch.setattr(torch, "equal", lambda left, right:
                            False if tuple(left.shape) == (2048, 2048) else original(left, right))
    elif defect == "missing_receipt":
        from contextlib import contextmanager
        @contextmanager
        def no_trace(*args):
            yield
        monkeypatch.setattr(faults, "_client_receipt_trace", no_trace)
    else:
        from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
        original = RemoteTensorSession.stats
        calls = []
        def changed(self):
            value = original(self)
            if self.address == worker.address:
                calls.append(None)
                if len(calls) >= 3:
                    value["worker_epoch"] = "different-worker"
            return value
        monkeypatch.setattr(RemoteTensorSession, "stats", changed)
    with pytest.raises(AssertionError, match=match) as caught:
        faults.slow_consumer(worker.address, worker.runtime.max_bytes, 3, require_delivery=True)
    assert not caught.value.delivery_report["passed"]


def test_close_uses_remaining_absolute_budget_and_refuses_expiry():
    class Session:
        _lock = threading.RLock()
        timeout = 30
        seen = None
        def close(self):
            self.seen = self.timeout
    session = Session()
    faults._close_session_before(session, time.monotonic() + .5)
    assert 0 < session.seen <= .5
    with pytest.raises(TimeoutError, match="unconfirmed"):
        faults._close_session_before(session, time.monotonic() - 1)
