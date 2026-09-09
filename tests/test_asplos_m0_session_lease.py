"""Correctness oracles for persistent-state lease renewal and cleanup."""

import threading
import time

import pytest
import torch

from djinn.core.session_lease import SessionLeaseRenewer
from djinn.server.persistent_state_store import PersistentStateStore, StateNotFound
from djinn.server.session_manager import SessionManager
from djinn.wire.transport.protocol import LEASE_RENEW_STATE_ID
from tests.asplos_client_harness import (
    CLIENT_PRELUDE as _CLIENT_PRELUDE,
    run_client_subprocess as _run_client_subprocess,
)


def _manager(monkeypatch, *, timeout=0.12, monitor_interval=0.01):
    import djinn.server.session_manager as session_module

    monkeypatch.setattr(SessionManager, "_try_get_vmu", lambda self: None)
    monkeypatch.setattr(session_module, "get_memory_metrics", lambda: None)
    return SessionManager(
        heartbeat_timeout_secs=timeout,
        monitor_interval_secs=monitor_interval,
    )


def _wait_until(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_expired_lease_reclaims_only_its_parked_state(monkeypatch):
    manager = _manager(monkeypatch)
    store = PersistentStateStore(
        device=torch.device("cpu"),
        host_capacity_bytes=1024,
        session_manager=manager,
    )
    store.persist(
        state_id="a1",
        session_id="tenant-a",
        tensor=torch.tensor([1.0, 2.0]),
    )
    store.persist(
        state_id="b1",
        session_id="tenant-b",
        tensor=torch.tensor([9.0]),
    )
    store.park_session("tenant-a")

    keep_b_alive = threading.Event()

    def renew_b():
        while not keep_b_alive.wait(0.02):
            assert manager.heartbeat("tenant-b")

    renewer = threading.Thread(target=renew_b)
    renewer.start()
    try:
        assert _wait_until(lambda: store.session_stats("tenant-a")["entries"] == 0)
        assert store.session_stats("tenant-a")["parked_bytes"] == 0
        assert store.stats()["host_reserved_bytes"] == 0
        assert store.read(state_id="b1", session_id="tenant-b").tolist() == [9.0]
        with pytest.raises(StateNotFound):
            store.read(state_id="a1", session_id="tenant-a")
    finally:
        keep_b_alive.set()
        renewer.join(timeout=1)
        manager.close()


def test_renewed_idle_lease_survives_then_cleans_after_renewal_stops(monkeypatch):
    manager = _manager(monkeypatch)
    store = PersistentStateStore(
        device=torch.device("cpu"),
        host_capacity_bytes=1024,
        session_manager=manager,
    )
    value = torch.tensor([3.0, 4.0])
    store.persist(state_id="a1", session_id="tenant-a", tensor=value)
    store.park_session("tenant-a")

    try:
        live_until = time.monotonic() + 0.4
        while time.monotonic() < live_until:
            assert manager.heartbeat("tenant-a")
            time.sleep(0.02)

        assert store.session_stats("tenant-a")["parked_bytes"] == 8
        assert store.read(state_id="a1", session_id="tenant-a").tolist() == value.tolist()

        assert _wait_until(lambda: store.session_stats("tenant-a")["entries"] == 0)
        assert store.stats()["host_reserved_bytes"] == 0
    finally:
        manager.close()


def test_cleanup_rechecks_expiry_after_a_racing_heartbeat(monkeypatch):
    manager = _manager(monkeypatch, timeout=1.0)
    try:
        manager.create_session(session_id="tenant-a")
        assert manager.heartbeat("tenant-a")
        assert manager.kill_session("tenant-a", only_if_expired=True) == 0
        assert manager.get_session_info("tenant-a")["state"] == "active"
    finally:
        manager.close()


def test_session_id_cannot_be_reused_until_cleanup_callbacks_finish(monkeypatch):
    manager = _manager(monkeypatch, timeout=1.0)
    callback_started = threading.Event()
    finish_callback = threading.Event()
    callback_calls = []

    def blocked_cleanup(session_id):
        callback_calls.append(session_id)
        callback_started.set()
        assert finish_callback.wait(timeout=2)

    manager.register_cleanup_callback(blocked_cleanup)
    manager.create_session(session_id="tenant-a")
    killer = threading.Thread(target=manager.kill_session, args=("tenant-a",))
    killer.start()
    assert callback_started.wait(timeout=2)

    try:
        with pytest.raises(RuntimeError):
            manager.create_session(session_id="tenant-a")
        # A request racing the monitor must not invoke destructive callbacks a
        # second time while the first cleanup is still in progress.
        assert manager.kill_session("tenant-a", only_if_expired=True) == 0
        assert callback_calls == ["tenant-a"]
    finally:
        finish_callback.set()
        killer.join(timeout=2)

    try:
        assert not killer.is_alive()
        assert manager.create_session(session_id="tenant-a") == "tenant-a"
        assert manager.get_session_info("tenant-a")["state"] == "active"
    finally:
        manager.close()


def test_lease_expiry_uses_monotonic_time(monkeypatch):
    manager = _manager(monkeypatch, timeout=1.0)
    try:
        manager.create_session(session_id="tenant-a")
        lease = manager.sessions["tenant-a"]
        lease.last_heartbeat = time.time() + 3600
        lease.last_heartbeat_monotonic = time.monotonic() - 2

        assert not lease.is_alive
        assert manager.kill_session("tenant-a", only_if_expired=True) == 0
        assert manager.get_session_info("tenant-a")["state"] == "cleaned"
    finally:
        manager.close()


def test_internal_renewal_id_cannot_alias_application_state(monkeypatch):
    manager = _manager(monkeypatch, timeout=1.0)
    store = PersistentStateStore(
        device=torch.device("cpu"),
        host_capacity_bytes=1024,
        session_manager=manager,
    )
    try:
        with pytest.raises(ValueError, match="reserved"):
            store.persist(
                state_id=LEASE_RENEW_STATE_ID,
                session_id="tenant-a",
                tensor=torch.tensor([1.0]),
            )
        assert manager.get_session_info("tenant-a") is None

        store.persist(
            state_id="state-a",
            session_id="tenant-a",
            tensor=torch.tensor([1.0]),
        )
        before = manager.get_session_info("tenant-a")["last_heartbeat"]
        time.sleep(0.01)
        assert store.release(
            state_id=LEASE_RENEW_STATE_ID,
            session_id="tenant-a",
        )
        assert manager.get_session_info("tenant-a")["last_heartbeat"] > before
        assert store.session_stats("tenant-a")["entries"] == 1
        assert not store.release(
            state_id=LEASE_RENEW_STATE_ID,
            session_id="unknown-tenant",
        )
    finally:
        manager.close()


def test_failed_cleanup_callback_is_retried_before_lease_is_marked_clean(monkeypatch):
    manager = _manager(monkeypatch, timeout=0.05, monitor_interval=0.01)
    attempts = []

    def fail_once(session_id):
        attempts.append(session_id)
        if len(attempts) == 1:
            raise RuntimeError("injected cleanup failure")

    manager.register_cleanup_callback(fail_once)
    manager.create_session(session_id="tenant-a")
    manager.register_ref("tenant-a", "state-a")
    try:
        assert _wait_until(lambda: manager.get_stats()["cleanup_failures"] >= 1)
        assert _wait_until(
            lambda: manager.get_session_info("tenant-a")["state"] == "cleaned"
        )
        assert len(attempts) >= 2
        assert manager.get_stats()["cleanup_retries"] >= 1
    finally:
        manager.close()


def test_client_renewer_reference_counts_handles_and_stops_cleanly():
    class Coordinator:
        def __init__(self):
            self.calls = []

        async def renew_remote_state_session(self, session_id):
            self.calls.append(session_id)
            return True

    coordinator = Coordinator()
    renewer = SessionLeaseRenewer(interval_seconds=0.02, rpc_timeout_seconds=0.2)
    renewer.register("tenant-a", coordinator)
    renewer.register("tenant-a", coordinator)
    try:
        assert _wait_until(lambda: renewer.stats()["renewals_acknowledged"] >= 2)
        renewer.unregister("tenant-a")
        assert renewer.stats()["registered_handles"] == 1
        renewer.unregister("tenant-a")
        assert renewer.stats()["registered_sessions"] == 0
    finally:
        assert renewer.shutdown()

    assert coordinator.calls
    assert all(call == "tenant-a" for call in coordinator.calls)


def test_persistent_handle_renews_over_the_client_wire_without_server_imports():
    body = r'''
import time

os.environ["DJINN_SESSION_LEASE_RENEW_INTERVAL_SECONDS"] = "0.05"
os.environ["DJINN_SESSION_LEASE_RPC_TIMEOUT_SECONDS"] = "0.5"
worker = WorkerDouble(reserve_band_socket())
signals = []
state = {}


@worker.handle(MessageType.PERSIST_STATE)
def handle_persist(payload):
    request = SecureSerializer.deserialize_request(payload)
    state[request["state_id"]] = request["tensor"].clone()
    return SecureSerializer.serialize_response({"status": "success"})


@worker.handle(MessageType.RELEASE_STATE)
def handle_renew_or_release(payload):
    request = SecureSerializer.deserialize_request(payload)
    if request["type"] == "LEASE_RENEW":
        signals.append(request)
        return SecureSerializer.serialize_response({"status": "success", "released": True})
    state.pop(request["state_id"], None)
    return SecureSerializer.serialize_response({"status": "success"})


worker.start()
init_result = djinn.init(server_address=worker.address, auto_connect=True)
with djinn.session(session_id="wire-lease-tenant"):
    handle = djinn.persist(torch.tensor([1.0]))
    deadline = time.time() + 2
    while len(signals) < 2 and time.time() < deadline:
        time.sleep(0.01)
    handle.close()

time.sleep(0.1)
signals_after_close = len(signals)
time.sleep(0.15)
asyncio.run(shutdown_runtime())
worker.stop()

print("signals=", signals)
print("server_imports=", attempted_server_imports)
print("handler_errors=", worker.handler_errors)

assert init_result.get("status") == "success", init_result
assert len(signals) >= 2, signals
assert all(item["type"] == "LEASE_RENEW" for item in signals)
assert len(signals) == signals_after_close, signals
assert attempted_server_imports == [], attempted_server_imports
assert worker.handler_errors == [], worker.handler_errors
'''

    completed = _run_client_subprocess(_CLIENT_PRELUDE + body)
    print(completed.stdout, end="")
    assert completed.returncode == 0, (
        "persistent handle did not renew its worker lease\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
