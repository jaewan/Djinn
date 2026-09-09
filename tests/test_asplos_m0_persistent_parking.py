"""Focused oracles for routing explicit state through phase-driven parking."""

import asyncio

import torch

from djinn.handlers.agent_handler import AgentPhaseHandler
from djinn.server.persistent_state_store import PersistentStateStore
from tests.asplos_client_harness import (
    CLIENT_PRELUDE as _CLIENT_PRELUDE,
    run_client_subprocess as _run_client_subprocess,
)


class _NoopMetrics:
    def record_semantic_signal(self, phase):
        pass


def _install_phase_dependencies(monkeypatch, store):
    import djinn.server.memory_metrics as metrics_module
    import djinn.server.multi_tenant.kv_session_manager as kv_module
    import djinn.server.persistent_state_store as state_module

    monkeypatch.setattr(state_module, "get_persistent_state_store", lambda: store)
    monkeypatch.setattr(kv_module, "get_kv_session_manager", lambda: None)
    monkeypatch.setattr(metrics_module, "get_metrics", lambda: _NoopMetrics())


def test_phase_handler_waits_for_persistent_state_placement(monkeypatch):
    """An acknowledged phase response must describe completed placement."""
    store = PersistentStateStore(
        device=torch.device("cpu"),
        host_capacity_bytes=1024 * 1024,
    )
    value = torch.tensor([1.0, 2.0, 3.0])
    store.persist(state_id="a1", session_id="tenant-a", tensor=value)

    _install_phase_dependencies(monkeypatch, store)

    async def exercise():
        handler = AgentPhaseHandler()
        parked = await handler.on_phase_signal("tenant-a", "IO_WAIT", {})
        assert parked["status"] == "ok", parked
        assert parked["action"] == "parked"
        assert parked["persistent_state"]["moved_states"] == 1
        assert store.stats()["resident_bytes"] == 0
        assert store.stats()["parked_bytes"] == value.numel() * value.element_size()

        restored = await handler.on_phase_signal("tenant-a", "COMPUTE", {})
        assert restored["status"] == "ok", restored
        assert restored["action"] == "restored"
        assert restored["persistent_state"]["moved_states"] == 1
        assert store.stats()["parked_bytes"] == 0
        assert store.read(state_id="a1", session_id="tenant-a").tolist() == value.tolist()

    asyncio.run(exercise())


def test_phase_handler_does_not_ack_failed_parking(monkeypatch):
    """Exhausted host backing must not be reported as reclaimed capacity."""
    store = PersistentStateStore(
        device=torch.device("cpu"),
        host_capacity_bytes=4,
    )
    value = torch.tensor([1.0, 2.0])
    store.persist(state_id="a1", session_id="tenant-a", tensor=value)
    _install_phase_dependencies(monkeypatch, store)

    result = asyncio.run(
        AgentPhaseHandler().on_phase_signal("tenant-a", "IO_WAIT", {})
    )

    assert result["status"] == "error", result
    assert result["action"] == "park_failed"
    assert result["persistent_state"]["failed_states"] == 1
    assert store.stats()["resident_bytes"] == value.numel() * value.element_size()
    assert store.stats()["parked_bytes"] == 0
    assert store.read(state_id="a1", session_id="tenant-a").tolist() == value.tolist()


def test_synchronous_public_phase_signal_crosses_the_wire_and_waits_for_reply():
    """Normal synchronous applications need a real phase barrier, not a false True."""
    body = r'''
worker = WorkerDouble(reserve_band_socket())
signals = []


@worker.handle(MessageType.SIGNAL_PHASE)
def handle_signal(payload):
    request = SecureSerializer.deserialize_request(payload)
    signals.append(request)
    return SecureSerializer.serialize_response(
        {"status": "ok", "action": "parked", "completed": True}
    )


worker.start()
init_result = djinn.init(server_address=worker.address, auto_connect=True)
with djinn.session(session_id="sync-phase-client"):
    signaled = djinn.signal_phase("IO_WAIT")

asyncio.run(shutdown_runtime())
worker.stop()

print("init_status=", init_result.get("status"))
print("signaled=", signaled)
print("signals=", signals)
print("handler_errors=", worker.handler_errors)

assert init_result.get("status") == "success", init_result
assert signaled is True
assert len(signals) == 1, signals
assert signals[0]["session_id"] == "sync-phase-client"
assert signals[0]["phase"] == "IO_WAIT"
assert worker.handler_errors == [], worker.handler_errors
'''

    completed = _run_client_subprocess(_CLIENT_PRELUDE + body)
    print(completed.stdout, end="")
    assert completed.returncode == 0, (
        "synchronous signal_phase did not reach the worker\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
