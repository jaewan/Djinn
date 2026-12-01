"""An unbound phase timer may not act on a reused session identifier."""
import asyncio
from contextlib import nullcontext
from types import SimpleNamespace

import pytest


class _Manager:
    def __init__(self):
        self.generation = 'old'
        self.events = []

    async def park_kv_to_host(self, sid, publication_guard=None):
        from djinn.server.multi_tenant.kv_session_manager import KVPlacementResult
        self.events.append(('park', sid, self.generation))
        return KVPlacementResult('moved', moved_bytes=16)

    async def set_prefetch_in_progress(self, sid, value):
        self.events.append(('flag', sid, self.generation, value))
        return True

    async def restore_kv_from_host(self, sid, publication_guard=None):
        self.events.append(('restore', sid, self.generation))
        return 16


class _Store:
    def __init__(self, failed):
        self.failed = failed

    def renew_session_lease(self, sid):
        return True

    def park_session(self, sid):
        return {'failed_states': int(self.failed), 'moved_states': 0}

    def get_parked_size_bytes(self, sid):
        return 0

    def restore_session(self, sid):
        return {'failed_states': 0, 'moved_states': 0}


def _install(monkeypatch, manager, store):
    from djinn.server import gpu_serialization, memory_metrics, persistent_state_store
    from djinn.server.multi_tenant import kv_session_manager

    monkeypatch.setattr(kv_session_manager, 'get_kv_session_manager', lambda: manager)
    monkeypatch.setattr(persistent_state_store, 'get_persistent_state_store', lambda: store)
    monkeypatch.setattr(memory_metrics, 'get_metrics', lambda: SimpleNamespace(
        record_semantic_signal=lambda *_: None, record_semantic_prefetch=lambda *_: None))
    monkeypatch.setattr(gpu_serialization, '_lock', None)
    monkeypatch.setattr(gpu_serialization, '_owner_task', None)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    monkeypatch.setattr('djinn.server.gpu_reservation.get_gpu_reservation_controller',
                        lambda: SimpleNamespace(reservation=lambda **_kwargs: nullcontext()))


@pytest.mark.asyncio
@pytest.mark.parametrize('failed', [False, True])
async def test_io_wait_does_not_prefetch_after_failure_or_session_reuse(monkeypatch, failed):
    from djinn.handlers.agent_handler import AgentPhaseHandler

    manager, store = _Manager(), _Store(failed)
    _install(monkeypatch, manager, store)
    handler = AgentPhaseHandler()
    response = await handler.on_phase_signal('same-id', 'IO_WAIT', {'estimated_resume_ms': 1})
    assert response['status'] == ('error' if failed else 'ok')
    manager.generation = 'replacement'
    await asyncio.sleep(0.02)
    assert manager.events == [('park', 'same-id', 'old')]


@pytest.mark.asyncio
async def test_compute_still_restores_kv_on_demand(monkeypatch):
    from djinn.handlers.agent_handler import AgentPhaseHandler

    manager = _Manager()
    _install(monkeypatch, manager, _Store(False))
    response = await AgentPhaseHandler().on_phase_signal('same-id', 'COMPUTE', {})
    assert response['status'] == 'ok' and response['kv_action'] == 'restored'
    assert manager.events == [('restore', 'same-id', 'old')]


@pytest.mark.asyncio
async def test_idle_tracker_refuses_unbound_timers(monkeypatch):
    from djinn.server.multi_tenant import kv_session_manager
    from djinn.server.semantic_idle_detector import SemanticActivityTracker

    manager = _Manager()
    monkeypatch.setattr(kv_session_manager, 'get_kv_session_manager', lambda: manager)
    tracker = SemanticActivityTracker()
    tracker._event_loop = asyncio.get_running_loop()
    tracker.register_session('same-id')
    tracker.mark_signal_managed('same-id', estimated_resume_ms=1)
    tracker.schedule_prefetch('same-id')
    manager.generation = 'replacement'
    await asyncio.sleep(0.02)
    await tracker._execute_prefetch('same-id')
    assert not manager.events
