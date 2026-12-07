"""Owned phase admission, completion joins, and recoverable partial placement."""
import asyncio
import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from djinn.server.owned_phase import handle_owned_phase
from djinn.server.multi_tenant.kv_session_manager import KVPlacementResult
import djinn.server.session_manager as leases

# Typed park outcome a manager reports for each pre-existing residency.
_PARK_FOR_RESIDENCY = {
    'absent': KVPlacementResult('absent'),
    'swapped': KVPlacementResult('already_parked'),
    'resident': KVPlacementResult('refused', 'memory_limit'),
    'missing': KVPlacementResult('state_lost', 'missing_authoritative_kv'),
    'unknown': KVPlacementResult('state_lost', 'conflicting_kv_authority'),
}


@pytest.fixture
def rig(monkeypatch):
    monkeypatch.setattr(leases, 'get_memory_metrics', lambda: None)
    manager = leases.SessionManager(vmu=None, monitor_interval_secs=60)
    hold = manager.admit_request('s', 3, 'seed', time.monotonic() + 60)
    hold.release()
    calls = []
    result = dict(failed_states=[], moved_states=1, moved_bytes=16)
    store = SimpleNamespace(
        park_session=lambda sid: calls.append('park') or result,
        restore_session=lambda sid: calls.append('restore') or result,
        get_parked_size_bytes=lambda sid: 16)
    class KV:
        async def park_kv_to_host(self, sid, *, publication_guard):
            with publication_guard():
                assert publication_guard.lease is manager.sessions[sid]
            calls.append('kv_park'); return KVPlacementResult('moved', moved_bytes=8)
        async def restore_kv_from_host(self, sid, *, publication_guard):
            with publication_guard():
                assert publication_guard.lease is manager.sessions[sid]
            calls.append('kv_restore'); return 8
        def session_residency(self, sid):
            return 'swapped' if 'kv_restore' not in calls else 'resident'
        async def phase_residency(self, sid):
            return self.session_residency(sid)
    monkeypatch.setattr(leases, 'get_session_manager', lambda: manager)
    monkeypatch.setattr('djinn.server.persistent_state_store._store', store)
    monkeypatch.setattr('djinn.server.persistent_state_store.get_persistent_state_store', lambda: store)
    monkeypatch.setattr('djinn.server.multi_tenant.kv_session_manager.get_kv_session_manager', lambda: KV())
    monkeypatch.setattr('djinn.server.gpu_reservation.get_gpu_reservation_controller',
                        lambda: SimpleNamespace(reservation=lambda **kw: nullcontext()))
    monkeypatch.setattr('djinn.server.gpu_serialization._lock', None)
    server = SimpleNamespace(_v1_deadline=lambda req: time.monotonic()+60)
    yield SimpleNamespace(manager=manager, store=store, calls=calls, result=result, server=server)
    manager.close()


def request(**kw):
    return dict(session_id='s', epoch=3, phase='IO_WAIT', **kw)


@pytest.mark.parametrize('phase,expected', [('IO_WAIT', ['kv_park','park']), ('COMPUTE', ['restore','kv_restore'])])
def test_completed_transition_and_repeat(rig, phase, expected):
    async def run():
        for _ in range(2):
            result = await handle_owned_phase(rig.server, dict(session_id='s',epoch=3,phase=phase))
            assert result['status'] == 'ok'
            assert rig.manager.sessions['s'].resource_borrows == 0
        assert rig.calls == expected * 2
    asyncio.run(run())


def test_model_step_session_can_park_and_restore(rig):
    rig.manager.sessions['s'].model_step_protocol = True
    async def run():
        for phase in ('IO_WAIT', 'COMPUTE'):
            result = await handle_owned_phase(rig.server, dict(session_id='s', epoch=3, phase=phase))
            assert result['status'] == 'ok'
        assert rig.calls == ['kv_park', 'park', 'restore', 'kv_restore']
        assert rig.manager.sessions['s'].model_step_protocol
    asyncio.run(run())


@pytest.mark.parametrize('phase', ['IO_WAIT', 'COMPUTE'])
@pytest.mark.parametrize('device', ['cpu', 'cuda:3'])
def test_persistent_transition_passes_its_selected_device(rig, monkeypatch, phase, device):
    import torch
    selected = []
    rig.store.device = torch.device(device)

    async def run(launch, synchronize, *, cuda_device=None):
        selected.append(cuda_device)
        return launch()

    monkeypatch.setattr('djinn.server.completion_safe_launch.run_completion_safe', run)
    result = asyncio.run(handle_owned_phase(
        rig.server, dict(session_id='s', epoch=3, phase=phase)))
    assert result['status'] == 'ok'
    assert selected == [None if device == 'cpu' else torch.device(device)]


@pytest.mark.parametrize('changes,code', [({'session_id':'missing'},'SESSION_LEASE_INVALID'),
    ({'epoch':4},'STALE_EPOCH'), ({'epoch':True},'INVALID_EPOCH'), ({'phase':'BAD'},'INVALID_PHASE')])
def test_invalid_is_effect_free(rig, changes, code):
    req=request(); req.update(changes)
    assert asyncio.run(handle_owned_phase(rig.server, req))['code']==code
    assert rig.calls == [] and set(rig.manager.sessions)=={'s'}


def test_busy_refuses_without_placement(rig):
    hold=rig.manager.admit_request('s',3,'busy',time.monotonic()+60)
    try:
        assert asyncio.run(handle_owned_phase(rig.server,request()))['code']=='REQUEST_LIFETIME_SESSION_BUSY'
        assert not rig.calls
    finally:
        hold.release()


def test_partial_reports_completed_kv_and_preserves_retry(rig):
    rig.result['failed_states']=[{'state_id':'x','error':'host quota'}]
    result=asyncio.run(handle_owned_phase(rig.server,request()))
    assert result['code']=='PHASE_TRANSITION_PARTIAL'
    assert result['progress']['kv_bytes']==8
    assert rig.manager.sessions['s'].resource_borrows==0
    rig.result['failed_states']=[]
    assert asyncio.run(handle_owned_phase(rig.server,request()))['status']=='ok'


def test_cancel_joins_copy_and_refuses_following_stage(rig):
    entered, finish=threading.Event(), threading.Event()
    def restore(sid):
        entered.set()
        assert finish.wait(3)
        return rig.result
    rig.store.restore_session=restore
    async def run():
        req=request(); req['phase']='COMPUTE'
        task=asyncio.create_task(handle_owned_phase(rig.server,req))
        while not entered.is_set():
            await asyncio.sleep(.001)
        task.cancel(); await asyncio.sleep(.01); task.cancel()
        assert not task.done()
        assert rig.manager.sessions['s'].resource_borrows==1
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert 'kv_restore' not in rig.calls
        assert rig.manager.sessions['s'].resource_borrows==0
    try:
        asyncio.run(run())
    finally:
        finish.set()


def test_close_revokes_but_copy_remains_owned(rig):
    entered, finish=threading.Event(), threading.Event()
    def park(sid):
        entered.set(); assert finish.wait(3); return rig.result
    rig.store.park_session=park
    async def run():
        task=asyncio.create_task(handle_owned_phase(rig.server,request()))
        while not entered.is_set():
            await asyncio.sleep(.001)
        lease=rig.manager.sessions['s']
        rig.manager.begin_close(lease, expected_epoch=3)
        assert lease.resource_borrows==1
        finish.set()
        result=await task
        assert result['status']=='error'
        assert lease.resource_borrows==0
    try:
        asyncio.run(run())
    finally:
        finish.set()


def test_task_creation_failure_releases_parent_custody(rig, monkeypatch):
    async def run():
        def fail(coro):
            raise MemoryError('owner allocation')
        monkeypatch.setattr('djinn.server.owned_phase.asyncio.create_task', fail)
        result = await handle_owned_phase(rig.server, request())
        assert result['code'] == 'PHASE_TRANSITION_FAILED'
        assert rig.manager.sessions['s'].resource_borrows == 0
        assert rig.calls == []
    asyncio.run(run())


def test_expired_deadline_refuses_before_copy(rig):
    rig.server._v1_deadline = lambda req: time.monotonic() - 1
    result = asyncio.run(handle_owned_phase(rig.server, request()))
    assert result['status'] == 'error'
    assert rig.calls == []
    assert rig.manager.sessions['s'].resource_borrows == 0


def test_terminal_obligation_blocks_phase(rig):
    lease = rig.manager.sessions['s']
    lease.terminal_obligations.add('unfinished')
    try:
        result = asyncio.run(handle_owned_phase(rig.server, request()))
        assert result['code'] == 'REQUEST_LIFETIME_SESSION_BUSY'
        assert rig.calls == []
    finally:
        lease.terminal_obligations.clear()


def test_cleaned_session_is_not_reopened(rig):
    lease = rig.manager.sessions['s']
    lease.state = leases.SessionState.CLEANED
    req = request(); req['epoch'] = 4
    result = asyncio.run(handle_owned_phase(rig.server, req))
    assert result['code'] == 'SESSION_LEASE_INVALID'
    assert rig.manager.sessions['s'] is lease and lease.epoch == 3
    assert rig.calls == []


def test_unknown_completion_quarantines_hold(rig, monkeypatch):
    import djinn.server.completion_safe_launch as completion
    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    async def unsafe(*args, **kwargs):
        completion._completion_fault = RuntimeError('terminal fence failed')
        raise completion.GpuCompletionUnknown('terminal fence failed')
    monkeypatch.setattr(completion, 'run_completion_safe', unsafe)
    result = asyncio.run(handle_owned_phase(rig.server, request()))
    lease = rig.manager.sessions['s']
    try:
        assert result['status'] == 'error'
        assert lease.resource_borrows == 1
        assert len(completion._quarantine) == 1
    finally:
        # The fake fence failure has no actual outstanding work.
        for hold in list(lease.request_holds.values()):
            hold.release()


def test_shutdown_refuses_new_phase(rig):
    rig.server._v1_stopping = True
    result = asyncio.run(handle_owned_phase(rig.server, request()))
    assert result['code'] == 'REQUEST_ADMISSION_REFUSED'
    assert not rig.calls


def test_kv_action_distinguishes_restore_from_missing_state(rig, monkeypatch):
    req = request(); req['phase'] = 'COMPUTE'
    assert asyncio.run(handle_owned_phase(rig.server, req))['kv_action'] == 'restored'
    monkeypatch.setattr('djinn.server.multi_tenant.kv_session_manager.get_kv_session_manager', lambda: None)
    assert asyncio.run(handle_owned_phase(rig.server, req))['kv_action'] == 'no_kv_state'


@pytest.mark.parametrize('phase,residency', [('IO_WAIT', 'resident'), ('COMPUTE', 'swapped'),
    ('IO_WAIT', 'missing'), ('COMPUTE', 'missing'), ('IO_WAIT', 'unknown'), ('COMPUTE', 'unknown')])
def test_unachieved_kv_placement_refuses_and_preserves_persistent_progress(rig, monkeypatch, phase, residency):
    class KV:
        async def park_kv_to_host(self, sid, **kwargs):
            return _PARK_FOR_RESIDENCY[residency]
        async def restore_kv_from_host(self, sid, **kwargs):
            return 0
        def session_residency(self, sid):
            return residency
        async def phase_residency(self, sid):
            return residency
    monkeypatch.setattr('djinn.server.multi_tenant.kv_session_manager.get_kv_session_manager', lambda: KV())
    result = asyncio.run(handle_owned_phase(rig.server, dict(session_id='s', epoch=3, phase=phase)))
    assert result['status'] == 'error' and result['code'] == 'PHASE_TRANSITION_PARTIAL'
    assert 'action' not in result
    assert result['progress']['kv_residency'] == residency
    assert result['progress']['kv_bytes'] == 0
    assert result['progress']['persistent_state']['moved_bytes'] == 16
    assert not rig.manager.sessions['s'].resource_borrows


@pytest.mark.parametrize('phase,residency,action', [('IO_WAIT', 'absent', 'no_kv_state'),
    ('COMPUTE', 'absent', 'no_kv_state'), ('IO_WAIT', 'swapped', 'already_parked'),
    ('COMPUTE', 'resident', 'already_resident')])
def test_zero_copy_already_target_or_absent_is_success(rig, monkeypatch, phase, residency, action):
    class KV:
        async def park_kv_to_host(self, sid, **kwargs):
            return _PARK_FOR_RESIDENCY[residency]
        async def restore_kv_from_host(self, sid, **kwargs):
            return 0
        def session_residency(self, sid):
            return residency
        async def phase_residency(self, sid):
            return residency
    monkeypatch.setattr('djinn.server.multi_tenant.kv_session_manager.get_kv_session_manager', lambda: KV())
    result = asyncio.run(handle_owned_phase(rig.server, dict(session_id='s', epoch=3, phase=phase)))
    assert result['status'] == 'ok' and result['kv_action'] == action
    assert not rig.manager.sessions['s'].resource_borrows


@pytest.mark.parametrize('exists,payload,swapped,authoritative,mapping,expected', [
    (False, False, False, False, False, 'absent'),
    (True, False, False, False, False, 'absent'),
    (True, False, False, True, False, 'missing'),
    (True, True, False, True, False, 'resident'),
    (True, False, True, True, False, 'missing'),
    (True, False, True, True, None, 'missing'),
    (True, False, True, True, True, 'swapped'),
    (True, True, True, True, True, 'unknown'),
])
def test_phase_residency_checks_real_metadata_without_creating_pool(monkeypatch,
        exists, payload, swapped, authoritative, mapping, expected):
    from djinn.server.multi_tenant.kv_session_manager import KVSessionManager, KVSession
    import djinn.server.host_swap_pool_v2 as pools
    kv = KVSessionManager()
    if exists:
        kv._sessions['s'] = KVSession('s', -1, kv_cache=object() if payload else None,
            is_swapped=swapped, had_authoritative_kv=authoritative)
    # This opaque payload cannot be read or sized as a tensor. Only metadata
    # and the existing pool mapping are admissible for this query.
    monkeypatch.setattr(pools, 'get_swap_pool', lambda *a, **k: pytest.fail('pool construction'))
    monkeypatch.setattr(pools, '_global_swap_pool',
                        SimpleNamespace(is_swapped=lambda sid: mapping) if mapping is not None else None)
    assert asyncio.run(kv.phase_residency('s')) == expected


def test_public_close_waits_before_releasing_any_state(rig, monkeypatch):
    from types import MethodType
    from djinn.server.server import DjinnServer
    entered, finish = threading.Event(), threading.Event()
    def park(sid):
        entered.set(); assert finish.wait(3); return rig.result
    rig.store.park_session = park
    released = []
    rig.store.release_session = lambda sid: released.append('persistent') or 1
    class KV:
        async def park_kv_to_host(self, sid, **kwargs):
            return KVPlacementResult('absent')
        async def close_session(self, sid):
            released.append('kv'); return 0
    kv_owner = KV()
    monkeypatch.setattr('djinn.server.multi_tenant.kv_session_manager._global_kv_session_manager', kv_owner)
    monkeypatch.setattr('djinn.server.multi_tenant.kv_session_manager.get_kv_session_manager', lambda: kv_owner)
    monkeypatch.setattr('djinn.server.server.get_session_manager', lambda: rig.manager)
    monkeypatch.setattr('djinn.server.semantic_idle_detector.get_activity_tracker', lambda: None)
    server = rig.server
    server._v1_requests = {}
    server._pending_tasks = {}
    server._close_session_resources_impl = MethodType(DjinnServer._close_session_resources_impl, server)
    server._close_v1_session = MethodType(DjinnServer._close_v1_session, server)
    async def run():
        server._task_lock = asyncio.Lock()
        phase = asyncio.create_task(handle_owned_phase(server, request()))
        while not entered.is_set():
            await asyncio.sleep(.001)
        close = asyncio.create_task(server._close_v1_session('s', 3))
        await asyncio.sleep(.01)
        assert released == [] and not close.done()
        assert rig.manager.sessions['s'].resource_borrows == 1
        finish.set()
        assert (await phase)['status'] == 'error'
        await close
        assert released == ['kv', 'persistent']
        assert rig.manager.sessions['s'].state is leases.SessionState.CLEANED
        assert not server._v1_phase_owners
    try:
        asyncio.run(run())
    finally:
        finish.set()


@pytest.mark.parametrize('outcome,code', [('indeterminate', 'KV_PARK_INDETERMINATE'),
                                          ('stale', 'STALE_EPOCH')])
def test_unsafe_kv_park_outcome_skips_persistent_copies(rig, monkeypatch, outcome, code):
    class KV:
        async def park_kv_to_host(self, sid, *, publication_guard):
            return KVPlacementResult(outcome, 'injected')
        async def phase_residency(self, sid):
            return 'resident'
    monkeypatch.setattr('djinn.server.multi_tenant.kv_session_manager.get_kv_session_manager', lambda: KV())
    result = asyncio.run(handle_owned_phase(rig.server, request()))
    assert result['status'] == 'error' and result['code'] == code
    assert result['progress']['persistent_state'] == {'outcome': 'not_attempted'}
    assert result['progress']['kv_placement']['outcome'] == outcome
    assert 'park' not in rig.calls
    assert not rig.manager.sessions['s'].resource_borrows


def test_owned_phase_passes_hold_bound_guard_to_typed_park(rig, monkeypatch):
    seen = []
    class KV:
        async def park_kv_to_host(self, sid, *, publication_guard):
            with publication_guard():
                seen.append((publication_guard.lease is rig.manager.sessions[sid],
                             rig.manager.sessions[sid].epoch))
            return KVPlacementResult('already_parked')
        async def phase_residency(self, sid):
            return 'swapped'
    monkeypatch.setattr('djinn.server.multi_tenant.kv_session_manager.get_kv_session_manager', lambda: KV())
    result = asyncio.run(handle_owned_phase(rig.server, request()))
    assert result['status'] == 'ok' and result['kv_action'] == 'already_parked'
    assert seen == [(True, 3)]


def _ticket(**overrides):
    value = dict(session_id='s', incarnation='inc', lease_epoch=3, content_version=1, park_id='p1')
    value.update(overrides)
    return value


@pytest.mark.parametrize('stale', [None, 'park_changed'])
def test_compute_ticket_is_checked_before_persistent_restore(rig, monkeypatch, stale):
    seen = []
    class KV:
        async def check_park_ticket(self, sid, ticket):
            seen.append(('check', ticket.park_id)); return stale
        async def restore_kv_from_host(self, sid, *, publication_guard, expected_ticket=None):
            seen.append(('restore', expected_ticket.park_id)); return 8
        async def phase_residency(self, sid):
            return 'resident'
    monkeypatch.setattr('djinn.server.multi_tenant.kv_session_manager.get_kv_session_manager', lambda: KV())
    result = asyncio.run(handle_owned_phase(rig.server, dict(session_id='s', epoch=3, phase='COMPUTE', kv_ticket=_ticket())))
    if stale is None:
        assert result['status'] == 'ok' and seen == [('check', 'p1'), ('restore', 'p1')]
        assert rig.calls == ['restore']
    else:
        assert result['code'] == 'STALE_PARK_TICKET' and seen == [('check', 'p1')]
        assert rig.calls == []  # no persistent restore on behalf of a stale ticket
    assert not rig.manager.sessions['s'].resource_borrows


@pytest.mark.parametrize('kw', [dict(phase='COMPUTE', kv_ticket={'park_id': 'x'}),
                                dict(phase='COMPUTE', kv_ticket=_ticket(lease_epoch=2)),
                                dict(phase='COMPUTE', kv_ticket=_ticket(session_id='other')),
                                dict(phase='IO_WAIT', kv_ticket=_ticket())])
def test_invalid_public_ticket_refused_before_admission(rig, kw):
    params = dict(kw)
    phase_name = params.pop('phase')
    result = asyncio.run(handle_owned_phase(rig.server, dict(session_id='s', epoch=3,
                                                             phase=phase_name, **params)))
    assert result['code'] == 'INVALID_KV_TICKET' and rig.calls == []


def test_client_phase_waits_out_a_draining_borrow(rig, monkeypatch):
    """perf_a40_20261207 P3: IO_WAIT sent right after a step's reply can meet that step's hold
    still being released; it now waits (holding nothing) instead of leaving the KV resident."""
    monkeypatch.setenv('DJINN_PHASE_BUSY_WAIT_MS', '2000')
    hold = rig.manager.admit_request('s', 3, 'draining', time.monotonic() + 60)

    async def run():
        asyncio.get_running_loop().call_later(0.05, hold.release)
        started = time.monotonic()
        result = await handle_owned_phase(rig.server, request())
        return result, time.monotonic() - started
    result, waited = asyncio.run(run())
    assert result['status'] == 'ok' and 0.04 <= waited < 1.5
    assert rig.server._phase_busy_waits['waits'] == 1 and rig.server._phase_busy_waits['gave_up'] == 0
    assert rig.manager.sessions['s'].resource_borrows == 0


def test_client_phase_wait_is_bounded_and_server_parks_never_wait(rig, monkeypatch):
    monkeypatch.setenv('DJINN_PHASE_BUSY_WAIT_MS', '30')
    hold = rig.manager.admit_request('s', 3, 'long', time.monotonic() + 60)
    try:
        started = time.monotonic()
        assert asyncio.run(handle_owned_phase(rig.server, request()))['code'] == 'REQUEST_LIFETIME_SESSION_BUSY'
        assert 0.025 <= time.monotonic() - started < 1.0
        assert rig.server._phase_busy_waits['gave_up'] == 1
        started = time.monotonic()
        assert asyncio.run(handle_owned_phase(rig.server, request(), origin='pressure'))['code'] == \
            'REQUEST_LIFETIME_SESSION_BUSY'
        assert time.monotonic() - started < 0.02 and rig.server._phase_busy_waits['waits'] == 1
        assert rig.calls == []
    finally:
        hold.release()
