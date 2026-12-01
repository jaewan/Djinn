"""Typed KV placement outcomes and exact committed-park tickets.

The real HostSwapPool and KVSessionManager run on CPU tensors with CUDA
doubles. A zero byte count must never certify absence or capacity, and a
delayed caller holding a ticket must never act on a successor incarnation.
"""
import asyncio
import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch


def _kv(value=1.0):
    return ((torch.full((1, 1, 2, 2), value), torch.full((1, 1, 2, 2), value)),)


KV_BYTES = 32


class _Lease:
    def __init__(self, session_id, epoch):
        self.session_id, self.epoch = session_id, epoch
        self.is_alive, self.protected_v1, self.resource_borrows = True, True, 0


@pytest.fixture
def env(monkeypatch):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    from djinn.server import completion_safe_launch as completion, gpu_serialization as serial
    from djinn.server import host_swap_pool_v2 as pools
    from djinn.server import session_manager as sm_module
    from djinn.server.multi_tenant import kv_session_manager as module

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    pool = pools.HostSwapPool(pool_size_gb=0.01, host_budget=HostMemoryBudget(1024 * 1024))
    monkeypatch.setattr(pools, 'get_swap_pool', lambda: pool)
    monkeypatch.setattr(pools, '_global_swap_pool', pool)
    monkeypatch.setattr(pools, '_require_cuda_source', lambda *_a: None)
    monkeypatch.setattr(pools, '_require_restore_device', lambda *_a: None)
    noop = lambda: None
    monkeypatch.setattr(pools, 'get_metrics', lambda: SimpleNamespace(
        record_swap_success=noop, record_swap_failure=noop,
        record_restore_success=noop, record_restore_failure=noop))
    monkeypatch.setattr(pools, '_allocate_host_kv_tensor',
                        lambda data: torch.empty(data.shape, dtype=data.dtype, device='cpu'))
    monkeypatch.setattr(pools, '_allocate_cuda_kv_tensor',
                        lambda data, device: torch.empty_like(data, device='cpu'))
    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    monkeypatch.setattr(serial, '_lock', None)
    monkeypatch.setattr(serial, '_owner_task', None)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    monkeypatch.setattr('djinn.server.gpu_reservation.get_gpu_reservation_controller',
                        lambda: SimpleNamespace(reservation=lambda **kwargs: nullcontext()))

    class Event:
        def record(self, _stream=None):
            pass

        def synchronize(self):
            pass

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'Event', Event)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: object())
    fence = SimpleNamespace(hook=None)

    def synchronize(_device=None):
        if fence.hook is not None:
            fence.hook()

    monkeypatch.setattr(torch.cuda, 'synchronize', synchronize)
    monkeypatch.setattr(module, '_swap_ttl_for', lambda sid: None)
    monkeypatch.setattr(module, '_swap_deadline_probe_for', lambda sid: None)
    sessions = SimpleNamespace(lock=threading.RLock(), sessions={})  # production SessionManager.lock is an RLock
    monkeypatch.setattr(sm_module, 'get_session_manager', lambda: sessions)
    manager = module.KVSessionManager()

    def add(session_id='s', *, lease=None, kv=None, **kwargs):
        sess = module.KVSession(session_id, 0, kv_cache=_kv() if kv is None else kv,
                                bytes_used=KV_BYTES, _publication_lease=lease, **kwargs)
        manager._sessions[session_id] = sess
        manager.stats['kv_bytes_pinned'] += KV_BYTES if sess.kv_cache is not None else 0
        return sess

    def lease(session_id='s', epoch=1):
        item = _Lease(session_id, epoch)
        sessions.sessions[session_id] = item
        return item

    def guard(item):
        guard = sm_module.SessionPublicationGuard(sessions, item, item.epoch)
        return guard

    return SimpleNamespace(pool=pool, pools=pools, module=module, manager=manager, add=add,
                           lease=lease, guard=guard, fence=fence, sessions=sessions,
                           completion=completion)


# -- Outcomes ---------------------------------------------------------------

@pytest.mark.asyncio
async def test_absent_session_is_absent_not_capacity(env):
    result = await env.manager.park_kv_to_host('missing')
    assert result.outcome == 'absent' and result.moved_bytes == 0 and result.ticket is None


@pytest.mark.asyncio
async def test_never_published_session_is_absent(env):
    env.manager._sessions['s'] = env.module.KVSession('s', 0)
    assert (await env.manager.park_kv_to_host('s')).outcome == 'absent'


@pytest.mark.asyncio
async def test_moved_mints_exact_ticket_and_repeat_is_already_parked(env):
    sess = env.add()
    first = await env.manager.park_kv_to_host('s')
    assert first.outcome == 'moved' and first.moved_bytes == KV_BYTES
    ticket = first.ticket
    assert ticket.session_id == 's' and ticket.incarnation == sess.incarnation
    assert ticket.content_version == sess.content_version and sess.park_ticket == ticket
    assert env.pool.committed_park_id('s') == ticket.park_id
    again = await env.manager.park_kv_to_host('s')
    assert again.outcome == 'already_parked' and again.moved_bytes == 0 and again.ticket == ticket
    assert first.as_dict()['park_id'] == ticket.park_id


@pytest.mark.asyncio
async def test_missing_backing_is_state_lost_not_absent(env):
    sess = env.add()
    sess.kv_cache, sess.had_authoritative_kv = None, True
    result = await env.manager.park_kv_to_host('s')
    assert (result.outcome, result.reason) == ('state_lost', 'missing_authoritative_kv')
    sess.is_swapped = True
    result = await env.manager.park_kv_to_host('s')
    assert (result.outcome, result.reason) == ('state_lost', 'missing_committed_mapping')


@pytest.mark.asyncio
async def test_host_capacity_refusal_is_typed_and_keeps_kv_resident(env):
    sess = env.add()
    source = sess.kv_cache
    env.pool.pool_size_gb = 1e-12
    result = await env.manager.park_kv_to_host('s')
    assert (result.outcome, result.reason, result.moved_bytes) == ('refused', 'memory_limit', 0)
    assert sess.kv_cache is source and not sess.is_swapped and sess.park_ticket is None
    assert not env.pool.is_swapped('s')


@pytest.mark.asyncio
async def test_session_limit_refusal_is_typed(env):
    env.add()
    env.pool.max_swapped_sessions = 0
    result = await env.manager.park_kv_to_host('s')
    assert (result.outcome, result.reason) == ('refused', 'session_limit')


@pytest.mark.asyncio
async def test_foreign_host_mapping_is_state_lost(env):
    env.add()
    env.pool.swapped_sessions['s'] = env.pools.SwapMapping('s', _kv(), KV_BYTES, 0, time.time(), 'tuple')
    result = await env.manager.park_kv_to_host('s')
    assert (result.outcome, result.reason) == ('state_lost', 'unexpected_host_mapping')


@pytest.mark.asyncio
async def test_unknown_completion_is_indeterminate_and_quarantined(env):
    sess = env.add()
    calls = []

    def fail():
        calls.append(1)
        if len(calls) == 2:  # terminal fence after the copy was issued
            raise RuntimeError('injected fence failure')

    env.fence.hook = fail
    result = await env.manager.park_kv_to_host('s')
    assert result.outcome == 'indeterminate' and result.moved_bytes == 0
    assert env.completion._completion_fault is not None and env.completion._quarantine
    # A later call refuses without touching storage.
    again = await env.manager.park_kv_to_host('s')
    assert again.outcome == 'indeterminate' and 'worker_completion_unknown' in again.reason
    assert sess.park_ticket is None


@pytest.mark.asyncio
async def test_legacy_evict_raises_rather_than_reporting_zero_on_unknown_completion(env):
    from djinn.server.completion_safe_launch import GpuCompletionUnknown
    env.add()
    env.completion._completion_fault = RuntimeError('earlier fault')
    with pytest.raises(GpuCompletionUnknown):
        await env.manager.evict_kv_to_host('s')


@pytest.mark.asyncio
async def test_invalid_outcome_combinations_are_rejected(env):
    with pytest.raises(ValueError):
        env.module.KVPlacementResult('absent', moved_bytes=4)
    with pytest.raises(ValueError):
        env.module.KVPlacementResult('moved', moved_bytes=0)
    with pytest.raises(ValueError):
        env.module.KVPlacementResult('ok')


# -- Epoch binding ------------------------------------------------------------

@pytest.mark.asyncio
async def test_guarded_park_on_stale_epoch_is_stale(env):
    lease = env.lease(epoch=1)
    sess = env.add(lease=lease)
    guard = env.guard(lease)
    lease.epoch = 2
    result = await env.manager.park_kv_to_host('s', publication_guard=guard)
    assert (result.outcome, result.reason) == ('stale', 'session_epoch_changed')
    assert sess.kv_cache is not None and not env.pool.swapped_sessions


@pytest.mark.asyncio
async def test_epoch_rollover_during_copy_discards_staged_park(env):
    lease = env.lease(epoch=1)
    sess = env.add(lease=lease)
    source = sess.kv_cache
    guard = env.guard(lease)
    calls = []

    def reopen_during_copy():
        calls.append(1)
        if len(calls) == 2:  # copy issued, before manager publication
            env.lease(epoch=2)

    env.fence.hook = reopen_during_copy
    result = await env.manager.park_kv_to_host('s', publication_guard=guard)
    assert (result.outcome, result.reason) == ('stale', 'session_incarnation_changed')
    assert sess.kv_cache is source and not sess.is_swapped and sess.park_ticket is None
    assert not env.pool.swapped_sessions  # staged mapping discarded


@pytest.mark.asyncio
async def test_guard_for_other_lease_cannot_park(env):
    from djinn.server.session_manager import SessionLeaseInvalid
    env.add(lease=env.lease(epoch=1))
    other = _Lease('s', 1)
    with pytest.raises(SessionLeaseInvalid):
        # The guard itself refuses: its lease is not the live one.
        with env.guard(other)():
            pass
    result = await env.manager.park_kv_to_host('s', publication_guard=env.guard(other))
    assert result.outcome == 'stale'


# -- Ticket-checked restore ------------------------------------------------------

@pytest.mark.asyncio
async def test_valid_ticket_restores_and_clears_ticket(env):
    lease = env.lease()
    sess = env.add(lease=lease)
    ticket = (await env.manager.park_kv_to_host('s', publication_guard=env.guard(lease))).ticket
    restored = await env.manager.restore_kv_from_host('s', publication_guard=env.guard(lease),
                                                      expected_ticket=ticket)
    assert restored == KV_BYTES and not sess.is_swapped and sess.park_ticket is None
    assert not env.pool.is_swapped('s')
    # The consumed ticket never restores twice; it is reported as 'consumed'
    # (lost-reply retry) while the session is unchanged since that restore.
    with pytest.raises(env.module.StaleKVParkTicket, match='consumed'):
        await env.manager.restore_kv_from_host('s', expected_ticket=ticket)
    sess.content_version += 1  # any committed change afterwards makes it plainly stale
    with pytest.raises(env.module.StaleKVParkTicket, match='not_parked'):
        await env.manager.restore_kv_from_host('s', expected_ticket=ticket)


@pytest.mark.asyncio
async def test_close_and_reopen_same_id_invalidates_ticket(env):
    env.add()
    old = (await env.manager.park_kv_to_host('s')).ticket
    await env.manager.close_session('s')
    successor = env.add()
    new = (await env.manager.park_kv_to_host('s')).ticket
    assert new.park_id != old.park_id
    with pytest.raises(env.module.StaleKVParkTicket, match='kv_incarnation_changed'):
        await env.manager.restore_kv_from_host('s', expected_ticket=old)
    assert successor.is_swapped and successor.park_ticket == new
    assert env.pool.committed_park_id('s') == new.park_id


@pytest.mark.asyncio
async def test_repark_invalidates_previous_ticket(env):
    sess = env.add()
    old = (await env.manager.park_kv_to_host('s')).ticket
    await env.manager.restore_kv_from_host('s')
    new = (await env.manager.park_kv_to_host('s')).ticket
    assert (new.incarnation, new.content_version) == (old.incarnation, old.content_version)
    with pytest.raises(env.module.StaleKVParkTicket, match='park_changed'):
        await env.manager.restore_kv_from_host('s', expected_ticket=old)
    assert sess.is_swapped and sess.park_ticket == new


@pytest.mark.asyncio
async def test_superseding_update_invalidates_ticket(env):
    sess = env.add()
    old = (await env.manager.park_kv_to_host('s')).ticket
    env.manager._move_structure_to_device = lambda data, device: data
    await env.manager.update_kv('s', _kv(7.0))
    assert sess.park_ticket is None and not env.pool.is_swapped('s')
    with pytest.raises(env.module.StaleKVParkTicket, match='not_parked'):
        await env.manager.restore_kv_from_host('s', expected_ticket=old)
    assert float(sess.kv_cache[0][0].flatten()[0]) == 7.0


@pytest.mark.asyncio
async def test_lease_rollover_invalidates_ticket_without_touching_successor_park(env):
    lease = env.lease(epoch=1)
    sess = env.add(lease=lease)
    ticket = (await env.manager.park_kv_to_host('s', publication_guard=env.guard(lease))).ticket
    assert ticket.lease_epoch == 1
    env.lease(epoch=2)  # same ID reopened under a new lease object
    with pytest.raises(env.module.StaleKVParkTicket, match='lease_incarnation_changed'):
        await env.manager.restore_kv_from_host('s', expected_ticket=ticket)
    assert sess.is_swapped and env.pool.committed_park_id('s') == ticket.park_id


@pytest.mark.asyncio
async def test_worker_replacement_invalidates_ticket(env):
    env.add()
    ticket = (await env.manager.park_kv_to_host('s')).ticket
    replacement = env.module.KVSessionManager()
    with pytest.raises(env.module.StaleKVParkTicket, match='session_absent'):
        await replacement.restore_kv_from_host('s', expected_ticket=ticket)


@pytest.mark.asyncio
async def test_pool_mapping_replaced_invalidates_ticket(env):
    sess = env.add()
    ticket = (await env.manager.park_kv_to_host('s')).ticket
    env.pool.swapped_sessions['s'].park_id = 'forged'
    with pytest.raises(env.module.StaleKVParkTicket, match='pool_mapping_changed'):
        await env.manager.restore_kv_from_host('s', expected_ticket=ticket)
    assert sess.is_swapped


@pytest.mark.asyncio
async def test_delayed_ticket_restore_after_close_reopen_race(env):
    """A delayed restore queued behind close/reopen never acts on the successor."""
    env.add()
    ticket = (await env.manager.park_kv_to_host('s')).ticket

    async def delayed():
        await asyncio.sleep(0)
        return await env.manager.restore_kv_from_host('s', expected_ticket=ticket)

    async def close_reopen_park():
        await env.manager.close_session('s')
        env.add()
        return await env.manager.park_kv_to_host('s')

    reopen_task = asyncio.create_task(close_reopen_park())
    delayed_task = asyncio.create_task(delayed())
    reopened, stale = await asyncio.gather(reopen_task, delayed_task, return_exceptions=True)
    assert reopened.outcome == 'moved'
    assert isinstance(stale, env.module.StaleKVParkTicket)
    assert env.manager._sessions['s'].is_swapped


# -- Session-ID-only callbacks ---------------------------------------------------

@pytest.mark.asyncio
async def test_idle_callback_refuses_lease_bound_session(env):
    sess = env.add(lease=env.lease())
    source = sess.kv_cache
    result = await env.manager.idle_park_callback('s')
    assert (result.outcome, result.reason) == ('refused', 'requires_epoch_bound_phase')
    assert sess.kv_cache is source and not env.pool.swapped_sessions


@pytest.mark.asyncio
async def test_idle_callback_parks_unbound_legacy_session(env):
    env.add()
    assert (await env.manager.idle_park_callback('s')).outcome == 'moved'


@pytest.mark.asyncio
async def test_resume_callback_never_restores_by_session_id(env):
    sess = env.add()
    await env.manager.park_kv_to_host('s')
    assert await env.manager.resume_restore_callback('s') is None
    assert sess.is_swapped and env.pool.is_swapped('s')


def test_server_main_wires_ticket_safe_callbacks():
    from pathlib import Path
    text = Path(__file__).resolve().parents[1].joinpath('djinn/server/server_main.py').read_text()
    assert 'register_idle_callback(kv_manager.idle_park_callback)' in text
    assert 'register_resume_callback(kv_manager.resume_restore_callback)' in text
    assert 'register_resume_callback(kv_manager.restore_kv_from_host)' not in text


# -- Independent review witnesses (28 Nov) ---------------------------------------

@pytest.mark.asyncio
async def test_delayed_idle_callback_cannot_park_bound_successor(env):
    """The binding decision is made inside the gate, not before waiting for it."""
    env.add()  # unbound session that went idle
    holding, release = asyncio.Event(), asyncio.Event()

    async def occupy_gate():
        async with env.manager._session_operation('s'):
            holding.set()
            await release.wait()

    occupier = asyncio.create_task(occupy_gate())
    await holding.wait()
    callback = asyncio.create_task(env.manager.idle_park_callback('s'))
    await asyncio.sleep(0.01)
    # Same ID closed and reopened as a protected, lease-bound incarnation.
    env.manager._sessions.pop('s')
    successor = env.add(lease=env.lease(epoch=2))
    source = successor.kv_cache
    release.set()
    await occupier
    result = await callback
    assert (result.outcome, result.reason) == ('refused', 'requires_epoch_bound_phase')
    assert result.incarnation == successor.incarnation
    assert successor.kv_cache is source and not successor.is_swapped
    assert not env.pool.swapped_sessions


@pytest.mark.asyncio
async def test_host_mapping_without_manager_entry_is_state_lost_not_absent(env):
    env.pool.swapped_sessions['ghost'] = env.pools.SwapMapping(
        'ghost', _kv(), KV_BYTES, 0, time.time(), 'tuple', managed=True, park_id='p')
    result = await env.manager.park_kv_to_host('ghost')
    assert (result.outcome, result.reason) == ('state_lost', 'unexpected_host_mapping')


@pytest.mark.asyncio
async def test_empty_session_with_host_mapping_is_state_lost(env):
    env.manager._sessions['s'] = env.module.KVSession('s', 0)
    env.pool.swapped_sessions['s'] = env.pools.SwapMapping('s', _kv(), KV_BYTES, 0, time.time(), 'tuple')
    result = await env.manager.park_kv_to_host('s')
    assert (result.outcome, result.reason) == ('state_lost', 'unexpected_host_mapping')


async def _max_heartbeat_gap(operation, hold_seconds, pool):
    """Hold the pool lock in a thread while operation runs; return max loop gap."""
    import threading
    locked, done = threading.Event(), threading.Event()

    def holder():
        with pool._lock:
            locked.set()
            time.sleep(hold_seconds)
        done.set()

    thread = threading.Thread(target=holder)
    thread.start()
    await asyncio.to_thread(locked.wait)
    gaps, last = [], time.monotonic()
    task = asyncio.create_task(operation())
    while not task.done():
        await asyncio.sleep(0.01)
        now = time.monotonic()
        gaps.append(now - last)
        last = now
    result = await task
    thread.join()
    return max(gaps), result


@pytest.mark.asyncio
async def test_already_parked_check_does_not_block_event_loop_on_pool_lock(env):
    env.add()
    await env.manager.park_kv_to_host('s')
    gap, result = await _max_heartbeat_gap(lambda: env.manager.park_kv_to_host('s'), 0.3, env.pool)
    assert result.outcome == 'already_parked'
    assert gap < 0.15, f'event loop stalled {gap:.3f}s behind the pool lock'


@pytest.mark.asyncio
async def test_phase_residency_does_not_block_event_loop_on_pool_lock(env):
    env.add()
    await env.manager.park_kv_to_host('s')
    gap, residency = await _max_heartbeat_gap(lambda: env.manager.phase_residency('s'), 0.3, env.pool)
    assert residency == 'swapped' and gap < 0.15


@pytest.mark.asyncio
async def test_check_park_ticket_matches_restore_semantics(env):
    env.add()
    ticket = (await env.manager.park_kv_to_host('s')).ticket
    assert await env.manager.check_park_ticket('s', ticket) is None
    await env.manager.restore_kv_from_host('s')
    assert await env.manager.check_park_ticket('s', ticket) == 'consumed'
    await env.manager.park_kv_to_host('s')  # a new park supersedes the consumed one
    assert await env.manager.check_park_ticket('s', ticket) == 'park_changed'


def test_ticket_wire_decoding_is_strict(env):
    ticket = env.module.KVParkTicket('s', 'inc', 1, 2, 'park')
    assert env.module.ticket_from_wire(ticket.as_dict()) == ticket
    for bad in ({}, dict(ticket.as_dict(), extra=1), dict(ticket.as_dict(), park_id=''),
                dict(ticket.as_dict(), content_version='2'), 'ticket'):
        with pytest.raises(ValueError):
            env.module.ticket_from_wire(bad)


@pytest.mark.asyncio
@pytest.mark.parametrize('outcome,code', [('stale', 'STALE_EPOCH'),
                                          ('indeterminate', 'KV_PARK_INDETERMINATE')])
async def test_legacy_handler_stops_before_persistent_park(monkeypatch, outcome, code):
    from djinn.handlers.agent_handler import AgentPhaseHandler
    from djinn.server import memory_metrics, persistent_state_store
    from djinn.server.multi_tenant import kv_session_manager as module
    calls = []

    class KV:
        async def park_kv_to_host(self, sid, **_kwargs):
            return module.KVPlacementResult(outcome, 'injected')

    store = SimpleNamespace(renew_session_lease=lambda sid: True,
                            park_session=lambda sid: calls.append('park') or {})
    monkeypatch.setattr(module, 'get_kv_session_manager', lambda: KV())
    monkeypatch.setattr(persistent_state_store, 'get_persistent_state_store', lambda: store)
    monkeypatch.setattr(memory_metrics, 'get_metrics', lambda: SimpleNamespace(
        record_semantic_signal=lambda *_: None))
    response = await AgentPhaseHandler().on_phase_signal('s', 'IO_WAIT', {})
    assert response['status'] == 'error' and response['code'] == code
    assert response['persistent_state'] == {'outcome': 'not_attempted'} and calls == []


@pytest.mark.asyncio
async def test_unknown_completion_dominates_stale_guard_and_refusal(env):
    lease = env.lease(epoch=1)
    env.add(lease=lease)
    guard = env.guard(lease)
    lease.epoch = 2  # the guard is stale...
    env.completion._completion_fault = RuntimeError('earlier fault')  # ...and the worker is faulted
    assert (await env.manager.park_kv_to_host('s', publication_guard=guard)).outcome == 'indeterminate'
    assert (await env.manager.idle_park_callback('s')).outcome == 'indeterminate'


@pytest.mark.asyncio
async def test_unguarded_park_of_lease_bound_session_is_refused(env):
    # P2.0 F1: without a publication guard the owner check and the commit's
    # lease/epoch check are skipped; a lease-bound session must not move.
    item = env.lease('s')
    sess = env.add('s', lease=item)
    kv = sess.kv_cache
    result = await env.manager.park_kv_to_host('s')
    assert result.outcome == 'refused' and result.reason == 'requires_epoch_bound_phase'
    assert sess.kv_cache is kv and not sess.is_swapped and not env.pool.is_swapped('s')
    assert await env.manager.evict_kv_to_host('s') == 0
    # The same session parks under a guard bound to its lease.
    guarded = await env.manager.park_kv_to_host('s', publication_guard=env.guard(item))
    assert guarded.outcome == 'moved' and sess.is_swapped
    # Restore follows the same rule: refused without a guard, nothing copied.
    from djinn.server.session_manager import SessionLeaseInvalid
    with pytest.raises(SessionLeaseInvalid, match='kv_requires_publication_guard'):
        await env.manager.restore_kv_from_host('s')
    assert sess.is_swapped and env.pool.is_swapped('s')
    assert await env.manager.restore_kv_from_host('s', publication_guard=env.guard(item)) == KV_BYTES
    assert not sess.is_swapped


def test_unowned_eviction_helpers_are_gone():
    # P2.0 F2: get_eviction_candidates always returned [] (``with`` on an
    # asyncio.Lock raised and was swallowed) and force_evict_oldest deleted
    # parked host state. Server-initiated placement must go through the
    # lease-bound park path (an owned placement primitive), not these.
    from djinn.server.host_swap_pool_v2 import HostSwapPool
    from djinn.server.multi_tenant.kv_session_manager import KVSessionManager
    assert not hasattr(KVSessionManager, 'get_eviction_candidates')
    assert not hasattr(KVSessionManager, '_flatten_structure_to_tensor')
    assert not hasattr(HostSwapPool, 'force_evict_oldest')
    assert not hasattr(HostSwapPool, 'empty_cache')



@pytest.mark.asyncio
async def test_legacy_phase_handler_moves_step_route_sessions_under_their_lease(env, monkeypatch):
    # P2.0 F1 follow-up (review): with V1 off, the step route binds every KV
    # session to its request lease (capture_request_publication_guard ->
    # get_or_create). The legacy phase handler must park and restore it under
    # that lease, not be refused.
    from djinn.handlers.agent_handler import AgentPhaseHandler
    from djinn.server import memory_metrics, persistent_state_store
    item = env.lease('s')
    from djinn.server.session_manager import SessionLeaseInvalid

    def capture(sid):                       # as SessionManager.capture_request_publication_guard
        lease = env.sessions.sessions.get(sid)
        if lease is None or not lease.is_alive:
            raise SessionLeaseInvalid(sid, 'session_lease_not_live')
        return env.guard(lease)
    env.sessions.capture_request_publication_guard = capture
    sess = await env.manager.get_or_create('s', 0, publication_guard=env.guard(item))
    assert sess._publication_lease is item
    sess.kv_cache, sess.had_authoritative_kv = _kv(), True
    store = SimpleNamespace(
        renew_session_lease=lambda sid: True,
        park_session=lambda sid: {'moved_states': [], 'failed_states': []},
        get_parked_size_bytes=lambda sid: 0,
        restore_session=lambda sid: {'moved_states': [], 'failed_states': []})
    monkeypatch.setattr(env.module, 'get_kv_session_manager', lambda: env.manager)
    monkeypatch.setattr(persistent_state_store, 'get_persistent_state_store', lambda: store)
    monkeypatch.setattr(memory_metrics, 'get_metrics', lambda: SimpleNamespace(
        record_semantic_signal=lambda *_: None))
    handler = AgentPhaseHandler()
    parked = await handler.on_phase_signal('s', 'IO_WAIT', {})
    assert parked['status'] == 'ok' and parked['kv_action'] == 'evicted', parked
    assert sess.is_swapped and env.pool.is_swapped('s')
    resumed = await handler.on_phase_signal('s', 'COMPUTE', {})
    assert resumed['status'] == 'ok' and resumed.get('kv_action') == 'restored', resumed.get('message')
    assert not sess.is_swapped
    # A lease that is gone yields no guard: the bound session is refused, not moved.
    env.sessions.sessions.pop('s')
    refused = await handler.on_phase_signal('s', 'IO_WAIT', {})
    assert refused.get('kv_placement', {}).get('outcome') == 'refused' and not sess.is_swapped, refused
