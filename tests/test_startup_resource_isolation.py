"""Existing-owner housekeeping; CPU metadata evidence, not CUDA qualification."""
import asyncio
from collections import OrderedDict
from contextlib import asynccontextmanager
import os
from pathlib import Path
import queue
import threading
import time
from types import SimpleNamespace

import pytest
import torch

import djinn.backend.runtime.unified_vmu as vmu
import djinn.server.host_swap_pool_v2 as pools
import djinn.server.multi_tenant.kv_session_manager as kv
import djinn.server.persistent_state_store as stores
import djinn.server.semantic_idle_detector as activity
import djinn.server.server as service


@pytest.fixture(autouse=True)
def isolated_owners(monkeypatch):
    """A swallowed constructor exception must still fail the control."""
    expected_root = os.environ.get('DJINN_STARTUP_EXPECT_SOURCE_ROOT')
    if expected_root:
        for module in (kv, pools, stores, activity, vmu, service):
            assert Path(module.__file__).resolve().is_relative_to(Path(expected_root).resolve())
    attempted = []
    def forbidden(*args, **kwargs):
        attempted.append((args, kwargs))
        raise AssertionError("housekeeping called an owner factory or initialized CUDA")
    monkeypatch.setattr(kv, '_global_kv_session_manager', None)
    monkeypatch.setattr(pools, '_global_swap_pool', None)
    monkeypatch.setattr(stores, '_store', None)
    monkeypatch.setattr(activity, '_global_activity_tracker', None)
    monkeypatch.setattr(vmu, '_global_vmus', {})
    for module, name in ((kv, 'get_kv_session_manager'),
                         (service, 'get_kv_session_manager'),
                         (pools, 'get_swap_pool'), (stores, 'get_persistent_state_store'),
                         (activity, 'get_activity_tracker'), (vmu, 'get_vmu'),
                         (service, 'get_vmu'), (torch.cuda, '_lazy_init')):
        monkeypatch.setattr(module, name, forbidden)
    from djinn.server import gpu_serialization
    monkeypatch.setattr(gpu_serialization, '_lock', None)
    monkeypatch.setattr(gpu_serialization, '_owner_task', None)
    yield attempted
    assert attempted == [], "a caught factory error is still an isolation failure"


def existing_pool(monkeypatch, entries):
    """Use the real public retirement/accounting path without its constructor."""
    pool = object.__new__(pools.HostSwapPool)
    pool._lock = threading.Lock()
    pool._clean = OrderedDict()
    pool.swapped_sessions = {
        sid: pools.SwapMapping(sid, torch.arange(size, dtype=torch.uint8), size, -1, timestamp=0)
        for sid, size in entries.items()
    }
    pool.stats = {'current_swapped_mb': sum(entries.values()) / 1024**2, 'clean_retained': 0}
    monkeypatch.setattr(pools, '_global_swap_pool', pool)
    return pool


def bare_server(monkeypatch, trace):
    server = object.__new__(service.DjinnServer)
    server._task_lock = asyncio.Lock()
    server._pending_tasks = {}
    server._lease_cleanup_queue = queue.Queue()
    manager = SimpleNamespace(kill_session=lambda sid: trace.append(('lease', sid)) or 3)
    monkeypatch.setattr(service, 'get_session_manager', lambda: manager)
    return server


@pytest.mark.parametrize('cuda_available', [False, True])
def test_server_close_absent_owners_does_not_construct(monkeypatch, cuda_available):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: cuda_available)
    async def scenario():
        trace = []
        server = bare_server(monkeypatch, trace)
        closed = await server._close_session_resources_impl('absent')
        assert closed == {'kv_bytes': 0, 'persistent_states': 0, 'pending_refs': 3,
                          'pending_executions_cancelled': 0}
        assert trace == [('lease', 'absent')]
        assert kv._global_kv_session_manager is pools._global_swap_pool is None
        assert stores._store is activity._global_activity_tracker is None
        assert vmu._global_vmus == {}
    asyncio.run(scenario())


@pytest.mark.parametrize('cuda_available', [False, True])
def test_lease_loop_reconciles_without_constructing_absent_owners(monkeypatch, cuda_available):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: cuda_available)
    async def scenario():
        server = bare_server(monkeypatch, [])
        async def stop_after_reconciliation(delay):
            assert delay == 0.1
            raise asyncio.CancelledError
        monkeypatch.setattr(service.asyncio, 'sleep', stop_after_reconciliation)
        with pytest.raises(asyncio.CancelledError):
            await server._lease_cleanup_loop()
        assert kv._global_kv_session_manager is pools._global_swap_pool is None
        assert vmu._global_vmus == {}
    asyncio.run(scenario())


@pytest.mark.parametrize('cuda_available', [False, True])
def test_audit_empty_manager_does_not_construct_swap_pool(monkeypatch, cuda_available):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: cuda_available)
    async def scenario():
        manager = kv.KVSessionManager()
        report = await manager.audit_resources()
        assert report['healthy'] and report['total_sessions'] == 0
        assert report['swap_pool_entries'] == 0 and report['issues'] == []
        assert await manager.cleanup_orphaned_resources() == 0
        assert pools._global_swap_pool is None and vmu._global_vmus == {}
    asyncio.run(scenario())


@pytest.mark.parametrize('cuda_available', [False, True])
def test_resident_close_retires_charge_without_constructing_swap_pool(monkeypatch, cuda_available):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: cuda_available)
    async def scenario():
        manager = kv.KVSessionManager()
        value = torch.arange(4.)
        sess = await manager.get_or_create('resident', -1, initial_kv=value)
        released = []
        async def release():
            released.append(True)
        sess.retained_charge = SimpleNamespace(release=release)
        assert await manager.close_session('resident') == 16
        assert released == [True] and sess.kv_cache is sess.retained_charge is None
        assert manager.stats['kv_bytes_pinned'] == 0 and manager._sessions == {}
        assert await manager.close_session('resident') == 0
    asyncio.run(scenario())


def test_existing_pool_without_manager_is_reconciled_by_real_lease_loop(monkeypatch):
    async def scenario():
        pool = existing_pool(monkeypatch, {'orphan-a': 7, 'orphan-b': 11})
        mappings = list(pool.swapped_sessions.values())
        server = bare_server(monkeypatch, [])
        async def stop_after_reconciliation(_):
            raise asyncio.CancelledError
        monkeypatch.setattr(service.asyncio, 'sleep', stop_after_reconciliation)
        with pytest.raises(asyncio.CancelledError):
            await server._lease_cleanup_loop()
        assert pool.swapped_sessions == {} and pool.stats['current_swapped_mb'] == 0
        assert all(mapping.cpu_data is None for mapping in mappings)
        assert kv._global_kv_session_manager is None
    asyncio.run(scenario())


def test_server_close_releases_pool_only_owner_and_preserves_other_entry(monkeypatch):
    async def scenario():
        pool = existing_pool(monkeypatch, {'closed': 7, 'other': 11})
        mapping = pool.swapped_sessions['closed']
        server = bare_server(monkeypatch, [])
        assert (await server._close_session_resources_impl('closed'))['kv_bytes'] == 7
        assert set(pool.swapped_sessions) == {'other'} and mapping.cpu_data is None
        assert pool.stats['current_swapped_mb'] == 11 / 1024**2
        assert (await server._close_session_resources_impl('closed'))['kv_bytes'] == 0
        assert kv._global_kv_session_manager is None
    asyncio.run(scenario())


def test_existing_manager_reclaims_orphans_preserving_authoritative_swaps(monkeypatch):
    async def scenario():
        pool = existing_pool(monkeypatch, {'live': 7, 'orphan': 11})
        manager = kv.KVSessionManager()
        manager._sessions['live'] = kv.KVSession('live', -1, is_swapped=True, bytes_used=7)
        monkeypatch.setattr(kv, '_global_kv_session_manager', manager)
        report = await manager.audit_resources()
        assert [issue['type'] for issue in report['issues']] == ['orphaned_swaps']
        assert await kv.cleanup_existing_kv_resources() == 1
        assert set(pool.swapped_sessions) == {'live'}
        assert (await manager.audit_resources())['healthy']
        assert pool.stats['current_swapped_mb'] == 7 / 1024**2
        assert await kv.close_existing_kv_session('live') == 7
        assert pool.swapped_sessions == {} and pool.stats['current_swapped_mb'] == 0
    asyncio.run(scenario())


def test_absent_pool_reports_lost_swap_and_cleanup_closes_instead_of_blessing():
    async def scenario():
        manager = kv.KVSessionManager()
        sess = kv.KVSession('lost', -1, is_swapped=True, bytes_used=7)
        manager._sessions['lost'] = sess
        assert manager.is_swapped('lost') is False
        assert sess.is_swapped is True
        assert await manager.phase_residency('lost') == 'missing'
        report = await manager.audit_resources()
        assert [issue['type'] for issue in report['issues']] == ['missing_swaps']
        assert await manager.cleanup_orphaned_resources() == 1
        assert 'lost' not in manager._sessions
        assert pools._global_swap_pool is None and vmu._global_vmus == {}
    asyncio.run(scenario())


def test_inspection_of_existing_mapping_does_not_change_authority(monkeypatch):
    async def scenario():
        pool = existing_pool(monkeypatch, {'swapped': 7})
        manager = kv.KVSessionManager()
        sess = kv.KVSession('swapped', -1, is_swapped=True, bytes_used=7)
        manager._sessions['swapped'] = sess
        assert manager.is_swapped('unknown') is False
        assert manager.is_swapped('swapped') is True
        assert await manager.phase_residency('swapped') == 'swapped'
        assert sess.is_swapped and set(pool.swapped_sessions) == {'swapped'}
    asyncio.run(scenario())


@pytest.mark.parametrize('manager_present', [False, True])
def test_busy_pool_defers_reconciliation_without_blocking_event_loop(monkeypatch, manager_present):
    pool = existing_pool(monkeypatch, {'live': 7, 'orphan': 11})
    manager = kv.KVSessionManager() if manager_present else None
    if manager is not None:
        manager._sessions['live'] = kv.KVSession('live', -1, is_swapped=True, bytes_used=7)
        manager._sessions['missing'] = kv.KVSession('missing', -1, is_swapped=True, bytes_used=5)
        monkeypatch.setattr(kv, '_global_kv_session_manager', manager)
    entered, release, expired = threading.Event(), threading.Event(), threading.Event()
    def transfer_holds_pool():
        with pool._lock:
            entered.set()
            if not release.wait(3):
                expired.set()
    transfer = threading.Thread(target=transfer_holds_pool)
    transfer.start()
    assert entered.wait(1)
    async def scenario():
        progressed = []
        async def control():
            await asyncio.sleep(0)
            progressed.append(True)
        independent = asyncio.create_task(control())
        started = time.monotonic()
        if manager is not None:
            report = await asyncio.wait_for(manager.audit_resources(), 0.5)
            assert report['swap_pool_entries'] is None and report['healthy'] is False
            assert report['issues'] == [{'type': 'swap_pool_busy'}]
            assert report['total_sessions'] == report['total_swapped'] == 2
        assert await asyncio.wait_for(kv.cleanup_existing_kv_resources(), 0.5) == 0
        await asyncio.wait_for(independent, 0.5)
        assert progressed == [True] and time.monotonic() - started < 0.5
        assert not expired.is_set()
        assert set(pool.swapped_sessions) == {'live', 'orphan'}
        assert pool.stats['current_swapped_mb'] == 18 / 1024**2
        if manager is not None:
            assert set(manager._sessions) == {'live', 'missing'}
            assert all(sess.is_swapped for sess in manager._sessions.values())
    try:
        asyncio.run(scenario())
    finally:
        release.set()
        transfer.join(1)
    assert not transfer.is_alive() and not expired.is_set()
    async def after_transfer():
        assert await kv.cleanup_existing_kv_resources() == 2
        if manager is not None:
            assert set(manager._sessions) == set(pool.swapped_sessions) == {'live'}
            assert (await manager.audit_resources())['healthy']
            assert pool.stats['current_swapped_mb'] == 7 / 1024**2
        else:
            assert pool.swapped_sessions == {} and pool.stats['current_swapped_mb'] == 0
    asyncio.run(after_transfer())


@pytest.mark.parametrize('pool_present', [False, True])
def test_swapped_publication_retires_only_existing_pool(monkeypatch, pool_present):
    async def scenario():
        pool = existing_pool(monkeypatch, {'session': 7}) if pool_present else None
        manager = kv.KVSessionManager()
        sess = kv.KVSession('session', -1, is_swapped=True, bytes_used=7)
        manager._sessions['session'] = sess
        value = torch.arange(3.)
        result = await manager.update_kv('session', value)
        assert result.kv_cache is value and not result.is_swapped
        assert manager.stats['kv_bytes_pinned'] == 12
        if pool is not None:
            assert pool.swapped_sessions == {} and pool.stats['current_swapped_mb'] == 0
        assert await manager.close_session('session') == 12
    asyncio.run(scenario())


def test_close_preserves_existing_continuation_barrier_and_activity_order(monkeypatch):
    async def scenario():
        trace = []
        async def close_kv(sid):
            trace.append(('kv', sid))
            return 5
        monkeypatch.setattr(kv, '_global_kv_session_manager', SimpleNamespace(close_session=close_kv))
        continuation = SimpleNamespace(release_session_metadata=lambda sid:
                                       trace.append(('metadata', sid)) or 2)
        store = SimpleNamespace(_continuation_executor=continuation,
                                release_session=lambda sid: trace.append(('store', sid)) or 4)
        monkeypatch.setattr(stores, '_store', store)
        monkeypatch.setattr(activity, '_global_activity_tracker', SimpleNamespace(
            unregister_session=lambda sid: trace.append(('activity', sid))))
        from djinn.server import gpu_serialization
        @asynccontextmanager
        async def guard(*, phase):
            assert phase == 'continuation_close'
            trace.append(('guard-enter', None))
            yield
            trace.append(('guard-exit', None))
        monkeypatch.setattr(gpu_serialization, 'gpu_execution_guard', guard)
        server = bare_server(monkeypatch, trace)
        server._lease_cleanup_queue.put('closed')
        receipts = []
        async def close(sid):
            receipts.append(await server._close_session_resources_impl(sid))
        server._close_session_resources = close
        async def stop_after_reconciliation(delay):
            assert delay == 0
            raise asyncio.CancelledError
        async def reconcile():
            trace.append(('reconcile', None))
            return 0
        monkeypatch.setattr(service, 'cleanup_existing_kv_resources', reconcile)
        monkeypatch.setattr(service.asyncio, 'sleep', stop_after_reconciliation)
        with pytest.raises(asyncio.CancelledError):
            await server._lease_cleanup_loop()
        assert trace == [('kv', 'closed'), ('guard-enter', None), ('store', 'closed'),
                         ('metadata', 'closed'), ('guard-exit', None),
                         ('activity', 'closed'), ('lease', 'closed'), ('reconcile', None)]
        assert receipts[0]['kv_bytes'] == 5 and receipts[0]['persistent_states'] == 4
        assert receipts[0]['continuation_records'] == 2
    asyncio.run(scenario())


def test_real_kv_transitions_still_resolve_required_pool(monkeypatch):
    """Exercise real manager transfer/publication paths with a CPU mover double."""
    async def scenario():
        manager = kv.KVSessionManager()
        value = torch.arange(8.)
        await manager.get_or_create('session', -1, initial_kv=value)
        resolved = []
        pool = existing_pool(monkeypatch, {})
        monkeypatch.setattr(pools, '_global_swap_pool', None)
        def allocate(sid, source, gpu_device, **kwargs):
            assert kwargs['managed'] is True
            pool.swapped_sessions[sid] = pools.SwapMapping(
                sid, source.clone(), source.numel() * source.element_size(), gpu_device,
                timestamp=0, managed=True, park_pending=True, park_token=kwargs['park_token'])
            pool.stats['current_swapped_mb'] = 32 / 1024**2
            return 32
        def resolve():
            resolved.append(True)
            monkeypatch.setattr(pools, '_global_swap_pool', pool)
            return pool
        pool.allocate_and_swap = allocate
        pool.restore_and_copy = lambda sid, device, events, retain_mapping, restore_token, chunk_hook=None: (
            pool.swapped_sessions[sid].cpu_data.clone())
        monkeypatch.setattr(pools, 'get_swap_pool', resolve)
        monkeypatch.setattr(pools, '_require_restore_device', lambda *_args: None)
        assert await manager.evict_kv_to_host('session') == 32
        assert manager._sessions['session'].is_swapped and manager._sessions['session'].kv_cache is None
        assert manager.stats['kv_bytes_pinned'] == 0
        assert await manager.restore_kv_from_host('session') == 32
        assert len(resolved) == 2 and pool.swapped_sessions == {}
        assert torch.equal(manager._sessions['session'].kv_cache, value)
        assert manager.stats['kv_bytes_pinned'] == 32
        assert await manager.close_session('session') == 32
    asyncio.run(scenario())
