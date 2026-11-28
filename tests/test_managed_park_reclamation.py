"""Managed KV staging cannot be reclaimed while the terminal fence is pending.

The pool and manager are real; all CUDA operations are CPU-only doubles.
"""
import asyncio
import threading
import time
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.asyncio
async def test_managed_park_protects_staged_and_committed_host_state(monkeypatch):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    from djinn.server import completion_safe_launch as completion, gpu_serialization as serial
    from djinn.server import host_swap_pool_v2 as pools
    from djinn.server.multi_tenant import kv_session_manager as module

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    pool = pools.HostSwapPool(pool_size_gb=0.01, host_budget=HostMemoryBudget(1024 * 1024))
    monkeypatch.setattr(pools, '_require_cuda_source', lambda *_args: None)
    monkeypatch.setattr(pools, 'get_swap_pool', lambda: pool)
    monkeypatch.setattr(pools, '_global_swap_pool', pool)
    monkeypatch.setattr(pools, 'get_metrics', lambda: SimpleNamespace(
        record_swap_success=lambda: None, record_swap_failure=lambda: None))
    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    monkeypatch.setattr(serial, '_lock', None)
    monkeypatch.setattr(serial, '_owner_task', None)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'Event', lambda: object())
    monkeypatch.setattr(module, '_swap_ttl_for', lambda sid: None)
    monkeypatch.setattr(module, '_swap_deadline_probe_for', lambda sid: None)
    real_empty = torch.empty

    def cpu_empty(*args, **kwargs):
        kwargs.pop('pin_memory', None)
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(pools, '_allocate_host_kv_tensor',
                        lambda data: cpu_empty(data.shape, dtype=data.dtype, device='cpu', pin_memory=True))
    entered, release = threading.Event(), threading.Event()
    fences = []

    def fence(_device):
        fences.append(1)
        if len(fences) > 1:
            entered.set()
            if not release.wait(5):
                raise RuntimeError('test fence timeout')

    monkeypatch.setattr(torch.cuda, 'synchronize', fence)
    manager = module.KVSessionManager()
    source = ((torch.ones(1, 1, 2, 2), torch.ones(1, 1, 2, 2)),)
    session = module.KVSession('s', 0, kv_cache=source, bytes_used=32)
    manager._sessions['s'] = session
    manager.stats['kv_bytes_pinned'] = 32
    task = asyncio.create_task(manager.evict_kv_to_host('s'))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        assert not pool.is_swapped('s')
        assert pool.get_swapped_data('s') is None and pool.get_swapped_size_bytes('s') == 0
        assert pool.restore_and_copy('s') is None
        assert pool.force_evict_oldest() == 0
        with pool._lock:
            pool.swapped_sessions['s'].expires_at = time.time() - 1
            assert pool._cleanup_stale_swaps() == 0
        with pytest.raises(RuntimeError, match='managed|pending'):
            pool.release_session('s')
        with pytest.raises(RuntimeError, match='managed|pending'):
            pool.clear()
        assert session.kv_cache is source and not session.is_swapped
    finally:
        release.set()
        result = await asyncio.wait_for(task, timeout=5)
    assert result == 32 and session.is_swapped and session.kv_cache is None
    assert pool.is_swapped('s') and pool.force_evict_oldest() == 0
    with pytest.raises(RuntimeError, match='managed'):
        pool.restore_and_copy('s')
    assert await manager.close_session('s') == 32
    assert not pool.is_swapped('s')


@pytest.mark.asyncio
async def test_repeated_cancel_while_waiting_to_publish_still_commits_park(monkeypatch):
    from djinn.server import completion_safe_launch as completion, gpu_serialization as serial
    from djinn.server import host_swap_pool_v2 as pools
    from djinn.server.multi_tenant import kv_session_manager as module

    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    monkeypatch.setattr(serial, '_lock', None)
    monkeypatch.setattr(serial, '_owner_task', None)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda _device: None)
    monkeypatch.setattr(module, '_swap_ttl_for', lambda sid: None)
    monkeypatch.setattr(module, '_swap_deadline_probe_for', lambda sid: None)
    entered, release = threading.Event(), threading.Event()
    decisions = []

    def copy(_sid, _source, _device, **kwargs):
        assert kwargs['managed'] is True
        entered.set()
        if not release.wait(5):
            raise RuntimeError('test copy timeout')
        return 4

    def commit(_sid, _size, _token, publish, park_id=None):
        decisions.append('commit')
        publish()

    pool = SimpleNamespace(allocate_and_swap=copy, commit_managed_park=commit,
                           discard_managed_park=lambda sid, token: decisions.append('discard'))
    monkeypatch.setattr(pools, 'get_swap_pool', lambda: pool)
    manager = module.KVSessionManager()
    source = torch.ones(1)
    session = module.KVSession('s', 0, kv_cache=source, bytes_used=4)
    manager._sessions['s'] = session
    manager.stats['kv_bytes_pinned'] = 4
    task = asyncio.create_task(manager.evict_kv_to_host('s'))
    locked = False
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        await manager._lock.acquire()
        locked = True
        release.set()
        async def waiting():
            while not getattr(manager._lock, '_waiters', None):
                await asyncio.sleep(.001)
        await asyncio.wait_for(waiting(), timeout=3)
        task.cancel()
        await asyncio.sleep(.01)
        task.cancel()
        await asyncio.sleep(.01)
        assert not task.done() and session.kv_cache is source
        manager._lock.release()
        locked = False
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
        assert decisions == ['commit']
        assert session.is_swapped and session.kv_cache is None
        assert manager.stats['kv_bytes_pinned'] == 0
    finally:
        release.set()
        if locked:
            manager._lock.release()
        await asyncio.gather(task, return_exceptions=True)


def test_wrong_park_owner_cannot_publish_or_discard_pending_mapping(monkeypatch):
    from djinn.server import host_swap_pool_v2 as pools

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    pool = pools.HostSwapPool(pool_size_gb=0.01)
    token, wrong = object(), object()
    mapping = pools.SwapMapping('s', torch.ones(1), 4, 0, time.time(),
                                managed=True, park_pending=True, park_token=token)
    pool.swapped_sessions['s'] = mapping
    published = []
    with pytest.raises(RuntimeError, match='changed'):
        pool.commit_managed_park('s', 4, wrong, lambda: published.append(True))
    with pytest.raises(RuntimeError, match='committed'):
        pool.discard_managed_park('s', wrong)
    assert not published and pool.swapped_sessions['s'] is mapping
    assert mapping.park_pending and mapping.cpu_data is not None


def test_park_publication_exception_keeps_pending_mapping_for_abort(monkeypatch):
    from djinn.server import host_swap_pool_v2 as pools

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    pool = pools.HostSwapPool(pool_size_gb=0.01)
    token = object()
    mapping = pools.SwapMapping('s', torch.ones(1), 4, 0, time.time(),
                                managed=True, park_pending=True, park_token=token)
    pool.swapped_sessions['s'] = mapping
    def fail():
        raise ValueError('injected publication failure')
    with pytest.raises(ValueError, match='publication failure'):
        pool.commit_managed_park('s', 4, token, fail)
    assert pool.swapped_sessions['s'] is mapping and mapping.park_pending
    pool.discard_managed_park('s', token)
    assert 's' not in pool.swapped_sessions
