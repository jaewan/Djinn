"""The host swap pool does not hold its lock across allocation/copy issue.

Real HostSwapPool on CPU tensors with CUDA doubles. A copy is held open inside
the (unlocked) staging phase; meanwhile other pool operations must complete
promptly and must treat the in-flight entry as unavailable.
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


@pytest.fixture
def rig(monkeypatch):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    from djinn.server import completion_safe_launch as completion
    from djinn.server import host_swap_pool_v2 as pools

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    budget = HostMemoryBudget(1 << 20)
    pool = pools.HostSwapPool(pool_size_gb=0.01, host_budget=budget)
    monkeypatch.setattr(pools, '_require_cuda_source', lambda *a: None)
    monkeypatch.setattr(pools, '_require_restore_device', lambda *a: None)
    noop = lambda: None
    monkeypatch.setattr(pools, 'get_metrics', lambda: SimpleNamespace(
        record_swap_success=noop, record_swap_failure=noop,
        record_restore_success=noop, record_restore_failure=noop))
    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'Event', lambda: SimpleNamespace(record=lambda *_: None))
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: SimpleNamespace(wait_event=lambda *_: None))
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *_: None)
    gate = SimpleNamespace(entered=threading.Event(), release=threading.Event(), hold=False)

    def held(alloc):
        def allocate(*args, **kwargs):
            if gate.hold:
                gate.hold = False
                gate.entered.set()
                assert gate.release.wait(5), 'test copy timeout'
            return alloc(*args, **kwargs)
        return allocate

    monkeypatch.setattr(pools, '_allocate_host_kv_tensor', held(
        lambda data: torch.empty(data.shape, dtype=data.dtype)))
    monkeypatch.setattr(pools, '_allocate_cuda_kv_tensor', held(
        lambda data, device: torch.empty_like(data, device='cpu')))
    return SimpleNamespace(pool=pool, pools=pools, gate=gate, budget=budget)


def _in_thread(fn):
    box = {}
    thread = threading.Thread(target=lambda: box.setdefault('value', fn()))
    thread.start()
    return thread, box


def _fast(fn, limit=0.1):
    start = time.monotonic()
    value = fn()
    elapsed = time.monotonic() - start
    assert elapsed < limit, f'pool operation waited {elapsed:.3f}s behind a copy'
    return value


def test_staging_park_does_not_hold_the_pool_lock(rig):
    pool = rig.pool
    pool.swapped_sessions['other'] = rig.pools.SwapMapping(
        'other', _kv(), 32, 0, time.time(), 'tuple', managed=True, park_pending=True,
        park_token=(token := object()))
    rig.gate.hold = True
    thread, box = _in_thread(lambda: pool.allocate_and_swap('slow', _kv(), 0))
    try:
        assert rig.gate.entered.wait(3)
        # Another session's commit and every read path proceed immediately.
        _fast(lambda: pool.commit_managed_park('other', 32, token, lambda: None, park_id='p'))
        assert _fast(lambda: pool.committed_park_id('other')) == 'p'
        _fast(pool.get_stats)
        state = _fast(lambda: pool.mapping_state('slow'))
        assert state['staging'] and state['pending']
    finally:
        rig.gate.release.set()
        thread.join(5)
    assert box['value'] == 32 and pool.is_swapped('slow')
    assert pool.mapping_state('slow')['staging'] is False


def test_staging_placeholder_is_unavailable_to_every_other_path(rig):
    pool = rig.pool
    rig.gate.hold = True
    thread, box = _in_thread(lambda: pool.allocate_and_swap('s', _kv(), 0, ttl_seconds=1e-9))
    try:
        assert rig.gate.entered.wait(3)
        assert not pool.is_swapped('s') and pool.get_swapped_size_bytes('s') == 0
        assert pool.get_swapped_data('s') is None and pool.restore_and_copy('s') is None
        with pytest.raises(RuntimeError):
            pool.release_session('s')
        assert pool.release_idle_session('s') == 0
        assert pool.force_evict_oldest(10) == 0
        with pool._lock:
            time.sleep(0.01)
            assert pool._cleanup_stale_swaps() == 0  # expired TTL, still not reaped
        with pytest.raises(RuntimeError):
            pool.clear()
        refusal = {}
        assert pool.allocate_and_swap('s', _kv(), 0, refusal=refusal) == 0
        assert refusal['reason'] == 'already_swapped'
        with pytest.raises(RuntimeError):
            pool.commit_managed_park('s', 32, object(), lambda: None)
    finally:
        rig.gate.release.set()
        thread.join(5)
    assert box['value'] == 32


def test_staging_reservation_counts_toward_memory_limit(rig):
    pool = rig.pool
    pool.pool_size_gb = 48 / 1024**3  # room for one 32-byte KV, not two
    rig.gate.hold = True
    thread, box = _in_thread(lambda: pool.allocate_and_swap('first', _kv(), 0))
    try:
        assert rig.gate.entered.wait(3)
        refusal = {}
        assert pool.allocate_and_swap('second', _kv(), 0, refusal=refusal) == 0
        assert refusal['reason'] == 'memory_limit'
    finally:
        rig.gate.release.set()
        thread.join(5)
    assert box['value'] == 32


def test_managed_park_stays_pending_until_commit(rig):
    pool = rig.pool
    token = object()
    assert pool.allocate_and_swap('m', _kv(), 0, managed=True, park_token=token) == 32
    state = pool.mapping_state('m')
    assert state['pending'] and not state['staging'] and not pool.is_swapped('m')
    pool.commit_managed_park('m', 32, token, lambda: None, park_id='p')
    assert pool.is_swapped('m') and pool.committed_park_id('m') == 'p'


def test_failed_copy_removes_placeholder_and_releases_reservation(rig, monkeypatch):
    pool = rig.pool
    monkeypatch.setattr(rig.pools, '_allocate_host_kv_tensor',
                        lambda data: (_ for _ in ()).throw(RuntimeError('injected')))
    refusal = {}
    assert pool.allocate_and_swap('s', _kv(), 0, refusal=refusal) == 0
    assert refusal['reason'] == 'copy_failed'
    assert 's' not in pool.swapped_sessions and rig.budget.snapshot()['reserved_bytes'] == 0
    assert pool.stats['current_swapped_mb'] == 0


def test_legacy_restore_pins_source_without_holding_lock(rig):
    pool = rig.pool
    source = _kv(3.0)
    pool.swapped_sessions['r'] = rig.pools.SwapMapping('r', source, 32, 0, time.time(), 'tuple')
    rig.gate.hold = True
    thread, box = _in_thread(lambda: pool.restore_and_copy('r', 0))
    try:
        assert rig.gate.entered.wait(3)
        _fast(pool.get_stats)
        with pytest.raises(RuntimeError):
            pool.release_session('r')
        assert pool.release_idle_session('r') == 0 and pool.force_evict_oldest(10) == 0
        assert pool.swapped_sessions['r'].cpu_data is source
    finally:
        rig.gate.release.set()
        thread.join(5)
    restored = box['value']
    assert float(restored[0][0].flatten()[0]) == 3.0
    assert 'r' not in pool.swapped_sessions  # standalone restore consumes on success


def test_failed_legacy_restore_unpins_and_keeps_host_image(rig, monkeypatch):
    pool = rig.pool
    source = _kv(4.0)
    mapping = rig.pools.SwapMapping('r', source, 32, 0, time.time(), 'tuple')
    pool.swapped_sessions['r'] = mapping
    monkeypatch.setattr(rig.pools, '_allocate_cuda_kv_tensor',
                        lambda data, device: (_ for _ in ()).throw(RuntimeError('injected')))
    assert pool.restore_and_copy('r', 0) is None
    assert pool.swapped_sessions['r'] is mapping and mapping.restore_token is None
    assert mapping.cpu_data is source


@pytest.mark.asyncio
async def test_orphan_cleanup_skips_in_flight_mapping(rig, monkeypatch):
    from djinn.server.multi_tenant import kv_session_manager as module
    monkeypatch.setattr(rig.pools, '_global_swap_pool', rig.pool)
    monkeypatch.setattr(module, '_global_kv_session_manager', None)
    rig.gate.hold = True
    thread, box = _in_thread(lambda: rig.pool.allocate_and_swap('orphan', _kv(), 0))
    try:
        assert await asyncio.to_thread(rig.gate.entered.wait, 3)
        assert await module.cleanup_existing_kv_resources() == 0
        assert rig.pool.mapping_state('orphan')['staging']
    finally:
        rig.gate.release.set()
        thread.join(5)
    assert box['value'] == 32
    assert await module.cleanup_existing_kv_resources() == 1  # quiescent orphan released
