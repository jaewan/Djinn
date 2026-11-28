"""Managed restore retains its host source until device publication.

The real pool and manager execute with CPU tensors and fake CUDA events.
"""
import asyncio
from contextlib import nullcontext
import threading
import time
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.asyncio
async def test_managed_restore_prevents_source_release_during_completion(monkeypatch):
    from djinn.server import completion_safe_launch as completion, gpu_serialization as serial
    from djinn.server import host_swap_pool_v2 as pools
    from djinn.server.multi_tenant import kv_session_manager as module

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    pool = pools.HostSwapPool(pool_size_gb=0.01)
    source = torch.tensor([42.0])
    mapping = pools.SwapMapping('s', source, 4, 0, time.time(), 'tensor',
                                managed=True, park_token=object())
    pool.swapped_sessions['s'] = mapping
    pool.stats['current_swapped_mb'] = 4 / 1024**2
    monkeypatch.setattr(pools, 'get_swap_pool', lambda: pool)
    monkeypatch.setattr(pools, 'get_metrics', lambda: SimpleNamespace(
        record_restore_success=lambda: None, record_restore_failure=lambda: None))
    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    monkeypatch.setattr(serial, '_lock', None)
    monkeypatch.setattr(serial, '_owner_task', None)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    monkeypatch.setattr('djinn.server.gpu_reservation.get_gpu_reservation_controller',
                        lambda: SimpleNamespace(reservation=lambda **kwargs: nullcontext()))
    entered, release = threading.Event(), threading.Event()

    class Event:
        def record(self, _stream):
            pass

        def synchronize(self):
            entered.set()
            if not release.wait(5):
                raise RuntimeError('test fence timeout')

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'Event', Event)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: object())
    real_empty_like = torch.empty_like

    def cpu_empty_like(value, *args, **kwargs):
        kwargs['device'] = 'cpu'
        return real_empty_like(value, *args, **kwargs)

    monkeypatch.setattr(pools, '_allocate_cuda_kv_tensor',
                        lambda data, device: cpu_empty_like(data, device='cpu'))
    monkeypatch.setattr(pools, '_require_restore_device', lambda *_args: None)
    manager = module.KVSessionManager()
    session = module.KVSession('s', 0, kv_cache=None, bytes_used=4,
                               is_swapped=True, had_authoritative_kv=True)
    manager._sessions['s'] = session
    task = asyncio.create_task(manager.restore_kv_from_host('s'))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        with pytest.raises(RuntimeError, match='managed|restore'):
            pool.release_session('s')
        with pytest.raises(RuntimeError, match='managed|restore'):
            pool.clear()
        assert pool.get_swapped_data('s') is None
        assert mapping.cpu_data is source
        assert session.is_swapped and session.kv_cache is None
    finally:
        release.set()
        result = await asyncio.wait_for(task, timeout=5)
    assert result == 4 and not session.is_swapped
    assert torch.equal(session.kv_cache, source) and not pool.is_swapped('s')


@pytest.mark.asyncio
async def test_failed_restore_fence_retains_host_token_and_poisoned_admission(monkeypatch):
    from djinn.server import completion_safe_launch as completion, gpu_serialization as serial
    from djinn.server import host_swap_pool_v2 as pools
    from djinn.server.multi_tenant import kv_session_manager as module

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    pool = pools.HostSwapPool(pool_size_gb=0.01)
    source = torch.tensor([42.0])
    mapping = pools.SwapMapping('s', source, 4, 0, time.time(), 'tensor',
                                managed=True, park_token=object())
    pool.swapped_sessions['s'] = mapping
    monkeypatch.setattr(pools, 'get_swap_pool', lambda: pool)
    monkeypatch.setattr(pools, 'get_metrics', lambda: SimpleNamespace(record_restore_success=lambda: None))
    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    monkeypatch.setattr(serial, '_lock', None)
    monkeypatch.setattr(serial, '_owner_task', None)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    monkeypatch.setattr('djinn.server.gpu_reservation.get_gpu_reservation_controller',
                        lambda: SimpleNamespace(reservation=lambda **kwargs: nullcontext()))

    class Event:
        def record(self, _stream):
            pass
        def synchronize(self):
            raise RuntimeError('injected terminal fence failure')

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'Event', Event)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: object())
    real_empty_like = torch.empty_like
    def cpu_empty_like(value, *args, **kwargs):
        kwargs['device'] = 'cpu'
        return real_empty_like(value, *args, **kwargs)
    monkeypatch.setattr(pools, '_allocate_cuda_kv_tensor',
                        lambda data, device: cpu_empty_like(data, device='cpu'))
    monkeypatch.setattr(pools, '_require_restore_device', lambda *_args: None)
    manager = module.KVSessionManager()
    session = module.KVSession('s', 0, kv_cache=None, bytes_used=4,
                               is_swapped=True, had_authoritative_kv=True)
    manager._sessions['s'] = session
    with pytest.raises(completion.GpuCompletionUnknown):
        await manager.restore_kv_from_host('s')
    assert session.is_swapped and session.kv_cache is None
    assert mapping.cpu_data is source and mapping.restore_token is not None
    with pytest.raises(RuntimeError, match='managed|restore'):
        pool.release_session('s')
    with pytest.raises(completion.GpuCompletionUnknown):
        async with serial.gpu_execution_guard():
            pytest.fail('worker admitted a request after an unknown fence')


def test_wrong_restore_owner_cannot_consume_or_abort_mapping(monkeypatch):
    from djinn.server import host_swap_pool_v2 as pools

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    pool = pools.HostSwapPool(pool_size_gb=0.01)
    mapping = pools.SwapMapping('s', torch.ones(1), 4, 0, time.time(),
                                managed=True, park_token=object())
    pool.swapped_sessions['s'] = mapping
    token, wrong = pool.begin_managed_restore('s'), object()
    published = []
    with pytest.raises(RuntimeError, match='identity'):
        pool.finish_managed_restore('s', wrong, lambda: published.append(True))
    with pytest.raises(RuntimeError, match='identity'):
        pool.abort_managed_restore('s', wrong)
    assert not published and mapping.restore_token is token and mapping.cpu_data is not None
    pool.abort_managed_restore('s', token)
    assert mapping.restore_token is None and pool.swapped_sessions['s'] is mapping


def test_restore_publication_exception_keeps_exact_host_source(monkeypatch):
    from djinn.server import host_swap_pool_v2 as pools

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    pool = pools.HostSwapPool(pool_size_gb=0.01)
    mapping = pools.SwapMapping('s', torch.ones(1), 4, 0, time.time(),
                                managed=True, park_token=object())
    pool.swapped_sessions['s'] = mapping
    token = pool.begin_managed_restore('s')
    def fail():
        raise ValueError('injected publication failure')
    with pytest.raises(ValueError, match='publication failure'):
        pool.finish_managed_restore('s', token, fail)
    assert mapping.restore_token is token and pool.swapped_sessions['s'] is mapping
    pool.abort_managed_restore('s', token)
    assert pool.get_swapped_data('s') is mapping.cpu_data
