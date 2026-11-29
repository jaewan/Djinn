"""A failed partial KV copy must keep its destination until the terminal join.

CUDA APIs are doubles; this checks Python ownership and publication ordering,
not the behavior of a physical device or its allocator.
"""
import asyncio
from contextlib import nullcontext
import gc
import threading
from types import SimpleNamespace
import weakref

import pytest
import torch


@pytest.mark.asyncio
async def test_partial_park_destination_is_owned_until_failed_copy_is_drained(monkeypatch):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    from djinn.server import completion_safe_launch as completion, gpu_serialization, host_swap_pool_v2
    from djinn.server.multi_tenant import kv_session_manager

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    budget = HostMemoryBudget(1024 * 1024)
    pool = host_swap_pool_v2.HostSwapPool(pool_size_gb=0.01, host_budget=budget)
    # CPU tensors stand in for the CUDA operands only in this interleaving test.
    monkeypatch.setattr(host_swap_pool_v2, '_require_cuda_source', lambda *_args: None)
    monkeypatch.setattr(host_swap_pool_v2, 'get_swap_pool', lambda: pool)
    monkeypatch.setattr(host_swap_pool_v2.logger, 'error', lambda *a, **k: None)
    monkeypatch.setattr(host_swap_pool_v2, 'get_metrics', lambda: SimpleNamespace(
        record_swap_failure=lambda: None, record_swap_success=lambda: None))
    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    monkeypatch.setattr(gpu_serialization, '_lock', None)
    monkeypatch.setattr(gpu_serialization, '_owner_task', None)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')

    fence_entered, release = threading.Event(), threading.Event()

    class Stream:
        def query(self):
            return False

        def synchronize(self):
            if not release.wait(5):
                raise RuntimeError('test timed out waiting for stream release')

    class Event:
        def record(self, *_args):
            raise AssertionError('the second copy must fail before event recording')

    fence_calls = []
    def fence(_device):
        fence_calls.append(1)
        if len(fence_calls) == 1:  # Producer join precedes staging.
            return
        fence_entered.set()
        if not release.wait(5):
            raise RuntimeError('test timed out waiting for fence release')

    pool.swap_stream, pool.restore_stream = Stream(), None
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'stream', lambda _stream: nullcontext())
    monkeypatch.setattr(torch.cuda, 'Event', Event)
    monkeypatch.setattr(torch.cuda, 'synchronize', fence)
    real_empty, real_copy = torch.empty, torch.Tensor.copy_
    destinations, calls = [], []

    def cpu_empty(*args, **kwargs):
        kwargs.pop('pin_memory', None)
        result = real_empty(*args, **kwargs)
        destinations.append(weakref.ref(result))
        return result

    def partial_copy(destination, source, *args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError('injected partial-copy failure')
        return real_copy(destination, source, *args, **kwargs)

    monkeypatch.setattr(host_swap_pool_v2, '_allocate_host_kv_tensor',
                        lambda data: cpu_empty(data.shape, dtype=data.dtype, device='cpu', pin_memory=True))
    monkeypatch.setattr(torch.Tensor, 'copy_', partial_copy)
    manager = kv_session_manager.KVSessionManager()
    source = ((torch.ones(1, 1, 2, 2), torch.ones(1, 1, 2, 2)),)
    manager._sessions['s'] = kv_session_manager.KVSession(
        session_id='s', gpu_id=0, kv_cache=source, bytes_used=32, had_authoritative_kv=True)
    manager.stats['kv_bytes_pinned'] = 32
    task = asyncio.create_task(manager.evict_kv_to_host('s'))
    try:
        assert await asyncio.to_thread(fence_entered.wait, 3), 'terminal fence was not reached'
        assert len(destinations) == 2 and len(calls) == 2
        gc.collect()
        assert destinations[0]() is not None, 'first issued destination lost before the terminal fence'
        assert manager._sessions['s'].kv_cache is source
    finally:
        release.set()
        assert await asyncio.wait_for(task, timeout=5) == 0
    assert manager._sessions['s'].kv_cache is source
    assert not manager._sessions['s'].is_swapped
    assert 's' not in pool.swapped_sessions
    assert budget.snapshot()['reserved_bytes'] == 0


@pytest.mark.asyncio
async def test_partial_restore_destination_is_owned_until_failed_copy_is_drained(monkeypatch):
    from djinn.server import completion_safe_launch as completion, gpu_serialization as serial
    from djinn.server import host_swap_pool_v2 as module
    import time

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    pool = module.HostSwapPool(pool_size_gb=0.01)
    source = ((torch.ones(1, 1, 2, 2), torch.ones(1, 1, 2, 2)),)
    mapping = module.SwapMapping('s', source, 32, 0, time.time(), 'tuple')
    pool.swapped_sessions['s'] = mapping
    monkeypatch.setattr(module.logger, 'error', lambda *a, **k: None)
    monkeypatch.setattr(module, 'get_metrics', lambda: SimpleNamespace(record_restore_failure=lambda: None))
    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    monkeypatch.setattr(serial, '_lock', None)
    monkeypatch.setattr(serial, '_owner_task', None)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    entered, release = threading.Event(), threading.Event()

    class Stream:
        pass

    class Event:
        def record(self, *_args):
            raise AssertionError('copy failure must precede event recording')

    def fence(_device):
        entered.set()
        if not release.wait(5):
            raise RuntimeError('test timed out waiting for fence release')

    pool.restore_stream = Stream()
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'stream', lambda _stream: nullcontext())
    monkeypatch.setattr(torch.cuda, 'Event', Event)
    monkeypatch.setattr(torch.cuda, 'synchronize', fence)
    real_empty_like, real_copy = torch.empty_like, torch.Tensor.copy_
    destinations, calls = [], []

    def cpu_empty_like(value, *args, **kwargs):
        kwargs['device'] = 'cpu'
        result = real_empty_like(value, *args, **kwargs)
        destinations.append(weakref.ref(result))
        return result

    def partial_copy(destination, value, *args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError('injected partial-copy failure')
        return real_copy(destination, value, *args, **kwargs)

    monkeypatch.setattr(module, '_allocate_cuda_kv_tensor',
                        lambda data, device: cpu_empty_like(data, device='cpu'))
    monkeypatch.setattr(torch.Tensor, 'copy_', partial_copy)

    async def restore():
        async with serial.gpu_execution_guard(phase='fixture_restore'):
            return await asyncio.to_thread(pool.restore_and_copy, 's')

    task = asyncio.create_task(restore())
    try:
        assert await asyncio.to_thread(entered.wait, 3), 'terminal fence was not reached'
        assert len(destinations) == 2 and len(calls) == 2
        gc.collect()
        assert destinations[0]() is not None
        assert pool.swapped_sessions['s'] is mapping
        assert serial.get_gpu_execution_lock().locked()
    finally:
        release.set()
        assert await asyncio.wait_for(task, timeout=5) is None
    assert pool.swapped_sessions['s'] is mapping
    assert pool.swapped_sessions['s'].cpu_data is source


@pytest.mark.parametrize('direction', ['park', 'restore'])
@pytest.mark.asyncio
async def test_partial_copy_unknown_fence_quarantines_staging_and_refuses_admission(monkeypatch, direction):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    from djinn.server import completion_safe_launch as completion, gpu_serialization as serial
    from djinn.server import host_swap_pool_v2 as module
    import time

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    budget = HostMemoryBudget(1024 * 1024)
    pool = module.HostSwapPool(pool_size_gb=0.01, host_budget=budget)
    monkeypatch.setattr(module, '_require_cuda_source', lambda *_args: None)
    source = ((torch.ones(1, 1, 2, 2), torch.ones(1, 1, 2, 2)),)
    if direction == 'restore':
        mapping = module.SwapMapping('s', source, 32, 0, time.time(), 'tuple')
        pool.swapped_sessions['s'] = mapping
    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    monkeypatch.setattr(serial, '_lock', None)
    monkeypatch.setattr(serial, '_owner_task', None)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')

    class Stream:
        def query(self):
            return True

        def synchronize(self):
            pass

    class Event:
        def record(self, *_args):
            raise AssertionError('copy failure must precede event recording')

    def fail_fence(_device):
        raise RuntimeError('injected terminal fence failure')

    stream = Stream()
    pool.swap_stream = stream if direction == 'park' else None
    pool.restore_stream = stream if direction == 'restore' else None
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'stream', lambda _stream: nullcontext())
    monkeypatch.setattr(torch.cuda, 'Event', Event)
    monkeypatch.setattr(torch.cuda, 'synchronize', fail_fence)
    real_empty, real_empty_like, real_copy = torch.empty, torch.empty_like, torch.Tensor.copy_
    destinations, calls = [], []

    def cpu_empty(*args, **kwargs):
        kwargs.pop('pin_memory', None)
        result = real_empty(*args, **kwargs)
        destinations.append(weakref.ref(result))
        return result

    def cpu_empty_like(value, *args, **kwargs):
        kwargs['device'] = 'cpu'
        result = real_empty_like(value, *args, **kwargs)
        destinations.append(weakref.ref(result))
        return result

    def partial_copy(destination, value, *args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError('injected partial-copy failure')
        return real_copy(destination, value, *args, **kwargs)

    monkeypatch.setattr(module, '_allocate_host_kv_tensor',
                        lambda data: cpu_empty(data.shape, dtype=data.dtype, device='cpu', pin_memory=True))
    monkeypatch.setattr(module, '_allocate_cuda_kv_tensor',
                        lambda data, device: cpu_empty_like(data, device='cpu'))
    monkeypatch.setattr(torch.Tensor, 'copy_', partial_copy)
    with pytest.raises(completion.GpuCompletionUnknown):
        async with serial.gpu_execution_guard(phase='fixture'):
            if direction == 'park':
                await asyncio.to_thread(pool.allocate_and_swap, 's', source)
            else:
                await asyncio.to_thread(pool.restore_and_copy, 's')
    gc.collect()
    assert len(destinations) == 2 and all(ref() is not None for ref in destinations)
    assert completion._quarantine
    retained_owners = completion._quarantine[0][0]
    assert retained_owners[0] is pool
    assert any(isinstance(owner, list) and any(item is destinations[0]() for item in owner)
               for owner in retained_owners)
    if direction == 'park':
        assert 's' not in pool.swapped_sessions
        assert budget.snapshot()['reserved_bytes'] == 32
    else:
        assert pool.swapped_sessions['s'] is mapping
        assert mapping.cpu_data is source
    with pytest.raises(completion.GpuCompletionUnknown):
        async with serial.gpu_execution_guard(phase='next'):
            pytest.fail('a poisoned worker admitted GPU work')


def test_metrics_failure_does_not_change_successful_transfer_result(monkeypatch):
    from djinn.server import host_swap_pool_v2 as module

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    pool = module.HostSwapPool(pool_size_gb=0.01)
    monkeypatch.setattr(module, '_require_cuda_source', lambda *_args: None)
    real_empty, real_empty_like = torch.empty, torch.empty_like

    def cpu_empty(*args, **kwargs):
        kwargs.pop('pin_memory', None)
        return real_empty(*args, **kwargs)

    def cpu_empty_like(value, *args, **kwargs):
        kwargs['device'] = 'cpu'
        return real_empty_like(value, *args, **kwargs)

    class BrokenMetrics:
        def record_swap_success(self):
            raise RuntimeError('injected metrics error')

        def record_restore_success(self):
            raise RuntimeError('injected metrics error')

    monkeypatch.setattr(module, '_allocate_host_kv_tensor',
                        lambda data: cpu_empty(data.shape, dtype=data.dtype, device='cpu', pin_memory=True))
    monkeypatch.setattr(module, '_allocate_cuda_kv_tensor',
                        lambda data, device: cpu_empty_like(data, device='cpu'))
    monkeypatch.setattr(module, 'get_metrics', lambda: BrokenMetrics())
    source = ((torch.tensor([[[[1.0]]]]), torch.tensor([[[[2.0]]]])),)
    assert pool.allocate_and_swap('s', source) == 8
    assert pool.stats['swaps_performed'] == 1
    restored = pool.restore_and_copy('s')
    assert torch.equal(restored[0][0], source[0][0])
    assert torch.equal(restored[0][1], source[0][1])
    assert 's' not in pool.swapped_sessions
    assert pool.stats['restores_performed'] == 1


@pytest.mark.parametrize('direction', ['park', 'restore'])
def test_failure_during_bookkeeping_rolls_back_mapping(monkeypatch, direction):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    from djinn.server import host_swap_pool_v2 as module
    import time

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    budget = HostMemoryBudget(1024 * 1024)
    pool = module.HostSwapPool(pool_size_gb=0.01, host_budget=budget)
    monkeypatch.setattr(module, '_require_cuda_source', lambda *_args: None)
    source = ((torch.tensor([[[[1.0]]]]), torch.tensor([[[[2.0]]]])),)
    mapping = module.SwapMapping('s', source, 8, 0, time.time(), 'tuple')
    if direction == 'restore':
        pool.swapped_sessions['s'] = mapping
        pool.stats['current_swapped_mb'] = 8 / 1024**2
    real_empty, real_empty_like = torch.empty, torch.empty_like

    def cpu_empty(*args, **kwargs):
        kwargs.pop('pin_memory', None)
        return real_empty(*args, **kwargs)

    def cpu_empty_like(value, *args, **kwargs):
        kwargs['device'] = 'cpu'
        return real_empty_like(value, *args, **kwargs)

    monkeypatch.setattr(torch.cuda, 'synchronize', lambda _device: None)

    def fail_log(*_args, **_kwargs):
        raise RuntimeError('injected bookkeeping error')

    monkeypatch.setattr(module, '_allocate_host_kv_tensor',
                        lambda data: cpu_empty(data.shape, dtype=data.dtype, device='cpu', pin_memory=True))
    monkeypatch.setattr(module, '_allocate_cuda_kv_tensor',
                        lambda data, device: cpu_empty_like(data, device='cpu'))
    monkeypatch.setattr(module.logger, 'info', fail_log)
    monkeypatch.setattr(module, 'get_metrics', lambda: SimpleNamespace(
        record_swap_failure=lambda: None, record_restore_failure=lambda: None))
    if direction == 'park':
        assert pool.allocate_and_swap('s', source) == 0
        assert 's' not in pool.swapped_sessions
        assert pool.stats['swaps_performed'] == 0
        assert pool.stats['total_swapped_bytes'] == 0
        assert budget.snapshot()['reserved_bytes'] == 0
    else:
        assert pool.restore_and_copy('s') is None
        assert pool.swapped_sessions['s'] is mapping
        assert pool.stats['restores_performed'] == 0
        assert pool.stats['current_swapped_mb'] == 8 / 1024**2


def test_unknown_cache_type_cannot_be_silently_rebuilt_as_dynamic_cache(monkeypatch):
    from djinn.server.host_swap_pool_v2 import HostSwapPool

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    pool = HostSwapPool(pool_size_gb=0.01)
    layer = SimpleNamespace(keys=torch.ones(1, 1, 2, 2), values=torch.ones(1, 1, 2, 2))
    foreign_cache = SimpleNamespace(layers=[layer], extra_state='must-not-be-lost')
    with pytest.raises(TypeError, match='unsupported'):
        pool._prepare_for_swap(foreign_cache)


def test_incomplete_legacy_cache_is_refused_before_staging(monkeypatch):
    from djinn.server.host_swap_pool_v2 import HostSwapPool

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    pool = HostSwapPool(pool_size_gb=0.01)
    mismatched = ((torch.ones(1, 1, 2, 2), torch.ones(1, 1, 1, 2)),)
    with pytest.raises(TypeError, match='unsupported'):
        pool._prepare_for_swap(mismatched)


def test_full_history_legacy_and_dynamic_cache_are_accepted(monkeypatch):
    from djinn.server.host_swap_pool_v2 import HostSwapPool
    from transformers.cache_utils import DynamicCache

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    pool = HostSwapPool(pool_size_gb=0.01)
    key, value = torch.ones(1, 1, 2, 2), torch.ones(1, 1, 2, 2)
    legacy = ((key, value),)
    assert pool._prepare_for_swap(legacy) == (legacy, 'tuple')
    cache = DynamicCache()
    cache.update(key, value, 0)
    converted, kind = pool._prepare_for_swap(cache)
    assert kind == 'dynamic_cache'
    assert converted[0][0] is key and converted[0][1] is value


def test_shared_kv_storage_is_refused_until_alias_preservation_is_qualified(monkeypatch):
    from djinn.server.host_swap_pool_v2 import HostSwapPool
    from transformers import GPT2Config, GPT2LMHeadModel

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    pool = HostSwapPool(pool_size_gb=0.01)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_positions=16, n_ctx=16,
                                       n_layer=1, n_head=2, n_embd=8)).eval()
    with torch.inference_mode():
        cache = model(input_ids=torch.tensor([[1, 2, 3]]), use_cache=True).past_key_values
    assert cache[0][0].untyped_storage()._cdata == cache[0][1].untyped_storage()._cdata
    with pytest.raises(TypeError, match='shared|aliased|extent|offset'):
        pool._prepare_for_swap(cache)


def test_cpu_kv_cannot_be_published_as_gpu_park(monkeypatch):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    from djinn.server import host_swap_pool_v2 as module

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    budget = HostMemoryBudget(1024)
    pool = module.HostSwapPool(pool_size_gb=0.01, host_budget=budget)
    monkeypatch.setattr(module, 'get_metrics', lambda: SimpleNamespace(
        record_swap_success=lambda: None, record_swap_failure=lambda: None))
    real_empty, allocations = torch.empty, []

    def cpu_empty(*args, **kwargs):
        kwargs.pop('pin_memory', None)
        allocations.append(1)
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(module, '_allocate_host_kv_tensor',
                        lambda data: cpu_empty(data.shape, dtype=data.dtype, device='cpu', pin_memory=True))
    source = ((torch.ones(1, 1, 2, 2), torch.ones(1, 1, 2, 2)),)
    assert pool.allocate_and_swap('s', source, gpu_device=0) == 0
    assert not allocations and not pool.is_swapped('s')
    assert budget.snapshot()['reserved_bytes'] == 0


def test_restore_wrong_device_refuses_before_allocation(monkeypatch):
    from djinn.server import host_swap_pool_v2 as module
    import time

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    pool = module.HostSwapPool(pool_size_gb=0.01)
    source = torch.ones(2)
    mapping = module.SwapMapping('s', source, 8, 0, time.time(), 'tensor')
    pool.swapped_sessions['s'] = mapping
    monkeypatch.setattr(module, 'get_metrics', lambda: SimpleNamespace(
        record_restore_success=lambda: None, record_restore_failure=lambda: None))
    allocations, real_empty_like = [], torch.empty_like

    def cpu_empty_like(value, *args, **kwargs):
        allocations.append(1)
        kwargs['device'] = 'cpu'
        return real_empty_like(value, *args, **kwargs)

    monkeypatch.setattr(module, '_allocate_cuda_kv_tensor',
                        lambda data, device: cpu_empty_like(data, device='cpu'))
    assert pool.restore_and_copy('s', gpu_device=1) is None
    assert not allocations and pool.swapped_sessions['s'] is mapping


def test_restore_wrong_stream_device_refuses_before_allocation(monkeypatch):
    from djinn.server import host_swap_pool_v2 as module
    import time

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    pool = module.HostSwapPool(pool_size_gb=0.01)
    mapping = module.SwapMapping('s', torch.ones(2), 8, 0, time.time(), 'tensor')
    pool.swapped_sessions['s'] = mapping
    pool.restore_stream = SimpleNamespace(device=torch.device('cuda:1'))
    monkeypatch.setattr(module, 'get_metrics', lambda: SimpleNamespace(record_restore_failure=lambda: None))
    allocations = []
    monkeypatch.setattr(module, '_allocate_cuda_kv_tensor', lambda *a, **k: allocations.append(1))
    assert pool.restore_and_copy('s', gpu_device=0) is None
    assert not allocations and pool.swapped_sessions['s'] is mapping
