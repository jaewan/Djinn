"""CPU layout contracts for managed KV copies; CUDA allocations are doubles."""
import time
from types import SimpleNamespace

import pytest
import torch


def _transposed_pair():
    key = torch.arange(24, dtype=torch.float32).reshape(1, 3, 2, 4).transpose(1, 2)
    value = (torch.arange(24, dtype=torch.float32) + 50).reshape(1, 3, 2, 4).transpose(1, 2)
    assert not key.is_contiguous() and key.storage_offset() == 0
    return ((key, value),)


@pytest.mark.parametrize('append_chunk', ['0', '4'])
def test_managed_park_restore_preserves_dense_noncontiguous_tensor_strides(monkeypatch, append_chunk):
    """Without KV append the physical strides round-trip exactly; with it the
    restored layer is a sequence-prefix view with reserved capacity holding the
    same values, shape and dtype (validation compares the logical layout)."""
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    from djinn.server import host_swap_pool_v2 as pools
    from djinn.server import kv_append
    monkeypatch.setenv(kv_append.ENV, append_chunk)

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    pool = pools.HostSwapPool(pool_size_gb=0.01, host_budget=HostMemoryBudget(1024 * 1024))
    monkeypatch.setattr(pools, '_require_cuda_source', lambda *_args: None)
    monkeypatch.setattr(pools, 'get_metrics', lambda: SimpleNamespace(
        record_swap_success=lambda: None, record_swap_failure=lambda: None,
        record_restore_success=lambda: None, record_restore_failure=lambda: None))
    real_empty, real_empty_like, real_empty_strided = torch.empty, torch.empty_like, torch.empty_strided

    def host_empty(*args, **kwargs):
        kwargs.pop('pin_memory', None)
        kwargs['device'] = 'cpu'
        return real_empty(*args, **kwargs)

    def cpu_empty_like(value, *args, **kwargs):
        kwargs['device'] = 'cpu'
        return real_empty_like(value, *args, **kwargs)

    def cpu_empty_strided(*args, **kwargs):
        kwargs.pop('pin_memory', None)
        kwargs['device'] = 'cpu'
        return real_empty_strided(*args, **kwargs)

    monkeypatch.setattr(torch, 'empty', host_empty)
    monkeypatch.setattr(torch, 'empty_like', cpu_empty_like)
    monkeypatch.setattr(torch, 'empty_strided', cpu_empty_strided)
    source, token = _transposed_pair(), object()
    nbytes = sum(t.numel() * t.element_size() for t in source[0])
    assert pool.allocate_and_swap('s', source, 0, managed=True, park_token=token) == nbytes
    pool.commit_managed_park('s', nbytes, token, lambda: None)
    restored_token = pool.begin_managed_restore('s')
    restored = pool.restore_and_copy('s', 0, [], retain_mapping=True, restore_token=restored_token)
    for original, result in zip(source[0], restored[0]):
        assert torch.equal(original, result)
        assert result.shape == original.shape and result.dtype == original.dtype
        if append_chunk == '0':
            assert result.stride() == original.stride()
            assert result.storage_offset() == original.storage_offset()
            assert result.untyped_storage().nbytes() == original.untyped_storage().nbytes()
        else:
            assert kv_append.prefix_capacity(result) == original.shape[-2] + 4
    monkeypatch.setattr(pools, '_require_restore_device', lambda *_args: None)  # CPU doubles
    pool.validate_managed_restore('s', restored_token, pools._legacy_to_dynamic_cache(restored))
    pool.abort_managed_restore('s', restored_token)
    pool.release_session('s')


@pytest.mark.parametrize('kind', ['overlap', 'offset', 'gaps', 'shared'])
def test_unsupported_single_tensor_storage_is_refused_before_copy(monkeypatch, kind):
    from djinn.server import host_swap_pool_v2 as pools

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    pool = pools.HostSwapPool(pool_size_gb=0.01)
    if kind == 'overlap':
        key = torch.ones(1, 1, 3, 4).expand(1, 2, 3, 4)
    elif kind == 'offset':
        key = torch.ones(25)[1:].reshape(1, 2, 3, 4)
    elif kind == 'gaps':
        key = torch.ones(1, 2, 3, 8)[..., ::2]
    else:
        key = torch.ones(1, 2, 3, 4)
    value = key if kind == 'shared' else torch.ones(1, 2, 3, 4)
    with pytest.raises(TypeError, match='overlap|dense|storage|offset|shared|aliased'):
        pool._prepare_for_swap(((key, value),))


def test_restore_token_is_released_when_shape_validation_refuses(monkeypatch):
    """A wrong result may not replace the authoritative host cache."""
    from djinn.server import host_swap_pool_v2 as pools

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    pool = pools.HostSwapPool(pool_size_gb=0.01)
    source = torch.ones(4)
    mapping = pools.SwapMapping('s', source, 16, 0, time.time(), 'tensor',
                                managed=True, park_token=object())
    pool.swapped_sessions['s'] = mapping
    token = pool.begin_managed_restore('s')
    with pytest.raises(RuntimeError, match='layout|shape|dtype'):
        pool.validate_managed_restore('s', token, torch.ones(5))
    pool.abort_managed_restore('s', token)
    assert pool.swapped_sessions['s'] is mapping and mapping.cpu_data is source


@pytest.mark.asyncio
@pytest.mark.parametrize('corruption', ['shape', 'dtype', 'stride', 'device'])
async def test_manager_refuses_mismatched_restored_image_and_keeps_host(monkeypatch, corruption):
    from contextlib import nullcontext
    from djinn.server import gpu_serialization as serial, host_swap_pool_v2 as pools
    from djinn.server.multi_tenant import kv_session_manager as manager_module

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda _device: None)
    monkeypatch.setattr(serial, '_lock', None)
    monkeypatch.setattr(serial, '_owner_task', None)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    monkeypatch.setattr('djinn.server.gpu_reservation.get_gpu_reservation_controller',
                        lambda: SimpleNamespace(reservation=lambda **_kwargs: nullcontext()))
    pool = pools.HostSwapPool(pool_size_gb=0.01)
    source = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    mapping = pools.SwapMapping('s', source, 16, 0, time.time(), 'tensor',
                                managed=True, park_token=object())
    pool.swapped_sessions['s'] = mapping
    monkeypatch.setattr(pools, 'get_swap_pool', lambda: pool)
    if corruption == 'shape':
        result = torch.arange(2, dtype=torch.float32)
    elif corruption == 'dtype':
        result = source.to(dtype=torch.float64)
    elif corruption == 'stride':
        result = source.T.clone(memory_format=torch.preserve_format)
    else:
        result = source.clone()  # The real validator must refuse CPU as CUDA.
    monkeypatch.setattr(pool, 'restore_and_copy', lambda *_args, **_kwargs: result)
    manager = manager_module.KVSessionManager()
    session = manager_module.KVSession('s', 0, kv_cache=None, bytes_used=16,
                                       is_swapped=True, had_authoritative_kv=True)
    manager._sessions['s'] = session
    with pytest.raises(RuntimeError, match='layout|shape|dtype|CUDA device'):
        await manager.restore_kv_from_host('s')
    assert session.is_swapped and session.kv_cache is None
    assert pool.swapped_sessions['s'] is mapping and mapping.cpu_data is source
    assert mapping.restore_token is None and manager.stats['kv_bytes_pinned'] == 0
