"""Managed parks fence producers before D2H and fail closed on lost discovery.

CPU tensors and CUDA calls are doubles; these are ordering/state tests, not
physical-device qualification.
"""
import pytest
import torch
from types import SimpleNamespace


@pytest.mark.asyncio
async def test_managed_park_fences_before_and_after_copy(monkeypatch):
    from djinn.server import completion_safe_launch as completion, gpu_serialization as serial
    from djinn.server import host_swap_pool_v2 as pools
    from djinn.server.multi_tenant import kv_session_manager as module

    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    monkeypatch.setattr(serial, '_lock', None)
    monkeypatch.setattr(serial, '_owner_task', None)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    events = []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda device: events.append(('fence', device)))
    def copy(*args, **kwargs):
        events.append(('copy', args[2]))
        return 0
    monkeypatch.setattr(pools, 'get_swap_pool', lambda: SimpleNamespace(allocate_and_swap=copy))
    monkeypatch.setattr(module, '_swap_ttl_for', lambda sid: None)
    monkeypatch.setattr(module, '_swap_deadline_probe_for', lambda sid: None)
    manager = module.KVSessionManager()
    source = torch.ones(1)
    manager._sessions['s'] = module.KVSession('s', 0, kv_cache=source, bytes_used=4)
    assert await manager.evict_kv_to_host('s') == 0
    assert events == [('fence', 0), ('copy', 0), ('fence', 0)]
    assert manager._sessions['s'].kv_cache is source


@pytest.mark.asyncio
async def test_unavailable_device_does_not_silently_skip_required_fence(monkeypatch):
    from djinn.server import completion_safe_launch as completion, gpu_serialization as serial
    from djinn.server import host_swap_pool_v2 as pools
    from djinn.server.multi_tenant import kv_session_manager as module

    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    monkeypatch.setattr(serial, '_lock', None)
    monkeypatch.setattr(serial, '_owner_task', None)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    called = []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    def lost(_device):
        raise RuntimeError('injected device synchronization failure')
    monkeypatch.setattr(torch.cuda, 'synchronize', lost)
    def copy(*args, **kwargs):
        called.append(True)
        return 0
    monkeypatch.setattr(pools, 'get_swap_pool', lambda: SimpleNamespace(allocate_and_swap=copy))
    monkeypatch.setattr(module, '_swap_ttl_for', lambda sid: None)
    monkeypatch.setattr(module, '_swap_deadline_probe_for', lambda sid: None)
    manager = module.KVSessionManager()
    source = torch.ones(1)
    manager._sessions['s'] = module.KVSession('s', 0, kv_cache=source, bytes_used=4)
    with pytest.raises(completion.GpuCompletionUnknown):
        await manager.evict_kv_to_host('s')
    assert not called and manager._sessions['s'].kv_cache is source
    with pytest.raises(completion.GpuCompletionUnknown):
        async with serial.gpu_execution_guard():
            pytest.fail('device admission remained open')


@pytest.mark.asyncio
async def test_restore_without_event_fails_closed_if_device_discovery_disappears(monkeypatch):
    from contextlib import nullcontext
    from djinn.server import completion_safe_launch as completion, gpu_serialization as serial
    from djinn.server import host_swap_pool_v2 as pools
    from djinn.server.multi_tenant import kv_session_manager as module

    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    monkeypatch.setattr(serial, '_lock', None)
    monkeypatch.setattr(serial, '_owner_task', None)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    def lost(_device):
        raise RuntimeError('injected device synchronization failure')
    monkeypatch.setattr(torch.cuda, 'synchronize', lost)
    restored = torch.ones(1)
    pool = SimpleNamespace(get_swapped_size_bytes=lambda sid: 4,
                           restore_and_copy=lambda *args, **kwargs: restored,
                           begin_managed_restore=lambda sid: object(),
                           abort_managed_restore=lambda sid, token: None)
    monkeypatch.setattr(pools, 'get_swap_pool', lambda: pool)
    monkeypatch.setattr('djinn.server.gpu_reservation.get_gpu_reservation_controller',
                        lambda: SimpleNamespace(reservation=lambda **kwargs: nullcontext()))
    manager = module.KVSessionManager()
    manager._sessions['s'] = module.KVSession('s', 0, kv_cache=None, bytes_used=4,
                                               is_swapped=True, had_authoritative_kv=True)
    with pytest.raises(completion.GpuCompletionUnknown):
        await manager.restore_kv_from_host('s')
    assert manager._sessions['s'].is_swapped and manager._sessions['s'].kv_cache is None
    assert any(restored is owner for owners, _error in completion._quarantine for owner in owners)
