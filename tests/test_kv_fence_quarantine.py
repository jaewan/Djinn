"""A failing KV fence poisons queued execution before releasing the GPU guard."""
import asyncio
from contextlib import nullcontext
import threading
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize('direction', ['park', 'restore'])
def test_failed_kv_fence_blocks_already_queued_gpu_work(monkeypatch, direction):
    from djinn.server import completion_safe_launch as completion, gpu_serialization as serial
    import djinn.server.multi_tenant.kv_session_manager as module
    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    monkeypatch.setattr(serial, '_lock', None)
    monkeypatch.setattr(serial, '_owner_task', None)
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    entered, finish = threading.Event(), threading.Event()
    source = (torch.ones(4),)
    def fail_fence(*args):
        entered.set()
        assert finish.wait(3)
        raise RuntimeError('injected terminal fence failure')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'synchronize', fail_fence)
    def restore(sid, gpu, events, **kwargs):
        events.append(SimpleNamespace(synchronize=fail_fence))
        return source
    pool = SimpleNamespace(allocate_and_swap=lambda *a, **k: 16,
                           restore_and_copy=restore,
                           get_swapped_size_bytes=lambda sid: 16,
                           begin_managed_restore=lambda sid: object(),
                           abort_managed_restore=lambda sid, token: None)
    monkeypatch.setattr('djinn.server.host_swap_pool_v2.get_swap_pool', lambda: pool)
    monkeypatch.setattr('djinn.server.gpu_reservation.get_gpu_reservation_controller',
                        lambda: SimpleNamespace(reservation=lambda **kw: nullcontext()))
    monkeypatch.setattr(module, '_swap_ttl_for', lambda sid: None)
    monkeypatch.setattr(module, '_swap_deadline_probe_for', lambda sid: None)
    async def run():
        manager = module.KVSessionManager()
        session = await manager.get_or_create('s', 0)
        session.kv_cache = source if direction == 'park' else None
        session.is_swapped = direction == 'restore'
        manager.stats['kv_bytes_pinned'] = 16 if direction == 'park' else 0
        transfer = asyncio.create_task(manager.evict_kv_to_host('s') if direction == 'park'
                                       else manager.restore_kv_from_host('s'))
        while not entered.is_set():
            await asyncio.sleep(.001)
        launched = []
        async def queued():
            async with serial.gpu_execution_guard():
                launched.append(True)
        waiter = asyncio.create_task(queued())
        while not getattr(serial.get_gpu_execution_lock(), '_waiters', None):
            await asyncio.sleep(.001)
        finish.set()
        outcomes = await asyncio.gather(transfer, waiter, return_exceptions=True)
        assert all(isinstance(error, completion.GpuCompletionUnknown) for error in outcomes)
        assert not launched
        assert completion._quarantine
        if direction == 'restore':
            assert any(source is item for owners, _error in completion._quarantine
                       for item in owners), 'restored output is not an explicit quarantined owner'
        assert session.is_swapped == (direction == 'restore')
        assert manager.stats['kv_bytes_pinned'] == (16 if direction == 'park' else 0)
    try:
        asyncio.run(run())
    finally:
        finish.set()
