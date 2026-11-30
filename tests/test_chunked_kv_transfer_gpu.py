"""GPU: chunked park/restore of prefix-view KV is bitwise exact, and queued GPU
work that runs between chunks never overlaps the transfer's copies.

Real HostSwapPool (CUDA streams, strict pre-pinned slab, pitched copies) and the
real GPU guard. A concurrent task keeps queuing guarded GPU work; every time it
holds the guard it checks on the device that both transfer streams are idle.
"""
import asyncio
import threading
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

LAYERS, HEADS, TOKENS, DIM = 4, 32, 300, 128


@pytest.mark.asyncio
async def test_gpu_chunked_park_restore_is_exact_and_never_overlaps_guarded_work(monkeypatch):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    from djinn.server import completion_safe_launch as completion, gpu_serialization as serial
    from djinn.server import host_swap_pool_v2 as pools, copy2d, transfer_chunks
    from djinn.server import session_manager as sm_module
    from djinn.server.kv_append import allocate_prefix, is_prefix_view
    from djinn.server.multi_tenant import kv_session_manager as module

    monkeypatch.setenv('DJINN_KV_HOST_PREPIN_GB', '0.25')
    monkeypatch.setenv('DJINN_KV_HOST_PREPIN_STRICT', '1')
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    tensor_bytes = HEADS * TOKENS * DIM * 2
    monkeypatch.setenv('DJINN_KV_TRANSFER_CHUNK_BYTES', str(tensor_bytes))  # boundary per tensor
    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    monkeypatch.setattr(serial, '_lock', None)
    monkeypatch.setattr(serial, '_owner_task', None)
    pool = pools.HostSwapPool(pool_size_gb=0.25, host_budget=HostMemoryBudget(1 << 30))
    assert pool._slab is not None, pool.slab_error
    monkeypatch.setattr(pools, 'get_swap_pool', lambda: pool)
    monkeypatch.setattr(pools, '_global_swap_pool', pool)
    monkeypatch.setattr('djinn.server.gpu_reservation.get_gpu_reservation_controller',
                        lambda: SimpleNamespace(reservation=lambda **kwargs: nullcontext()))
    monkeypatch.setattr(module, '_swap_ttl_for', lambda sid: None)
    monkeypatch.setattr(module, '_swap_deadline_probe_for', lambda sid: None)
    sessions = SimpleNamespace(lock=threading.RLock(), sessions={})
    monkeypatch.setattr(sm_module, 'get_session_manager', lambda: sessions)
    for key in transfer_chunks.STATS:
        monkeypatch.setitem(transfer_chunks.STATS, key, type(transfer_chunks.STATS[key])())

    torch.manual_seed(0)
    layers = []
    for _ in range(LAYERS):
        pair = []
        for _ in range(2):
            view = allocate_prefix((1, HEADS, TOKENS, DIM), torch.float16, 'cuda:0')
            view.copy_(torch.randn(1, HEADS, TOKENS, DIM, device='cuda:0', dtype=torch.float16))
            assert is_prefix_view(view)
            pair.append(view)
        layers.append(tuple(pair))
    kv = tuple(layers)
    reference = [(k.clone(), v.clone()) for k, v in kv]
    torch.cuda.synchronize()

    manager = module.KVSessionManager()
    sess = module.KVSession('g', 0, kv_cache=kv, bytes_used=LAYERS * 2 * tensor_bytes)
    manager._sessions['g'] = sess
    manager.stats['kv_bytes_pinned'] += sess.bytes_used

    observations = []
    stop = asyncio.Event()
    scratch = torch.randn(512, 512, device='cuda:0')

    async def guarded_work():
        while not stop.is_set():
            async with serial.gpu_execution_guard(phase='decode'):
                observations.append((pool.swap_stream.query(), pool.restore_stream.query()))
                (scratch @ scratch).sum().item()          # real GPU work under the guard
            await asyncio.sleep(0)

    copies_before = copy2d.STATS['copies']
    worker = asyncio.ensure_future(guarded_work())
    try:
        await asyncio.sleep(0.01)
        parked = await manager.park_kv_to_host('g')
        assert parked.outcome == 'moved' and sess.is_swapped
        restored = await manager.restore_kv_from_host('g', expected_ticket=parked.ticket)
        assert restored > 0 and not sess.is_swapped
    finally:
        stop.set()
        await worker
    torch.cuda.synchronize()

    got = sess.kv_cache.to_legacy_cache() if hasattr(sess.kv_cache, 'to_legacy_cache') else sess.kv_cache
    for (k, v), (rk, rv) in zip(got, reference):
        assert torch.equal(k, rk) and torch.equal(v, rv)
        assert is_prefix_view(k) and is_prefix_view(v)
    assert copy2d.STATS['copies'] - copies_before == 2 * LAYERS * 2   # every copy pitched
    assert transfer_chunks.STATS['yields'] >= 2, transfer_chunks.STATS
    # Whenever queued work held the guard, no transfer copy was in flight.
    assert observations and all(a and b for a, b in observations), observations
