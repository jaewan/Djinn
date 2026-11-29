"""Backing-level controls; CUDA case is bounded constructed-owner qualification."""
import asyncio
import threading
from types import SimpleNamespace

import pytest
import torch

from djinn.server.resource_report import ResourceReporter
from djinn.server.owner_resource_inventory import vmu_inventory, model_inventory, kv_inventory
from djinn.server.multi_tenant.kv_session_manager import KVSession, KVSessionManager
from djinn.server.host_swap_pool_v2 import SwapMapping


@pytest.fixture
def isolated(monkeypatch):
    import djinn.backend.runtime.unified_vmu as vmu
    import djinn.backend.runtime.host_weights as sources
    import djinn.server.model_cache_v23 as models
    import djinn.server.model_weight_swap_pool as model_swap
    import djinn.server.gpu_cache as legacy
    import djinn.server.host_swap_pool_v2 as kv_swap
    import djinn.server.multi_tenant.kv_session_manager as kv
    import djinn.server.hybrid_executor as hybrid
    import djinn.server.gpu_serialization as gpu_guard
    import djinn.server.persistent_state_store as persistent
    monkeypatch.setenv('DJINN_SERIALIZE_GPU_EXECUTION', '1')
    for module, name, value in [(vmu, '_global_vmus', {}), (sources, '_sources', {}),
            (models, '_global_cache', None), (model_swap, '_global_model_swap_pool', None),
            (legacy, '_global_cache', None), (kv_swap, '_global_swap_pool', None),
            (kv, '_global_kv_session_manager', None), (hybrid, '_global_executor', None),
            (gpu_guard, '_lock', None)]:
        monkeypatch.setattr(module, name, value)
    monkeypatch.setattr(persistent, 'peek_persistent_state_store', lambda: None)
    return SimpleNamespace(vmu=vmu, sources=sources, models=models, model_swap=model_swap,
                           kv_swap=kv_swap, kv=kv, hybrid=hybrid, legacy=legacy, guard=gpu_guard)


def segment(buffer, capacity=4096):
    return SimpleNamespace(buffer=buffer, capacity=capacity, lock=threading.Lock(), current_offset=0)


def install_model_and_slab(isolated, device='cpu'):
    slab = torch.zeros(256, dtype=torch.float32, device=device)
    vmu = SimpleNamespace(lock=threading.Lock(), text_segment=segment(slab),
                          data_segment=segment(None), stack_segment=segment(None))
    isolated.vmu._global_vmus[0] = vmu
    model = torch.nn.Linear(4, 4, bias=False)
    model.weight = torch.nn.Parameter(slab[:16].view(4, 4), requires_grad=False)
    cache = SimpleNamespace(lock=threading.Lock(), models={'model': model},
        _retired_ring_models={}, _registration_locks={}, _ring_turnover_active=None)
    isolated.models._global_cache = cache
    return slab, vmu, model, cache


def test_slab_model_ring_aliases_are_one_physical_backing(isolated):
    slab, vmu, model, cache = install_model_and_slab(isolated)
    host = torch.ones(16)
    block = SimpleNamespace(host_buffer=host, host_sources={'same': host})
    registration = SimpleNamespace(host_weights={'weight': host}, blocks=[block])
    ring = SimpleNamespace(lock=threading.RLock(), buffer=slab[64:], registrations={'model': registration})
    streamer = SimpleNamespace(queue_lock=threading.Lock(), _staging_lock=threading.RLock(),
        prefetch_queue=[], _staging_leases=set(), _region_slots={},
        _staging_pool=[torch.empty(8), torch.empty(8)])
    model._djinn_ring_streaming = SimpleNamespace(ring_buffer=ring, streamer=streamer)
    model._djinn_immutable_host_source = SimpleNamespace(tensors={'weight': host})
    isolated.sources._sources['source'] = model._djinn_immutable_host_source
    report = ResourceReporter('owner-test').sample(SimpleNamespace())
    inventory = report['storage_inventory']
    assert inventory['complete']
    assert inventory['totals']['physical_bytes'] == 1024 + 64 + 64
    assert inventory['totals']['physical_storages'] == 4
    assert inventory['totals']['reclaimable_bytes'] == 0
    slab_row = next(row for row in inventory['storages'] if row['physical_bytes'] == 1024)
    assert set(slab_row['providers']) == {'vmu', 'models'}
    assert vmu.data_segment.buffer is None and vmu.stack_segment.buffer is None
    assert inventory['providers']['vmu']['logical_regions'][0]['capacity_bytes'] == 4096


def test_no_getter_or_state_dict_hook_invoked(isolated, monkeypatch):
    slab, vmu, model, cache = install_model_and_slab(isolated)
    def forbidden(*args, **kwargs):
        pytest.fail('inventory invoked allocating getter or application hook')
    monkeypatch.setattr(isolated.vmu, 'get_vmu', forbidden)
    monkeypatch.setattr(isolated.models, 'get_model_cache_v23', forbidden)
    monkeypatch.setattr(model, 'state_dict', forbidden)
    assert vmu_inventory()['totals']['physical_bytes'] == 1024
    assert model_inventory()['totals']['physical_bytes'] == 1024


def test_initialized_hybrid_executor_borrows_canonical_models(isolated, monkeypatch):
    slab, vmu, model, cache = install_model_and_slab(isolated)
    vmu.device = torch.device('cpu')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    executor = isolated.hybrid.HybridExecutor(vmu)
    isolated.hybrid._global_executor = executor
    assert executor._ensure_model_on_gpu(model) is model
    assert not hasattr(executor, 'model_cache')

    inventory = ResourceReporter('borrowed-model-test').sample(SimpleNamespace())['storage_inventory']
    assert inventory['complete'], inventory
    assert inventory['totals']['physical_storages'] == 1
    assert inventory['totals']['physical_bytes'] == slab.untyped_storage().nbytes()
    assert set(inventory['storages'][0]['providers']) == {'vmu', 'models'}
    assert not any('hybrid_retained' in str(row)
                   for row in inventory['providers']['models']['storages'])


def test_model_lock_contention_is_unknown_and_nonblocking(isolated):
    _, _, _, cache = install_model_and_slab(isolated)
    cache.lock.acquire()
    try:
        sample = model_inventory()
        assert not sample['complete'] and sample['totals'] is None
    finally:
        cache.lock.release()


def test_kv_tuple_and_cache_layouts_count_backing_not_bytes_used(isolated):
    slab, vmu, _, _ = install_model_and_slab(isolated)
    manager = KVSessionManager()
    keys, values = slab[:8], slab[8:16]
    manager._sessions['a'] = KVSession('a', 0, kv_cache=((keys, values),), bytes_used=1)
    manager._sessions['b'] = KVSession('b', 0, kv_cache=SimpleNamespace(
        layers=[SimpleNamespace(keys=keys, values=values)]), bytes_used=999999)
    isolated.kv._global_kv_session_manager = manager
    async def scenario():
        report = ResourceReporter('kv-test').sample(SimpleNamespace())
        assert report['storage_inventory']['complete']
        assert report['storage_inventory']['totals']['physical_bytes'] == 1024
        assert set(report['storage_inventory']['storages'][0]['providers']) == {'vmu', 'models', 'kv'}
    asyncio.run(scenario())


def test_kv_movement_and_unsupported_cache_are_unknown(isolated):
    manager = KVSessionManager()
    isolated.kv._global_kv_session_manager = manager
    async def scenario():
        manager._operation_gates['moving'] = [asyncio.Lock(), 1]
        result = kv_inventory()
        assert not result['complete'] and result['totals'] is None
        manager._operation_gates.clear()
        manager._sessions['opaque'] = KVSession('opaque', 0, kv_cache=object())
        assert not kv_inventory()['complete']
    asyncio.run(scenario())


def test_pending_swap_event_is_observed_without_fence(isolated):
    class Event:
        def query(self):
            pytest.fail('query not permitted')
        def synchronize(self):
            pytest.fail('fence not permitted')
    host = torch.ones(16)
    mapping = SwapMapping('session', (host[:8], host[8:]), 1, 0, 0, completion_event=Event())
    isolated.kv_swap._global_swap_pool = SimpleNamespace(_lock=threading.Lock(), swapped_sessions={'session': mapping})
    result = kv_inventory()
    assert result['complete'] and result['busy']
    assert result['totals']['physical_bytes'] == 64
    assert result['totals']['parked_bytes'] == 64
    assert result['totals']['pageable_host_bytes'] == 64


def test_lockless_legacy_cache_is_not_silently_certified(isolated):
    isolated.legacy._global_cache = SimpleNamespace(_lock=asyncio.Lock(), cache_new={}, cache_old={})
    result = model_inventory()
    assert not result['complete'] and result['totals'] is None
    assert 'snapshot lock' in result['reason']


@pytest.mark.skipif(not torch.cuda.is_available(), reason='bounded A40 owner backing qualification')
def test_cuda_model_vmu_kv_backing_and_pinned_swap_dedup(isolated):
    # Constructed owners use actual tensors and production lock/layout contracts;
    # this is not a full model load or end-to-end production registration claim.
    slab, vmu, model, cache = install_model_and_slab(isolated, 'cuda:0')
    manager = KVSessionManager()
    manager._sessions['resident'] = KVSession('resident', 0, kv_cache=((slab[:8], slab[8:16]),))
    host = torch.ones(16, pin_memory=True)
    manager._sessions['parked'] = KVSession('parked', 0, is_swapped=True, had_authoritative_kv=True)
    mapping = SwapMapping('parked', (host[:8], host[8:]), 123456, 0, 0)
    isolated.kv._global_kv_session_manager = manager
    isolated.kv_swap._global_swap_pool = SimpleNamespace(_lock=threading.Lock(), swapped_sessions={'parked': mapping})
    async def scenario():
        report = ResourceReporter('cuda-owner-test').sample(SimpleNamespace())
        inventory = report['storage_inventory']
        assert inventory['complete']
        assert inventory['totals']['physical_bytes'] == 1024 + 64
        assert inventory['totals']['physical_storages'] == 2
        assert inventory['totals']['pinned_host_bytes'] == 64
        assert inventory['totals']['parked_bytes'] == 64
        assert report['hbm']['reclaimable_bytes'] == 0
    asyncio.run(scenario())


def test_same_host_backing_with_staging_and_parked_roles_is_accounted(isolated):
    host = torch.ones(16)
    isolated.model_swap._global_model_swap_pool = SimpleNamespace(
        _lock=threading.Lock(), _pending_backing_bytes=0,
        _model_pinned_buffers={'model': host},
        swapped_models={'model': SimpleNamespace(cpu_weights={'weight': host}, completion_event=None)})
    inventory = model_inventory()
    assert inventory['complete']
    assert inventory['totals']['physical_bytes'] == 64
    assert inventory['totals']['mixed_role_bytes'] == 64
    assert inventory['totals']['resident_bytes'] == inventory['totals']['parked_bytes'] == 0


@pytest.mark.parametrize('standalone', [False, True])
def test_retired_metadata_keeps_ring_backing_visible(isolated, standalone):
    slab, _, model, cache = install_model_and_slab(isolated)
    model.weight = torch.nn.Parameter(torch.ones(4, 4), requires_grad=False)
    model._djinn_ring_streaming = None
    ring_buffer = torch.zeros_like(slab) if standalone else slab[64:]
    ring = SimpleNamespace(lock=threading.RLock(), buffer=ring_buffer, registrations={})
    cache.models.clear()
    cache._retired_ring_models['retired'] = model
    cache._retired_ring_metadata = {'retired': {'ring': ring}}
    inventory = ResourceReporter('retired-owner-test').sample(SimpleNamespace())['storage_inventory']
    assert inventory['complete']
    assert inventory['totals']['physical_bytes'] == 1024 + 64 + (1024 if standalone else 0)
    assert any('weight_ring' in row.get('roles', []) for row in inventory['providers']['models']['storages'])


def test_actual_simple_gpu_cache_is_observed_and_deduplicated(isolated):
    import numpy as np
    from djinn.server.gpu_cache import SimpleGPUCache
    cache = SimpleGPUCache(device=torch.device('cpu'))
    isolated.legacy._global_cache = cache
    backing = torch.arange(8.0)
    cache.get_weights_by_identifier({'tensor': backing})
    # NumPy zero-copy on CPU gives the legacy API a distinct TensorImpl but
    # deliberately use the same published tensor via legacy helper for exact
    # StorageImpl deduplication within the identifier table.
    cache.publish_weight('alias', backing.view(2, 4))
    cache.get_weights('legacy', {0: np.ones(4, dtype=np.float32)})
    report = model_inventory()
    assert report['complete']
    assert report['totals']['physical_bytes'] == 32 + 16
    assert report['totals']['physical_storages'] == 2
    cache.clear()
    assert model_inventory()['totals']['physical_bytes'] == 0


def test_simple_gpu_cache_mutation_contention_is_unknown(isolated, monkeypatch):
    import concurrent.futures
    from djinn.server.gpu_cache import SimpleGPUCache
    cache = SimpleGPUCache(device=torch.device('cpu'))
    isolated.legacy._global_cache = cache
    entered, finish = threading.Event(), threading.Event()
    original = torch.Tensor.to

    def blocked_copy(tensor, *args, **kwargs):
        entered.set()
        assert finish.wait(3)
        return original(tensor, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, 'to', blocked_copy)
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            loading = pool.submit(cache.get_weights_by_identifier, {'weight': torch.ones(8)})
            try:
                assert entered.wait(2)
                report = model_inventory()
                assert not report['complete'] and report['totals'] is None
            finally:
                finish.set()
            loading.result(timeout=3)
    assert model_inventory()['totals']['physical_bytes'] == 32


def test_simple_gpu_cache_nested_eviction_and_legacy_helpers_preserve_policy(isolated):
    import numpy as np
    from djinn.server.gpu_cache import SimpleGPUCache
    cache = SimpleGPUCache(max_models=1, device=torch.device('cpu'))
    cache.warmup('first', {0: np.ones(4, dtype=np.float32)})
    cache.warmup('second', {0: np.ones(8, dtype=np.float32)})
    assert not cache.has_model('first') and cache.has_model('second')
    assert cache.get_stats()['evictions'] == 1
    assert cache.get_model_memory_mb('second') == 32 / (1024 * 1024)
    before = cache.get_stats()
    value = torch.ones(4)
    cache.publish_weight('legacy-published', value)
    assert cache.peek_weight('legacy-published') is value
    assert cache.get_stats() == before  # Existing direct-publish counter policy.
    assert cache.evict_until_freed(1) == 32 / (1024 * 1024)
    cache.clear()
    assert cache.peek_weight('legacy-published') is None
