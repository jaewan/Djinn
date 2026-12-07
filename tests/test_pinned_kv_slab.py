"""Pre-pinned KV host slab: layout, storage-tracked lifetime, completion gating,
and HostSwapPool integration (CPU tensors with CUDA doubles; pin=False)."""
import gc
import threading
import time
from types import SimpleNamespace

import pytest
import torch

from djinn.server import pinned_kv_slab as slabs


class FakeEvent:
    done = True

    def __init__(self):
        self.recorded = False

    def record(self, *_):
        self.recorded = True

    def query(self):
        return FakeEvent.done


@pytest.fixture(autouse=True)
def fake_cuda(monkeypatch):
    FakeEvent.done = True
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'Event', FakeEvent)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda *a: SimpleNamespace(wait_event=lambda *_: None))


def slab(capacity=1 << 20):
    return slabs.PinnedKVSlab(capacity, pin=False)


def test_layout_aligns_each_tensor_and_matches_strided_extent():
    a = torch.empty(3, 5)                      # 60 bytes
    b = torch.empty(4, 4).t()                  # strided, same extent
    offsets, total = slabs.region_layout([a, b])
    assert offsets == [0, 64] and total == 64 + 64
    assert slabs.storage_span_bytes(torch.empty(0)) == 0


def test_regions_are_views_of_the_slab_with_their_own_storage():
    s = slab()
    source = torch.arange(24.).reshape(2, 3, 4).transpose(1, 2)
    region = s.allocate(slabs.region_layout([source])[1])
    t = region.tensor_like(source, 0)
    assert t.shape == source.shape and t.stride() == source.stride()
    assert s.base_ptr <= t.data_ptr() < s.base_ptr + s.capacity
    assert t.untyped_storage()._cdata != s._base.untyped_storage()._cdata
    t.copy_(source)
    assert torch.equal(t, source)


def test_region_returns_only_after_last_view_dies_and_coalesces():
    s = slab(4 * slabs.ALIGNMENT)
    first = s.allocate(2 * slabs.ALIGNMENT)
    second = s.allocate(2 * slabs.ALIGNMENT)
    assert s.allocate(1) is None                       # full
    view = first.tensor_like(torch.empty(8), 0)[2:4]   # a derived view outlives everything else
    del first; gc.collect()
    assert s.allocate(1) is None                       # still referenced by `view`
    del view; gc.collect()
    assert s.allocate(2 * slabs.ALIGNMENT) is not None  # reclaimed (and dropped again)
    del second; gc.collect()
    whole = s.allocate(4 * slabs.ALIGNMENT)             # neighbours coalesced
    assert whole is not None and whole.offset == 0
    snap = s.snapshot()
    assert snap['allocation_failures'] == 2 and snap['in_use_bytes'] == 4 * slabs.ALIGNMENT


def test_incomplete_device_work_delays_reuse():
    s = slab(2 * slabs.ALIGNMENT)
    region = s.allocate(2 * slabs.ALIGNMENT)
    FakeEvent.done = False
    del region; gc.collect()
    assert s.allocate(1) is None and s.snapshot()['waiting_regions'] == 1
    FakeEvent.done = True
    assert s.allocate(2 * slabs.ALIGNMENT) is not None


def test_unrecordable_completion_leaks_instead_of_reusing(monkeypatch):
    s = slab(2 * slabs.ALIGNMENT)
    region = s.allocate(2 * slabs.ALIGNMENT)

    def broken():
        raise RuntimeError('no device')

    monkeypatch.setattr(torch.cuda, 'Event', broken)
    del region; gc.collect()
    monkeypatch.setattr(torch.cuda, 'Event', FakeEvent)
    assert s.allocate(1) is None
    snap = s.snapshot()
    assert snap['leaked_regions'] == 1 and snap['leaked_bytes'] == 2 * slabs.ALIGNMENT


def test_finalizer_does_not_take_the_slab_lock():
    """A region can die anywhere, including while the slab lock is held."""
    s = slab(2 * slabs.ALIGNMENT)
    region = s.allocate(2 * slabs.ALIGNMENT)
    with s._lock:              # non-reentrant: a locking finalizer would deadlock here
        del region
        gc.collect()
    assert s.allocate(2 * slabs.ALIGNMENT) is not None


# -- HostSwapPool integration -------------------------------------------------

def _kv(value=1.0, n=2):
    return tuple((torch.full((1, 2, 4, 8), value + i), torch.full((1, 2, 4, 8), -value - i))
                 for i in range(n))


@pytest.fixture
def pool(monkeypatch):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    from djinn.server import completion_safe_launch as completion
    from djinn.server import host_swap_pool_v2 as pools

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)  # no real streams/slab
    budget = HostMemoryBudget(1 << 22)
    p = pools.HostSwapPool(pool_size_gb=1 / 1024, host_budget=budget)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(pools, '_require_cuda_source', lambda *a: None)
    monkeypatch.setattr(pools, '_require_restore_device', lambda *a: None)
    noop = lambda: None
    monkeypatch.setattr(pools, 'get_metrics', lambda: SimpleNamespace(
        record_swap_success=noop, record_swap_failure=noop,
        record_restore_success=noop, record_restore_failure=noop))
    monkeypatch.setattr(completion, '_completion_fault', None)
    monkeypatch.setattr(completion, '_quarantine', [])
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *_: None)
    monkeypatch.setattr(pools, '_allocate_cuda_kv_tensor', lambda data, device: torch.empty_like(data))
    s = slabs.PinnedKVSlab(64 * 1024, pin=False)
    p._slab, p._slab_lease = s, budget.retain('kv-host-slab', 'kv_host_slab', [s._base])
    return SimpleNamespace(pool=p, slab=s, budget=budget, pools=pools)


def test_park_uses_one_slab_region_charged_once_and_restores_exactly(pool):
    p, s, budget = pool.pool, pool.slab, pool.budget
    source = _kv()
    charged = budget._total()
    assert charged == s.capacity                        # the slab, once
    assert p.allocate_and_swap('a', source, 0) == 4 * 256
    host = p.swapped_sessions['a'].cpu_data
    tensors = [t for layer in host for t in layer]
    assert all(s.base_ptr <= t.data_ptr() < s.base_ptr + s.capacity for t in tensors)
    # One storage per tensor: the image passes the pool's own layout checks,
    # which managed restore applies to the host source before commit.
    assert len({t.untyped_storage()._cdata for t in tensors}) == len(tensors)
    assert all(t.storage_offset() == 0 for t in tensors)
    pool.pools._require_independent_kv_storage(host)
    assert pool.pools._kv_layout_signature(host) == pool.pools._kv_layout_signature(source)
    assert budget._total() == charged                   # the park lease adds no bytes
    assert p.stats['prepinned_parks'] == 1 and p.stats['prepin_fallbacks'] == 0
    restored = p.restore_and_copy('a', 0)
    for (k, v), (k0, v0) in zip(restored, source):
        assert torch.equal(k, k0) and torch.equal(v, v0)
    del host, tensors, restored
    gc.collect()
    assert s.snapshot()['in_use_bytes'] == 0           # mapping gone -> region reclaimed
    slab_stats = p.get_stats()['slab']
    assert slab_stats['allocations'] == 1 and slab_stats['released'] == 1
    assert budget._total() == charged


def test_slab_exhaustion_falls_back_to_ordinary_allocation(pool, monkeypatch):
    p, s = pool.pool, pool.slab
    monkeypatch.setattr(pool.pools, '_allocate_host_kv_tensor',
                        lambda data: torch.empty_strided(data.shape, data.stride(), dtype=data.dtype))
    big = s.allocate(s.capacity)                        # occupy the whole slab
    assert p.allocate_and_swap('b', _kv(), 0) == 4 * 256
    assert p.stats['prepin_fallbacks'] == 1 and p.stats['prepinned_parks'] == 0
    host = p.swapped_sessions['b'].cpu_data
    assert not (s.base_ptr <= host[0][0].data_ptr() < s.base_ptr + s.capacity)
    assert pool.budget._total() == s.capacity + 4 * 256  # ordinary park charged normally
    del big


def test_failed_copy_returns_the_region(pool, monkeypatch):
    p, s = pool.pool, pool.slab
    original = slabs.SlabRegion.tensor_like
    calls = []

    def failing(self, source, offset, **kwargs):
        calls.append(offset)
        if len(calls) == 3:
            raise RuntimeError('copy issue failed')
        return original(self, source, offset, **kwargs)

    monkeypatch.setattr(slabs.SlabRegion, 'tensor_like', failing)
    # pytest's log capture would retain the logged exc_info, whose traceback
    # references the failing frame and so the region (reuse is delayed, never
    # unsafe). Keep this test about the pool's own references.
    monkeypatch.setattr(pool.pools, 'logger', SimpleNamespace(
        error=lambda *a, **k: None, info=lambda *a, **k: None,
        warning=lambda *a, **k: None, debug=lambda *a, **k: None))
    refusal = {}
    assert p.allocate_and_swap('c', _kv(), 0, refusal=refusal) == 0
    assert refusal['reason'] == 'copy_failed' and 'c' not in p.swapped_sessions
    gc.collect()
    assert s.snapshot()['in_use_bytes'] == 0
    assert pool.budget._total() == s.capacity


def _new_pool(monkeypatch, budget_bytes, env):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    from djinn.server import host_swap_pool_v2 as pools
    for name in ('DJINN_KV_HOST_PREPIN_GB', 'DJINN_DEPLOYMENT_PROFILE'):
        monkeypatch.delenv(name, raising=False)
    if env is None:
        monkeypatch.delenv('DJINN_KV_HOST_PREPIN', raising=False)
    else:
        monkeypatch.setenv('DJINN_KV_HOST_PREPIN', env)
    monkeypatch.setattr(torch.cuda, 'Stream', lambda *a, **k: None)
    real = slabs.PinnedKVSlab
    monkeypatch.setattr(slabs, 'PinnedKVSlab', lambda cap, **kw: real(cap, streams=kw.get('streams', ()), pin=False))
    return pools.HostSwapPool(pool_size_gb=64 / 1024**2, host_budget=HostMemoryBudget(budget_bytes))


def test_slab_is_off_outside_model_v1_unless_requested(monkeypatch):
    assert _new_pool(monkeypatch, 1 << 22, None)._slab is None
    assert _new_pool(monkeypatch, 1 << 22, '0')._slab is None
    enabled = _new_pool(monkeypatch, 1 << 22, '1')
    assert enabled._slab is not None and enabled._slab.capacity == 64 * 1024**2 // 1024
    assert enabled._host_budget._total() == enabled._slab.capacity


def test_slab_over_host_budget_is_reported_not_silent(monkeypatch):
    pool = _new_pool(monkeypatch, 1024, '1')
    assert pool._slab is None and 'HOST_PAYLOAD_LIMIT' in pool.slab_error
    assert pool._host_budget._total() == 0


def test_prepin_request_resolution():
    from djinn.server.host_swap_pool_v2 import prepin_request
    gib, pool = 1024**3, 32 * 1024**3
    assert prepin_request(pool, {}) == (0, False)
    assert prepin_request(pool, {'DJINN_DEPLOYMENT_PROFILE': 'compatibility'}) == (0, False)
    # Serving default: bounded, implicit (degrade-and-report, never refuse start).
    assert prepin_request(pool, {'DJINN_DEPLOYMENT_PROFILE': 'model-v1'}) == (gib, False)
    assert prepin_request(gib // 2, {'DJINN_DEPLOYMENT_PROFILE': 'model-v1'}) == (gib // 2, False)
    # Explicit requests.
    assert prepin_request(pool, {'DJINN_DEPLOYMENT_PROFILE': 'model-v1',
                                 'DJINN_KV_HOST_PREPIN': '0'}) == (0, False)
    assert prepin_request(pool, {'DJINN_KV_HOST_PREPIN': '1'}) == (pool, True)
    assert prepin_request(pool, {'DJINN_KV_HOST_PREPIN_GB': '2'}) == (2 * gib, True)
    assert prepin_request(gib, {'DJINN_KV_HOST_PREPIN_GB': '2'}) == (gib, True)
    assert prepin_request(pool, {'DJINN_KV_HOST_PREPIN_GB': '0'}) == (0, False)
    for bad in ({'DJINN_KV_HOST_PREPIN': 'yes'}, {'DJINN_KV_HOST_PREPIN_GB': '-1'},
                {'DJINN_KV_HOST_PREPIN_GB': 'nan'}):
        with pytest.raises(ValueError):
            prepin_request(pool, bad)


def test_model_v1_default_pins_a_bounded_slab(monkeypatch):
    pool = _new_pool(monkeypatch, 1 << 22, None)
    assert pool._slab is None
    monkeypatch.setenv('DJINN_DEPLOYMENT_PROFILE', 'model-v1')
    from djinn.server import host_swap_pool_v2 as pools
    monkeypatch.setattr(pools, 'DEFAULT_MODEL_V1_PREPIN_GB', 16 / 1024**2)  # 16 KiB for the test
    sized = pools.HostSwapPool(pool_size_gb=64 / 1024**2, host_budget=pool._host_budget.__class__(1 << 22))
    assert sized._slab is not None and sized._slab.capacity == 16 * 1024
    assert sized.slab_explicit is False


def test_store_empty_transition_matches_the_real_movers():
    from djinn.server.persistent_state_store import PersistentStateStore
    store = PersistentStateStore(device="cpu")
    history = []
    store._record = lambda op, sid, **kw: history.append((op, sid))
    for op, mover in (('park_session', store.park_session), ('restore_session', store.restore_session)):
        expected = mover('nobody')
        assert store.empty_transition('nobody', op) == expected
    assert history == [('park_session', 'nobody')] * 2 + [('restore_session', 'nobody')] * 2
    store.persist(state_id='x', session_id='someone', tensor=torch.ones(4))
    assert store.has_session_entries('someone') and store.empty_transition('someone', 'park_session') is None
    with pytest.raises(ValueError):
        store.empty_transition('nobody', 'release')
    assert store.settled_park('someone') is None
    assert store.park_session('someone')['moved_states'] == 1
    assert store.settled_park('someone') == store.park_session('someone')
    store.persist(state_id='y', session_id='someone', tensor=torch.zeros(4))
    assert store.settled_park('someone') is None


def test_unowned_prefix_view_is_refused_without_allocating_or_changing_source(pool):
    """The transfer format cannot reconstruct an unqualified prefix layout."""
    from djinn.server import kv_append
    buffers = [torch.full((1, 2, 6, 8), float(i)) for i in range(4)]
    source = ((buffers[0][:, :, :4], buffers[1][:, :, :4]),
              (buffers[2][:, :, :4], buffers[3][:, :, :4]))
    assert all(kv_append.is_prefix_view(t) and not kv_append.is_owned(t)
               for layer in source for t in layer)
    snapshots = [b.clone() for b in buffers]
    p, s = pool.pool, pool.slab
    refusal = {}
    assert p.allocate_and_swap('pv', source, 0, refusal=refusal) == 0
    assert refusal['reason'] == 'unsupported_layout'
    assert 'pv' not in p.swapped_sessions and s.snapshot()['in_use_bytes'] == 0
    assert all(torch.equal(b, before) for b, before in zip(buffers, snapshots))


def test_owned_prefix_view_parks_dense_and_restores_with_capacity(pool, monkeypatch):
    from djinn.server import kv_append
    monkeypatch.setenv(kv_append.ENV, "4")
    monkeypatch.setattr(pool.pools, '_allocate_cuda_prefix_kv_tensor',
                        lambda data, device: kv_append.allocate_prefix(
                            tuple(data.shape), data.dtype, 'cpu'))
    p, s = pool.pool, pool.slab
    source = tuple((kv_append._append(None, torch.full((1, 2, 4, 8), 1.0 + i)),
                    kv_append._append(None, torch.full((1, 2, 4, 8), -1.0 - i))) for i in range(2))
    assert all(kv_append.is_owned(t) and kv_append.is_prefix_view(t)
               for layer in source for t in layer)
    assert p.allocate_and_swap('pv', source, 0) == 4 * 256
    mapping = p.swapped_sessions['pv']
    assert mapping.prefix_layout
    host = [t for layer in mapping.cpu_data for t in layer]
    assert all(t.is_contiguous() and t.untyped_storage().nbytes() == 256 for t in host)
    assert s.snapshot()['in_use_bytes'] >= 4 * 256
    restored = p.restore_and_copy('pv', 0)
    for (k, v), (k0, v0) in zip(restored, source):
        assert torch.equal(k, k0) and torch.equal(v, v0)
        assert kv_append.writable_in_place(k) and kv_append.prefix_capacity(k) == 8


def test_strict_slab_exhaustion_refuses_without_fallback(pool, monkeypatch):
    """The opt-in pool limit must not become an unbounded second pin path."""
    monkeypatch.setenv('DJINN_KV_HOST_PREPIN_STRICT', '1')
    monkeypatch.setattr(pool.pools, '_allocate_host_kv_tensor',
                        lambda *_: pytest.fail('strict slab fell back to pinning'))
    occupied = pool.slab.allocate(pool.slab.capacity)
    before = pool.budget._total()
    refusal = {}
    assert pool.pool.allocate_and_swap('strict', _kv(), 0, refusal=refusal) == 0
    assert refusal['reason'] == 'slab_exhausted'
    assert 'strict' not in pool.pool.swapped_sessions and pool.budget._total() == before
    del occupied


def test_strict_slab_refuses_if_slab_is_unavailable(pool, monkeypatch):
    monkeypatch.setenv('DJINN_KV_HOST_PREPIN_STRICT', '1')
    monkeypatch.setattr(pool.pools, '_allocate_host_kv_tensor',
                        lambda *_: pytest.fail('missing strict slab fell back to pinning'))
    pool.pool._slab = None
    refusal = {}
    assert pool.pool.allocate_and_swap('strict', _kv(), 0, refusal=refusal) == 0
    assert refusal['reason'] == 'slab_unavailable'
    assert 'strict' not in pool.pool.swapped_sessions
