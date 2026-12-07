"""CPU controls for placement incarnations, staging leases and host ownership."""
import copy
import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

from djinn.backend.runtime import host_memory, host_weights
from djinn.backend.runtime.ring_buffer import WeightRingBuffer
from djinn.backend.runtime.weight_streamer import WeightStreamer
from djinn.server.model_cache_v23 import ModelCacheV23
from djinn.server import ring_buffer_model_cache as attachment


class Blocks(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Linear(16, 16, bias=False) for _ in range(4)])
        self.config = SimpleNamespace(_name_or_path='fixture/model', _commit_hash='a' * 40)
        self.eval()
    def forward(self, value):
        for layer in self.layers:
            value = layer(value)
        return value


@pytest.fixture
def rig(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setenv('GENIE_VMU_RING_THRESHOLD', '0')
    monkeypatch.delenv('DJINN_RETAIN_IMMUTABLE_HOST_SOURCES', raising=False)
    monkeypatch.setattr('djinn.server.resilient_model_handler._device_and_text_budget_gb', lambda idx: (1, 1))
    budget = host_memory.HostMemoryBudget()
    monkeypatch.setattr(host_memory, '_budget', budget)
    monkeypatch.setattr(host_weights, '_sources', __import__('weakref').WeakValueDictionary())
    monkeypatch.setattr(host_weights, '_poisoned_contents', set())
    ring = WeightRingBuffer(3072, 'cpu', streaming_slots=2, slot_sizing='exact', host_backing='bounded')
    streamer = WeightStreamer(ring, torch.device('cpu'))
    monkeypatch.setitem(attachment._SHARED_RING, 0, (ring, streamer))
    cache = ModelCacheV23(vmu=SimpleNamespace(device=torch.device('cpu')))
    return cache, ring, streamer, budget


def transition(cache, action, fingerprint='a'):
    with cache.ring_turnover_scope(fingerprint, assert_quiescent=lambda: None) as permit:
        return getattr(cache, action + '_ring_model')(fingerprint, permit=permit)


def register(cache, model=None, fingerprint='a'):
    model = model or Blocks()
    assert cache.register_model(fingerprint, model, 'fixture/model',
                                registration_identity={'checkpoint': 'a' * 40})
    return model


def test_placement_changes_on_reactivation_but_content_and_image_identity_do_not(rig):
    cache, ring, _, _ = rig
    model = Blocks(); retry = copy.deepcopy(model)
    register(cache, model)
    first = cache.get_placement_identity('a')
    assert first['incarnation'] == 1 and first['worker_id'] == cache.worker_id
    assert first == model._djinn_ring_streaming.placement_identity == ring.registrations['a'].placement_identity
    register(cache, retry)
    assert cache.get_placement_identity('a') == first
    with cache.ring_turnover_scope('a', assert_quiescent=lambda: None) as permit:
        receipt = cache.retire_ring_model('a', permit=permit)
        assert receipt['placement_identity'] == first
        with pytest.raises(RuntimeError, match='placement incarnation or state changed'):
            permit.validate('a', model)
    assert cache.get_placement_identity('a') is None
    receipt = transition(cache, 'reactivate')
    second = cache.get_placement_identity('a')
    assert second['incarnation'] > first['incarnation']
    assert second['worker_id'] == first['worker_id']
    assert second['content_digest'] == first['content_digest']
    assert receipt['previous_placement_identity'] == first and receipt['placement_identity'] == second
    with pytest.raises(RuntimeError, match='MODEL_PLACEMENT_STALE'):
        with cache.placement_lease('a', expected=first):
            pytest.fail('stale placement admitted')


def test_live_placement_lease_blocks_retirement_and_exact_model_is_required(rig):
    cache, _, _, _ = rig
    model = register(cache)
    with pytest.raises(RuntimeError, match='MODEL_PLACEMENT_STALE'):
        with cache.placement_lease('a', expected_model=Blocks()):
            pytest.fail('different model object admitted')
    with cache.placement_lease('a', expected_model=model) as lease:
        assert lease.validate() == cache.get_placement_identity('a')
        with pytest.raises(RuntimeError, match='placement lease remains active'):
            transition(cache, 'retire')
    with pytest.raises(RuntimeError, match='MODEL_PLACEMENT_STALE'):
        lease.validate()
    assert transition(cache, 'retire')['retired']


def test_text_placement_borrow_blocks_unregister_and_clear(monkeypatch):
    from djinn.backend.runtime.unified_vmu import TextSegment
    import weakref
    from djinn.server import graph_replay
    class VMU:
        device = torch.device('cpu')
        def __init__(self):
            self.text_segment = TextSegment(1 << 16, self.device)
        def load_model_to_text(self, key, state):
            return self.text_segment.load_model_weights(key, state)
        def unload_model_from_text(self, key):
            return self.text_segment.unload_model(key)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setenv('GENIE_VMU_RING_THRESHOLD', '.8')
    cache = ModelCacheV23(VMU())
    other = ModelCacheV23(VMU())
    assert cache.worker_id != other.worker_id
    model = torch.nn.Linear(2, 2)
    assert cache.register_model('local', model)
    key = (torch.device('cpu'), (1, 4), torch.long, (('layer', 0, (0,)),))
    with cache.placement_lease('local') as placement:
        _, entry = graph_replay._placement_entry(placement.record, key, True)
        prior = weakref.ref(entry)
        entry.graph = object()
        assert graph_replay.captured(graph_replay._placement_entry(placement.record, key, False))
        del entry
        for operation in (lambda: cache.unregister_model('local'), cache.clear):
            with pytest.raises(RuntimeError, match='MODEL_PLACEMENT_BUSY'):
                operation()
    assert cache.unregister_model('local')
    assert cache.get_placement_identity('local') is None
    assert prior() is None
    assert cache.register_model('local', model)
    with cache.placement_lease('local') as replacement:
        assert graph_replay._placement_entry(replacement.record, key, False) is None
        assert not graph_replay.captured(graph_replay._placement_entry(replacement.record, key, True))
    cache.clear()


def test_altered_observation_token_is_not_current_readiness(rig):
    cache, ring, _, _ = rig
    register(cache)
    token = cache.get_placement_identity('a')
    token['incarnation'] += 10
    assert cache.get_placement_identity('a')['incarnation'] == 1
    ring.registrations['a'].placement_identity = token
    assert cache.get_model('a') is None
    with pytest.raises(RuntimeError, match='MODEL_PLACEMENT_STALE'):
        with cache.placement_lease('a'):
            pytest.fail('changed placement metadata admitted')


def test_poison_invalidates_placement_and_staging_leases(rig):
    cache, ring, streamer, _ = rig
    register(cache)
    with cache.placement_lease('a') as placement, streamer.staging_lease('a') as staging:
        ring.poison_registration('a', 'injected')
        with pytest.raises(RuntimeError, match='MODEL_PLACEMENT_STALE'):
            placement.validate()
        with pytest.raises(RuntimeError, match='RING_STAGING_LEASE_STALE'):
            staging.validate()
        assert cache.get_placement_identity('a') is None and cache.get_model('a') is None


def test_live_staging_lease_blocks_retirement_and_replacement(rig):
    cache, _, streamer, _ = rig
    register(cache)
    with streamer.staging_lease('a') as lease:
        with pytest.raises(RuntimeError, match='staging lease remains active'):
            transition(cache, 'retire')
        with pytest.raises(RuntimeError, match='RING_STAGING_TOO_SMALL'):
            streamer.reserve_staging(2048)
    with pytest.raises(RuntimeError, match='RING_STAGING_LEASE_STALE'):
        lease.validate()
    assert transition(cache, 'retire')['retired']


def test_closed_leases_do_not_keep_retired_registration_backing_alive(rig):
    cache, ring, streamer, _ = rig
    register(cache)
    registration = weakref.ref(ring.registrations['a'])
    with cache.placement_lease('a') as placement, streamer.staging_lease('a') as staging:
        placement.validate()
        staging.validate()
    transition(cache, 'retire')
    gc.collect()
    assert registration() is None
    with pytest.raises(RuntimeError, match='MODEL_PLACEMENT_STALE'):
        placement.validate()
    with pytest.raises(RuntimeError, match='RING_STAGING_LEASE_STALE'):
        staging.validate()


def test_completed_replacement_preserves_old_pool_on_dma_or_budget_refusal(rig, monkeypatch):
    cache, _, streamer, budget = rig
    register(cache)
    transition(cache, 'retire')
    old = streamer._staging_pool
    generation = streamer._staging_generation
    complete = False
    monkeypatch.setattr(streamer, '_staging_events', [SimpleNamespace(query=lambda: complete)])
    with pytest.raises(RuntimeError, match='RING_STAGING_TOO_SMALL'):
        streamer.reserve_staging(2048)
    assert streamer._staging_pool is old
    complete = True
    before = budget.snapshot()['reserved_bytes']
    budget.limit_bytes = before + 4095
    with pytest.raises(host_memory.HostMemoryRejected):
        streamer.reserve_staging(2048)
    assert streamer._staging_pool is old and streamer._staging_generation == generation
    assert budget.snapshot()['reserved_bytes'] == before
    budget.limit_bytes = before + 4096
    assert streamer.reserve_staging(2048) == 4096
    assert streamer._staging_pool is not old and streamer._staging_generation == generation + 1
    assert budget.snapshot()['reserved_bytes'] == before + 4096 - sum(t.numel() for t in old)


def test_retirement_copy_budget_refuses_before_mutation_and_releases_after_reactivation(rig):
    cache, _, _, budget = rig
    model = register(cache)
    before = budget.snapshot()['reserved_bytes']
    budget.limit_bytes = before
    with pytest.raises(host_memory.HostMemoryRejected):
        transition(cache, 'retire')
    assert cache.get_model('a') is model and not model._djinn_ring_streaming._retirement_mutation_started
    budget.limit_bytes = None
    assert transition(cache, 'retire')['retired']
    assert model._djinn_retirement_host_lease is not None
    assert transition(cache, 'reactivate')['reactivated']
    assert model._djinn_retirement_host_lease is None


def test_immutable_source_is_canonical_across_fractional_registrations(rig, monkeypatch):
    cache, ring, _, budget = rig
    monkeypatch.setenv('DJINN_RETAIN_IMMUTABLE_HOST_SOURCES', '1')
    monkeypatch.setenv('DJINN_ENABLE_RING_TURNOVER', '1')
    monkeypatch.setenv('DJINN_RING_TURNOVER_ALLOWED_MODELS', 'fixture/model')
    model = Blocks(); second = copy.deepcopy(model); expected = copy.deepcopy(model)
    register(cache, model)
    source = model._djinn_immutable_host_source
    for block in ring.registrations['a'].blocks:
        for name, value in block.host_sources.items():
            assert value.untyped_storage()._cdata == source.tensors[name].untyped_storage()._cdata
    receipt = transition(cache, 'retire')
    assert receipt['immutable_resident_source_bytes'] > 0
    assert receipt['new_host_copy_reservation_bytes'] == 0
    assert receipt['resident_d2h_avoided_bytes'] == 0  # CPU probe is not CUDA copy evidence.
    register(cache, second, 'b')
    assert second._djinn_immutable_host_source is source
    params = dict(second.named_parameters(remove_duplicate=False))
    for name, allocation in ring.registrations['b'].layer_allocations.items():
        if not allocation.is_resident:
            assert params[name].data_ptr() == source.tensors[name].data_ptr()
    with torch.no_grad():
        assert torch.equal(second(torch.ones(1, 16)), expected(torch.ones(1, 16)))
    assert budget.snapshot()['categories']['immutable_weights']['owned_storage_bytes'] == 4096


def test_raw_immutable_source_mutation_refuses_retirement_before_detachment(rig, monkeypatch):
    cache, ring, _, _ = rig
    monkeypatch.setenv('DJINN_RETAIN_IMMUTABLE_HOST_SOURCES', '1')
    monkeypatch.setenv('DJINN_ENABLE_RING_TURNOVER', '1')
    monkeypatch.setenv('DJINN_RING_TURNOVER_ALLOWED_MODELS', 'fixture/model')
    model = register(cache)
    source = model._djinn_immutable_host_source
    source.tensors['layers.0.weight'].data.add_(1)
    with pytest.raises(RuntimeError, match='IMMUTABLE_HOST_WEIGHTS_CHANGED'):
        transition(cache, 'retire')
    assert 'a' in ring.registrations
    assert not model._djinn_ring_streaming._retirement_mutation_started
    assert cache.get_model('a') is None
    with pytest.raises(RuntimeError, match='IMMUTABLE_HOST_WEIGHTS_POISONED'):
        model(torch.ones(1, 16))


def test_direct_attachment_retains_canonical_source_and_poison_authority(rig):
    from djinn.server.model_cache_v23 import digest_state_dict, DIGEST_MODE_FULL
    _, ring, _, _ = rig
    model = Blocks()
    offered = copy.deepcopy(model).state_dict()
    digest = digest_state_dict(offered, DIGEST_MODE_FULL)
    source = host_weights.get_immutable_host_source(digest, offered)
    assert not hasattr(model, '_djinn_immutable_host_source')
    attachment.attach_ring_streaming(
        model=model, fingerprint='direct', device='cpu', capacity_bytes=ring.capacity_bytes,
        content_digest=digest, host_source=source)
    assert model._djinn_immutable_host_source is source
    assert ring.registrations['direct'].immutable_host_source is source
    params = dict(model.named_parameters(remove_duplicate=False))
    for name, allocation in ring.registrations['direct'].layer_allocations.items():
        if not allocation.is_resident:
            assert params[name].data_ptr() == source.tensors[name].data_ptr()
    source.poison('direct attachment control')
    with pytest.raises(RuntimeError, match='IMMUTABLE_HOST_WEIGHTS_POISONED'):
        model(torch.ones(1, 16))
