"""A published streamed module must use the host storages its ring owns."""
import copy
import gc
from types import SimpleNamespace

import pytest
import torch

from djinn.backend.runtime import host_memory
from djinn.backend.runtime.ring_buffer import WeightRingBuffer
from djinn.backend.runtime.weight_hooks import RingBufferHookManager
from djinn.backend.runtime.weight_streamer import WeightStreamer


class Blocks(torch.nn.Module):
    def __init__(self, *, noncontiguous=False):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Linear(16, 16, bias=False) for _ in range(4)])
        for layer in self.layers:
            data = (torch.arange(256, dtype=torch.float32).reshape(16, 16) % 5) / 4
            layer.weight.data = data.t() if noncontiguous else data

    def forward(self, value):
        for layer in self.layers:
            value = layer(value)
        return value


@pytest.fixture(autouse=True)
def cpu_budget(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(host_memory, '_budget', host_memory.HostMemoryBudget())


def setup(model, policy):
    ring = WeightRingBuffer(3072, 'cpu', streaming_slots=2, slot_sizing='exact', host_backing=policy)
    registration = ring.register_model('m', model.state_dict())
    streamer = WeightStreamer(ring, torch.device('cpu'))
    manager = RingBufferHookManager(model, ring, 'm', streamer)
    return ring, registration, manager


def host_view(block, name, allocation):
    if name in block.host_sources:
        return block.host_sources[name].view(allocation.dtype).view(allocation.shape)
    start, end = block.param_offsets[name]
    return block.host_buffer[start:end].view(allocation.dtype).view(allocation.shape)


@pytest.mark.parametrize('policy', ['pinned', 'bounded'])
@pytest.mark.parametrize('noncontiguous', [False, True])
def test_streamed_tensors_use_canonical_host_storage_before_first_forward(policy, noncontiguous):
    model = Blocks(noncontiguous=noncontiguous).eval()
    expected = copy.deepcopy(model)(torch.ones(1, 16))
    original = {name: value.data_ptr() for name, value in model.named_parameters()}
    ring, registration, manager = setup(model, policy)
    manager.install_hooks()
    parameters = dict(model.named_parameters())
    checked = 0
    for block in registration.blocks:
        if block.is_resident:
            continue
        for name in block.param_names:
            source = host_view(block, name, registration.layer_allocations[name])
            assert parameters[name].data_ptr() == source.data_ptr()
            assert parameters[name].untyped_storage()._cdata == source.untyped_storage()._cdata
            assert parameters[name].is_contiguous()
            if policy == 'pinned' or noncontiguous:
                assert parameters[name].data_ptr() != original[name]
            checked += 1
    assert checked > 0
    with torch.no_grad():
        assert torch.equal(model(torch.ones(1, 16)), expected)


@pytest.mark.parametrize('policy', ['pinned', 'bounded'])
def test_streamed_alias_does_not_replace_a_resident_tied_object(policy):
    model = Blocks().eval()
    model.layers[-1].weight = model.layers[0].weight
    expected = copy.deepcopy(model)(torch.ones(1, 16))
    ring, registration, manager = setup(model, policy)
    first, last = [registration.layer_allocations[name] for name in ('layers.0.weight', 'layers.3.weight')]
    assert first.is_resident and not last.is_resident
    manager.install_hooks()
    assert model.layers[-1].weight is model.layers[0].weight
    assert model.layers[0].weight.data_ptr() == ring.buffer.data_ptr() + first.offset
    with torch.no_grad():
        for _ in range(2):
            assert torch.equal(model(torch.ones(1, 16)), expected)


@pytest.mark.parametrize('policy', ['pinned', 'bounded'])
def test_only_streamed_ties_keep_object_identity_and_correct_passes(policy):
    model = Blocks().eval()
    model.layers[-1].weight = model.layers[1].weight
    expected = copy.deepcopy(model)(torch.ones(1, 16))
    ring, registration, manager = setup(model, policy)
    assert all(not registration.layer_allocations[name].is_resident
               for name in ('layers.1.weight', 'layers.3.weight'))
    manager.install_hooks()
    assert model.layers[1].weight is model.layers[-1].weight
    owned_storages = {host_view(block, name, registration.layer_allocations[name]).untyped_storage()._cdata
                      for block in registration.blocks if not block.is_resident for name in block.param_names}
    assert model.layers[1].weight.untyped_storage()._cdata in owned_storages
    with torch.no_grad():
        for _ in range(2):
            assert torch.equal(model(torch.ones(1, 16)), expected)


@pytest.mark.parametrize('policy', ['pinned', 'bounded'])
def test_invalid_host_span_refuses_before_any_parameter_binding(policy):
    model = Blocks().eval()
    original = {name: value.data_ptr() for name, value in model.named_parameters()}
    ring, registration, manager = setup(model, policy)
    block = next(block for block in registration.blocks if not block.is_resident)
    name = block.param_names[0]
    if policy == 'bounded':
        block.host_sources[name] = block.host_sources[name][:-1]
    else:
        start, end = block.param_offsets[name]
        block.param_offsets[name] = (start, end - 1)
    with pytest.raises(RuntimeError, match='RING_HOST_BINDING_INVALID'):
        manager.install_hooks()
    assert not manager.mutation_started
    assert original == {name: value.data_ptr() for name, value in model.named_parameters()}


def test_reactivation_refresh_drops_obsolete_packed_sources_and_keeps_auxiliary_buffer(monkeypatch):
    from djinn.server.model_cache_v23 import ModelCacheV23
    from djinn.server.host_load_admission import finish_host_load
    from djinn.server import ring_buffer_model_cache as attachment
    monkeypatch.setenv('GENIE_VMU_RING_THRESHOLD', '0')
    monkeypatch.delenv('DJINN_RETAIN_IMMUTABLE_HOST_SOURCES', raising=False)
    monkeypatch.setattr('djinn.server.resilient_model_handler._device_and_text_budget_gb', lambda idx: (1, 1))
    budget = host_memory.get_host_memory_budget()
    ring = WeightRingBuffer(3072, 'cpu', streaming_slots=2, slot_sizing='exact', host_backing='pinned')
    streamer = WeightStreamer(ring, torch.device('cpu'))
    monkeypatch.setitem(attachment._SHARED_RING, 0, (ring, streamer))
    cache = ModelCacheV23(vmu=SimpleNamespace(device=torch.device('cpu')))
    model = Blocks().eval()
    model.register_buffer('auxiliary', torch.ones(12), persistent=False)
    model._djinn_host_load_lease = budget.retain('loader', 'loader',
        list(model.parameters()) + list(model.buffers()))
    assert cache.register_model('m', model, 'fixture/model')
    finish_host_load(model, published=True)
    old_sources = {block.host_buffer.untyped_storage()._cdata for block in
                   ring.registrations['m'].blocks if not block.is_resident}
    assert old_sources <= set(budget._storages)
    assert model.auxiliary.untyped_storage()._cdata in budget._storages
    first_lease = model._djinn_host_load_lease
    for operation in ('retire', 'reactivate'):
        with cache.ring_turnover_scope('m', assert_quiescent=lambda: None) as permit:
            getattr(cache, operation + '_ring_model')('m', permit=permit)
    gc.collect()
    assert model._djinn_host_load_lease is not first_lease
    assert old_sources.isdisjoint(budget._storages)
    assert model.auxiliary.untyped_storage()._cdata in budget._storages
    for block in ring.registrations['m'].blocks:
        if not block.is_resident:
            assert block.host_buffer.untyped_storage()._cdata in budget._storages
