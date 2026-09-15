"""Bounded synchronous ring turnover, exercised with real CPU bindings.

These tests establish runtime detachment and permit discrimination, not public
service quiescence or CUDA completion. The latter has a separately gated GPU
qualification. No GPU discovery, model download, or background work is needed.
"""
import copy
import gc
import threading
from types import SimpleNamespace

import pytest
import torch

from djinn.backend.runtime.ring_buffer import WeightRingBuffer
from djinn.backend.runtime.weight_hooks import RingBufferHookManager
from djinn.backend.runtime.weight_streamer import WeightStreamer, PrefetchJob
from djinn.server.model_cache_v23 import ModelCacheV23, _RingTurnoverPermit, digest_state_dict
from djinn.server import ring_buffer_model_cache as attachment


class TiedStack(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Linear(16, 16, bias=False)
        self.layers = torch.nn.ModuleList([torch.nn.Linear(16, 16) for _ in range(8)])
        self.head = torch.nn.Linear(16, 16, bias=False)
        self.head.weight = self.embed.weight
        self.register_buffer('auxiliary', torch.ones(16), persistent=False)

    def forward(self, value):
        value = self.embed(value) + self.auxiliary
        for layer in self.layers:
            value = torch.tanh(layer(value))
        return self.head(value)


def attach(cache, ring, streamer, model_id, model):
    state = model.state_dict()
    cache._digests[model_id] = digest_state_dict(state, 'full')
    reg = ring.register_model(model_id, state, content_digest=cache._digests[model_id])
    manager = RingBufferHookManager(model, ring, model_id, streamer=streamer,
                                    layer_names=reg.layer_names)
    manager.install_hooks()
    model._djinn_ring_streaming = manager
    with cache.lock:
        cache._publish_model_locked(model_id, model)
    return reg, manager


@pytest.fixture
def rig(monkeypatch):
    torch.manual_seed(921)
    model = TiedStack().eval()
    expected = copy.deepcopy(model).eval()
    ring = WeightRingBuffer(5440, 'cpu', streaming_slots=2, slot_sizing='exact')
    streamer = WeightStreamer(ring, torch.device('cpu'))
    cache = ModelCacheV23(vmu=SimpleNamespace(device=torch.device('cpu')))
    reg, manager = attach(cache, ring, streamer, 'a', model)
    monkeypatch.setitem(attachment._SHARED_RING, 0, (ring, streamer))
    return cache, ring, streamer, model, expected, reg, manager


def quiet():
    return None


def retire(cache, model_id='a', validator=quiet):
    with cache.ring_turnover_scope(model_id, assert_quiescent=validator) as permit:
        return cache.retire_ring_model(model_id, permit=permit)


def reactivate(cache, model_id='a'):
    with cache.ring_turnover_scope(model_id, assert_quiescent=quiet) as permit:
        return cache.reactivate_ring_model(model_id, permit=permit)


def test_fractional_a_b_a_exact_outputs_and_host_parameter_identity(rig):
    cache, ring, streamer, model, expected, reg, manager = rig
    value = torch.randn(3, 16)
    with torch.no_grad():
        assert torch.equal(model(value), expected(value))
    assert not reg.layer_allocations['head.weight'].is_resident
    receipt = retire(cache)
    assert receipt['host_detached'] and receipt['registrations_after'] == []
    assert receipt['host_retained_unique_storage_bytes'] > 0
    assert receipt['resident_d2h_bytes'] == 0  # CPU fixture, not claimed DMA.
    assert cache.get_model('a') is None
    assert model.head.weight is model.embed.weight
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, expected.state_dict()[name]), name
        assert tensor.untyped_storage()._cdata != ring.buffer.untyped_storage()._cdata
    with pytest.raises(RuntimeError, match='RING_MODEL_RETIRED'):
        model(value)
    with pytest.raises(RuntimeError, match='RING_MODEL_RETIRED'):
        model.layers[0](value)
    other = TiedStack().eval()
    other_expected = copy.deepcopy(other)
    attach(cache, ring, streamer, 'b', other)
    with torch.no_grad():
        assert torch.equal(other(value), other_expected(value))
    # B actually overwrote the ring; detached A remains its original checkpoint.
    assert all(torch.equal(t, expected.state_dict()[n]) for n, t in model.state_dict().items())
    retire(cache, 'b')
    result = reactivate(cache)
    assert result['host_checkpoint_reused'] and result['reactivated']
    assert cache.get_model('a') is model
    with torch.no_grad():
        for _ in range(3):
            assert torch.equal(model(value), expected(value))
    assert model.head.weight is model.embed.weight
    with pytest.raises(RuntimeError, match='RING_STATE_DICT_UNSUPPORTED'):
        model.state_dict()


def test_resident_retirement_preserves_disjoint_neighbor(monkeypatch):
    cache = ModelCacheV23(vmu=SimpleNamespace(device=torch.device('cpu')))
    ring = WeightRingBuffer(512, 'cpu')
    streamer = WeightStreamer(ring, torch.device('cpu'))
    monkeypatch.setitem(attachment._SHARED_RING, 0, (ring, streamer))
    a, b = torch.nn.Sequential(torch.nn.Linear(4, 4)).eval(), torch.nn.Sequential(torch.nn.Linear(4, 4)).eval()
    expected_a, expected_b = copy.deepcopy(a), copy.deepcopy(b)
    ar, _ = attach(cache, ring, streamer, 'a', a)
    br, _ = attach(cache, ring, streamer, 'b', b)
    bbytes = ring.buffer[br.buffer_start_offset:br.buffer_end_offset].clone()
    value = torch.randn(2, 4)
    receipt = retire(cache)
    assert receipt['registrations_after'] == ['b']
    assert torch.equal(ring.buffer[br.buffer_start_offset:br.buffer_end_offset], bbytes)
    with torch.no_grad():
        assert torch.equal(b(value), expected_b(value))
    reactivate(cache)
    with torch.no_grad():
        assert torch.equal(a(value), expected_a(value))
        assert torch.equal(b(value), expected_b(value))
    assert ring.registrations['a'].buffer_start_offset == ar.buffer_start_offset


def test_default_unregister_and_clear_still_refuse(rig):
    cache, ring, _, model, _, reg, _ = rig
    with pytest.raises(RuntimeError, match='RING_RETIREMENT_UNSUPPORTED'):
        cache.unregister_model('a')
    with pytest.raises(RuntimeError, match='RING_RETIREMENT_UNSUPPORTED'):
        cache.clear()
    assert cache.get_model('a') is model and ring.registrations['a'] is reg


@pytest.mark.parametrize('permit', [True, None, object()])
def test_boolean_or_foreign_object_cannot_authorize_retirement(rig, permit):
    cache, ring, _, model, _, reg, _ = rig
    with pytest.raises(RuntimeError, match='RING_RETIREMENT_PERMIT'):
        cache.retire_ring_model('a', permit=permit)
    assert ring.registrations['a'] is reg and cache.get_model('a') is model


def test_permit_cannot_be_constructed_outside_scope(rig):
    cache, _, _, model, *_ = rig
    with pytest.raises(RuntimeError, match='RING_RETIREMENT_PERMIT'):
        _RingTurnoverPermit(object(), cache, 'a', model, quiet)


def test_expired_nested_and_wrong_fingerprint_permits_refuse(rig):
    cache, ring, _, model, _, reg, _ = rig
    with cache.ring_turnover_scope('a', assert_quiescent=quiet) as permit:
        with pytest.raises(RuntimeError, match='RING_RETIREMENT_PERMIT'):
            with cache.ring_turnover_scope('a', assert_quiescent=quiet):
                pass
        with pytest.raises(RuntimeError, match='RING_RETIREMENT_PERMIT'):
            cache.retire_ring_model('b', permit=permit)
    with pytest.raises(RuntimeError, match='RING_RETIREMENT_PERMIT'):
        cache.retire_ring_model('a', permit=permit)
    assert ring.registrations['a'] is reg and cache.get_model('a') is model


def test_permit_is_thread_and_cache_bound(rig):
    cache, ring, *_ = rig
    other = ModelCacheV23(vmu=SimpleNamespace(device=torch.device('cpu')))
    errors = []
    with cache.ring_turnover_scope('a', assert_quiescent=quiet) as permit:
        def target():
            try:
                cache.retire_ring_model('a', permit=permit)
            except RuntimeError as exc:
                errors.append(str(exc))
        thread = threading.Thread(target=target)
        thread.start()
        thread.join(timeout=2)
        assert not thread.is_alive()
        with pytest.raises(RuntimeError, match='RING_RETIREMENT_PERMIT'):
            other.retire_ring_model('a', permit=permit)
    assert len(errors) == 1 and 'RING_RETIREMENT_PERMIT' in errors[0]
    assert 'a' in ring.registrations


def test_live_state_validator_rechecked_at_reclamation_boundary(rig):
    cache, ring, *_ = rig
    calls = []
    def validator():
        calls.append(1)
        if len(calls) > 2:
            raise RuntimeError('LIVE_STATE')
    with cache.ring_turnover_scope('a', assert_quiescent=validator) as permit:
        with pytest.raises(RuntimeError, match='LIVE_STATE'):
            cache.retire_ring_model('a', permit=permit)
    assert 'a' in ring.registrations and cache.get_model('a') is not None


def test_boolean_validator_does_not_count_as_live_check(rig):
    cache, ring, *_ = rig
    with pytest.raises(RuntimeError, match='validator must assert'):
        retire(cache, validator=lambda: True)
    assert 'a' in ring.registrations


@pytest.mark.parametrize('defect', ['host_missing', 'missing_tensor', 'extra_owner', 'queued_prefetch', 'region'])
def test_preflight_failure_preserves_registration_and_live_hooks(rig, defect):
    cache, ring, streamer, model, _, reg, manager = rig
    if defect == 'host_missing':
        next(block for block in reg.blocks if not block.is_resident).host_buffer = None
    elif defect == 'missing_tensor':
        reg.layer_allocations['absent.weight'] = next(iter(reg.layer_allocations.values()))
    elif defect == 'extra_owner':
        class OtherOwner:
            pass
        other_owner = OtherOwner()
        ring._bound_hook_managers['a'].add(other_owner)
    elif defect == 'queued_prefetch':
        streamer.prefetch_queue.append(PrefetchJob('a', 0, 'x', torch.zeros(1)))
    else:
        manager._region = {'kind': 'full'}
    with pytest.raises(RuntimeError, match='RING_RETIREMENT'):
        retire(cache)
    assert ring.registrations['a'] is reg and cache.get_model('a') is model
    assert manager.hooks_installed
    assert not getattr(model, '_djinn_ring_retired', False)


def test_restored_preflight_input_can_retire_and_reactivate_normally(rig):
    cache, ring, _, model, expected, reg, manager = rig
    block = next(block for block in reg.blocks if not block.is_resident)
    host = block.host_buffer
    block.host_buffer = None
    with pytest.raises(RuntimeError, match='RING_RETIREMENT_HOST'):
        retire(cache)
    assert not manager._retirement_mutation_started
    assert not getattr(model, '_djinn_ring_turnover_failed', False)
    assert cache.get_model('a') is model
    block.host_buffer = host
    assert retire(cache)['retired']
    assert reactivate(cache)['reactivated']
    value = torch.ones(1, 16)
    with torch.no_grad():
        assert torch.equal(model(value), expected(value))


def test_fractional_exclusivity_survives_opt_in_feature(rig):
    cache, ring, _, _, _, reg, _ = rig
    with pytest.raises(RuntimeError, match='RING_EXCLUSIVE_STREAMING'):
        ring.register_model('b', TiedStack().state_dict())
    assert ring.registrations == {'a': reg}


def test_retired_fingerprint_cannot_be_implicitly_reregistered(rig):
    cache, *_ = rig
    retire(cache)
    assert cache.register_model('a', TiedStack().eval()) is False
    assert cache.get_model('a') is None


def test_fence_precedes_detachment_and_registration_reuse(rig, monkeypatch):
    cache, ring, _, _, _, _, manager = rig
    steps = []
    original = manager._retire_quiescent_to_host
    def detach():
        assert steps == ['fence']
        steps.append('detach')
        return original()
    monkeypatch.setattr(manager, '_retire_quiescent_to_host', detach)
    monkeypatch.setattr(ring, 'device', torch.device('cuda:0'))
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda device: steps.append('fence'))
    receipt = retire(cache)
    assert steps == ['fence', 'detach'] and receipt['device_synchronized']
    assert not ring.registrations


def test_expected_exclusivity_conflict_is_retryable_without_host_mutation(rig):
    cache, ring, streamer, model, expected, *_ = rig
    retire(cache)
    attach(cache, ring, streamer, 'b', TiedStack().eval())
    with pytest.raises(RuntimeError, match='RING_EXCLUSIVE_STREAMING'):
        reactivate(cache)
    assert not getattr(model, '_djinn_ring_turnover_failed', False)
    assert all(torch.equal(t, expected.state_dict()[n]) for n, t in model.state_dict().items())
    retire(cache, 'b')
    assert reactivate(cache)['reactivated']


def test_partial_retirement_never_reclaims_and_poisoned_model_cannot_retry(rig, monkeypatch):
    cache, ring, _, model, _, reg, manager = rig
    remove = manager.remove_hooks
    def fail_after_hook_removal():
        remove()
        raise RuntimeError('injected detach failure')
    monkeypatch.setattr(manager, 'remove_hooks', fail_after_hook_removal)
    with pytest.raises(RuntimeError, match='injected detach failure'):
        retire(cache)
    assert ring.registrations['a'] is reg
    assert model._djinn_ring_turnover_failed
    with pytest.raises(RuntimeError, match='RING_MODEL_RETIRED'):
        model(torch.randn(1, 16))
    with pytest.raises(RuntimeError, match='RING_RETIREMENT_FAILED'):
        retire(cache)


@pytest.mark.parametrize('capacity', [5440, 1 << 16], ids=['fractional', 'resident'])
@pytest.mark.parametrize('failed_position', ['first', 'middle', 'last'])
def test_retirement_guard_failure_is_tracked_contained_and_never_retryable(
        monkeypatch, capacity, failed_position):
    model = TiedStack().eval()
    original_state = copy.deepcopy(model.state_dict())
    ring = WeightRingBuffer(capacity, 'cpu', streaming_slots=2, slot_sizing='exact')
    streamer = WeightStreamer(ring, torch.device('cpu'))
    cache = ModelCacheV23(vmu=SimpleNamespace(device=torch.device('cpu')))
    reg, manager = attach(cache, ring, streamer, 'a', model)
    monkeypatch.setitem(attachment._SHARED_RING, 0, (ring, streamer))
    modules = list(model.modules())
    index = {'first': 0, 'middle': len(modules) // 2, 'last': len(modules) - 1}[failed_position]
    target = modules[index]
    real_register = target.register_forward_pre_hook
    failure = RuntimeError('injected retirement guard failure')
    def fail(*args, **kwargs):
        raise failure
    monkeypatch.setattr(target, 'register_forward_pre_hook', fail)
    with pytest.raises(RuntimeError, match='injected retirement guard failure') as caught:
        retire(cache)
    assert caught.value is failure
    assert ring.registrations['a'] is reg and cache.models['a'] is model
    assert model._djinn_ring_turnover_failed
    assert len(model._djinn_ring_retired_guards) == index
    assert cache.get_model('a') is None
    assert cache.validate_cached_registration('a', state_dict=original_state) is False
    assert not cache.register_model('a', TiedStack().eval())
    for module in modules:
        with pytest.raises(RuntimeError, match='RING_MODEL_RETIRED'):
            module(torch.ones(1, 16))
    monkeypatch.setattr(target, 'register_forward_pre_hook', real_register)
    counts = [len(module._forward_pre_hooks) for module in modules]
    manager._poison_retained_retirement()
    assert [len(module._forward_pre_hooks) for module in modules] == counts
    for operation in (retire, reactivate):
        with pytest.raises(RuntimeError, match='RING_RETIREMENT_FAILED'):
            operation(cache)
    assert ring.registrations['a'] is reg


def test_unexpected_reactivation_failure_remains_guarded_and_unservable(rig, monkeypatch):
    cache, ring, _, model, *_ = rig
    retire(cache)
    def failure(**kwargs):
        raise RuntimeError('injected attach failure')
    monkeypatch.setattr(attachment, 'attach_ring_streaming', failure)
    with pytest.raises(RuntimeError, match='injected attach failure'):
        reactivate(cache)
    assert cache.get_model('a') is None and model._djinn_ring_turnover_failed
    with pytest.raises(RuntimeError, match='RING_MODEL_RETIRED'):
        model.layers[0](torch.randn(1, 16))


def test_second_fully_resident_module_owner_remains_visible_after_manager_collection():
    cache = ModelCacheV23(vmu=SimpleNamespace(device=torch.device('cpu')))
    ring = WeightRingBuffer(1024, 'cpu')
    streamer = WeightStreamer(ring, torch.device('cpu'))
    model = torch.nn.Sequential(torch.nn.Linear(4, 4)).eval()
    reg, manager = attach(cache, ring, streamer, 'a', model)
    second = torch.nn.Sequential(torch.nn.Linear(4, 4)).eval()
    second.load_state_dict(model.state_dict())
    extra = RingBufferHookManager(second, ring, 'a', streamer=streamer)
    extra.install_hooks()
    extra.remove_hooks()
    del extra
    gc.collect()
    assert set(ring._bound_hook_managers['a']) == {manager}
    assert set(ring._bound_ring_models['a']) == {model, second}
    with pytest.raises(RuntimeError, match='RING_RETIREMENT_OWNERS'):
        retire(cache)
    assert ring.registrations['a'] is reg


def test_exact_resident_aliases_survive_retirement_reactivation(monkeypatch):
    torch.manual_seed(93)
    model = TiedStack().eval()
    expected = copy.deepcopy(model)
    ring = WeightRingBuffer(5440, 'cpu', streaming_slots=2, slot_sizing='exact', resident_aliases='exact')
    streamer = WeightStreamer(ring, torch.device('cpu'))
    cache = ModelCacheV23(vmu=SimpleNamespace(device=torch.device('cpu')))
    reg, _ = attach(cache, ring, streamer, 'a', model)
    monkeypatch.setitem(attachment._SHARED_RING, 0, (ring, streamer))
    assert reg.resident_alias_map
    retire(cache)
    assert model.embed.weight is model.head.weight
    reactivate(cache)
    value = torch.randn(2, 16)
    with torch.no_grad():
        assert torch.equal(model(value), expected(value))


@pytest.mark.parametrize('transfer_fails', [False, True])
def test_reactivation_places_nonpersistent_buffer_before_publication(rig, monkeypatch, transfer_fails):
    """CPU control simulates a foreign device; it is NOT CUDA transfer evidence.

    Real module traversal and reactivation are exercised. Only the device query
    and copy of the named non-persistent buffer are intercepted, so removing the
    production buffer loop makes this test fail despite correct ring parameters.
    """
    cache, ring, _, model, expected, *_ = rig
    retire(cache)
    buffer = model.auxiliary
    assert 'auxiliary' not in model.state_dict()
    parameters_before = {name: id(p) for name, p in model.named_parameters()}
    original_device, original_to = torch.Tensor.device, torch.Tensor.to
    moves = []
    def device_query(tensor):
        if tensor is buffer and not moves:
            return torch.device('cuda:7')  # simulated only; no device access
        return original_device.__get__(tensor)
    def move(tensor, device, *args, **kwargs):
        if tensor is buffer:
            assert cache.models.get('a') is None
            assert model._djinn_ring_retired
            if transfer_fails:
                raise RuntimeError('injected buffer transfer failure')
            assert device == ring.device == torch.device('cpu')
            moves.append(device)
            return tensor.clone()
        return original_to(tensor, device, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, 'device', property(device_query))
    monkeypatch.setattr(torch.Tensor, 'to', move)
    if transfer_fails:
        with pytest.raises(RuntimeError, match='injected buffer transfer failure'):
            reactivate(cache)
        assert cache.get_model('a') is None and model._djinn_ring_turnover_failed
        with pytest.raises(RuntimeError, match='RING_MODEL_RETIRED'):
            model.layers[0](torch.randn(1, 16))
        return
    receipt = reactivate(cache)
    assert moves == [ring.device]
    assert model.auxiliary.device == ring.device
    assert receipt['moved_buffers'] == 1
    assert receipt['moved_buffer_payload_bytes'] == buffer.numel() * buffer.element_size()
    assert receipt['buffer_h2d_payload_bytes'] == 0  # target is CPU in this fixture
    assert {name: id(p) for name, p in model.named_parameters()} == parameters_before
    value = torch.randn(2, 16)
    with torch.no_grad():
        assert torch.equal(model(value), expected(value))
