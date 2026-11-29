"""H0: a ring registration is usable only if it was completely published.

Two defects reproduced on `f7f9398` motivate this file, both with real CPU
ring/cache code and no CUDA context:

R1. `attach_ring_streaming` published the ring registration, then installed
    hooks. A hook-install failure returned failure to the cache -- which
    therefore published nothing and never ran its own content check -- while
    leaving the ring registration in place. `WeightRingBuffer.register_model`
    returned an existing same-id registration without looking at the offered
    content, so a retry under the same fingerprint carrying DIFFERENT weights
    succeeded and executed on the first attempt's resident bytes.

R2. `_install_block_hooks` warned and skipped blocks whose module it could not
    resolve, then set `hooks_installed`; its caller set `streaming_active`. A
    model with four root-level parameters reported 4 blocks, 3 streamed, hooks
    installed and streaming active, with `__ring_model_pass__` as its only hook.

The contract asserted here: a failed attachment leaves either nothing (when
detachment is provable) or a poisoned, refused id (when it is not) -- never a
registration a later attempt can be served from; and an unsupported topology is
refused before any binding is mutated rather than reported as streaming.
"""
import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import djinn.server.ring_buffer_model_cache as rbmc
from djinn.backend.runtime.ring_buffer import WeightRingBuffer
from djinn.backend.runtime.weight_hooks import (
    RingBufferHookManager,
    RingCoverageError,
)
from djinn.backend.runtime.weight_streamer import WeightStreamer

RING_BYTES = 3072
FP = "h0-fingerprint"


class Blocks(nn.Module):
    """Four `layers.N` blocks, 1 KiB each: 3072 bytes of ring oversubscribes."""

    def __init__(self, fill):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Linear(16, 16, bias=False) for _ in range(4)]
        )
        with torch.no_grad():
            for layer in self.layers:
                layer.weight.fill_(fill)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class RootParams(nn.Module):
    """Four ROOT-level parameters: no owning submodule exists to carry a hook."""

    def __init__(self):
        super().__init__()
        for i in range(4):
            self.register_parameter(f"w{i}", nn.Parameter(torch.ones(16, 16)))

    def forward(self, x):
        for i in range(4):
            x = x @ getattr(self, f"w{i}")
        return x


@pytest.fixture
def ring():
    """A fresh CPU ring published as the shared one, so the real attach path runs."""
    saved = dict(rbmc._SHARED_RING)
    rbmc._SHARED_RING.clear()
    buffer = WeightRingBuffer(
        RING_BYTES, "cpu", streaming_slots=2, slot_sizing="exact"
    )
    streamer = WeightStreamer(ring_buffer=buffer, device=torch.device("cpu"))
    rbmc._SHARED_RING[0] = (buffer, streamer)
    yield buffer
    rbmc._SHARED_RING.clear()
    rbmc._SHARED_RING.update(saved)


def attach(model, fingerprint=FP, digest=None, capacity=RING_BYTES):
    return rbmc.attach_ring_streaming(
        model=model, fingerprint=fingerprint, device="cpu",
        capacity_bytes=capacity, content_digest=digest,
    )


def fail_at(monkeypatch, method, exc=RuntimeError("injected")):
    """Make one step of installation fail, leaving the others real."""
    def boom(self, *args, **kwargs):
        raise exc
    monkeypatch.setattr(RingBufferHookManager, method, boom)


def legacy_wrapper(buffer, streamer):
    wrapper = rbmc.RingBufferModelCache.__new__(rbmc.RingBufferModelCache)
    wrapper.ring_buffer = buffer
    wrapper.weight_streamer = streamer
    wrapper.switch_coordinator = object()
    wrapper.ring_buffer_config = SimpleNamespace(
        enabled=True, capacity_gb=buffer.capacity_bytes / 2**30, vram_threshold=0)
    wrapper.max_vram_gb = 1
    wrapper.hook_managers = {}
    wrapper.models_using_ring_buffer = set()
    wrapper.fallback_calls = []
    wrapper._register_with_standard_cache = lambda *args: wrapper.fallback_calls.append(args)
    return wrapper


@pytest.fixture(params=["primary", "legacy"])
def maintained_route(request, ring):
    buffer, streamer = rbmc._SHARED_RING[0]
    buffer.host_backing = "bounded"
    wrapper = legacy_wrapper(buffer, streamer)

    def register(model, fingerprint=FP):
        if request.param == "primary":
            from djinn.server.model_cache_v23 import digest_state_dict, DIGEST_MODE_FULL
            return attach(model, fingerprint, digest_state_dict(model.state_dict(), DIGEST_MODE_FULL))
        wrapper.register_model(fingerprint, {}, {}, model.state_dict(), model=model)
        return wrapper.hook_managers[fingerprint]

    return register, wrapper, streamer


def test_maintained_routes_refuse_small_staging_before_model_mutation(maintained_route, ring, monkeypatch):
    register, wrapper, streamer = maintained_route
    streamer._staging_buffer(512)
    # A prior incomplete DMA forbids replacement even before new bindings.
    monkeypatch.setattr(streamer, '_staging_events', [SimpleNamespace(query=lambda: False)])
    model = Blocks(1.0).eval()
    original = copy.deepcopy(model.state_dict())
    with pytest.raises(RuntimeError, match="RING_STAGING_TOO_SMALL"):
        register(model)
    assert wrapper.fallback_calls == []
    assert FP not in ring.registrations
    assert FP not in ring._poisoned_model_ids
    assert not hasattr(model, "_djinn_ring_streaming")
    assert all(not getattr(m, "_djinn_ring_export_guard", False) for m in model.modules())
    assert all(torch.equal(v, original[k]) for k, v in model.state_dict().items())


@pytest.mark.parametrize("stage", ["_preflight_coverage", "prepare_staging",
                                  "_bind_resident_params", "_install_block_hooks"])
def test_maintained_routes_reconcile_each_failure(maintained_route, ring, monkeypatch, stage):
    register, wrapper, streamer = maintained_route
    model = Blocks(1.0).eval()
    if stage == "prepare_staging":
        monkeypatch.setattr(streamer, stage, lambda registration: (_ for _ in ()).throw(RuntimeError("injected")))
    else:
        fail_at(monkeypatch, stage)
    with pytest.raises(RuntimeError, match="injected"):
        register(model)
    assert wrapper.fallback_calls == []
    mutated = stage in {"_bind_resident_params", "_install_block_hooks"}
    assert (FP in ring.registrations) == mutated
    assert (FP in ring._poisoned_model_ids) == mutated
    if mutated:
        with pytest.raises(RuntimeError, match="RING_REGISTRATION_POISONED"):
            model(torch.ones(1, 16))
    else:
        monkeypatch.undo()
        manager = register(Blocks(2.0).eval())
        assert manager.streaming_active


def test_maintained_routes_reuse_and_conflict_controls(maintained_route, ring):
    register, wrapper, _ = maintained_route
    first = Blocks(1.0).eval()
    register(first)
    registration = ring.registrations[FP]
    second = Blocks(1.0).eval()
    register(second)
    assert ring.registrations[FP] is registration
    with pytest.raises(RuntimeError, match="RING_REGISTRATION_IDENTITY_CONFLICT"):
        register(Blocks(2.0).eval())
    assert FP not in ring._poisoned_model_ids
    assert wrapper.fallback_calls == []
    with torch.no_grad():
        assert torch.equal(first(torch.ones(1, 16)), second(torch.ones(1, 16)))


def test_unchanged_failed_reuse_keeps_incumbent_usable(maintained_route, ring, monkeypatch):
    register, _, _ = maintained_route
    first = Blocks(1.0).eval()
    register(first)
    registration = ring.registrations[FP]
    fail_at(monkeypatch, '_preflight_coverage')
    with pytest.raises(RuntimeError, match='injected'):
        register(Blocks(1.0).eval())
    assert ring.registrations[FP] is registration
    assert FP not in ring._poisoned_model_ids
    with torch.no_grad():
        assert torch.equal(first(torch.ones(1, 16)), Blocks(1.0).eval()(torch.ones(1, 16)))


def test_failure_after_staging_reservation_is_still_detached(maintained_route, ring, monkeypatch):
    register, wrapper, streamer = maintained_route
    prepare = streamer.prepare_staging
    def fail_after(registration):
        prepare(registration)
        raise RuntimeError('after staging')
    monkeypatch.setattr(streamer, 'prepare_staging', fail_after)
    with pytest.raises(RuntimeError, match='after staging'):
        register(Blocks(1.0).eval())
    assert streamer._staging_pool
    assert FP not in ring.registrations
    assert FP not in ring._poisoned_model_ids
    assert wrapper.fallback_calls == []


def test_partial_publication_and_failed_cleanup_poison(ring, monkeypatch):
    model = Blocks(1.0).eval()
    wrapper = legacy_wrapper(ring, rbmc._SHARED_RING[0][1])
    class FailedPublication(set):
        def add(self, value):
            raise RuntimeError('publication failed')
    wrapper.models_using_ring_buffer = FailedPublication()
    with pytest.raises(RuntimeError, match='publication failed'):
        wrapper.register_model(FP, {}, {}, model.state_dict(), model=model)
    assert FP in ring._poisoned_model_ids
    assert FP in ring.registrations
    assert wrapper.fallback_calls == []
    with pytest.raises(RuntimeError, match='RING_REGISTRATION_POISONED'):
        model.layers[0](torch.ones(1, 16))


def test_rollback_failure_keeps_backing_and_refuses_reuse(maintained_route, ring, monkeypatch):
    register, wrapper, _ = maintained_route
    fail_at(monkeypatch, '_preflight_coverage')
    def cleanup_failure(*args, **kwargs):
        raise RuntimeError('cleanup failed')
    monkeypatch.setattr(ring, 'discard_failed_registration', cleanup_failure)
    with pytest.raises(RuntimeError, match='injected'):
        register(Blocks(1.0).eval())
    assert FP in ring.registrations
    assert FP in ring._poisoned_model_ids
    assert wrapper.fallback_calls == []


def test_real_retirement_allows_completed_staging_replacement_for_larger_geometry(ring):
    from djinn.server.model_cache_v23 import ModelCacheV23, digest_state_dict
    ring.host_backing = 'bounded'
    first = Blocks(1.0).eval()
    digest = digest_state_dict(first.state_dict(), 'full')
    attach(first, digest=digest)
    cache = ModelCacheV23(vmu=SimpleNamespace(device=torch.device('cpu')))
    cache._digests[FP] = digest
    with cache.lock:
        cache._publish_model_locked(FP, first)
    streamer = rbmc._SHARED_RING[0][1]
    old_pool = streamer._staging_pool
    with torch.no_grad():
        first(torch.ones(1, 16))

    with cache.ring_turnover_scope(FP, assert_quiescent=lambda: None) as permit:
        assert cache.retire_ring_model(FP, permit=permit)['retired']
    larger = Blocks(1.0).eval()
    larger.layers = nn.ModuleList([nn.Linear(20, 20, bias=False) for _ in range(4)])
    expected = copy.deepcopy(larger)
    assert attach(larger, fingerprint='larger').streaming_active
    assert streamer._staging_pool is not old_pool
    assert streamer._staging_pool[0].numel() > old_pool[0].numel()
    assert 'larger' not in ring._poisoned_model_ids
    with torch.no_grad():
        assert torch.equal(larger(torch.ones(1, 20)), expected(torch.ones(1, 20)))
    with pytest.raises(RuntimeError, match='RING_MODEL_RETIRED'):
        first(torch.ones(1, 16))


def test_poison_cannot_be_routed_through_either_standard_cache(ring):
    from djinn.server.model_cache_v23 import ModelCacheV23
    ring.poison_registration(FP, 'injected')
    wrapper = legacy_wrapper(ring, rbmc._SHARED_RING[0][1])
    wrapper.ring_buffer_config.enabled = False
    tiny = nn.Linear(1, 1).eval()
    with pytest.raises(RuntimeError, match='RING_REGISTRATION_POISONED'):
        wrapper.register_model(FP, {}, {}, tiny.state_dict(), model=tiny)
    assert not wrapper.fallback_calls
    cache = ModelCacheV23(vmu=SimpleNamespace(device=torch.device('cpu')))
    assert cache.register_model(FP, tiny) is False
    assert FP not in cache.models


def test_legacy_executes_its_published_model_and_preserves_standard_route(ring):
    import asyncio
    wrapper = legacy_wrapper(ring, rbmc._SHARED_RING[0][1])
    model = Blocks(1.0).eval()
    wrapper.register_model(FP, {}, {}, model.state_dict(), model=model)
    wrapper.switch_coordinator = None
    with torch.no_grad():
        expected = Blocks(1.0).eval()(torch.ones(1, 16))
    assert torch.equal(asyncio.run(wrapper.execute(FP, dict(x=torch.ones(1, 16)))), expected)
    wrapper.ring_buffer_config.enabled = False
    wrapper.register_model('unaffected', {}, {}, {}, model=nn.Linear(1, 1))
    assert len(wrapper.fallback_calls) == 1


def test_legacy_without_concrete_model_refuses_before_reserving(ring):
    wrapper = legacy_wrapper(ring, rbmc._SHARED_RING[0][1])
    with pytest.raises(RuntimeError, match='RING_MODEL_REQUIRED'):
        wrapper.register_model(FP, {}, {}, Blocks(1.0).state_dict())
    assert FP not in ring.registrations
    assert not wrapper.fallback_calls


def test_v23_publication_failure_uses_common_poison_protocol(ring, monkeypatch):
    from djinn.server.model_cache_v23 import ModelCacheV23
    import djinn.server.resilient_model_handler as handler
    monkeypatch.setenv('GENIE_VMU_RING_THRESHOLD', '0')
    monkeypatch.setattr(handler, '_device_and_text_budget_gb', lambda idx: (1, 1))
    cache = ModelCacheV23(vmu=SimpleNamespace(device=torch.device('cpu')))
    class FailedPublication(dict):
        def __setitem__(self, key, value):
            raise RuntimeError('v23 publication failed')
    cache.models = FailedPublication()
    model = Blocks(1.0).eval()
    assert cache.register_model(FP, model) is False
    assert FP in ring.registrations and FP in ring._poisoned_model_ids
    assert FP not in cache.models
    with pytest.raises(RuntimeError, match='RING_REGISTRATION_POISONED'):
        model(torch.ones(1, 16))


def test_poisoned_incumbent_refuses_wire_retry_and_public_lookup(ring, monkeypatch):
    import asyncio
    from djinn.server.model_cache_v23 import ModelCacheV23
    from djinn.server.server import DjinnServer
    monkeypatch.setenv('GENIE_VMU_RING_THRESHOLD', '0')
    monkeypatch.delenv('DJINN_ENABLE_RING_TURNOVER', raising=False)
    monkeypatch.setattr('djinn.server.resilient_model_handler._device_and_text_budget_gb',
                        lambda idx: (1, 1))
    cache = ModelCacheV23(vmu=SimpleNamespace(device=torch.device('cpu')))
    monkeypatch.setattr('djinn.server.model_cache_v23.get_model_cache_v23', lambda: cache)
    server = object.__new__(DjinnServer)
    server._registration_locks = {}
    server.config = SimpleNamespace(registration_dtype='float32')
    request = dict(fingerprint=FP, model_id='audit/model',
                   model_class='transformers.AuditFixture', revision='a' * 40)
    identity = server._registration_identity(request, kind='pinned_checkpoint', model_id='audit/model')
    first = Blocks(1.).eval()
    state = copy.deepcopy(first.state_dict())
    assert cache.register_model(FP, first, registration_identity=identity)
    assert cache.get_model(FP) is first
    assert asyncio.run(server._handle_register_model(request))['status'] == 'success'
    fail_at(monkeypatch, '_install_block_hooks')
    with pytest.raises(RuntimeError, match='injected'):
        attach(Blocks(1.).eval())
    assert FP in ring._poisoned_model_ids
    assert cache.validate_cached_registration(FP, registration_identity=identity) is False
    assert cache.validate_cached_registration(FP, state_dict=state) is False
    assert cache.get_model(FP) is None
    assert cache.models[FP] is first  # Ownership survives refusal.
    assert asyncio.run(server._handle_register_model(request))['status'] == 'error'
    with pytest.raises(RuntimeError, match='RING_REGISTRATION_POISONED'):
        cache.bind_registration_identity(FP, identity)


@pytest.mark.parametrize('coordinator', [None, object()])
def test_legacy_poison_refuses_before_coordinator_or_forward(ring, coordinator):
    import asyncio
    wrapper = legacy_wrapper(ring, rbmc._SHARED_RING[0][1])
    wrapper.register_model(FP, {}, {}, Blocks(1.).state_dict(), model=Blocks(1.).eval())
    wrapper.switch_coordinator = coordinator
    ring.poison_registration(FP, 'injected')
    with pytest.raises(RuntimeError, match='RING_REGISTRATION_POISONED'):
        asyncio.run(wrapper.execute(FP, dict(x=torch.ones(1, 16))))


@pytest.mark.parametrize('operation', ['register', 'validate'])
def test_poison_during_content_hash_cannot_become_a_cache_hit(ring, monkeypatch, operation):
    import djinn.server.model_cache_v23 as cache_module
    monkeypatch.setenv('GENIE_VMU_RING_THRESHOLD', '0')
    monkeypatch.setattr('djinn.server.resilient_model_handler._device_and_text_budget_gb',
                        lambda idx: (1, 1))
    cache = cache_module.ModelCacheV23(vmu=SimpleNamespace(device=torch.device('cpu')))
    assert cache.register_model(FP, Blocks(1.).eval())
    digest = cache_module.digest_state_dict
    def poison_after_hash(*args, **kwargs):
        value = digest(*args, **kwargs)
        ring.poison_registration(FP, 'poison while hash released the GIL')
        return value
    monkeypatch.setattr(cache_module, 'digest_state_dict', poison_after_hash)
    candidate = Blocks(1.).eval()
    result = (cache.register_model(FP, candidate) if operation == 'register' else
              cache.validate_cached_registration(FP, state_dict=candidate.state_dict()))
    assert result is False
    assert cache.get_model(FP) is None


@pytest.mark.parametrize('mismatch', ['shape', 'dtype', 'bytes'])
def test_streamed_geometry_refuses_before_binding(ring, monkeypatch, mismatch):
    wrapper = legacy_wrapper(ring, rbmc._SHARED_RING[0][1])
    model = Blocks(1.).eval()
    original = copy.deepcopy(model.state_dict())
    state = copy.deepcopy(original)
    if mismatch == 'shape':
        state['layers.1.weight'] = state['layers.1.weight'].reshape(8, 32)
    elif mismatch == 'dtype':
        state['layers.1.weight'] = state['layers.1.weight'].view(torch.int32)
    else:
        register = ring.register_model
        def damaged_allocation(*args, **kwargs):
            registration = register(*args, **kwargs)
            registration.layer_allocations['layers.1.weight'].size_bytes -= 4
            return registration
        monkeypatch.setattr(ring, 'register_model', damaged_allocation)
    with pytest.raises(RingCoverageError, match='RING_COVERAGE_UNSUPPORTED'):
        wrapper.register_model(FP, {}, {}, state, model=model)
    assert FP not in ring.registrations and FP not in ring._poisoned_model_ids
    assert not wrapper.hook_managers and not wrapper.fallback_calls
    assert all(torch.equal(value, original[name]) for name, value in model.state_dict().items())
    assert not hasattr(model, '_djinn_ring_streaming')


def test_failed_guard_api_contains_all_modules_and_retry_is_idempotent(ring, monkeypatch):
    model = Blocks(1.).eval()
    def broken(*args, **kwargs):
        raise RuntimeError('hook API unavailable')
    monkeypatch.setattr(model.layers[1], 'register_forward_pre_hook', broken)
    with pytest.raises(RuntimeError, match='hook API unavailable'):
        attach(model)
    assert FP in ring.registrations and FP in ring._poisoned_model_ids
    manager = next(iter(ring._bound_hook_managers[FP]))
    for module in model.modules():
        with pytest.raises(RuntimeError, match='RING_REGISTRATION_POISONED'):
            module(torch.ones(1, 16))
    counts = [len(m._forward_pre_hooks) for m in model.modules()]
    monkeypatch.undo()
    manager.refuse_failed_attachment()
    assert [len(m._forward_pre_hooks) for m in model.modules()] == counts
    with pytest.raises(RuntimeError, match='RING_REGISTRATION_POISONED'):
        model.layers[3](torch.ones(1, 16))
    assert torch.equal(Blocks(1.).eval()(torch.ones(1, 16)), torch.full((1, 16), 65536.))


def test_secondary_containment_error_preserves_original_failure_and_other_owners(ring, monkeypatch):
    first = Blocks(1.).eval()
    first_manager = attach(first)
    other = Blocks(1.).eval()
    attach(other)
    monkeypatch.setattr(first_manager, 'refuse_failed_attachment',
                        lambda: (_ for _ in ()).throw(RuntimeError('secondary containment failure')))
    fail_at(monkeypatch, '_install_block_hooks', ValueError('original attachment failure'))
    with pytest.raises(ValueError, match='original attachment failure'):
        attach(Blocks(1.).eval())
    assert FP in ring._poisoned_model_ids
    with pytest.raises(RuntimeError, match='RING_REGISTRATION_POISONED'):
        other(torch.ones(1, 16))
    # Already installed block hooks also consult poison, even if a new guard
    # could not be installed for this incumbent.
    with pytest.raises(RuntimeError, match='RING_REGISTRATION_POISONED'):
        first(torch.ones(1, 16))


# --------------------------------------------------------------------------
# R1: a failed attachment must not leave a registration a retry can be served
# --------------------------------------------------------------------------

def test_failed_attach_before_binding_rolls_back_and_retry_uses_own_weights(
    ring, monkeypatch
):
    """The reproduced R1 case: fail before any binding, then retry with B."""
    first, second = Blocks(1.0).eval(), Blocks(2.0).eval()

    fail_at(monkeypatch, "_preflight_coverage")
    with pytest.raises(RuntimeError):
        attach(first)

    # Nothing is left behind, so the id is free rather than orphaned.
    assert FP not in ring.registrations
    assert FP not in ring._poisoned_model_ids

    monkeypatch.undo()
    attach(second)

    registration = ring.registrations[FP]
    resident = [
        name for name, alloc in registration.layer_allocations.items()
        if alloc.is_resident
    ]
    assert resident, "expected at least one resident allocation to check"
    bound = dict(second.named_parameters())
    for name in resident:
        # Before the repair these read 1.0: the second model executed on the
        # first model's resident bytes.
        assert torch.unique(bound[name]).tolist() == [2.0]


def test_rolled_back_registration_does_not_strand_the_exclusive_ring(
    ring, monkeypatch
):
    """A failed fractional attach must not lock the ring out of further use.

    Fractional residency requires an exclusive registration, so an orphan left
    by a failed attempt would refuse every other model until worker restart.
    """
    fail_at(monkeypatch, "_preflight_coverage")
    with pytest.raises(RuntimeError):
        attach(Blocks(1.0).eval())
    monkeypatch.undo()

    other = Blocks(3.0).eval()
    manager = attach(other, fingerprint="a-different-model")
    assert manager.streaming_active


@pytest.mark.parametrize("method", ["_bind_resident_params", "_install_block_hooks"])
def test_failure_after_binding_begins_poisons_rather_than_rolls_back(
    ring, monkeypatch, method
):
    """Detachment is not provable once bindings exist, so refuse the id.

    Rollback would hand the next registrant storage a module may still alias.
    The PoC keeps the backing owned and requires explicit recovery instead.
    """
    fail_at(monkeypatch, method)
    with pytest.raises(RuntimeError):
        attach(Blocks(1.0).eval())
    monkeypatch.undo()

    assert FP in ring._poisoned_model_ids
    # The registration is retained: poisoning keeps ownership, it does not free.
    assert FP in ring.registrations

    with pytest.raises(RuntimeError, match="RING_REGISTRATION_POISONED"):
        attach(Blocks(2.0).eval())


def test_poisoned_registration_also_refuses_hook_installation(ring, monkeypatch):
    fail_at(monkeypatch, "_bind_resident_params")
    with pytest.raises(RuntimeError):
        attach(Blocks(1.0).eval())
    monkeypatch.undo()

    model = Blocks(2.0).eval()
    manager = RingBufferHookManager(
        model=model, ring_buffer=ring, model_id=FP,
        streamer=rbmc._SHARED_RING[0][1],
    )
    with pytest.raises(RuntimeError, match="RING_REGISTRATION_POISONED"):
        manager.install_hooks()


def test_same_content_retry_after_clean_rollback_succeeds(ring, monkeypatch):
    """A rollback must leave the id genuinely reusable, not merely refused."""
    fail_at(monkeypatch, "_preflight_coverage")
    with pytest.raises(RuntimeError):
        attach(Blocks(1.0).eval())
    monkeypatch.undo()

    manager = attach(Blocks(1.0).eval())
    assert manager.streaming_active
    assert manager.hooks_installed


# --------------------------------------------------------------------------
# Same-id reuse is content-bound, not name-bound
# --------------------------------------------------------------------------

def test_reuse_under_a_different_digest_is_refused(ring):
    attach(Blocks(1.0).eval(), digest="digest-of-A")
    with pytest.raises(RuntimeError, match="RING_REGISTRATION_IDENTITY_CONFLICT"):
        attach(Blocks(2.0).eval(), digest="digest-of-B")


def test_reuse_of_a_verified_registration_requires_a_digest(ring):
    attach(Blocks(1.0).eval(), digest="digest-of-A")
    with pytest.raises(RuntimeError, match="RING_REGISTRATION_UNVERIFIED"):
        ring.register_model(
            model_id=FP, state_dict=Blocks(2.0).eval().state_dict()
        )


def test_matching_digest_reuses_the_same_registration(ring):
    """Idempotent re-registration of the same content still returns the incumbent.

    The offered state dict comes from an equivalent fresh model: an attached
    streamed model refuses `state_dict()` export, because its streamed
    parameters are transient staging views.
    """
    attach(Blocks(1.0).eval(), digest="digest-of-A")
    registration = ring.registrations[FP]
    again = ring.register_model(
        model_id=FP,
        state_dict=Blocks(1.0).eval().state_dict(),
        content_digest="digest-of-A",
    )
    assert again is registration


def test_digestless_reuse_is_refused_outright(ring):
    """Structure is not identity, and the fallback that allowed it was reachable.

    Two models of one architecture are structurally identical, so the earlier
    "structural match plus a warning" path handed the second one the first
    one's resident bytes. RingBufferModelCache reaches this entry point without
    a digest and is selectable through ResilientModelHandler, so this was a
    production route, not a theoretical one.
    """
    model = Blocks(1.0).eval()
    ring.register_model(model_id=FP, state_dict=model.state_dict())
    with pytest.raises(RuntimeError, match="RING_REGISTRATION_UNVERIFIED"):
        ring.register_model(model_id=FP, state_dict=Blocks(2.0).eval().state_dict())


# --------------------------------------------------------------------------
# R2: incomplete coverage is refused before the model is touched
# --------------------------------------------------------------------------

def test_unhookable_topology_is_refused_before_any_binding(ring):
    model = RootParams().eval()
    before = copy.deepcopy(model.state_dict())

    with pytest.raises(RingCoverageError, match="RING_COVERAGE_UNSUPPORTED"):
        attach(model)

    # Refused while the model is still exactly as it was handed over.
    assert not hasattr(model, "_djinn_ring_streaming")
    storage = ring.buffer.untyped_storage()._cdata
    for tensor in list(model.parameters()) + list(model.buffers()):
        assert tensor.untyped_storage()._cdata != storage
    for module in model.modules():
        assert not getattr(module, "_djinn_ring_export_guard", False)
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])

    # Nothing was mutated, so this is the provable-detachment case.
    assert FP not in ring.registrations
    assert FP not in ring._poisoned_model_ids


def test_partially_hookable_model_is_refused_as_a_whole(ring):
    """One unresolvable block is enough: partial coverage is not streaming."""
    model = Blocks(1.0).eval()
    model.register_parameter("stray", nn.Parameter(torch.ones(16, 16)))

    with pytest.raises(RingCoverageError, match="RING_COVERAGE_UNSUPPORTED") as err:
        attach(model)
    assert "stray" in str(err.value)


def test_resident_allocation_without_a_matching_tensor_is_refused(ring):
    """`_bind_resident_params` used to discover this mid-rebind."""
    model = Blocks(1.0).eval()
    manager = RingBufferHookManager(
        model=model, ring_buffer=ring, model_id=FP,
        streamer=rbmc._SHARED_RING[0][1],
    )
    registration = ring.register_model(model_id=FP, state_dict=model.state_dict())
    allocation = next(iter(registration.layer_allocations.values()))
    registration.layer_allocations["absent.weight"] = allocation

    with pytest.raises(RingCoverageError, match="absent.weight"):
        manager.install_hooks()
    assert not manager.mutation_started


# --------------------------------------------------------------------------
# Supported paths keep working, and keep saying what they actually did
# --------------------------------------------------------------------------

def test_supported_streamed_model_reports_complete_coverage(ring):
    model = Blocks(1.0).eval()
    oracle = copy.deepcopy(model)
    manager = attach(model)
    registration = ring.registrations[FP]

    assert manager.hooks_installed and manager.streaming_active
    hooked = {
        key for key in manager.hook_handles if key != "__ring_model_pass__"
    }
    # One pre- and one post-hook per block, plus the model-pass hook.
    assert len(hooked) == 2 * len(registration.blocks)
    assert "__ring_model_pass__" in manager.hook_handles

    x = torch.randn(1, 16)
    with torch.no_grad():
        assert torch.equal(model(x), oracle(x))


def test_fully_resident_model_does_not_claim_streaming(ring):
    """A model that fits reports hooks installed and streaming inactive."""
    rbmc._SHARED_RING.clear()
    buffer = WeightRingBuffer(1 << 16, "cpu", streaming_slots=2)
    rbmc._SHARED_RING[0] = (
        buffer, WeightStreamer(ring_buffer=buffer, device=torch.device("cpu"))
    )
    model = Blocks(1.0).eval()
    oracle = copy.deepcopy(model)

    manager = attach(model, capacity=1 << 16)
    assert manager.hooks_installed
    assert not manager.streaming_active
    assert not buffer.registrations[FP].blocks

    x = torch.randn(1, 16)
    with torch.no_grad():
        assert torch.equal(model(x), oracle(x))


def test_a_second_resident_model_is_unaffected_by_a_poisoned_one(ring):
    """Poisoning refuses one id; it must not refuse disjoint registrations."""
    rbmc._SHARED_RING.clear()
    buffer = WeightRingBuffer(1 << 16, "cpu", streaming_slots=2)
    rbmc._SHARED_RING[0] = (
        buffer, WeightStreamer(ring_buffer=buffer, device=torch.device("cpu"))
    )
    first = attach(Blocks(1.0).eval(), fingerprint="model-a", capacity=1 << 16)
    assert first.hooks_installed

    buffer.poison_registration("model-a", "test")

    second = attach(Blocks(2.0).eval(), fingerprint="model-b", capacity=1 << 16)
    assert second.hooks_installed
    assert "model-b" in buffer.registrations


# --------------------------------------------------------------------------
# The server's own publication step: rollback is not always available
# --------------------------------------------------------------------------

def test_identity_publication_failure_never_exposes_an_unbound_ring_model(ring, monkeypatch):
    """Descriptor publication shares the real ring's post-mutation poison path."""
    from djinn.server.model_cache_v23 import ModelCacheV23
    from djinn.server.server import DjinnServer
    monkeypatch.setenv('GENIE_VMU_RING_THRESHOLD', '0')
    monkeypatch.setattr('djinn.server.resilient_model_handler._device_and_text_budget_gb',
                        lambda idx: (1, 1))
    cache = ModelCacheV23(vmu=SimpleNamespace(device=torch.device('cpu')))
    class FailedIdentity(dict):
        def __setitem__(self, key, value):
            raise ValueError('injected identity publication failure')
    cache._registration_identities = FailedIdentity()
    model = Blocks(1.).eval()
    identity = {'model_id': 'org/model', 'revision': 'a' * 40}
    assert not DjinnServer._publish_verified_registration(cache, FP, model, 'org/model', identity)
    assert FP in ring.registrations and FP in ring._poisoned_model_ids
    assert FP not in cache.models and cache.get_model(FP) is None
    assert cache.validate_cached_registration(FP, registration_identity=identity) is False
    with pytest.raises(RuntimeError, match='RING_REGISTRATION_POISONED'):
        model(torch.ones(1, 16))
