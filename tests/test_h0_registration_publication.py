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

def test_identity_binding_failure_reports_itself_not_the_rollback_refusal():
    """A ring-backed entry cannot be retired by ordinary unregistration.

    `_publish_verified_registration` rolls back by calling `unregister_model`,
    which refuses ring-backed entries: their shared registration and
    outstanding views outlive the cache entry. That refusal used to replace the
    binding failure being handled, so the service reported
    RING_RETIREMENT_UNSUPPORTED for what was actually a descriptor problem.
    """
    import torch as _torch
    from djinn.backend.runtime.unified_vmu import TextSegment
    from djinn.server.model_cache_v23 import ModelCacheV23
    from djinn.server.server import DjinnServer

    class LocalVMU:
        def __init__(self):
            self.device = _torch.device("cpu")
            self.text_segment = TextSegment(1 << 20, self.device)

        def load_model_to_text(self, key, state):
            return self.text_segment.load_model_weights(key, state)

        def unload_model_from_text(self, key):
            return self.text_segment.unload_model(key)

    available = _torch.cuda.is_available
    _torch.cuda.is_available = lambda: False
    try:
        cache = ModelCacheV23(LocalVMU())
        model = nn.Linear(2, 2).eval()
        identity = {"model_id": "org/model", "revision": "a" * 40}

        def refuse(*args, **kwargs):
            raise ValueError("injected bind failure")

        cache.bind_registration_identity = refuse
        # Mark the entry ring-backed the way attach_ring_streaming does, so
        # ordinary retirement refuses it during rollback.
        real_register = cache.register_model

        def register_as_ring(fingerprint, m, model_id=None):
            ok = real_register(fingerprint, m, model_id)
            m._djinn_ring_streaming = object()
            return ok

        cache.register_model = register_as_ring

        with pytest.raises(ValueError, match="injected bind failure"):
            DjinnServer._publish_verified_registration(
                cache, "ring-fp", model, "org/model", identity,
            )
        # Verified content stays published; the descriptor stays unbound, so a
        # later descriptor-bearing registration refuses rather than reuses it.
        assert cache.get_model("ring-fp") is model
        assert cache.validate_cached_registration(
            "ring-fp", registration_identity=identity
        ) is False
    finally:
        _torch.cuda.is_available = available
