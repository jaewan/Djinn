"""Resident tensors must point at their ring views before the first forward.

`WeightRingBuffer` receives a *state_dict*, not modules: both registration paths
(`_register_fully_resident` and `_register_with_fractional_residency`) copy
resident weights INTO the ring and neither can repoint the model's parameters.
Only the streamed path rebinds, and it does so per forward, to a slot view.

The gap was invisible while `HybridExecutor._ensure_model_on_gpu` moved the whole
model onto the device -- the placement streaming exists to avoid. Once that move
was skipped for ring-registered models, resident tensors stayed on the host and
OPT-30B failed in the embedding lookup: "index is on cuda:0, different from other
tensors on cpu".

The oracle here is VALUES AND ALIASING, not a count of bindings. A count cannot
distinguish a real rebind from a no-op, and it is actively misleading for tied
weights: two names can address one Parameter, so "2 bindings" may mean one object
was bound twice. What must hold is that the parameter reads through ring storage
and still carries the right values.
"""
import pytest
import threading
import torch
import torch.nn as nn

from djinn.backend.runtime.ring_buffer import LayerAllocation, ModelRegistration
from djinn.backend.runtime.weight_hooks import RingBufferHookManager


class _FakeRing:
    """Only what binding touches: a byte buffer and a registration table."""

    def __init__(self, nbytes):
        self.buffer = torch.zeros(nbytes, dtype=torch.uint8)
        self.registrations = {}
        self.lock = threading.RLock()

    def set_tied_weights(self, model_id, tied_weights):
        self.registrations[model_id].tied_weights = tied_weights


class _Tied(nn.Module):
    """OPT ties lm_head to the input embedding; the pattern is reproduced here."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(4, 2)
        self.head = nn.Linear(2, 4, bias=False)
        self.head.weight = self.embed.weight


def _alloc(name, offset, tensor, resident=True):
    return LayerAllocation(
        layer_name=name, layer_idx=0, offset=offset,
        size_bytes=tensor.numel() * tensor.element_size(),
        dtype=tensor.dtype, shape=tuple(tensor.shape), is_resident=resident,
    )


def _ring_view(ring, allocation):
    return ring.buffer[
        allocation.offset : allocation.end_offset()
    ].view(allocation.dtype).view(allocation.shape)


def _manager(model, allocations, blocks=()):
    """Build a manager over a ring that already holds the weights, as register_model does."""
    reg = ModelRegistration(model_id="m")
    reg.layer_allocations = allocations
    reg.blocks = list(blocks)
    ring = _FakeRing(max(a.end_offset() for a in allocations.values()
                         if a.offset >= 0) + 64)
    ring.registrations["m"] = reg
    named = dict(model.named_parameters(remove_duplicate=False))
    named.update(dict(model.named_buffers(remove_duplicate=False)))
    for name, allocation in allocations.items():
        if allocation.offset >= 0 and name in named:
            _ring_view(ring, allocation).copy_(named[name].detach())
    return RingBufferHookManager(model=model, ring_buffer=ring, model_id="m")


def _in_ring(tensor, ring) -> bool:
    base = ring.buffer.data_ptr()
    return base <= tensor.data_ptr() < base + ring.buffer.numel()


def _bound_view(tensor, mgr, allocations):
    """The ring view the tensor was actually bound to, found by address."""
    for allocation in allocations.values():
        if allocation.offset < 0:
            continue
        view = _ring_view(mgr.ring_buffer, allocation)
        if view.data_ptr() == tensor.data_ptr():
            return view
    return None


# --- streaming registration (blocks present) -------------------------------

def test_resident_tensor_reads_through_ring_storage():
    model = _Tied()
    original = model.embed.weight.detach().clone()
    allocations = {"embed.weight": _alloc("embed.weight", 0, model.embed.weight)}
    mgr = _manager(model, allocations)

    mgr._bind_resident_params()

    assert _in_ring(model.embed.weight, mgr.ring_buffer), (
        "resident tensor does not point into ring storage, so it is not resident "
        "in the ring at all"
    )
    assert torch.equal(model.embed.weight.detach(), original), (
        "binding changed the parameter's values"
    )
    # The decisive check: mutate the ring, and the parameter must see it.
    view = _bound_view(model.embed.weight, mgr, allocations)
    view.copy_(torch.full_like(view, 7.0))
    assert torch.equal(model.embed.weight.detach(), torch.full_like(original, 7.0)), (
        "parameter does not alias ring storage; it holds an independent copy"
    )


def test_tied_weight_aliasing_survives_binding():
    """Both names must still be one object, reading through the ring."""
    model = _Tied()
    original = model.embed.weight.detach().clone()
    allocations = {
        "embed.weight": _alloc("embed.weight", 0, model.embed.weight),
        "head.weight": _alloc("head.weight", 32, model.head.weight),
    }
    assert "head.weight" not in dict(model.named_parameters()), (
        "fixture no longer exercises the tied case"
    )
    mgr = _manager(model, allocations)

    mgr._bind_resident_params()

    assert model.head.weight is model.embed.weight, (
        "binding broke the tie between lm_head and the input embedding"
    )
    assert _in_ring(model.embed.weight, mgr.ring_buffer)
    assert torch.equal(model.embed.weight.detach(), original), (
        "a tied parameter ended up bound to storage holding the wrong values"
    )
    view = _bound_view(model.embed.weight, mgr, allocations)
    view.copy_(torch.full_like(view, 3.0))
    expected = torch.full_like(original, 3.0)
    assert torch.equal(model.embed.weight.detach(), expected)
    assert torch.equal(model.head.weight.detach(), expected), (
        "the two tied names no longer read the same storage"
    )


def test_streamed_allocations_are_left_alone():
    """Streamed tensors are bound per forward, to a slot -- not here."""
    model = _Tied()
    allocations = {
        "embed.weight": _alloc("embed.weight", 0, model.embed.weight),
        "head.weight": _alloc("head.weight", -1, model.head.weight, resident=False),
    }
    mgr = _manager(model, allocations)
    mgr._bind_resident_params()
    # Only the resident allocation may be bound; the streamed one has no fixed
    # offset and end_offset() raises for it.
    assert _in_ring(model.embed.weight, mgr.ring_buffer)


def test_missing_resident_tensor_refuses():
    model = _Tied()
    allocations = {"absent.weight": _alloc("absent.weight", 0, model.embed.weight)}
    mgr = _manager(model, allocations)
    with pytest.raises(RuntimeError, match="no matching parameter or buffer"):
        mgr._bind_resident_params()


# --- all-resident registration (blocks EMPTY) ------------------------------
# install_hooks() returns early when nothing streams. Binding must already have
# happened at that point, because attach_ring_streaming marks the model either
# way and the executor then skips parameter placement.

def test_all_resident_registration_binds_before_early_return():
    model = _Tied()
    original = model.embed.weight.detach().clone()
    allocations = {
        "embed.weight": _alloc("embed.weight", 0, model.embed.weight),
        "head.weight": _alloc("head.weight", 32, model.head.weight),
    }
    mgr = _manager(model, allocations, blocks=())      # nothing streams

    mgr.install_hooks()

    assert mgr.streaming_active is False, "fixture must exercise the fits-resident path"
    assert mgr.hooks_installed is True
    assert _in_ring(model.embed.weight, mgr.ring_buffer), (
        "a model that fits the ring had its weights copied into GPU ring storage "
        "while its parameters still pointed at host memory; with the executor's "
        "placement skipped for ring-registered models, the forward fails on a "
        "device mismatch"
    )
    view = _bound_view(model.embed.weight, mgr, allocations)
    view.copy_(torch.full_like(view, 5.0))
    assert torch.equal(model.embed.weight.detach(), torch.full_like(original, 5.0))
