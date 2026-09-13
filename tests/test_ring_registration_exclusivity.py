"""Fractional layouts own the window, including slots outside resident ranges.

Small CPU tensors drive the production registrar. Negative cases must fail
before touching existing buffer bytes, metadata or allocation statistics.
"""
import copy

import pytest
import torch

from djinn.backend.runtime.ring_buffer import ModelState, WeightRingBuffer


def weights(oversized, value):
    count = 12 if oversized else 1
    return {f"model.layers.{i}.weight": torch.full((4, 4), value)
            for i in range(count)}


@pytest.mark.parametrize("first_big,second_big", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("state", list(ModelState))
def test_conflict_refused_before_mutation(first_big, second_big, state):
    ring = WeightRingBuffer(512, "cpu", streaming_slots=2, slot_sizing="exact")
    first = ring.register_model("a", weights(first_big, 1.0))
    first.state = state  # Flags do not retire outstanding views or slot ownership.
    before_bytes = ring.buffer.clone()
    before_stats = copy.deepcopy(ring.stats)
    before_offset = ring._global_allocation_offset
    before_layout = copy.deepcopy(first.streaming_layout)
    with pytest.raises(RuntimeError, match="RING_EXCLUSIVE_STREAMING"):
        ring.register_model("b", weights(second_big, 2.0))
    assert torch.equal(ring.buffer, before_bytes)
    assert list(ring.registrations) == ["a"]
    assert ring.registrations["a"] is first
    assert first.state == state
    assert first.streaming_layout == before_layout
    assert ring.stats == before_stats
    assert ring._global_allocation_offset == before_offset


@pytest.mark.parametrize("oversized", [False, True])
def test_verified_same_identity_reuses_registration_without_writing(oversized):
    """Reuse is content-bound, and a refusal must not touch the ring.

    This previously registered 1.0 and then 9.0 under one id and asserted the
    second call reused the first registration -- i.e. it asserted the
    wrong-weight reuse itself, under the name "same identity". A second model
    is now refused; the no-write property it was really protecting is kept, and
    genuine idempotent re-registration is expressed by matching digests.
    """
    ring = WeightRingBuffer(512, "cpu", streaming_slots=2, slot_sizing="exact")
    reg = ring.register_model("a", weights(oversized, 1.0), content_digest="d1")
    before = ring.buffer.clone()

    assert ring.register_model("a", weights(oversized, 1.0),
                               content_digest="d1") is reg
    assert torch.equal(ring.buffer, before)

    with pytest.raises(RuntimeError, match="RING_REGISTRATION_IDENTITY_CONFLICT"):
        ring.register_model("a", weights(oversized, 9.0), content_digest="d9")
    assert torch.equal(ring.buffer, before)

    with pytest.raises(RuntimeError, match="RING_REGISTRATION_UNVERIFIED"):
        ring.register_model("a", weights(oversized, 9.0))
    assert torch.equal(ring.buffer, before)


def test_two_fully_resident_models_retain_disjoint_correct_views():
    ring = WeightRingBuffer(512, "cpu")
    a = ring.register_model("a", weights(False, 1.0))
    b = ring.register_model("b", weights(False, 2.0))
    assert a.buffer_end_offset <= b.buffer_start_offset
    assert torch.equal(ring.get_layer_view("a", "model.layers.0.weight"),
                       weights(False, 1.0)["model.layers.0.weight"])
    assert torch.equal(ring.get_layer_view("b", "model.layers.0.weight"),
                       weights(False, 2.0)["model.layers.0.weight"])
