"""Exact resident sharing: byte accounting, selection and real continuation hooks.

CPU-only tests use real tensors and the existing named-region executor. Aliases
are storage identities, not Tensor identities or coincidentally equal values.
The mutation tests demonstrate discrimination for their named failure classes.
"""
import copy

import pytest
import torch

from fixtures import tiny_model
from regions import exercise
from djinn.backend.runtime.ring_buffer import WeightRingBuffer


def state(alias="exact"):
    base = torch.arange(49, dtype=torch.float32)
    embed = base[:48]
    if alias == "exact":
        head = embed.detach()
    elif alias == "equal":
        head = embed.clone()
    elif alias == "partial":
        head = base[1:49]
    elif alias == "parameter":
        embed = torch.nn.Parameter(embed)
        head = torch.nn.Parameter(embed.detach())
    else:
        raise AssertionError(alias)
    # Name order deliberately puts both non-layer names ahead of layers, as a
    # selection-before-packing adversary. No layer can gain from a late-only
    # accounting reduction: credit must enter the first-fit decision itself.
    return {"embed.weight": embed, "head.weight": head,
            **{f"layers.{i}.weight": torch.arange(64, dtype=torch.float32).reshape(8, 8) + i
               for i in range(9)}}


def register(mode, slots=1, policy="tail_layers", alias="exact"):
    ring = WeightRingBuffer(1232 + 256 * slots, "cpu", streaming_slots=slots,
                            slot_sizing="exact", residency_policy=policy,
                            resident_aliases=mode)
    return ring, ring.register_model("m", state(alias))


def layers(reg):
    return [b.block_name for b in reg.blocks if b.is_resident and b.block_name.startswith("layers.")]


def unique_payload(reg):
    intervals = {(a.offset, a.end_offset()) for a in reg.layer_allocations.values() if a.is_resident}
    return sum(end - start for start, end in intervals)


def test_default_environment_and_refusal(monkeypatch):
    monkeypatch.delenv("DJINN_RING_RESIDENT_ALIASES", raising=False)
    assert WeightRingBuffer(1, "cpu").resident_aliases == "separate"
    monkeypatch.setenv("DJINN_RING_RESIDENT_ALIASES", "exact")
    assert WeightRingBuffer(1, "cpu").resident_aliases == "exact"
    assert WeightRingBuffer(1, "cpu", resident_aliases="separate").resident_aliases == "separate"
    for invalid in ("value", False, 1):
        with pytest.raises(ValueError, match="resident_aliases"):
            WeightRingBuffer(1, "cpu", resident_aliases=invalid)


@pytest.mark.parametrize("slots", [1, 2, 3])
@pytest.mark.parametrize("policy", ["registration", "tail_layers"])
def test_same_cap_selection_and_physical_ledger(slots, policy):
    old, legacy = register("separate", slots, policy)
    new, exact = register("exact", slots, policy)
    assert old.capacity_bytes == new.capacity_bytes
    assert len(layers(legacy)) == 3 and len(layers(exact)) == 4
    assert layers(exact) == [f"layers.{i}" for i in (range(5, 9) if policy == "tail_layers" else range(4))]
    assert len(exact.layer_allocations) == len(legacy.layer_allocations) == 11
    assert exact.resident_alias_map == {"head.weight": "embed.weight"}
    assert exact.streaming_layout["resident_alias_map"] == exact.resident_alias_map
    assert exact.streaming_layout["resident_aliases"] == "exact"
    assert exact.resident_bytes == 2 * 192 + 4 * 256  # Logical names, not physical bytes.
    assert unique_payload(exact) == 192 + 4 * 256
    assert exact.streaming_layout["resident_unique_weight_bytes"] == unique_payload(exact)
    assert exact.streaming_layout["resident_alias_saved_bytes"] == 192
    assert exact.streaming_layout["resident_footprint_bytes"] == unique_payload(exact)
    assert legacy.streaming_layout["resident_alias_saved_bytes"] == 0
    assert legacy.streamed_bytes - exact.streamed_bytes == 256
    assert exact.streamed_bytes == sum(b.host_buffer.numel() for b in exact.blocks if not b.is_resident)
    assert exact.streamed_bytes == exact.streaming_layout["streamed_weight_bytes_per_pass"]
    spans = sorted({(a.offset, a.end_offset()) for a in exact.layer_allocations.values() if a.is_resident}
                   | {(s.offset, s.offset + s.capacity_bytes) for s in exact.streaming_slots})
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    assert spans[-1][1] <= new.capacity_bytes
    assert len(exact.streaming_slots) == slots


@pytest.mark.parametrize("alias", ["exact", "parameter"])
def test_distinct_tensor_objects_share_exact_resident_view(alias):
    ring, reg = register("exact", alias=alias)
    a, b = reg.layer_allocations["embed.weight"], reg.layer_allocations["head.weight"]
    assert a is not b and a.offset == b.offset
    x, y = ring.get_layer_view("m", "embed.weight"), ring.get_layer_view("m", "head.weight")
    assert x.data_ptr() == y.data_ptr()
    x[7] = -512
    assert y[7].item() == -512


@pytest.mark.parametrize("slots", [1, 2, 3])
def test_actual_late_head_order_changes_head_traffic_not_layer_count(slots):
    registrations = []
    for mode in ("separate", "exact"):
        sd = state()
        sd["head.weight"] = sd.pop("head.weight")  # Actual OPT head is last.
        ring = WeightRingBuffer(1232 + 256 * slots, "cpu", streaming_slots=slots,
                                slot_sizing="exact", residency_policy="tail_layers",
                                resident_aliases=mode)
        registrations.append(ring.register_model("m", sd))
    legacy, exact = registrations
    assert layers(legacy) == layers(exact) == [f"layers.{i}" for i in range(5, 9)]
    assert not legacy.layer_allocations["head.weight"].is_resident
    assert exact.layer_allocations["head.weight"].is_resident
    assert exact.layer_allocations["head.weight"].offset == exact.layer_allocations["embed.weight"].offset
    assert legacy.streamed_bytes - exact.streamed_bytes == 192
    assert legacy.streaming_layout["resident_footprint_bytes"] == exact.streaming_layout["resident_footprint_bytes"]


@pytest.mark.parametrize("kind", ["negative", "conjugate"])
def test_logical_view_bits_refuse_before_copy(kind):
    sd = state()
    if kind == "negative":
        sd["head.weight"] = torch._neg_view(sd["embed.weight"])
    else:
        sd["embed.weight"] = sd["embed.weight"].to(torch.complex64) + 1j
        sd["head.weight"] = sd["embed.weight"].conj()
    ring = WeightRingBuffer(1500, "cpu", streaming_slots=1, slot_sizing="exact",
                            resident_aliases="exact")
    before = ring.buffer.clone()
    with pytest.raises(ValueError, match="view bits"):
        ring.register_model("m", sd)
    assert not ring.registrations and torch.equal(before, ring.buffer)


@pytest.mark.parametrize("alias", ["equal", "partial"])
def test_nonaliases_are_not_merged(alias):
    ring, reg = register("exact", alias=alias)
    assert not reg.resident_alias_map and len(layers(reg)) == 3
    assert reg.streaming_layout["resident_alias_saved_bytes"] == 0
    x, y = ring.get_layer_view("m", "embed.weight"), ring.get_layer_view("m", "head.weight")
    before = y.clone()
    x.fill_(-512)
    assert torch.equal(y, before)


def test_equal_pointer_different_shape_stride_and_dtype_not_merged():
    base = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    sd = {"a.weight": base, "b.weight": base.T, "c.weight": base.reshape(16),
          "d.weight": base.view(torch.int32)}
    ring = WeightRingBuffer(192, "cpu", streaming_slots=1, slot_sizing="exact",
                            resident_aliases="exact")
    assert not ring._exact_resident_aliases(sd, list(sd))
    reg = ring.register_model("m", sd)
    assert not reg.resident_alias_map
    assert len({a.offset for a in reg.layer_allocations.values() if a.is_resident}) == 2
    for name, tensor in sd.items():
        if reg.layer_allocations[name].is_resident:
            assert torch.equal(ring.get_layer_view("m", name), tensor)


@pytest.mark.parametrize("where", ["layer", "nonlayer"])
def test_cross_numbered_layer_alias_refuses_before_copy(where):
    sd = state()
    sd["layers.2.weight"] = sd["layers.0.weight"] if where == "layer" else sd["embed.weight"]
    ring = WeightRingBuffer(1500, "cpu", streaming_slots=1, slot_sizing="exact",
                            resident_aliases="exact")
    before = ring.buffer.clone()
    with pytest.raises(ValueError, match="cross-numbered-layer"):
        ring.register_model("m", sd)
    assert not ring.registrations and torch.equal(before, ring.buffer)


def test_streamed_alias_is_not_collapsed_into_resident_allocation():
    shared = torch.arange(16, dtype=torch.float32)
    sd = {"embed.weight": shared,
          "layers.0.weight": torch.ones(64),
          "head.weight": shared.detach(), "head.bias": torch.ones(64)}
    ring = WeightRingBuffer(384, "cpu", streaming_slots=1, slot_sizing="exact",
                            resident_aliases="exact")
    reg = ring.register_model("m", sd)
    assert reg.layer_allocations["embed.weight"].is_resident
    assert not reg.layer_allocations["head.weight"].is_resident
    assert reg.layer_allocations["head.weight"].offset == -1
    assert not reg.resident_alias_map
    head = next(b for b in reg.blocks if b.block_name == "head")
    assert head.host_buffer.numel() == 320
    assert torch.equal(head.host_buffer[:64].view(torch.float32), shared)


def test_streamed_canonical_does_not_prevent_later_resident_alias():
    shared = torch.arange(16, dtype=torch.float32)
    sd = {"embed.weight": shared, "embed.bias": torch.ones(64),
          "layers.0.weight": torch.ones(64), "head.weight": shared.detach()}
    ring = WeightRingBuffer(384, "cpu", streaming_slots=1, slot_sizing="exact",
                            resident_aliases="exact")
    reg = ring.register_model("m", sd)
    assert not reg.layer_allocations["embed.weight"].is_resident
    assert reg.layer_allocations["head.weight"].is_resident
    assert not reg.resident_alias_map
    assert torch.equal(ring.get_layer_view("m", "head.weight"), shared)


def test_fully_resident_exact_policy_refuses_before_write():
    ring = WeightRingBuffer(4096, "cpu", resident_aliases="exact")
    shared = torch.arange(48, dtype=torch.float32)
    before = ring.buffer.clone()
    with pytest.raises(ValueError, match="require fractional residency"):
        ring.register_model("m", {"embed.weight": shared, "head.weight": shared.detach()})
    assert not ring.registrations and torch.equal(before, ring.buffer)


def test_deduplicated_all_resident_fractional_geometry_refuses_before_write():
    shared = torch.arange(16, dtype=torch.float32)
    sd = {f"block{i}.weight": shared.detach() for i in range(5)}
    ring = WeightRingBuffer(192, "cpu", streaming_slots=1, slot_sizing="exact",
                            resident_aliases="exact")
    before = ring.buffer.clone()
    with pytest.raises(ValueError, match="at least one streamed block"):
        ring.register_model("m", sd)
    assert not ring.registrations and torch.equal(before, ring.buffer)


@pytest.mark.parametrize("operation", ["evict", "restore", "defrag"])
def test_unsupported_whole_model_lifecycle_refuses_before_mutation(operation):
    ring, reg = register("exact")
    before = ring.buffer.clone()
    offsets = {name: a.offset for name, a in reg.layer_allocations.items()}
    initial = (reg.state, reg.swap_timestamp)
    with pytest.raises(RuntimeError, match="whole-model"):
        if operation == "evict":
            ring.evict_model("m")
        elif operation == "restore":
            ring.restore_model("m", {})
        else:
            ring._defragment()
    assert (reg.state, reg.swap_timestamp) == initial
    assert {name: a.offset for name, a in reg.layer_allocations.items()} == offsets
    assert torch.equal(before, ring.buffer)


@pytest.mark.parametrize("slots", [1, 2, 3])
@pytest.mark.parametrize("policy", ["registration", "tail_layers"])
@pytest.mark.parametrize("resident_blocks", [0, 3])
def test_real_full_suffix_repeat_lifetimes(monkeypatch, slots, policy, resident_blocks):
    monkeypatch.setenv("DJINN_RING_RESIDENT_ALIASES", "exact")
    model = tiny_model("opt", 7)
    model.model.decoder.layers = torch.nn.ModuleList(
        [copy.deepcopy(model.model.decoder.layers[i % 3]) for i in range(9)])
    model.config.num_hidden_layers = 9
    model.eval()
    rows, _ = exercise("opt", slots, model=model, resident_blocks=resident_blocks,
                       residency_policy=policy, cuts=(1, 7, 4))
    assert len(rows) == 9 and all(all(row["checks"].values()) for row in rows)


def test_selection_test_rejects_late_only_alias_credit(monkeypatch):
    original = WeightRingBuffer._resident_block_indices
    def no_credit(self, *args):
        prior = self.resident_aliases
        self.resident_aliases = "separate"
        try:
            return original(self, *args)
        finally:
            self.resident_aliases = prior
    monkeypatch.setattr(WeightRingBuffer, "_resident_block_indices", no_credit)
    with pytest.raises(AssertionError):
        test_same_cap_selection_and_physical_ledger(1, "tail_layers")


def test_alias_test_rejects_noop_policy(monkeypatch):
    monkeypatch.setattr(WeightRingBuffer, "_exact_resident_aliases", lambda *a, **k: {})
    with pytest.raises(AssertionError):
        test_distinct_tensor_objects_share_exact_resident_view("exact")


def test_nonalias_test_rejects_value_equality_merge(monkeypatch):
    monkeypatch.setattr(WeightRingBuffer, "_exact_resident_aliases",
                        lambda *a, **k: {"head.weight": "embed.weight"})
    with pytest.raises(AssertionError):
        test_nonaliases_are_not_merged("equal")
