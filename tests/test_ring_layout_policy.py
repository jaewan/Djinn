"""Executable registration/binding checks for the bounded slot-layout pilot.

No checkpoints or downloads. CPU tests drive the actual ring, streamer and
hooks, not a copied implementation. CUDA cases additionally exercise event
ordering and repeated pass reuse against an independent resident module.
"""
import copy

import pytest
import torch

from djinn.backend.runtime.ring_buffer import RING_ALIGNMENT, WeightRingBuffer
from djinn.backend.runtime.weight_hooks import RingBufferHookManager
from djinn.backend.runtime.weight_streamer import WeightStreamer


class Stack(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Linear(16, 16) for _ in range(9)])

    def forward(self, x):
        for layer in self.layers:
            x = torch.tanh(layer(x))
        return x


def register(slots=3, sizing="legacy", capacity=5440):
    torch.manual_seed(182)
    model = Stack().eval()
    ring = WeightRingBuffer(capacity, "cpu", streaming_slots=slots, slot_sizing=sizing)
    reg = ring.register_model("m", model.state_dict())
    return model, ring, reg


@pytest.mark.parametrize("bad", [0, 4, -1, "oops", "2.5", 2.5, True])
def test_invalid_count_refused_before_allocation(bad):
    with pytest.raises(ValueError, match="streaming_slots"):
        WeightRingBuffer(128, "cpu", streaming_slots=bad)


def test_invalid_sizing_refused():
    with pytest.raises(ValueError, match="slot_sizing"):
        WeightRingBuffer(128, "cpu", slot_sizing="optimistic")


def test_environment_and_explicit_override(monkeypatch):
    monkeypatch.setenv("DJINN_RING_STREAMING_SLOTS", "2")
    monkeypatch.setenv("DJINN_RING_SLOT_SIZING", "exact")
    ring = WeightRingBuffer(5440, "cpu")
    assert (ring.requested_streaming_slots, ring.slot_sizing) == (2, "exact")
    explicit = WeightRingBuffer(5440, "cpu", streaming_slots=3, slot_sizing="legacy")
    assert (explicit.requested_streaming_slots, explicit.slot_sizing) == (3, "legacy")


def test_default_remains_three_legacy_slots(monkeypatch):
    monkeypatch.delenv("DJINN_RING_STREAMING_SLOTS", raising=False)
    monkeypatch.delenv("DJINN_RING_SLOT_SIZING", raising=False)
    ring = WeightRingBuffer(5440, "cpu")
    reg = ring.register_model("m", Stack().state_dict())
    assert len(reg.streaming_slots) == 3
    assert reg.streaming_slots[0].capacity_bytes == 1200
    assert reg.resident_bytes == 1088


def test_exact_two_slots_really_reduce_transfers_at_equal_capacity():
    _, legacy, old = register()
    _, exact, new = register(2, "exact")
    assert exact.capacity_bytes == legacy.capacity_bytes
    assert new.resident_bytes == 3 * 1088
    assert old.resident_bytes == 1088
    assert new.streamed_bytes == old.streamed_bytes - 2 * 1088
    assert len(new.streaming_slots) == 2
    assert new.streaming_slots[0].capacity_bytes == 1088


@pytest.mark.parametrize("slots", [1, 2, 3])
@pytest.mark.parametrize("sizing", ["legacy", "exact"])
def test_layout_ledger_and_nonoverlap(slots, sizing):
    _, ring, reg = register(slots, sizing)
    ledger = reg.streaming_layout
    assert sum(ledger[k] for k in
               ("resident_footprint_bytes", "staging_bytes", "unused_bytes")) == ring.capacity_bytes
    assert ledger["streamed_weight_bytes_per_pass"] == sum(
        b.total_bytes for b in reg.blocks if not b.is_resident)
    ranges = [(a.offset, a.end_offset()) for a in reg.layer_allocations.values() if a.is_resident]
    ranges += [(s.offset, s.offset + s.capacity_bytes) for s in reg.streaming_slots]
    ranges.sort()
    assert all(start % RING_ALIGNMENT == 0 and 0 <= start < end <= ring.capacity_bytes
               for start, end in ranges)
    assert all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:]))
    assert max(b.total_bytes for b in reg.blocks if not b.is_resident) <= min(
        s.capacity_bytes for s in reg.streaming_slots)


def test_tight_capacity_reports_actual_pool_and_zero_refuses():
    _, _, reg = register(3, "exact", capacity=1088)
    assert reg.streaming_layout["requested_slots"] == 3
    assert reg.streaming_layout["allocated_slots"] == 1
    with pytest.raises(RuntimeError, match="cannot hold a single"):
        register(3, "exact", capacity=1087)


def test_resident_padding_cannot_steal_slot():
    # Each block has two 4-byte tensors, separately aligned on the resident
    # path. Raw-byte budgeting would admit blocks whose footprint does not fit.
    state = {f"layers.{i}.{p}": torch.tensor([float(i)])
             for i in range(16) for p in ("weight", "bias")}
    ring = WeightRingBuffer(96, "cpu", streaming_slots=2, slot_sizing="exact")
    reg = ring.register_model("m", state)
    assert len(reg.streaming_slots) == 2
    assert reg.streaming_slots[-1].offset + 16 <= 96
    assert reg.streaming_layout["resident_footprint_bytes"] == 64


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("slots", [1, 2, 3])
@pytest.mark.parametrize("sizing", ["legacy", "exact"])
def test_production_hooks_repeated_passes_match_resident(device, slots, sizing, monkeypatch):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    monkeypatch.delenv("DJINN_PREFETCH_LOOKAHEAD", raising=False)
    torch.manual_seed(817)
    model = Stack().eval()
    oracle = copy.deepcopy(model).to(device).eval()
    ring = WeightRingBuffer(5440, device, streaming_slots=slots, slot_sizing=sizing)
    reg = ring.register_model("m", model.state_dict())
    streamer = WeightStreamer(ring, device=torch.device(device))
    hooks = RingBufferHookManager(model, ring, "m", streamer=streamer)
    hooks.install_hooks()
    assert reg.streamed_bytes > 0
    assert len(reg.streaming_slots) == slots
    with torch.no_grad():
        for _ in range(6):
            x = torch.randn(7, 16, device=device)
            expected = oracle(x)
            before = streamer.stats["total_bytes_prefetched"]
            actual = model(x)
            assert torch.equal(actual, expected), (actual - expected).abs().max().item()
            assert streamer.stats["total_bytes_prefetched"] > before
    hooks.remove_hooks()
