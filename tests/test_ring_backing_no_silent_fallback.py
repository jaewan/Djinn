"""The wire ring must never silently take a private slab beside a Text segment.

`TextSegment.reserve_tail` raises RuntimeError when the Text budget cannot fit
the request. `attach_ring_streaming` used to catch that alongside the
"no VMU on this device" errors and fall through to a private allocation. On a
card that HAS a Text segment this double-books the Text budget -- two windows of
the same size, which no per-component ledger reveals, and which is the same
double-allocation defect that was fixed in RingBufferModelCache and then
remained reachable through the wire path.

The distinction that matters:
  * no VMU at all      -> a private slab is correct; nothing to double-book
  * VMU present, reservation fails -> fatal; never quietly allocate beside it
"""
import pytest
import torch

from djinn.backend.runtime.ring_buffer import WeightRingBuffer


class _FullTextSegment:
    """A Text segment that exists but has no room left."""
    def reserve_tail(self, size_bytes, name=""):
        raise RuntimeError(
            f"Text Segment cannot reserve {size_bytes} bytes for {name!r}: only 0 free"
        )


class _RoomyTextSegment:
    def __init__(self, nbytes, device):
        self._buf = torch.zeros(nbytes, dtype=torch.uint8, device=device)
    def reserve_tail(self, size_bytes, name=""):
        return self._buf[:size_bytes]


def _attach(monkeypatch, segment_or_exc, capacity=1 << 20, device="cpu"):
    import djinn.server.ring_buffer_model_cache as rbmc

    monkeypatch.setattr(rbmc, "_SHARED_RING", {}, raising=False)

    class _VMU:
        def __init__(self, seg): self.text_segment = seg

    def fake_get_vmu(idx):
        if isinstance(segment_or_exc, Exception):
            raise segment_or_exc
        return _VMU(segment_or_exc)

    import djinn.backend.runtime.unified_vmu as vmu_mod
    monkeypatch.setattr(vmu_mod, "get_vmu", fake_get_vmu)

    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    return rbmc.attach_ring_streaming(
        model=model, fingerprint="fp", device=device, capacity_bytes=capacity
    )


def test_failed_reservation_beside_a_live_text_segment_is_fatal(monkeypatch):
    with pytest.raises(RuntimeError, match="cannot reserve"):
        _attach(monkeypatch, _FullTextSegment())


def test_absent_vmu_allows_a_private_slab(monkeypatch):
    hooks = _attach(monkeypatch, ImportError("no unified_vmu here"))
    assert hooks.ring_buffer.backing == "private"


def test_reservation_success_reports_vmu_backing(monkeypatch):
    seg = _RoomyTextSegment(1 << 21, "cpu")
    hooks = _attach(monkeypatch, seg)
    assert hooks.ring_buffer.backing == "vmu_text_tail"


def test_require_vmu_refuses_the_private_slab(monkeypatch):
    import djinn.server.ring_buffer_model_cache as rbmc
    monkeypatch.setattr(rbmc, "REQUIRE_VMU_RING", True)
    with pytest.raises(RuntimeError, match="DJINN_RING_REQUIRE_VMU"):
        _attach(monkeypatch, ImportError("no unified_vmu here"))


def test_backing_distinguishes_the_two_allocations():
    """The property must reflect the actual slab, not the caller's intent."""
    ext = torch.zeros(1 << 20, dtype=torch.uint8)
    assert WeightRingBuffer(
        capacity_bytes=1 << 20, device="cpu", external_buffer=ext
    ).backing == "vmu_text_tail"
    assert WeightRingBuffer(
        capacity_bytes=1 << 20, device="cpu"
    ).backing == "private"
