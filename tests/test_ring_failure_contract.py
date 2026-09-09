"""Exercise failure boundaries using real CPU/GPU ring hooks, not a copied loop."""
import copy

import pytest
import torch

from djinn.backend.runtime.ring_buffer import WeightRingBuffer
from djinn.backend.runtime.weight_hooks import RingBufferHookManager
from djinn.backend.runtime.weight_streamer import WeightStreamer


class Stack(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(8)])

    def forward(self, x):
        for layer in self.layers:
            x = torch.tanh(layer(x))
        return x


@pytest.fixture(params=["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
def rig(request):
    device = request.param
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(7209)
    model = Stack().eval()
    oracle = copy.deepcopy(model).to(device)
    ring = WeightRingBuffer(320, device, streaming_slots=2, slot_sizing="exact")
    reg = ring.register_model("m", model.state_dict())
    streamer = WeightStreamer(ring, device=torch.device(device))
    hooks = RingBufferHookManager(model, ring, "m", streamer=streamer)
    hooks.install_hooks()
    x = torch.randn(1, 4, device=device)
    with torch.no_grad():
        assert torch.equal(model(x), oracle(x))
    yield model, oracle, ring, reg, streamer, hooks, x
    hooks.remove_hooks()


def test_missing_host_backing_refuses_and_repair_recovers(rig):
    model, oracle, ring, reg, streamer, hooks, x = rig
    block = next(b for b in reg.blocks if not b.is_resident)
    saved = block.host_buffer
    block.host_buffer = None
    try:
        with torch.no_grad(), pytest.raises(RuntimeError, match="RING_PREFETCH_FAILED"):
            model(x)
    finally:
        block.host_buffer = saved
    with torch.no_grad():
        assert torch.equal(model(x), oracle(x))


def test_failed_fallback_cannot_execute_with_stale_bindings(rig, monkeypatch):
    model, oracle, ring, reg, streamer, hooks, x = rig
    monkeypatch.setattr(streamer, "prefetch_block", lambda *args: None)
    with torch.no_grad(), pytest.raises(RuntimeError, match="RING_PREFETCH_FAILED"):
        model(x)


@pytest.mark.parametrize("defect", ["missing_model", "negative_block", "no_slots", "short_host"])
def test_prefetch_invalid_metadata_refused_before_ring_mutation(rig, defect):
    model, oracle, ring, reg, streamer, hooks, x = rig
    block = next(b for b in reg.blocks if not b.is_resident)
    reg.block_to_slot.clear()
    model_id, block_id = "m", block.block_idx
    if defect == "missing_model":
        model_id = "absent"
    elif defect == "negative_block":
        block_id = -1
    elif defect == "no_slots":
        reg.streaming_slots = []
    elif defect == "short_host":
        block.host_buffer = block.host_buffer[:1]
    before = ring.buffer.clone()
    mapping = dict(reg.block_to_slot)
    with pytest.raises(RuntimeError, match="RING_PREFETCH_FAILED"):
        streamer.prefetch_block(model_id, block_id)
    assert torch.equal(before, ring.buffer)
    assert reg.block_to_slot == mapping


@pytest.mark.parametrize("child", [False, True])
def test_state_dict_refuses_staging_views_including_direct_submodule(rig, child):
    model, oracle, ring, reg, streamer, hooks, x = rig
    target = model.layers[2] if child else model
    with pytest.raises(RuntimeError, match="RING_STATE_DICT_UNSUPPORTED"):
        target.state_dict()
    # Removing execution hooks does not turn stale views back into weights.
    hooks.remove_hooks()
    with pytest.raises(RuntimeError, match="RING_STATE_DICT_UNSUPPORTED"):
        target.state_dict()


def test_resident_only_state_dict_remains_ordinary():
    model = Stack().eval()
    expected = copy.deepcopy(model.state_dict())
    ring = WeightRingBuffer(2048, "cpu")
    ring.register_model("m", model.state_dict())
    hooks = RingBufferHookManager(model, ring, "m")
    hooks.install_hooks()
    assert all(torch.equal(model.state_dict()[k], v) for k, v in expected.items())
    hooks.remove_hooks()
