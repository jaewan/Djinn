"""Tied weights must survive a resident/streamed split across forwards."""
import copy

import pytest
import torch

from djinn.backend.runtime.ring_buffer import WeightRingBuffer
from djinn.backend.runtime.weight_hooks import RingBufferHookManager
from djinn.backend.runtime.weight_registry import WeightNameRegistry
from djinn.backend.runtime.weight_streamer import WeightStreamer


class TiedStack(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Linear(16, 16, bias=False)
        # Ten makes the streamed head reuse a slot that the next pass's initial
        # prefetch overwrites, including the two-slot OPT failure geometry.
        self.layers = torch.nn.ModuleList([torch.nn.Linear(16, 16) for _ in range(10)])
        self.head = torch.nn.Linear(16, 16, bias=False)
        self.head.weight = self.embed.weight

    def forward(self, x):
        x = self.embed(x)
        for layer in self.layers:
            x = torch.tanh(layer(x))
        return self.head(x)


def test_registry_detects_same_parameter_under_two_names():
    registry = WeightNameRegistry(TiedStack())
    assert registry.tied_weights['head.weight'] == 'embed.weight'


@pytest.mark.parametrize('slots', [1, 2, 3])
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda:0', marks=pytest.mark.gpu)])
def test_tied_mixed_residency_repeated_forward(slots, device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    torch.manual_seed(83)
    model = TiedStack().eval()
    oracle = copy.deepcopy(model).to(device).eval()
    ring = WeightRingBuffer(5440, device, streaming_slots=slots, slot_sizing='exact')
    reg = ring.register_model('t', model.state_dict())
    assert reg.layer_allocations['embed.weight'].is_resident
    assert not reg.layer_allocations['head.weight'].is_resident
    streamer = WeightStreamer(ring, device=torch.device(device))
    hooks = RingBufferHookManager(model, ring, 't', streamer=streamer)
    hooks.install_hooks()
    assert model.head.weight is model.embed.weight
    with torch.no_grad():
        for i in range(5):
            x = torch.randn(4, 16, device=device)
            got = model(x)
            want = oracle(x)
            assert torch.equal(got, want), (i, (got - want).abs().max().item())
            assert model.head.weight is model.embed.weight
    hooks.remove_hooks()
