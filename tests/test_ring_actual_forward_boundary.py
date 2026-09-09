"""A late-executing norm must not be mistaken for a new model forward."""
import copy

import pytest
import torch

from djinn.backend.runtime.ring_buffer import WeightRingBuffer
from djinn.backend.runtime.weight_hooks import RingBufferHookManager
from djinn.backend.runtime.weight_streamer import WeightStreamer


class LateNorm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Linear(16, 16)
        # Like OPTDecoder: registered before layers, executed after them.
        self.final_norm = torch.nn.LayerNorm(16)
        self.layers = torch.nn.ModuleList([torch.nn.Linear(16, 16) for _ in range(9)])

    def forward(self, x):
        x = self.embed(x)
        for layer in self.layers:
            x = torch.tanh(layer(x))
        return self.final_norm(x)


@pytest.mark.parametrize("slots", [1, 2, 3])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
def test_late_norm_does_not_reset_pass_or_recopy_completed_block(slots, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(129)
    model = LateNorm().eval()
    oracle = copy.deepcopy(model).to(device)
    ring = WeightRingBuffer(5440, device, streaming_slots=slots, slot_sizing="exact")
    reg = ring.register_model("m", model.state_dict())
    streamer = WeightStreamer(ring, device=torch.device(device))
    hooks = RingBufferHookManager(model, ring, "m", streamer=streamer)
    hooks.install_hooks()
    with torch.no_grad():
        model(torch.randn(3, 16, device=device))
        for _ in range(4):
            x = torch.randn(3, 16, device=device)
            start = streamer.stats['total_bytes_prefetched']
            pass_start = getattr(streamer, '_pass_id', 0)
            out = model(x)
            assert torch.equal(out, oracle(x))
            assert streamer._pass_id - pass_start == 1, 'not exactly one actual model pass'
            copied = streamer.stats['total_bytes_prefetched'] - start
            assert copied == reg.streamed_bytes, (copied, reg.streamed_bytes)
    hooks.remove_hooks()
