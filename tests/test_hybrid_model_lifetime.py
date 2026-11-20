"""The executor must not outlive or cache the model owner's placement.

CPU backing exercises the CUDA-visible branch without creating a CUDA context;
real CUDA movement remains covered by test_ring_streamed_model_not_moved_to_device.
"""
import gc
from types import SimpleNamespace
import weakref

import pytest
import torch

from djinn.backend.runtime.unified_vmu import TextSegment
from djinn.server.hybrid_executor import HybridExecutor
from djinn.server.model_cache_v23 import ModelCacheV23


class LocalVMU:
    def __init__(self):
        self.device = torch.device('cpu')
        self.text_segment = TextSegment(1 << 20, self.device)

    def load_model_to_text(self, key, state):
        return self.text_segment.load_model_weights(key, state)

    def unload_model_from_text(self, key):
        return self.text_segment.unload_model(key)


class PlacementProbe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([2.0]))
        self.register_buffer('bias', torch.tensor([3.0]))
        self.whole_model_moves = 0

    def to(self, *args, **kwargs):
        self.whole_model_moves += 1
        return super().to(*args, **kwargs)

    def forward(self, value):
        return value * self.weight + self.bias


@pytest.fixture
def executor(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    result = HybridExecutor(SimpleNamespace(device=torch.device('cpu')))
    # Force only the placement helper's visibility branch. Its target stays CPU;
    # constructor streams and the CUDA driver are never involved.
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    return result


def test_canonical_unregister_drops_last_model_owner(executor, monkeypatch):
    monkeypatch.setenv('DJINN_TEXT_FIT_POLICY', 'legacy')
    monkeypatch.delenv('DJINN_ENABLE_RING_TURNOVER', raising=False)
    cache = ModelCacheV23(LocalVMU())
    model = PlacementProbe()
    reference = weakref.ref(model)
    assert cache.register_model('retiring-model', model)
    assert executor._ensure_model_on_gpu(cache.get_model('retiring-model')) is model
    assert torch.equal(model(torch.tensor([4.0])), torch.tensor([11.0]))
    assert cache.unregister_model('retiring-model')
    assert cache.get_model('retiring-model') is None
    del model
    gc.collect()
    assert reference() is None, 'executor retained a model after its owner unregistered it'


def test_same_model_rechecks_current_ring_placement(executor):
    model = PlacementProbe()
    model._djinn_ring_streaming = object()
    assert executor._ensure_model_on_gpu(model) is model
    assert model.whole_model_moves == 0, 'streamed parameters belong to block hooks'
    # Placement ownership can change while the Python module object survives.
    # A previous executor visit cannot authorize skipping its new placement.
    del model._djinn_ring_streaming
    assert executor._ensure_model_on_gpu(model) is model
    assert model.whole_model_moves == 1, 'old ring placement hid the ordinary move'
    model._djinn_ring_streaming = object()
    assert executor._ensure_model_on_gpu(model) is model
    assert model.whole_model_moves == 1, 'new ring placement moved streamed parameters'
    assert torch.equal(model(torch.tensor([4.0])), torch.tensor([11.0]))
