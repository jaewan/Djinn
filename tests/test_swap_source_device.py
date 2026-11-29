"""CPU sources must stay compact even when the pool has CUDA stream plumbing."""
import contextlib

import pytest
import torch

from djinn.backend.runtime.host_memory import HostMemoryBudget
from djinn.server.model_weight_swap_pool import ModelWeightSwapPool


class _Stream:
    def wait_stream(self, other): pass
    def synchronize(self): pass
    def query(self): return True


@pytest.mark.parametrize('stream_present', [False, True])
def test_cpu_strided_source_needs_only_the_admitted_destination(monkeypatch, stream_present):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    budget = HostMemoryBudget(8)
    pool = ModelWeightSwapPool(pool_size_gb=8 / 1024**3, host_budget=budget)
    pool.swap_stream = _Stream() if stream_present else None
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda *a: _Stream())
    monkeypatch.setattr(torch.cuda, 'stream', lambda *a: contextlib.nullcontext())
    empty = torch.empty
    def cpu_empty(*args, **kwargs):
        kwargs.pop('pin_memory', None)  # No CUDA allocator in this CPU control.
        return empty(*args, **kwargs)
    monkeypatch.setattr(torch, 'empty', cpu_empty)
    def forbidden(*args, **kwargs):
        raise AssertionError('CPU sources must not acquire an uncharged contiguous copy')
    source = torch.arange(4.0)[::2]
    monkeypatch.setattr(torch.Tensor, 'contiguous', forbidden)
    assert pool.evict_model_to_host('strided', {'x': source}) == 8
    output = pool.swapped_models['strided'].cpu_weights['x']
    assert torch.equal(output, source)
    assert output.untyped_storage().nbytes() == 8
    source.add_(10)
    assert torch.equal(output, torch.tensor([0., 2.]))
    assert budget.snapshot()['reserved_bytes'] == 8
