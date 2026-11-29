"""A cache placed on CPU must not query CUDA for free memory just because a GPU exists.

Both model caches guarded their free-memory query with torch.cuda.is_available()
and then queried self.device / self.vmu.device, which need not be a CUDA device.
The configuration that breaks is GPU present + CPU placement, and it was
invisible to every CPU-only run: with CUDA hidden, is_available() is False and
the correct branch is taken for the wrong reason.

These tests therefore force is_available() True while the placement stays CPU,
so the condition is covered on any machine, with or without a GPU. mem_get_info
is stubbed to fail loudly: reaching it at all is the defect.
"""
from types import SimpleNamespace

import pytest
import torch

from djinn.server.model_cache_v23 import ModelCacheV23
from djinn.server.memory_aware_model_cache import MemoryAwareModelCache


class _Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.arange(8.0, dtype=torch.float16))


@pytest.fixture
def cuda_present(monkeypatch):
    """A host that has CUDA, so is_available() alone cannot decide placement."""
    def refuse(device=None):
        raise AssertionError(
            f"mem_get_info reached with device={device!r}; a CPU placement must "
            "not query the CUDA driver for free memory")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", refuse)
    return refuse


def test_v23_cpu_placement_does_not_query_cuda_free_memory(cuda_present, monkeypatch):
    monkeypatch.setenv("GENIE_VMU_RING_THRESHOLD", "0.8")
    cache = ModelCacheV23(vmu=SimpleNamespace(device=torch.device("cpu")))
    # Registration must reach a decision without consulting the CUDA driver.
    # Before the fix this raised ValueError("Expected a cuda device, but got: cpu")
    # from inside mem_get_info, and every registration on such a host died there.
    try:
        cache.register_model("fp-cpu-placement", _Probe().eval())
    except AssertionError:
        raise
    except Exception:
        pass          # a later placement failure is fine; reaching the driver is not


def test_memory_aware_cpu_placement_uses_its_documented_cpu_default(cuda_present):
    cache = MemoryAwareModelCache(device="cpu")
    # The else branch this must take is labelled "Default 8GB for CPU", which is
    # the proof that a CPU placement is a supported configuration and not an
    # accident to be probed for GPU memory.
    assert cache.max_memory_bytes == int(8.0 * 1024 ** 3)


def test_memory_aware_cuda_placement_still_sizes_from_free_memory(monkeypatch):
    """The guard must not have been tightened into never querying at all."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (10 * 1024 ** 3, 16 * 1024 ** 3))
    cache = MemoryAwareModelCache(device="cuda:0", target_utilization=0.5)
    assert cache.max_memory_bytes == int(0.5 * 10 * 1024 ** 3)


def test_memory_aware_cuda_placement_without_cuda_falls_back(monkeypatch):
    """Placement says cuda but the host has none: still no driver query."""
    def refuse(device=None):
        raise AssertionError("mem_get_info reached with no CUDA available")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", refuse)
    assert MemoryAwareModelCache(device="cuda:0").max_memory_bytes == int(8.0 * 1024 ** 3)
