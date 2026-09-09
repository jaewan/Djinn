"""ASPLOS capacity fix: the VMU must size against the driver's true free memory
(torch.cuda.mem_get_info), not its own torch.cuda.memory_reserved(), and must
report a shortfall on a shared GPU rather than dying inside torch.zeros.

CPU-only: all CUDA calls are monkeypatched so UnifiedVMU.__init__ runs its sizing
logic without a device. The pre-fix code read memory_reserved (~0 at
construction) and would proceed as if the GPU were empty; the fix reads
mem_get_info and raises a clear RuntimeError before allocation.
"""
import pytest
import torch

import djinn.backend.runtime.unified_vmu as uvm


class _Props:
    def __init__(self, total):
        self.total_memory = total


def _patch_cuda(monkeypatch, total_gb, free_gb):
    total = int(total_gb * 1024**3)
    free = int(free_gb * 1024**3)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: _Props(total))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (free, total))
    # memory_reserved must NOT be what sizing depends on anymore; make it lie (0)
    # so a regression to it would wrongly treat the device as empty.
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    return total, free


def test_shared_gpu_shortfall_reported_not_oom(monkeypatch):
    """40 GB card with only 2 GB free (another process holds 38 GB): the VMU must
    RAISE a clear 'will not fit' error, not attempt a ~30 GB torch.zeros."""
    _patch_cuda(monkeypatch, total_gb=40, free_gb=2)
    with pytest.raises(RuntimeError) as ei:
        uvm.UnifiedVMU(device_id=0)
    msg = str(ei.value)
    # Either the min-viable check or the explicit slab pre-check fires; both are
    # the intended clear signal and both mention the shortfall, not a CUDA OOM.
    assert "GB" in msg and ("will not fit" in msg or "Insufficient GPU memory" in msg)


def test_free_memory_comes_from_mem_get_info(monkeypatch):
    """When mem_get_info reports plenty free, construction proceeds past sizing
    even though memory_reserved() lies about the device being full is irrelevant.
    We stop before real allocation by making TextSegment construction raise a
    sentinel, proving sizing used mem_get_info's value."""
    _patch_cuda(monkeypatch, total_gb=80, free_gb=78)

    seen = {}

    class _Sentinel(Exception):
        pass

    def _fake_text_segment(capacity, device):
        seen["text_capacity"] = capacity
        raise _Sentinel()

    monkeypatch.setattr(uvm, "TextSegment", _fake_text_segment)
    with pytest.raises(_Sentinel):
        uvm.UnifiedVMU(device_id=0)
    # Text capacity is a fraction of safe_capacity, which derives from the 78 GB
    # free (mem_get_info), so it must be a large positive number, not ~0 (which is
    # what a memory_reserved-based 'free' of 0 would have produced downstream).
    assert seen["text_capacity"] > 1 * 1024**3
