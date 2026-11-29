"""The raw allocator snapshot falls back to the public API on layout drift."""
from types import SimpleNamespace

import torch


def test_raw_layout_is_used_when_present(monkeypatch):
    from djinn.server import cuda_memory_snapshot as snap
    stats = {"allocated_bytes": {"all": {"current": 5, "peak": 9}},
             "reserved_bytes": {"all": {"current": 10, "peak": 20}}}
    monkeypatch.setattr(torch._C, '_cuda_memoryStats', lambda index: stats, raising=False)
    monkeypatch.setattr(snap, '_public', lambda index: (_ for _ in ()).throw(AssertionError('fallback')))
    assert snap.allocator_counters(0) == (5, 9, 20)


def test_layout_drift_falls_back_to_public_api(monkeypatch):
    from djinn.server import cuda_memory_snapshot as snap
    monkeypatch.setattr(torch._C, '_cuda_memoryStats', lambda index: {"renamed": {}}, raising=False)
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda d: 1)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda d: 2)
    monkeypatch.setattr(torch.cuda, 'max_memory_reserved', lambda d: 3)
    assert snap.allocator_counters(0) == (1, 2, 3)


def test_device_index_resolution(monkeypatch):
    from djinn.server import cuda_memory_snapshot as snap
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 7)
    assert snap._index(None) == 7 and snap._index(2) == 2
    assert snap._index('cuda:3') == 3 and snap._index(torch.device('cuda')) == 7
