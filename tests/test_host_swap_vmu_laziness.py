"""Registering a host pool must never construct a device VMU implicitly."""
from types import SimpleNamespace

import torch


def test_host_pool_does_not_initialize_vmu(monkeypatch):
    from djinn.backend.runtime import unified_vmu
    from djinn.server.host_swap_pool_v2 import HostSwapPool

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    created = []
    monkeypatch.setattr(unified_vmu, 'get_vmu', lambda: created.append(True))
    monkeypatch.setattr(unified_vmu, 'peek_vmu', lambda: None)
    pool = HostSwapPool(pool_size_gb=0.01)
    assert pool.pool_size_bytes > 0
    assert not created, 'host-only pool construction must not allocate a GPU arena'


def test_host_pool_registers_capacity_with_an_already_initialized_vmu(monkeypatch):
    from djinn.backend.runtime import unified_vmu
    from djinn.server.host_swap_pool_v2 import HostSwapPool

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    registrations, created = [], []
    existing = SimpleNamespace(register_host_pool=lambda name, size: registrations.append((name, size)))
    monkeypatch.setattr(unified_vmu, 'get_vmu', lambda: created.append(True))
    monkeypatch.setattr(unified_vmu, 'peek_vmu', lambda: existing)
    pool = HostSwapPool(pool_size_gb=0.01)
    assert not created
    assert registrations == [(pool._vmu_pool_name, pool.pool_size_bytes)]
