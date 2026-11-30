"""Pressure recovery uses observed driver bytes, never reserved-minus-live optimism."""
from contextlib import nullcontext

import pytest
import torch

from djinn.server.gpu_reservation import GpuReservationController, GpuReservationRejected


@pytest.mark.parametrize("released,allowed", [(400, True), (0, False), (100, False)])
def test_pressure_reclaims_once_and_rechecks_actual_free(monkeypatch, released, allowed):
    free = [100]
    reclaim_calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free[0], 1000))
    # Even an enormous inactive reservation must not be added to admission.
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 100000)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 1)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 1)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 1)
    def reclaim():
        reclaim_calls.append(True)
        free[0] += released
    monkeypatch.setattr(torch.cuda, "empty_cache", reclaim)
    controller = GpuReservationController(safety_margin_bytes=50)
    launched = False
    try:
        with controller.reservation(phase="restore", required_bytes=200):
            launched = True
    except GpuReservationRejected:
        assert not allowed
    assert launched is allowed
    assert len(reclaim_calls) == 1


def test_sufficient_free_does_not_flush_cache(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1000, 1000))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 1)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 1)
    def forbidden():
        pytest.fail("normal admission must not flush the allocator")
    monkeypatch.setattr(torch.cuda, "empty_cache", forbidden)
    with GpuReservationController(0).reservation(phase="restore", required_bytes=200):
        pass


def test_failed_reclaim_still_refuses(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (100, 1000))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    def failed():
        raise RuntimeError("allocator unavailable")
    monkeypatch.setattr(torch.cuda, "empty_cache", failed)
    with pytest.raises(GpuReservationRejected):
        with GpuReservationController(0).reservation(phase="restore", required_bytes=200):
            pytest.fail("cannot launch after failed pressure recovery")


@pytest.mark.gpu
def test_real_allocator_cache_is_reclaimable_on_pressure():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    device = torch.cuda.current_device()
    torch.cuda.empty_cache()
    value = torch.empty(128 * 1024**2, dtype=torch.uint8, device=device)
    torch.cuda.synchronize()
    del value
    free_before, _ = torch.cuda.mem_get_info(device)
    # No enormous allocation follows: qualify only recovery and admission of a
    # hypothetical request that was just beyond driver-free, not a capacity win.
    controller = GpuReservationController(0)
    with controller.reservation(phase="restore", required_bytes=free_before + 32 * 1024**2):
        free_after, _ = torch.cuda.mem_get_info(device)
        assert free_after >= free_before + 32 * 1024**2


@pytest.mark.parametrize("cached,flushes,allowed", [(50, 0, False), (400, 1, True)])
def test_flush_is_skipped_when_even_the_whole_cache_cannot_fit(monkeypatch, cached, flushes, allowed):
    # P2.0 F3: a flush returns at most reserved - allocated bytes. When free
    # plus that is still short, the flush (a device sync that drops the
    # cached workspace) cannot help: skip it and refuse.
    free = [100]
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free[0], 1000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 10 + cached)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 10)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 1)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 1)

    def reclaim():
        calls.append(True)
        free[0] += cached
    monkeypatch.setattr(torch.cuda, "empty_cache", reclaim)
    controller = GpuReservationController(safety_margin_bytes=50)
    launched = False
    try:
        with controller.reservation(phase="restore", required_bytes=200):
            launched = True
    except GpuReservationRejected:
        pass
    assert launched is allowed and len(calls) == flushes
    stats = controller.stats()
    assert stats["cache_reclaim_skipped"] == 1 - flushes
    # A skipped flush is still a reclaim attempt (audits count one per refusal).
    assert stats["cache_reclaim_attempts"] == 1
