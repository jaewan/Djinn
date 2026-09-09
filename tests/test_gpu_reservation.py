import pytest

from djinn.server.gpu_reservation import (
    GpuReservationController,
    GpuReservationRejected,
)


def test_reservation_rejects_before_launch(monkeypatch):
    import djinn.server.gpu_reservation as reservation_module

    monkeypatch.setattr(reservation_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        reservation_module.torch.cuda,
        "mem_get_info",
        lambda _device: (300, 1000),
    )
    controller = GpuReservationController(safety_margin_bytes=100)
    launched = False

    with pytest.raises(GpuReservationRejected) as captured:
        with controller.reservation(phase="restore", required_bytes=201):
            launched = True

    assert launched is False
    assert captured.value.code == "RESOURCE_EXHAUSTED"
    assert captured.value.required_bytes == 201
    assert controller.stats()["rejected"] == 1
    assert controller.stats()["active"] == 0


def test_reservation_is_released_on_failure(monkeypatch):
    import djinn.server.gpu_reservation as reservation_module

    monkeypatch.setattr(reservation_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        reservation_module.torch.cuda,
        "mem_get_info",
        lambda _device: (1000, 1000),
    )
    controller = GpuReservationController(safety_margin_bytes=100)

    with pytest.raises(RuntimeError, match="forward failed"):
        with controller.reservation(phase="prefill", required_bytes=200):
            raise RuntimeError("forward failed")

    assert controller.stats()["admitted"] == 1
    assert controller.stats()["active"] == 0


def test_measured_workspace_only_increases_highwater():
    controller = GpuReservationController(safety_margin_bytes=0)
    initial = controller.workspace_bytes("prefill")

    controller.observe_workspace("prefill", initial - 1)
    assert controller.workspace_bytes("prefill") == initial
    controller.observe_workspace("prefill", initial + 4096)
    assert controller.workspace_bytes("prefill") == initial + 4096


def test_interval_telemetry_is_intrinsic_and_drains(monkeypatch):
    import djinn.server.gpu_reservation as reservation_module

    free_values = iter(((1000, 2000), (900, 2000)))
    monkeypatch.setattr(reservation_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        reservation_module.torch.cuda, "mem_get_info", lambda _device: next(free_values)
    )
    monkeypatch.setattr(
        reservation_module.torch.cuda, "max_memory_allocated", lambda _device: 400
    )
    monkeypatch.setattr(
        reservation_module.torch.cuda, "max_memory_reserved", lambda _device: 500
    )
    controller = GpuReservationController(safety_margin_bytes=10)

    with controller.reservation(phase="prefill", required_bytes=100):
        pass

    interval = controller.drain_interval_stats()
    assert interval == {
        "admitted": 1,
        "rejected": 0,
        "peak_allocated_bytes": 400,
        "peak_reserved_bytes": 500,
        "minimum_free_bytes_at_boundaries": 900,
        "telemetry_errors": 0,
        "retry_count": 0,
    }
    assert controller.drain_interval_stats()["admitted"] == 0
    assert controller.stats()["peak_allocated_bytes"] == 400
