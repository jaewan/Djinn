import pytest

from djinn.server.gpu_reservation import (
    GpuReservationController,
    GpuReservationRejected,
)


def test_retention_uses_only_whole_inactive_blocks_and_preserves_grants(monkeypatch):
    import torch
    controller = GpuReservationController(safety_margin_bytes=10)
    controller._guaranteed['peer'] = (20, 10, 0, 1)
    monkeypatch.setattr(controller, '_free_bytes', lambda device, reclaim: 15)
    stats = {"reserved_bytes.all.current": 100, "active_bytes.all.current": 30,
             "inactive_split_bytes.all.current": 10}
    monkeypatch.setattr(torch.cuda, 'memory_stats', lambda device: stats)
    assert controller.can_retain_idle(0, 35)
    assert not controller.can_retain_idle(0, 36)
    del stats["active_bytes.all.current"]
    assert not controller.can_retain_idle(0, 0)
    assert controller.guaranteed('peer') == (20, 10, 0, 1)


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


@pytest.mark.parametrize("peer, expected", [(False, 108), (True, 117)])
def test_durable_consumption_refusal_reports_exact_resident_bound(monkeypatch, peer, expected):
    from djinn.server.gpu_reservation import torch

    free = 1000
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (free, 1000))
    controller = GpuReservationController(safety_margin_bytes=7)
    monkeypatch.setattr(controller, "_observe_boundary", lambda *args: None)
    with controller.reservation(phase="prefill", session_id="resident", required_bytes=0,
                                next_turn=(90, 5), require_next=True):
        pass
    if peer:
        with controller.reservation(phase="prefill", session_id="peer", required_bytes=0,
                                    next_turn=(70, 9), require_next=True):
            pass
    # Consumption fits the requester's guarantee. Durable growth still owes
    # 3 + 10 + max(T) + sum(G), plus the separately reported margin.
    operation = dict(phase="probe", session_id="resident", required_bytes=0,
                     persistent_bytes=3, durable_bytes=10)
    free = expected + 6
    with pytest.raises(GpuReservationRejected) as captured:
        with controller.reservation(**operation):
            pytest.fail("admitted below the guaranteed bound")
    assert captured.value.response()["metrics"] == {
        "phase": "probe", "free_bytes": free, "required_bytes": expected, "safety_margin_bytes": 7,
    }
    free = expected + 7
    with controller.reservation(**operation):
        pass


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


def _telemetry_control(monkeypatch, values):
    import djinn.server.gpu_reservation as module
    samples = iter(values)
    calls = []
    monkeypatch.setattr(module.torch.cuda, 'is_available', lambda: True)
    def free(device):
        calls.append(('free', device))
        return next(samples), 2000
    def peak(device):
        calls.append(('peak', device))
        return 450
    monkeypatch.setattr(module.torch.cuda, 'mem_get_info', free)
    monkeypatch.setattr(module.torch.cuda, 'max_memory_allocated', peak)
    monkeypatch.setattr(module.torch.cuda, 'max_memory_reserved', lambda device: 600)
    return GpuReservationController(safety_margin_bytes=0), calls


def test_region_telemetry_keeps_each_admission_and_flushes_once(monkeypatch):
    controller, calls = _telemetry_control(monkeypatch, [1000, 700, 900])
    with controller.region_telemetry():
        for _ in range(2):
            with controller.reservation(phase='node', required_bytes=100):
                assert controller.stats()['active'] == 1
            assert controller.stats()['active'] == 0
        assert not any(c[0] == 'peak' for c in calls)
    assert [c[0] for c in calls] == ['free', 'free', 'peak', 'free']
    result = controller.drain_interval_stats()
    assert result['admitted'] == 2
    assert result['peak_allocated_bytes'] == 450
    assert result['minimum_free_bytes_at_boundaries'] == 700
    assert result['telemetry_errors'] == 0


def test_region_refuses_later_node_under_pressure(monkeypatch):
    from contextlib import nullcontext
    import djinn.server.gpu_reservation as module
    controller, calls = _telemetry_control(monkeypatch, [1000, 50, 50, 40])
    monkeypatch.setattr(module.torch.cuda, 'device', lambda device: nullcontext())
    monkeypatch.setattr(module.torch.cuda, 'empty_cache', lambda: None)
    with pytest.raises(GpuReservationRejected):
        with controller.region_telemetry():
            with controller.reservation(phase='first', required_bytes=100):
                pass
            with controller.reservation(phase='second', required_bytes=100):
                pytest.fail('must refuse before work')
    assert controller.stats()['active'] == 0
    assert controller.stats()['rejected'] == 1
    assert sum(c[0] == 'peak' for c in calls) == 1
    assert controller.drain_interval_stats()['minimum_free_bytes_at_boundaries'] == 40


def test_region_exception_and_nesting_flush_and_reset(monkeypatch):
    controller, calls = _telemetry_control(monkeypatch, [1000, 900, 800, 700])
    with pytest.raises(ValueError, match='operation'):
        with controller.region_telemetry():
            with controller.region_telemetry():
                with controller.reservation(phase='node', required_bytes=100):
                    raise ValueError('operation')
    assert controller.stats()['active'] == 0
    assert sum(c[0] == 'peak' for c in calls) == 1
    with controller.reservation(phase='ordinary', required_bytes=100):
        pass
    assert sum(c[0] == 'peak' for c in calls) == 2


def test_region_unknown_completion_quarantines_and_does_not_query_cuda(monkeypatch):
    import djinn.server.completion_safe_launch as completion
    controller, calls = _telemetry_control(monkeypatch, [1000])
    owners = []
    monkeypatch.setattr(completion, 'quarantine_if_completion_unknown',
                        lambda owner: owners.append(owner) or True)
    with controller.region_telemetry():
        with controller.reservation(phase='node', required_bytes=100):
            pass
    assert calls == [('free', 0)]
    assert controller.stats()['active'] == 1
    assert controller.stats()['telemetry_errors'] == 1
    assert len(owners) == 2  # Per-reservation owner and scope owner both retained.


def test_region_telemetry_error_preserves_original_failure(monkeypatch):
    import djinn.server.gpu_reservation as module
    controller, _ = _telemetry_control(monkeypatch, [1000])
    def fail(device):
        raise RuntimeError('telemetry')
    monkeypatch.setattr(module.torch.cuda, 'max_memory_allocated', fail)
    with pytest.raises(ValueError, match='original'):
        with controller.region_telemetry():
            with controller.reservation(phase='node', required_bytes=100):
                raise ValueError('original')
    assert controller.stats()['active'] == 0
    assert controller.stats()['telemetry_errors'] == 1


def test_region_scope_is_thread_local(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    controller, calls = _telemetry_control(monkeypatch, [1000, 900, 800, 700])
    def other_thread():
        with controller.reservation(phase='other', required_bytes=100):
            pass
    with controller.region_telemetry():
        with controller.reservation(phase='node', required_bytes=100):
            pass
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(other_thread).result()
        assert sum(c[0] == 'peak' for c in calls) == 1
    assert sum(c[0] == 'peak' for c in calls) == 2
    assert controller.stats()['active'] == 0


def test_empty_and_cpu_region_do_not_query_cuda(monkeypatch):
    import djinn.server.gpu_reservation as module
    monkeypatch.setattr(module.torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(module.torch.cuda, 'mem_get_info', lambda *a: pytest.fail('CUDA query'))
    controller = GpuReservationController()
    with controller.region_telemetry():
        pass
    with controller.region_telemetry():
        with controller.reservation(phase='cpu', required_bytes=100):
            pass
    assert controller.stats()['telemetry_errors'] == 0


def test_a_refusal_records_why_and_an_admission_records_nothing(monkeypatch):
    """Observability for refusals pressure parking could not relieve (pp-diag)."""
    from contextlib import nullcontext
    import djinn.server.gpu_reservation as reservation_module
    cuda = reservation_module.torch.cuda
    monkeypatch.setattr(cuda, "is_available", lambda: True)
    monkeypatch.setattr(cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(cuda, "mem_get_info", lambda _device: (300, 1000))
    monkeypatch.setattr(cuda, "memory_reserved", lambda _device: 80)
    monkeypatch.setattr(cuda, "memory_allocated", lambda _device: 30)
    monkeypatch.setattr(cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(cuda, "device", lambda _device: nullcontext())
    controller = GpuReservationController(safety_margin_bytes=100)
    with controller.reservation(phase="decode", required_bytes=150):
        pass
    assert controller.refusal_log() == []
    for _ in range(205):
        with pytest.raises(GpuReservationRejected):
            with controller.reservation(phase="restore", required_bytes=201):
                pass
    log = controller.refusal_log()
    assert len(log) == 200                                  # bounded
    assert log[-1] == {"phase": "restore", "required": 201, "persistent": 0, "durable": 0,
                       "need_after": None, "need_all": None, "free_before": 300,
                       "cached_before": 50, "flushed": True, "free_after": 300,
                       "safety_margin": 100}
    assert controller.stats()["rejected"] == 205
