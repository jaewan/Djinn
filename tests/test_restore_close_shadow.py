import asyncio
from types import SimpleNamespace

from djinn.server import gpu_reservation, gpu_serialization, host_swap_pool_v2
from djinn.server.multi_tenant.kv_session_manager import KVParkTicket
from djinn.server.restore_diagnostics import RestoreDiagnostics


def test_shadow_observes_exact_ticket_after_release_without_settling(monkeypatch):
    import torch
    monkeypatch.setenv("DJINN_KV_CLOSE_RECLAIM", "shadow")
    diag = RestoreDiagnostics()
    controller = gpu_reservation.GpuReservationController(safety_margin_bytes=100)
    controller._guaranteed["peer"] = (10, 20, 0, 1)
    controller._rereserve["queued"] = 0
    monkeypatch.setattr(controller, "turn_reservation", lambda sid, context: (30, 40, 0, 1))
    monkeypatch.setattr(gpu_reservation, "get_gpu_reservation_controller", lambda: controller)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (230, 1024))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d: 150)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d: 50)
    def forbidden(*args, **kwargs):
        raise AssertionError("shadow attempted maintenance or changed reservation custody")
    monkeypatch.setattr(torch.cuda, "empty_cache", forbidden)
    monkeypatch.setattr(controller, "settle_reservations", forbidden)
    ticket = KVParkTicket("parked", "instance", 1, 7, "p")
    session = SimpleNamespace(is_swapped=True, park_origin="client", park_ticket=ticket, gpu_id=0)
    pool = SimpleNamespace(committed_park_id=lambda sid: "p", restore_device_bytes=lambda sid: (100, 256),
                           get_swapped_size_bytes=lambda sid: 90)
    monkeypatch.setattr(host_swap_pool_v2, "peek_swap_pool", lambda: pool)
    manager = SimpleNamespace(_sessions={"parked": session}, _operation_gates={})
    async def run():
        guard = asyncio.Lock()
        monkeypatch.setattr(gpu_serialization, "get_gpu_execution_lock", lambda: guard)
        diag.resident_released(manager, "closed", 0, 0)
        assert not diag.records
        diag.resident_released(manager, "closed", 0, 300)
        await asyncio.sleep(0)
        row = diag.records[-1]
        assert (row["ticket"], row["eligible"], row["demand_bytes"], row["shortfall_bytes"]) == (
            ticket.as_dict(), True, 290, 60)
        diag.resident_released(manager, "closed", 0, 300)
        session.park_ticket = None
        await asyncio.sleep(0)
        assert diag.records[-1]["reason"] == "stale_or_busy"
        session.park_ticket = ticket
        promised = asyncio.get_running_loop().create_future()
        promised.set_result(True)
        guard._waiters = [promised]
        diag.resident_released(manager, "closed", 0, 300)
        await asyncio.sleep(0)
        assert diag.records[-1]["reason"] == "foreground"
        assert controller._rereserve == {"queued": 0}
        assert controller._guaranteed == {"peer": (10, 20, 0, 1)}
        assert session.park_ticket == ticket
    asyncio.run(run())
