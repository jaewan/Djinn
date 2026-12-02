import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import threading
from types import SimpleNamespace

import pytest
import torch

from djinn.server import gpu_reservation, gpu_serialization, host_swap_pool_v2
from djinn.server.multi_tenant.kv_session_manager import KVParkTicket
from djinn.server.restore_diagnostics import RestoreDiagnostics


@pytest.fixture
def candidate(monkeypatch):
    monkeypatch.setenv("DJINN_KV_CLOSE_RECLAIM", "on")
    monkeypatch.setattr(gpu_serialization, "_lock", None)
    monkeypatch.setattr(gpu_serialization, "_priority_waiting", 0)
    diag = RestoreDiagnostics()
    ticket = KVParkTicket("alice", "instance", 1, 7, "park-1")
    sess = SimpleNamespace(is_swapped=True, park_origin="client", park_ticket=ticket, gpu_id=0)
    kv = SimpleNamespace(_sessions={"alice": sess}, _operation_gates={})
    state = dict(available=230, flushes=0)
    controller = gpu_reservation.GpuReservationController(safety_margin_bytes=100)
    controller._guaranteed["admitted"] = (10, 20, 0, 1)
    monkeypatch.setattr(controller, "turn_reservation", lambda sid, ctx: (30, 40, 0, 1))
    monkeypatch.setattr(gpu_reservation, "get_gpu_reservation_controller", lambda: controller)
    pool = SimpleNamespace(
        committed_park_id=lambda sid: sess.park_ticket.park_id,
        restore_device_bytes=lambda sid: (100, 256),
        get_swapped_size_bytes=lambda sid: 90,
    )
    monkeypatch.setattr(host_swap_pool_v2, "peek_swap_pool", lambda: pool)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (state["available"], 1024))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 150)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 50)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())

    def ineffective():
        state["flushes"] += 1

    monkeypatch.setattr(torch.cuda, "empty_cache", ineffective)
    return diag, kv, sess, state, controller


def test_ineffective_flush_preserves_ticket_ledger_and_cooldown(candidate):
    d, kv, s, mem, c = candidate

    async def run():
        ticket = s.park_ticket
        d.resident_released(kv, "bob", 0, 500)
        d.resident_released(kv, "carol", 0, 200)
        await d.maintenance
        r = next(i for i in d.records if i["reason"] == "flushed")
        assert r["driver_bytes_returned"] == 0 and r["ticket"] == ticket.as_dict()
        assert r["next_allowed"] >= r["flush_end"] + max(2, 99 * (r["flush_end"] - r["flush_start"]))
        assert any(i["reason"] == "coalesced" for i in d.records)
        d.resident_released(kv, "bob", 0, 500)
        await d.maintenance
        assert d.records[-1]["reason"] == "already_attempted"
        s.park_ticket = KVParkTicket("alice", "instance", 1, 7, "park-2")
        d.resident_released(kv, "bob", 0, 500)
        await d.maintenance
        assert d.records[-1]["reason"] == "cooldown"
        assert mem["flushes"] == 1 and c._guaranteed == {"admitted": (10, 20, 0, 1)}

    asyncio.run(run())


def test_stale_park_foreground_queue_and_handoff_skip(candidate):
    d, kv, s, mem, c = candidate

    async def run():
        ticket = s.park_ticket
        d.resident_released(kv, "bob", 0, 500)
        s.park_ticket = None
        await d.maintenance
        assert d.records[-1]["reason"] == "stale_or_busy"
        s.park_ticket = ticket
        close_scope = d.observe_ingress(lambda server, kind: nullcontext())
        with close_scope(None, "close"):
            d.resident_released(kv, "bob", 0, 500)
            with close_scope(None, "foreground"):
                await d.maintenance
        assert d.records[-1]["reason"] == "foreground"
        lock = gpu_serialization.get_gpu_execution_lock()
        promised = asyncio.get_running_loop().create_future()
        promised.set_result(True)
        lock._waiters = [promised]
        async with gpu_serialization.try_maintenance_guard() as owned:
            assert not owned
        assert not lock.locked() and mem["flushes"] == 0

    asyncio.run(run())


@pytest.mark.parametrize("trigger", ["close", "park"])
def test_cancellation_and_shutdown_join_flush_and_foreground_runs_after(candidate, monkeypatch, trigger):
    d, kv, s, mem, c = candidate
    entered, release = threading.Event(), threading.Event()

    def flush():
        entered.set()
        assert release.wait(4)
        mem["available"] += 80

    monkeypatch.setattr(torch.cuda, "empty_cache", flush)

    async def run():
        if trigger == "close":
            d.resident_released(kv, "bob", 0, 500)
        else:
            d.park_headroom = 150
            d.explicit_park_finished(kv, s)
        assert await asyncio.to_thread(entered.wait, 2)
        task = d.maintenance

        async def peer():
            async with gpu_serialization.gpu_execution_guard(phase="decode"):
                return mem["available"]

        foreground = asyncio.create_task(peer())
        stopping = asyncio.create_task(d.shutdown())
        task.cancel()
        await asyncio.sleep(0.035)
        task.cancel()
        assert (
            not foreground.done()
            and not stopping.done()
            and gpu_serialization.get_gpu_execution_lock().locked()
        )
        release.set()
        await stopping
        assert await foreground == 310 and task.cancelled()
        row = d.records[-1]
        assert row["cancelled"] and row["driver_bytes_returned"] == 80
        assert row["next_allowed"] >= row["flush_end"] + 99 * (row["flush_end"] - row["flush_start"])
        assert c._guaranteed["admitted"] == (10, 20, 0, 1) and s.park_ticket is not None
        assert not gpu_serialization.get_gpu_execution_lock().locked()

    try:
        asyncio.run(run())
    finally:
        release.set()


@pytest.mark.parametrize("change", ["stale_ticket", "has_room", "shutdown"])
def test_close_waiting_for_cpu_cannot_block_foreground_or_flush_obsolete_demand(candidate, change):
    d, kv, s, mem, _ = candidate

    async def run():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        release = threading.Event()
        occupied = loop.run_in_executor(None, release.wait)
        try:
            d.resident_released(kv, "bob", 0, 500)
            await asyncio.sleep(0)
            assert d.records[-1]["eligible"]
            assert not d.maintenance.done()
            async with asyncio.timeout(1), gpu_serialization.gpu_execution_guard(phase="decode"):
                assert mem["flushes"] == 0
                if change == "stale_ticket":
                    s.park_ticket = None
                elif change == "has_room":
                    mem["available"] = 1024
            if change == "shutdown":
                await asyncio.wait_for(d.shutdown(), 1)
                assert d.maintenance.cancelled()
        finally:
            release.set()
        await occupied
        if change != "shutdown":
            await d.maintenance
            assert d.records[-1]["reason"] == ("stale_or_busy" if change == "stale_ticket" else "driver_has_room")
        assert mem["flushes"] == 0
        assert d.last_attempt is None

    asyncio.run(run())
