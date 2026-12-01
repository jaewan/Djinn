"""Pressure-driven parking (design_pressure_park_20261201)."""
import contextlib
import time
from types import SimpleNamespace

import pytest
import torch

from djinn.server import server as server_module
from djinn.server.gpu_reservation import GpuReservationRejected
from tests.test_v1_probe_step import _handler, model  # noqa: F401 (fixture)


def _rejection():
    return GpuReservationRejected(phase="prefill", required_bytes=10, free_bytes=1, safety_margin_bytes=0)


@pytest.mark.asyncio
async def test_victims_are_quiescent_resident_other_sessions_least_recently_used_first(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    calls = []

    async def fake_phase(server, req):
        calls.append(req["session_id"])
        return {"status": "ok", "kv_bytes": 7}
    import djinn.server.owned_phase as owned_phase
    monkeypatch.setattr(owned_phase, "handle_owned_phase", fake_phase)
    try:
        for sid in ("old", "busy", "new", "me"):
            assert (await request(sid, [1, 2, 3]))["status"] == "success"
        caches._sessions["old"].last_access = time.time() - 100
        caches._sessions["busy"].last_access = time.time() - 200      # oldest, but has a live hold
        caches._sessions["new"].last_access = time.time()
        busy_hold = harness.manager.admit_request("busy", 1, "inflight", time.monotonic() + 30)
        record = {}
        assert await harness.server._pressure_park(exclude_session="me", record=record) == "old"
        assert calls == ["old"] and caches._sessions["old"].park_origin == "pressure"
        assert await harness.server._pressure_park(exclude_session="me", record=record) == "new"
        busy_hold.release()
        monkeypatch.setenv("DJINN_PRESSURE_PARK_MAX", "2")
        assert await harness.server._pressure_park(exclude_session="me", record=record) is None  # limit
        monkeypatch.setenv("DJINN_PRESSURE_PARK", "0")
        assert await harness.server._pressure_park(exclude_session="me", record={}) is None
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_a_refused_admission_is_retried_after_a_pressure_park(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    from djinn.server.gpu_reservation import GpuReservationController
    real = GpuReservationController.reservation
    state = {"refuse": 0, "parks": []}

    def reservation(self, **kwargs):
        if state["refuse"] > 0:
            state["refuse"] -= 1
            raise _rejection()
        return real(self, **kwargs)
    monkeypatch.setattr(GpuReservationController, "reservation", reservation)

    async def pressure(*, exclude_session, record=None):
        state["parks"].append(exclude_session)
        return "victim" if len(state["parks"]) < 3 else None
    monkeypatch.setattr(harness.server, "_pressure_park", pressure)
    try:
        assert (await request("owner", [1, 2, 3]))["status"] == "success"
        state["refuse"] = 1
        out = await request("owner", [4, 5])
        assert out["status"] == "success" and state["parks"] == ["owner"], out
        state["refuse"], state["parks"] = 99, []
        out = await request("owner", [6])
        assert out["status"] == "error" and out["code"] == "RESOURCE_EXHAUSTED"
        assert len(state["parks"]) == 3                       # retried until nothing was parked
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_a_probe_restores_a_pressure_parked_session_but_not_a_client_parked_one(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    try:
        assert (await request("owner", [1, 2, 3]))["status"] == "success"
        session = caches._sessions["owner"]
        host = session.kv_cache
        calls = []

        async def restore(session_id, *, publication_guard=None, expected_ticket=None):
            calls.append(session_id)
            s = caches._sessions[session_id]
            s.kv_cache, s.is_swapped = host, False
            return 1
        monkeypatch.setattr(caches, "restore_kv_from_host", restore)
        for origin, expect in (("client", "error"), ("pressure", "success")):
            session.kv_cache, session.is_swapped, session.park_origin = None, True, origin
            out = await request("owner", [4], probe=True)
            assert out["status"] == expect, (origin, out)
        assert calls == ["owner"]
    finally:
        harness.shutdown()
