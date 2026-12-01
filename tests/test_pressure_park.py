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
        return {"status": "ok", "kv_action": "evicted", "kv_bytes": 7}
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


# --- review (pp_review): each test below failed at aeb0158 ---

@pytest.mark.asyncio
async def test_a_park_this_request_did_not_cause_is_neither_counted_nor_labelled(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)

    async def already(server, req):              # e.g. the client's own background park committed first
        return {"status": "ok", "kv_action": "already_parked", "kv_bytes": 0}
    import djinn.server.owned_phase as owned_phase
    monkeypatch.setattr(owned_phase, "handle_owned_phase", already)
    try:
        for sid in ("victim", "me"):
            assert (await request(sid, [1, 2, 3]))["status"] == "success"
        caches._sessions["victim"].park_origin = "client"
        assert await harness.server._pressure_park(exclude_session="me", record={}) is None
        assert caches._sessions["victim"].park_origin == "client"
        assert harness.server._pressure_park_stats["parks"] == 0
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_a_session_being_background_parked_is_not_a_victim(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    calls = []

    async def fake_phase(server, req):
        calls.append(req["session_id"])
        return {"status": "ok", "kv_action": "evicted", "kv_bytes": 7}
    import djinn.server.owned_phase as owned_phase
    monkeypatch.setattr(owned_phase, "handle_owned_phase", fake_phase)
    try:
        for sid in ("parking", "me"):
            assert (await request(sid, [1, 2, 3]))["status"] == "success"
        caches._sessions["parking"].background_park = object()
        assert await harness.server._pressure_park(exclude_session="me", record={}) is None and calls == []
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_a_queue_deadline_refusal_does_not_trigger_pressure_parking(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    from djinn.server.gpu_reservation import GpuQueueRejected, GpuReservationController
    real = GpuReservationController.reservation
    state = {"refuse": 0, "parks": 0}

    def reservation(self, **kwargs):
        if state["refuse"]:
            state["refuse"] -= 1
            raise GpuQueueRejected(phase="prefill", deadline_seconds=1.0, waited_seconds=2.0)
        return real(self, **kwargs)
    monkeypatch.setattr(GpuReservationController, "reservation", reservation)

    async def pressure(*, exclude_session, record=None):
        state["parks"] += 1
        return "victim"
    monkeypatch.setattr(harness.server, "_pressure_park", pressure)
    try:
        assert (await request("owner", [1, 2, 3]))["status"] == "success"
        state["refuse"] = 1
        out = await request("owner", [4])
        assert out["status"] == "error" and state["parks"] == 0, out
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_park_origin_is_client_from_the_start_of_io_wait_and_cleared_on_restore(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    import djinn.server.owned_phase as owned_phase

    async def failing_transition(*a, **k):
        raise RuntimeError("persistent mover failed after the KV park")
    monkeypatch.setattr(owned_phase, "_transition", failing_transition)
    import djinn.server.session_manager as session_manager_module
    monkeypatch.setattr(session_manager_module, "get_session_manager", lambda: harness.manager)
    try:
        assert (await request("owner", [1, 2, 3]))["status"] == "success"
        session = caches._sessions["owner"]
        session.park_origin = "pressure"                # stale label from an earlier pressure park
        out = await owned_phase.handle_owned_phase(harness.server, {"session_id": "owner", "epoch": 1,
                                                                    "phase": "IO_WAIT"})
        assert out["status"] == "error" and session.park_origin == "client", out
    finally:
        harness.shutdown()
    from djinn.server.multi_tenant import kv_session_manager as kvm
    import inspect
    assert "sess.park_origin = None" in inspect.getsource(kvm.KVSessionManager.restore_kv_from_host)


@pytest.mark.asyncio
async def test_a_refusal_from_inside_the_forward_is_not_retried(monkeypatch, model):
    """preflight pp-r1/pp-r2: a capture's own capacity check refused mid-forward, the loop parked
    other sessions and re-ran the forward; the held refusal also pinned the failed attempt's
    GPU temporaries. Only admission-time refusals may be retried."""
    harness, caches, request = _handler(monkeypatch, model)
    state = {"parks": 0}

    async def pressure(*, exclude_session, record=None):
        state["parks"] += 1
        return "victim"
    monkeypatch.setattr(harness.server, "_pressure_park", pressure)
    import djinn.server.hybrid_executor as executor_module
    real = executor_module.get_hybrid_executor()

    class Failing:
        async def execute_with_lazy_outputs(self, **kw):
            raise _rejection()                     # raised by a hook during the forward
    try:
        assert (await request("owner", [1, 2, 3]))["status"] == "success"
        monkeypatch.setattr(executor_module, "get_hybrid_executor", lambda: Failing())
        out = await request("owner", [4])
        assert out["status"] == "error" and state["parks"] == 0, out
    finally:
        harness.shutdown()


def test_admitted_persistent_growth_is_checked_physically_at_allocation_sites(monkeypatch):
    """preflight pp-r3/pp-r4: captures the step's admission already covered were refused mid-forward
    (capture site) and at commit (the store's copy) by a second, session-less check of every
    guarantee against memory the step itself uses."""
    import contextlib as _c
    import djinn.server.gpu_reservation as gr
    import djinn.server.activation_hooks as hooks
    seen = []

    class Controller:
        @_c.contextmanager
        def reservation(self, *, phase, required_bytes, device, persistent_bytes=0):
            seen.append((phase, required_bytes, persistent_bytes))
            yield
    monkeypatch.setattr(gr, "get_gpu_reservation_controller", lambda: Controller())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with gr.device_allocation_preflight("cuda:0", 10, phase="x", persistent_bytes=64):
        pass
    with gr.persistent_growth_admitted():
        with gr.device_allocation_preflight("cuda:0", 10, phase="y", persistent_bytes=64):
            pass
    assert seen == [("x", 10, 64), ("y", 74, 0)]

    states = []

    @_c.contextmanager
    def preflight(device, nbytes, *, phase, persistent_bytes=0):
        states.append(gr._PERSISTENT_ADMITTED.get())
        yield
    monkeypatch.setattr(hooks, "device_allocation_preflight", preflight)
    net = torch.nn.Sequential(torch.nn.Linear(4, 4))

    class Store:
        _entries = {}

        def persist(self, **kw):
            states.append(("commit", gr._PERSISTENT_ADMITTED.get()))
            return SimpleNamespace(nbytes=64)
    for budget, admitted in ((0, False), (63, False), (64, True)):     # the capture is 4 x 4 fp32 = 64 B
        states.clear()
        with hooks.ActivationSession(net, {"capture": [{"module": "0", "state_id": "a", "session_id": "s"}]},
                                     store=Store(), capture_budget=budget):
            net(torch.ones(4, 4))
        assert states == [admitted, ("commit", admitted)], budget


@pytest.mark.asyncio
async def test_the_server_marks_captures_it_admitted(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    import djinn.server.hybrid_executor as executor_module
    real = executor_module.get_hybrid_executor()
    seen = []

    class Spy:
        async def execute_with_lazy_outputs(self, *, inputs, **kw):
            seen.append(inputs.get("_activation_capture_budget"))
            return await real.execute_with_lazy_outputs(inputs=inputs, **kw)
    import djinn.server.persistent_state_store as store_module

    class Store:
        _entries = {}

        def persist(self, **kw):
            return SimpleNamespace(nbytes=64)

        def release(self, **kw):
            pass

        def release_session(self, sid):
            return 0
    monkeypatch.setattr(store_module, "get_persistent_state_store", lambda: Store())
    try:
        assert (await request("owner", [1, 2, 3]))["status"] == "success"
        monkeypatch.setattr(executor_module, "get_hybrid_executor", lambda: Spy())
        cap = {"capture": [{"module": "transformer.h.0", "state_id": "c", "session_id": "owner"}]}
        out = await request("owner", [4, 5], probe=True, _activation_directives=cap)
        # rows x hidden x element size of the tiny model (16 wide, fp32)
        assert out["status"] == "success" and seen == [2 * 16 * 4], (out, seen)
        seen.clear()
        forged = await request("owner", [4, 5], probe=True, _activation_directives=cap,
                               **{"inputs": {"input_ids": torch.tensor([[4, 5]]),
                                             "_activation_capture_budget": 10 ** 12}})
        # A client-supplied budget never reaches the executor (refused or replaced).
        assert all(v != 10 ** 12 for v in seen), (forged, seen)
    finally:
        harness.shutdown()



def test_durable_capture_growth_never_consumes_a_guarantee_and_keeps_all_covered(monkeypatch):
    """Review (adm_review F1): captures admitted as consumption of the requester's guarantee wore
    away another session's guaranteed headroom over repeated probes."""
    import contextlib as _c
    from djinn.server.gpu_reservation import GpuReservationController
    MB = 10 ** 6
    device = SimpleNamespace(free=3000 * MB)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (device.free, 48 * 10 ** 9))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda *_: _c.nullcontext())
    c = GpuReservationController(safety_margin_bytes=500 * MB)
    c._observe_boundary = lambda *a, **k: None
    for sid, (t, g) in (("A", (100, 100)), ("B", (800, 1000))):
        with c.reservation(phase="prefill", required_bytes=0, session_id=sid, require_next=True,
                           next_turn=(t * MB, g * MB, 0, 1 << 30)):
            pass
    admitted = 0
    for _ in range(20):
        try:
            with c.reservation(phase="probe", required_bytes=10 * MB, session_id="A",
                               step_shape=(0, 1), durable_bytes=90 * MB):
                admitted += 1
            device.free -= 90 * MB                       # the capture stays allocated
        except GpuReservationRejected:
            break
    max_t, sum_g = c._ledger()
    assert device.free - 500 * MB >= max_t + sum_g       # every guarantee still covered
    assert admitted < 20


def test_after_a_capture_exceeds_the_budget_no_later_capture_is_relaxed(monkeypatch):
    """Review (adm_review F2'): an over-budget capture checked in full could take the slack reserved
    for the budget, and a later within-budget capture was then checked physically only."""
    import contextlib as _c
    import djinn.server.gpu_reservation as gr
    import djinn.server.activation_hooks as hooks
    states = []

    @_c.contextmanager
    def preflight(device, nbytes, *, phase, persistent_bytes=0):
        states.append(gr._PERSISTENT_ADMITTED.get())
        yield
    monkeypatch.setattr(hooks, "device_allocation_preflight", preflight)
    net = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Linear(8, 4))

    class Store:
        _entries = {}

        def persist(self, **kw):
            return SimpleNamespace(nbytes=1)
    # layer 0 output: 4 x 8 fp32 = 128 B (over a 100 B budget); layer 1 output: 64 B (would fit)
    directives = {"capture": [{"module": "0", "state_id": "a", "session_id": "s"},
                              {"module": "1", "state_id": "b", "session_id": "s"}]}
    with hooks.ActivationSession(net, directives, store=Store(), capture_budget=100):
        net(torch.ones(4, 4))
    assert states == [False, False]


@pytest.mark.asyncio
async def test_why_sessions_were_not_victims_is_counted_and_reported(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    import djinn.server.owned_phase as owned_phase
    async def fake_phase(server, req):
        raise AssertionError("no session is a valid victim")
    monkeypatch.setattr(owned_phase, "handle_owned_phase", fake_phase)
    try:
        for sid in ("busy", "parking", "me"):
            assert (await request(sid, [1, 2, 3]))["status"] == "success"
        caches._sessions["parking"].background_park = object()
        hold = harness.manager.admit_request("busy", 1, "inflight", time.monotonic() + 30)
        assert await harness.server._pressure_park(exclude_session="me", record={}) is None
        hold.release()
        report = harness.server._pressure_park_report()
        assert report["skipped"] == {"request_in_flight": 1, "background_park": 1}
        assert report["parks"] == 0 and isinstance(report["refusals"], list)
    finally:
        harness.shutdown()


# --- gap_20261201 d-gap2..6: a held refusal made the request frame cyclic garbage ---
import gc
import types


async def _request_frames_left_as_garbage(send):
    """Run send() with the cyclic GC off; return how many _execute_model_impl
    frames only the cyclic GC could free (they pin the request's outputs:
    d-gap6 found 5 such frames holding 5 GB of KV through execution_result)."""
    gc.collect()
    gc.disable()
    gc.set_debug(gc.DEBUG_SAVEALL)
    try:
        out = await send()
        gc.collect()
        frames = [g for g in gc.garbage if isinstance(g, types.FrameType)
                  and g.f_code.co_name == "_execute_model_impl"]
        return out, len(frames)
    finally:
        gc.set_debug(0)
        gc.garbage.clear()
        gc.enable()


@pytest.mark.asyncio
async def test_a_retried_restore_leaves_no_request_frame_in_a_cycle(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    try:
        assert (await request("owner", [1, 2, 3]))["status"] == "success"
        session = caches._sessions["owner"]
        host = session.kv_cache
        state = {"refuse": 1}

        async def restore(session_id, *, publication_guard=None, expected_ticket=None):
            if state["refuse"]:
                state["refuse"] -= 1
                raise _rejection()
            s = caches._sessions[session_id]
            s.kv_cache, s.is_swapped = host, False
            return 1
        monkeypatch.setattr(caches, "restore_kv_from_host", restore)

        async def pressure(*, exclude_session, record=None):
            return "victim"
        monkeypatch.setattr(harness.server, "_pressure_park", pressure)
        session.kv_cache, session.is_swapped, session.park_origin = None, True, "pressure"
        out, frames = await _request_frames_left_as_garbage(lambda: request("owner", [4], probe=True))
        assert out["status"] == "success" and state["refuse"] == 0, out
        assert frames == 0
    finally:
        harness.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("refusals", [1, 99])           # retried then admitted / finally refused
async def test_a_refused_admission_leaves_no_request_frame_in_a_cycle(monkeypatch, model, refusals):
    harness, caches, request = _handler(monkeypatch, model)
    from djinn.server.gpu_reservation import GpuReservationController
    real = GpuReservationController.reservation
    state = {"refuse": 0}

    def reservation(self, **kwargs):
        if state["refuse"] > 0:
            state["refuse"] -= 1
            raise _rejection()
        return real(self, **kwargs)
    monkeypatch.setattr(GpuReservationController, "reservation", reservation)
    parks = []

    async def pressure(*, exclude_session, record=None):
        parks.append(1)
        return "victim" if len(parks) < 3 else None
    monkeypatch.setattr(harness.server, "_pressure_park", pressure)
    try:
        assert (await request("owner", [1, 2, 3]))["status"] == "success"
        state["refuse"] = refusals
        out, frames = await _request_frames_left_as_garbage(lambda: request("owner", [4, 5]))
        assert out["status"] == ("success" if refusals == 1 else "error"), out
        assert frames == 0
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_a_final_refusal_from_inside_the_forward_leaves_no_request_frame_in_a_cycle(monkeypatch, model):
    """Red team: the forward path's change that matters is a final, non-retriable refusal."""
    harness, caches, request = _handler(monkeypatch, model)
    import djinn.server.hybrid_executor as executor_module

    class Failing:
        async def execute_with_lazy_outputs(self, **kw):
            raise _rejection()                     # raised by a hook during the forward
    try:
        assert (await request("owner", [1, 2, 3]))["status"] == "success"
        monkeypatch.setattr(executor_module, "get_hybrid_executor", lambda: Failing())
        out, frames = await _request_frames_left_as_garbage(lambda: request("owner", [4]))
        assert out["status"] == "error" and frames == 0, out
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_a_restore_that_loses_its_lease_leaves_no_request_frame_in_a_cycle(monkeypatch, model):
    """Red team: the restore task keeps its exception, whose traceback holds the frame."""
    from djinn.server.server import SessionLeaseInvalid       # the class the handler catches
    harness, caches, request = _handler(monkeypatch, model)
    try:
        assert (await request("owner", [1, 2, 3]))["status"] == "success"
        session = caches._sessions["owner"]
        calls = []

        async def restore(session_id, *, publication_guard=None, expected_ticket=None):
            calls.append(session_id)
            raise SessionLeaseInvalid(session_id, "lease revoked during restore")
        monkeypatch.setattr(caches, "restore_kv_from_host", restore)
        session.kv_cache, session.is_swapped, session.park_origin = None, True, "pressure"
        out, frames = await _request_frames_left_as_garbage(lambda: request("owner", [4], probe=True))
        assert out["status"] == "error" and calls == ["owner"] and frames == 0, out
    finally:
        harness.shutdown()


def test_forget_frames_clears_the_whole_cause_and_context_graph():
    from djinn.server.server import _forget_frames

    def raised(exc, cause=None):
        try:
            raise exc from cause
        except BaseException as e:      # noqa: BLE001
            return e
    root = raised(ValueError("root"))
    middle = raised(KeyError("middle"), root)
    top = raised(RuntimeError("top"), middle)
    top.__context__ = raised(OSError("context"))
    top.__context__.__context__ = top            # a cycle in the context chain
    _forget_frames(top)
    for e in (top, middle, root, top.__context__):
        assert e.__traceback__ is None
