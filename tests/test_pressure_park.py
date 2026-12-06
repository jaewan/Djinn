"""Pressure-driven parking (design_pressure_park_20261201)."""
import asyncio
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



@pytest.fixture(autouse=True)
def _immediate_idle_park(monkeypatch):
    """These tests drive the idle-park pass logic step by step; production
    coalesces kicks for DJINN_IDLE_PARK_COALESCE_MS before a pass starts."""
    monkeypatch.setenv("DJINN_IDLE_PARK_COALESCE_MS", "0")

def _use_wall_clock(caches):
    """Exercise the last_access fallback with the ages set by a parking test."""
    for session in caches._sessions.values():
        session.last_activity_monotonic = None


def _committed_pressure_park(caches, request):
    """The receipt and ownership that the transfer publishes atomically."""
    from djinn.server.multi_tenant.kv_session_manager import KVParkTicket, KVPlacementResult
    sid = request["session_id"]
    s = caches._sessions[sid]
    ticket = KVParkTicket(sid, s.incarnation, request["epoch"], s.content_version, "park-" + sid)
    s.park_ticket, s.park_origin, s.is_swapped, s.kv_cache = ticket, "pressure", True, None
    placement = KVPlacementResult("moved", moved_bytes=7, ticket=ticket,
                                  incarnation=s.incarnation, content_version=s.content_version)
    return {"status": "ok", "kv_action": "evicted", "kv_bytes": 7, "kv_placement": placement.as_dict()}


@pytest.mark.asyncio
async def test_partial_pressure_park_readmits_peer_and_resumes_exact_patch(monkeypatch):
    from transformers import LlamaConfig, LlamaForCausalLM
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    from djinn.server import host_swap_pool_v2 as pools, owned_phase, persistent_state_store as states
    from djinn.server.gpu_reservation import GpuReservationController
    from tests.test_v1_probe_step import _logits

    torch.manual_seed(41)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=97, hidden_size=16, intermediate_size=32,
                                        num_hidden_layers=2, num_attention_heads=2,
                                        num_key_value_heads=2)).eval()
    harness, caches, request = _handler(monkeypatch, model)
    monkeypatch.setenv("DJINN_IDLE_PARK", "0")
    monkeypatch.setattr("djinn.server.session_manager.get_session_manager", lambda: harness.manager)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    # Use the real managed host mapping, lease checks, copies and tickets on CPU.
    # Replace only device checks, the physical destination and the device fence.
    budget = HostMemoryBudget(1 << 20)
    pool = pools.HostSwapPool(pool_size_gb=0.001, host_budget=budget)
    monkeypatch.setattr(pools, "_global_swap_pool", pool)
    monkeypatch.setattr(pools, "get_swap_pool", lambda: pool)
    monkeypatch.setattr(pools, "_require_cuda_source", lambda *args: None)
    monkeypatch.setattr(pools, "_require_restore_device", lambda *args: None)
    monkeypatch.setattr(pools, "_require_stream_device", lambda *args: None)
    monkeypatch.setattr(pools, "_allocate_host_kv_tensor", lambda t: torch.empty_like(t))
    monkeypatch.setattr(pools, "_allocate_cuda_kv_tensor", lambda t, device: torch.empty_like(t))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    # Each capture holds one 16-wide fp32 row. Exactly one fits on the host.
    store = states.PersistentStateStore(device="cpu", session_manager=harness.manager,
                                        host_capacity_bytes=64, host_budget=budget)
    monkeypatch.setattr(states, "_store", store)
    monkeypatch.setattr(states, "get_persistent_state_store", lambda: store)
    reservation = GpuReservationController.reservation
    bob_admissions = []

    def reserve(controller, **kwargs):
        if kwargs.get("session_id") == "bob" and kwargs["phase"] == "prefill":
            bob_admissions.append(pool.is_swapped("alice"))
            if not bob_admissions[-1]:
                raise _rejection()
        return reservation(controller, **kwargs)

    monkeypatch.setattr(GpuReservationController, "reservation", reserve)
    observed_origin = []
    park_captures = store.park_session

    def park(session_id):
        session = caches._sessions[session_id]
        observed_origin.append((session.park_origin, session.park_ticket))
        return park_captures(session_id)

    monkeypatch.setattr(store, "park_session", park)
    transitions = []
    transition = owned_phase.handle_owned_phase

    async def phase(*args, **kwargs):
        result = await transition(*args, **kwargs)
        transitions.append(result)
        return result

    monkeypatch.setattr(owned_phase, "handle_owned_phase", phase)
    try:
        assert (await request("alice", [1, 2, 3]))["status"] == "success"
        alice = caches._sessions["alice"]
        kv_version, kv_bytes = alice.content_version, alice.bytes_used
        directives = [{"module": f"model.layers.{i}", "session_id": "alice", "state_id": f"revision{i}",
                       "positions": [0]} for i in range(2)]
        captured = await request("alice", [4], probe=True, _activation_directives={"capture": directives})
        assert captured["status"] == "success", captured
        entries = [store._require(d["state_id"], "alice") for d in directives]
        patch = {"patch": [dict(d, expected_version=entry.version) for d, entry in zip(directives, entries)]}
        before = await request("alice", [5], probe=True, _activation_directives=patch)
        plain = await request("alice", [5], probe=True)
        assert before["status"] == plain["status"] == "success", before
        assert not torch.equal(_logits(before), _logits(plain))

        bob = await request("bob", [7, 8])
        assert transitions and transitions[0].get("code") == "PHASE_TRANSITION_PARTIAL", transitions
        progress = transitions[0]["progress"]
        assert progress["kv_placement"]["outcome"] == "moved", progress
        assert bob["status"] == "success", (bob, harness.server._pressure_park_report())
        assert bob_admissions == [False, True]
        ticket = alice.park_ticket
        assert ticket is not None and ticket.content_version == kv_version
        assert observed_origin == [("pressure", ticket)]  # set before the capture refusal
        assert sorted(entry.residency.value for entry in entries) == ["parked", "resident"]
        counts = harness.server._pressure_park_report()
        assert (counts["parks"], counts["partial"], counts["failed"], counts["unrelieved"]) == (1, 1, 0, 0)
        assert counts["bytes"] == kv_bytes > 0 and counts["capture_bytes"] == 64

        after = await request("alice", [5], probe=True, _activation_directives=patch)
        assert after["status"] == "success", after
        assert torch.equal(_logits(before), _logits(after))
        assert alice.content_version == kv_version and alice.last_restored_park_id == ticket.park_id
        assert alice.park_origin is None and alice.park_ticket is None and not pool.is_swapped("alice")
    finally:
        harness.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("capture_bytes, successor", [(0, None), (21, None), (0, "client"), (0, "pressure")])
async def test_partial_without_current_kv_move_preserves_ownership(monkeypatch, model, capture_bytes, successor):
    from djinn.server import owned_phase
    from dataclasses import replace

    harness, caches, request = _handler(monkeypatch, model)

    async def fail(server, req, *, origin):
        if successor:
            # A delayed receipt is for a different ticket, even if the same
            # mechanism parked this newer image after the previous one.
            placement = _committed_pressure_park(caches, req)["kv_placement"]
            s = caches._sessions["victim"]
            s.park_ticket, s.park_origin = replace(s.park_ticket, park_id="new-image"), successor
        else:
            placement = {"outcome": "refused", "moved_bytes": 0, "ticket": None}
        return {"status": "error", "code": "PHASE_TRANSITION_PARTIAL",
                "progress": {"kv_placement": placement,
                             "persistent_state": {"moved_bytes": capture_bytes, "failed_states": 1}}}

    monkeypatch.setattr(owned_phase, "handle_owned_phase", fail)
    try:
        assert (await request("victim", [1, 2, 3]))["status"] == "success"
        assert await harness.server._pressure_park(exclude_session="bob", record={}) is None
        s = caches._sessions["victim"]
        assert s.is_swapped is bool(successor)
        assert s.park_origin == successor
        counts = harness.server._pressure_park_report()
        assert (counts["parks"], counts["partial"], counts["failed"], counts["unrelieved"]) == (0, 1, 1, 1)
        assert counts["bytes"] == 0 and counts["capture_bytes"] == capture_bytes
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_victims_are_quiescent_resident_other_sessions_least_recently_used_first(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    calls = []

    async def fake_phase(server, req, *, origin="client"):
        # G2 review: never the client origin (it would label an idle park's
        # unmoved record 'client' and block the session until it publishes).
        assert origin == "pressure"
        calls.append(req["session_id"])
        return _committed_pressure_park(caches, req)
    import djinn.server.owned_phase as owned_phase
    monkeypatch.setattr(owned_phase, "handle_owned_phase", fake_phase)
    try:
        for sid in ("old", "busy", "new", "me"):
            assert (await request(sid, [1, 2, 3]))["status"] == "success"
        caches._sessions["old"].last_access = time.time() - 100
        caches._sessions["busy"].last_access = time.time() - 200      # oldest, but has a live hold
        caches._sessions["new"].last_access = time.time() - 1      # newest, idle for 1 s
        busy_hold = harness.manager.admit_request("busy", 1, "inflight", time.monotonic() + 30)
        record = {}
        _use_wall_clock(caches)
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

    async def already(server, req, *, origin="client"):              # e.g. the client's own background park committed first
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

    async def fake_phase(server, req, *, origin="client"):
        calls.append(req["session_id"])
        return _committed_pressure_park(caches, req)
    import djinn.server.owned_phase as owned_phase
    monkeypatch.setattr(owned_phase, "handle_owned_phase", fake_phase)
    try:
        for sid in ("parking", "me"):
            assert (await request(sid, [1, 2, 3]))["status"] == "success"
        caches._operation_gates["parking"] = [None, 1]     # its copy holds the session gate (G2: not the record)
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
async def test_park_origin_is_client_from_the_start_of_io_wait(monkeypatch, model):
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
    async def fake_phase(server, req, *, origin="client"):
        raise AssertionError("no session is a valid victim")
    monkeypatch.setattr(owned_phase, "handle_owned_phase", fake_phase)
    try:
        for sid in ("busy", "parking", "me"):
            assert (await request(sid, [1, 2, 3]))["status"] == "success"
        caches._operation_gates["parking"] = [None, 1]
        for sid in ("busy", "parking"):
            caches._sessions[sid].last_access = time.time() - 1
        hold = harness.manager.admit_request("busy", 1, "inflight", time.monotonic() + 30)
        _use_wall_clock(caches)
        assert await harness.server._pressure_park(exclude_session="me", record={}) is None
        hold.release()
        report = harness.server._pressure_park_report()
        assert report["skipped"] == {"request_in_flight": 1, "operation_in_progress": 1}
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


# --- G2: idle parking off the request path (each test below failed at 5618d09) ---

calls_store = [None]


def _idle_rig(monkeypatch, harness, *, free, demand):
    """Record parks and publish the corresponding outcome and freed bytes."""
    import djinn.server.owned_phase as owned_phase
    from djinn.server import gpu_reservation
    calls = []

    async def fake_phase(server, req, *, origin="client"):
        sid = req["session_id"]
        calls.append((sid, req.get("kv_park"), origin))
        from djinn.server.multi_tenant.kv_session_manager import get_kv_session_manager
        sess = get_kv_session_manager()._sessions[sid]
        sess.background_park = ("p-" + sid, "moved", None)
        sess.last_park_release = ("p-" + sid, sess.bytes_used)
        sess.is_swapped = True
        free[0] += sess.bytes_used
        return {"status": "ok", "kv_action": "parking",
                "kv_placement": {"park_id": "p-" + sid}}
    monkeypatch.setattr(owned_phase, "handle_owned_phase", fake_phase)
    import djinn.server.persistent_state_store as pss
    store = SimpleNamespace(entries=set())
    store.has_session_entries = lambda sid: sid in store.entries
    store.empty_transition = lambda sid, op: None
    monkeypatch.setattr(pss, "get_persistent_state_store", lambda: store)
    calls_store[0] = store
    monkeypatch.setattr(harness.server, "_idle_park_free_bytes", lambda: free[0])
    monkeypatch.setattr(gpu_reservation.get_gpu_reservation_controller(), "recent_demand", lambda: demand)
    from djinn.server.multi_tenant.kv_session_manager import peek_kv_session_manager
    _use_wall_clock(peek_kv_session_manager())
    return calls


async def _idle_pass(server):
    server._kick_idle_park()
    await server._idle_park_task


@pytest.mark.asyncio
async def test_idle_park_retains_only_the_exact_shared_backing(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    monkeypatch.setenv('DJINN_KV_RETAIN_SHARED_IDLE', '1')
    try:
        for sid, ids in [('alice', [1, 2, 3]), ('bob', [1, 2, 3]), ('private', [1, 2, 4])]:
            assert (await request(sid, ids))['status'] == 'success'
            session = caches._sessions[sid]
            session.last_access = time.time() - 30
            session.bytes_used = 100
        alice, bob = (caches._sessions[sid] for sid in ('alice', 'bob'))
        opening = SimpleNamespace(cache=alice.kv_cache, owners=2, pending=0, size=100)
        alice.public_opening = bob.public_opening = opening
        bob.kv_cache = alice.kv_cache
        free = [0]
        calls = _idle_rig(monkeypatch, harness, free=free, demand=100)
        await _idle_pass(harness.server)
        assert calls == [('private', 'background', 'idle')]
        assert not alice.is_swapped and not bob.is_swapped

        # A departed owner leaves the final backing reclaimable by the usual path.
        bob.public_opening = None
        bob.is_swapped = True
        opening.owners = 1
        await _idle_pass(harness.server)
        assert calls[-1] == ('alice', 'background', 'idle')
    finally:
        harness.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize('active', [False, True])
async def test_shared_idle_parking_drains_only_a_fully_eligible_group(monkeypatch, model, active):
    from djinn.server import owned_phase
    harness, caches, request = _handler(monkeypatch, model)
    monkeypatch.setenv('DJINN_KV_RETAIN_SHARED_IDLE', '1')
    monkeypatch.setenv('DJINN_KV_PHYSICAL_PLACEMENT', '1')
    hold = None
    try:
        members = [f'shared-{i}' for i in range(5)]
        for sid in [*members, 'independent']:
            assert (await request(sid, [1, 2, 3]))['status'] == 'success'
            caches._sessions[sid].last_access = time.time() - 30
            caches._sessions[sid].bytes_used = 100 if sid in members else 30
        shared = [caches._sessions[sid] for sid in members]
        opening = SimpleNamespace(cache=shared[0].kv_cache, owners=5, pending=0, size=100)
        for session in shared:
            session.public_opening = opening
            session.kv_cache = opening.cache
        states = {sid: (caches._sessions[sid].content_version,
                        caches._sessions[sid].token_ids.tolist()) for sid in members}
        free = [0]
        _idle_rig(monkeypatch, harness, free=free, demand=100)
        calls, decisions = [], []
        harness.server._idle_park_observer = lambda event, sid, **kw: decisions.append((event, sid, kw))

        async def park(server, req, *, origin):
            sid = req['session_id']
            session = caches._sessions[sid]
            calls.append(sid)
            release = session.bytes_used
            if session.public_opening is not None:
                opening.owners -= 1
                session.public_opening = None
                release = 100 if opening.owners == 0 else 0
            session.is_swapped = True
            session.background_park = ('p-' + sid, 'moved', None)
            session.last_park_release = ('p-' + sid, release)
            free[0] += release
            return {'status': 'ok', 'kv_action': 'parking', 'kv_placement': {'park_id': 'p-' + sid}}

        monkeypatch.setattr(owned_phase, 'handle_owned_phase', park)
        if active:
            hold = harness.manager.admit_request(members[-1], 1, 'active', time.monotonic() + 10)
        await _idle_pass(harness.server)
        assert calls[0] == 'independent'  # releases bytes immediately
        if active:
            assert calls == ['independent']
            assert any(event == 'skip_shared' and members[-1] in detail['ineligible']
                       for event, _, detail in decisions)
            assert opening.owners == 5
            assert harness.server._idle_park_stats['bytes'] == 30
        else:
            assert set(calls[1:]) == set(members) and len(calls) == 6
            assert opening.owners == 0 and free[0] == 130
            assert harness.server._idle_park_stats['bytes'] == 130
            assert all((caches._sessions[sid].content_version,
                        caches._sessions[sid].token_ids.tolist()) == states[sid] for sid in members)
    finally:
        if hold is not None:
            hold.release()
        harness.shutdown()


@pytest.mark.parametrize('count', [128, 512, 1024])
def test_resident_backing_discovery_reads_each_session_once(count):
    from djinn.server.kv_placement_policy import resident_backing_groups

    visits = []
    opening = SimpleNamespace(cache=object())
    class Session:
        public_opening = opening
        is_swapped = False
        @property
        def kv_cache(self):
            visits.append(1)
            return opening.cache
    residents = {str(i): Session() for i in range(count)}
    groups = resident_backing_groups(residents)
    assert len(visits) == count and len(groups[id(opening)]) == count


@pytest.mark.asyncio
async def test_shared_group_is_not_drained_while_gpu_work_temporarily_consumes_headroom(monkeypatch, model):
    from djinn.server import gpu_serialization
    harness, caches, request = _handler(monkeypatch, model)
    monkeypatch.setenv('DJINN_KV_RETAIN_SHARED_IDLE', '1')
    monkeypatch.setattr(gpu_serialization, 'gpu_guard_idle', lambda: False)
    try:
        for sid in ('a', 'b'):
            assert (await request(sid, [1, 2, 3]))['status'] == 'success'
            caches._sessions[sid].last_access = time.time() - 30
            caches._sessions[sid].bytes_used = 100
        a, b = caches._sessions['a'], caches._sessions['b']
        opening = SimpleNamespace(cache=a.kv_cache, owners=2, pending=0, size=100)
        a.public_opening = b.public_opening = opening
        b.kv_cache = a.kv_cache
        calls = _idle_rig(monkeypatch, harness, free=[0], demand=100)
        await _idle_pass(harness.server)
        assert calls == [] and not a.is_swapped and not b.is_swapped
        assert harness.server._idle_park_stats['retained_shared'] >= 1
        assert harness.server._idle_park_wakeup is not None
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_an_idle_pass_parks_least_recently_used_idle_sessions_until_the_target_is_free(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    try:
        for sid in ("old", "busy", "older", "fresh", "gated"):
            assert (await request(sid, [1, 2, 3]))["status"] == "success"
        now = time.time()
        for sid, age in (("old", 50), ("busy", 300), ("older", 100), ("fresh", 0.01), ("gated", 400)):
            caches._sessions[sid].last_access = now - age
            caches._sessions[sid].bytes_used = 100
        busy_hold = harness.manager.admit_request("busy", 1, "inflight", time.monotonic() + 30)
        caches._operation_gates["gated"] = [None, 1]          # a transfer runs or waits on it
        free = [0]
        # target = demand 250 + spare 100 (largest resident KV) = 350: free 0 -> needs 4 parks of 100,
        # but only 'older' and 'old' are eligible ('busy' has a hold, 'gated' a KV operation, 'fresh'
        # was active 10 ms ago).
        calls = _idle_rig(monkeypatch, harness, free=free, demand=250)
        await _idle_pass(harness.server)
        assert calls == [("older", "background", "idle"), ("old", "background", "idle")], calls
        stats = harness.server._idle_park_stats
        assert stats["parks"] == 2 and stats["no_victim"] == 1
        assert harness.server._pressure_park_report()["idle_park"]["parks"] == 2
        # Both images have committed. Other sessions are still unavailable.
        calls.clear()
        free[0] = 150
        await _idle_pass(harness.server)
        assert calls == []
        busy_hold.release()
        del caches._operation_gates["gated"]
        # Releasing the hold and the gate makes two more victims available.
        await _idle_pass(harness.server)
        assert [c[0] for c in calls] == ["gated", "busy"], calls
        monkeypatch.setenv("DJINN_IDLE_PARK", "0")
        harness.server._idle_park_task = None
        harness.server._kick_idle_park()
        assert harness.server._idle_park_task is None
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_an_idle_pass_does_nothing_when_free_memory_covers_the_target(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    try:
        for sid in ("a", "b"):
            assert (await request(sid, [1, 2, 3]))["status"] == "success"
            caches._sessions[sid].last_access = time.time() - 60
            caches._sessions[sid].bytes_used = 100
        calls = _idle_rig(monkeypatch, harness, free=[350], demand=250)
        await _idle_pass(harness.server)
        assert calls == []
        calls = _idle_rig(monkeypatch, harness, free=[349], demand=250)
        await _idle_pass(harness.server)
        assert [c[0] for c in calls] == ["a"]
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_requests_kick_an_idle_pass_at_arrival_and_completion(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    kicks = []
    monkeypatch.setattr(harness.server, "_kick_idle_park", lambda: kicks.append(1))
    try:
        assert (await request("a", [1, 2, 3]))["status"] == "success"
        assert len(kicks) == 2
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_a_probe_restores_an_idle_parked_session(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    try:
        assert (await request("owner", [1, 2, 3]))["status"] == "success"
        session = caches._sessions["owner"]
        host = session.kv_cache

        async def restore(session_id, *, publication_guard=None, expected_ticket=None):
            s = caches._sessions[session_id]
            s.kv_cache, s.is_swapped = host, False
            return 1
        monkeypatch.setattr(caches, "restore_kv_from_host", restore)
        session.kv_cache, session.is_swapped, session.park_origin = None, True, "idle"
        out = await request("owner", [4], probe=True)
        assert out["status"] == "success", out
    finally:
        harness.shutdown()


def test_admission_records_the_free_bytes_each_admission_needed(monkeypatch):
    from djinn.server.gpu_reservation import GpuReservationController
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    c = GpuReservationController(safety_margin_bytes=10)
    assert c.recent_demand() == 0
    with c.reservation(phase="prefill", required_bytes=100):
        pass
    assert c.recent_demand() == 110                               # required + margin
    c._guaranteed["other"] = (500, 7, 0, 1)
    with c.reservation(phase="restore", required_bytes=0, persistent_bytes=40, session_id="me"):
        pass
    assert c.recent_demand() == 40 + 507 + 10                     # persistent + need_after + margin


# --- G2 review fixes (each failed before them) ---

@pytest.mark.asyncio
async def test_pressure_parking_skips_a_session_whose_idle_park_is_in_flight(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    calls = []

    async def fake_phase(server, req, *, origin="client"):
        calls.append(req["session_id"])
        return _committed_pressure_park(caches, req)
    import djinn.server.owned_phase as owned_phase
    monkeypatch.setattr(owned_phase, "handle_owned_phase", fake_phase)
    try:
        for sid in ("leaving", "other", "me"):
            assert (await request(sid, [1, 2, 3]))["status"] == "success"
        caches._sessions["leaving"].last_access = time.time() - 200
        caches._sessions["other"].last_access = time.time() - 100
        harness.server._idle_parking = {"leaving": ("p", 100, time.time())}
        caches._operation_gates["leaving"] = [None, 1]      # its copy holds the session gate
        _use_wall_clock(caches)
        assert await harness.server._pressure_park(exclude_session="me", record={}) == "other"
        assert calls == ["other"]
        assert harness.server._pressure_park_report()["skipped"].get("idle_parking") == 1
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_an_idle_pass_parks_stateful_sessions_and_backs_off_failed_victims(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    try:
        for sid in ("stateful", "flaky", "plain"):
            assert (await request(sid, [1, 2, 3]))["status"] == "success"
            caches._sessions[sid].bytes_used = 100
        now = time.time()
        for sid, age in (("stateful", 300), ("flaky", 200), ("plain", 100)):
            caches._sessions[sid].last_access = now - age
        calls = _idle_rig(monkeypatch, harness, free=[0], demand=10_000)
        calls_store[0].entries.add("stateful")   # v2: a KV-only idle park leaves its entries resident
        import djinn.server.owned_phase as owned_phase

        async def phase(server, req, *, origin="client"):
            calls.append(req["session_id"])
            if req["session_id"] == "flaky":
                return {"status": "error", "code": "PHASE_TRANSITION_FAILED"}
            sess = caches._sessions[req["session_id"]]
            sess.background_park, sess.is_swapped = ("p", "moved", None), True
            return {"status": "ok", "kv_action": "parking", "kv_placement": {"park_id": "p"}}
        monkeypatch.setattr(owned_phase, "handle_owned_phase", phase)
        await _idle_pass(harness.server)
        assert calls == ["stateful", "flaky", "plain"], calls
        calls.clear()
        for sid in ("stateful", "plain"):
            caches._sessions[sid].is_swapped = True          # committed
        await _idle_pass(harness.server)
        assert calls == [], calls                            # flaky is backing off
    finally:
        harness.shutdown()


def test_refused_admissions_do_not_raise_the_idle_park_target(monkeypatch):
    from djinn.server.gpu_reservation import GpuReservationController
    c = GpuReservationController(safety_margin_bytes=10)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=0: (1000, 2000))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    with c.reservation(phase="prefill", required_bytes=100):
        pass
    assert c.recent_demand() == 110
    with pytest.raises(GpuReservationRejected):
        with c.reservation(phase="prefill", required_bytes=5000):
            pass
    assert c.recent_demand() == 110


# --- G2 failure (gap_20261201 RESULTS G2): finished park records made sessions unparkable ---

@pytest.mark.asyncio
async def test_a_session_with_a_finished_background_park_record_is_a_victim_again(monkeypatch, model):
    """A committed background park leaves its outcome record; a restore keeps it
    (only a publishing step clears it, and probes never publish). Failed at ef9b1d3:
    neither parker would ever choose the session again."""
    harness, caches, request = _handler(monkeypatch, model)
    try:
        for sid in ("restored", "me"):
            assert (await request(sid, [1, 2, 3]))["status"] == "success"
        session = caches._sessions["restored"]
        session.last_access = time.time() - 60
        session.bytes_used = 100
        session.background_park = ("p1", "moved", None)    # parked in the background, then restored
        import djinn.server.owned_phase as owned_phase
        pressure_calls = []

        async def evict(server, req, *, origin="client"):
            pressure_calls.append(req["session_id"])
            return _committed_pressure_park(caches, req)
        monkeypatch.setattr(owned_phase, "handle_owned_phase", evict)
        _use_wall_clock(caches)
        source = session.kv_cache
        assert await harness.server._pressure_park(exclude_session="me", record={}) == "restored"
        session.is_swapped, session.park_ticket, session.kv_cache = False, None, source
        calls = _idle_rig(monkeypatch, harness, free=[0], demand=10_000)
        caches._sessions["me"].last_access = time.time()   # not idle
        await _idle_pass(harness.server)
        assert [c[0] for c in calls] == ["restored"], calls
    finally:
        harness.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome,origin,victim", [
    ("refused", "client", False),     # the client still holds a ticket its COMPUTE answers for
    ("failed", "client", False),
    ("stale", "client", False),
    ("refused", "idle", True),        # a server park's ticket is held by no client
    ("moved", "client", True),        # committed and restored since: certifies nothing
])
async def test_a_client_ticket_still_outstanding_keeps_its_session_from_server_parks(
        monkeypatch, model, outcome, origin, victim):
    """G2 review: parking over a client's unmoved background park would make its
    valid COMPUTE STALE_PARK_TICKET."""
    harness, caches, request = _handler(monkeypatch, model)
    try:
        for sid in ("s", "me"):
            assert (await request(sid, [1, 2, 3]))["status"] == "success"
        session = caches._sessions["s"]
        session.last_access, session.bytes_used = time.time() - 60, 100
        session.background_park, session.park_origin = ("p1", outcome, None), origin
        import djinn.server.owned_phase as owned_phase
        pressure_calls = []

        async def evict(server, req, *, origin="client"):
            pressure_calls.append(req["session_id"])
            return _committed_pressure_park(caches, req)
        monkeypatch.setattr(owned_phase, "handle_owned_phase", evict)
        _use_wall_clock(caches)
        source = session.kv_cache
        chosen = await harness.server._pressure_park(exclude_session="me", record={})
        assert (chosen == "s") is victim
        if victim:
            session.is_swapped, session.park_ticket, session.kv_cache = False, None, source
        calls = _idle_rig(monkeypatch, harness, free=[0], demand=10_000)
        caches._sessions["me"].last_access = time.time()
        await _idle_pass(harness.server)
        assert ([c[0] for c in calls] == ["s"]) is victim, calls
    finally:
        harness.shutdown()


# --- idle parking v2 (DESIGN_idle_park_v2): each test below failed at d308123 ---

@pytest.mark.asyncio
async def test_an_idle_pass_waits_for_each_park_to_commit(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    try:
        for sid in ("a", "b"):
            assert (await request(sid, [1, 2, 3]))["status"] == "success"
            caches._sessions[sid].last_access, caches._sessions[sid].bytes_used = time.time() - 60, 100
        calls = _idle_rig(monkeypatch, harness, free=[0], demand=150)
        import djinn.server.owned_phase as owned_phase
        release = asyncio.Event()
        held = []

        async def phase(server, req, *, origin="client"):
            sid = req["session_id"]
            calls.append(sid)

            async def park():                      # holds the gate until "committed"
                async with caches._session_operation(sid):
                    held.append(sid)
                    await release.wait()
                    caches._sessions[sid].is_swapped = True
                    caches._sessions[sid].background_park = ("p-" + sid, "moved", None)
            asyncio.ensure_future(park())
            await asyncio.sleep(0)
            return {"status": "ok", "kv_action": "parking", "kv_placement": {"park_id": "p-" + sid}}
        monkeypatch.setattr(owned_phase, "handle_owned_phase", phase)
        task = asyncio.ensure_future(_idle_pass(harness.server))
        for _ in range(20):
            await asyncio.sleep(0)
        assert calls == ["a"] and not task.done()       # waiting for a's commit before deciding more
        assert held == ["a"]
        release.set()
        await task
        assert calls[0] == "a" and caches._sessions["a"].is_swapped
    finally:
        harness.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("driver_free,flushed", [(100, True), (300, False)])
async def test_an_idle_pass_flushes_the_allocator_off_the_request_path(monkeypatch, model, driver_free, flushed):
    """Target met from cached bytes, but admission (driver-free only) would flush inside the
    next request: the pass flushes under the GPU lock instead, and only then."""
    harness, caches, request = _handler(monkeypatch, model)
    try:
        assert (await request("a", [1, 2, 3]))["status"] == "success"
        _idle_rig(monkeypatch, harness, free=[10_000], demand=250)          # target met
        flushes, guards = [], []
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (driver_free, 1 << 40))
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: flushes.append(1))
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
        import djinn.server.gpu_serialization as serial

        @contextlib.asynccontextmanager
        async def guard(*, phase="unknown", timeout_seconds=None):
            guards.append(phase)
            yield
        monkeypatch.setattr(serial, "gpu_execution_guard", guard)
        await _idle_pass(harness.server)
        assert bool(flushes) is flushed and (guards == ["idle_flush"]) is flushed
        assert harness.server._idle_park_stats.get("flushes", 0) == (1 if flushed else 0)
    finally:
        harness.shutdown()



@pytest.mark.asyncio
async def test_a_session_whose_probe_just_finished_is_not_idle(monkeypatch, model):
    """v2 review: probes never publish, so KV last_access stays at the request start;
    the server's own activity record decides idleness."""
    harness, caches, request = _handler(monkeypatch, model)
    try:
        for sid in ("probed", "old"):
            assert (await request(sid, [1, 2, 3]))["status"] == "success"
            caches._sessions[sid].last_access, caches._sessions[sid].bytes_used = time.time() - 60, 100
        calls = _idle_rig(monkeypatch, harness, free=[0], demand=10_000)
        assert (await request("probed", [4], probe=True))["status"] == "success"
        assert caches._sessions["probed"].last_activity_monotonic is not None
        await _idle_pass(harness.server)
        assert [c[0] for c in calls] == ["old"], calls
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_phase_activity_belongs_to_the_accepted_kv_incarnation(monkeypatch, model):
    from djinn.server import owned_phase, persistent_state_store as states, session_manager

    harness, caches, request = _handler(monkeypatch, model)
    monkeypatch.setenv("DJINN_IDLE_PARK", "0")
    monkeypatch.setattr(session_manager, "get_session_manager", lambda: harness.manager)
    store = states.PersistentStateStore(device="cpu", session_manager=harness.manager)
    monkeypatch.setattr(states, "_store", store)
    monkeypatch.setattr(states, "get_persistent_state_store", lambda: store)
    finished, deliver = asyncio.Event(), asyncio.Event()
    transition = owned_phase.handle_owned_phase

    async def delayed_reply(server, body):
        result = await transition(server, body)
        if result.get("status") == "ok" and body["epoch"] == 1:
            finished.set()  # the real phase has completed and released its hold
            await deliver.wait()
        return result

    monkeypatch.setattr(owned_phase, "handle_owned_phase", delayed_reply)
    signal = harness.server._handle_signal_phase
    body = {"session_id": "same", "epoch": 1, "phase": "COMPUTE"}
    pending = None
    try:
        assert (await request("same", [1, 2, 3]))["status"] == "success"
        old = caches._sessions["same"]
        old_stamp = old.last_activity_monotonic
        assert old_stamp is not None
        pending = asyncio.create_task(signal(body))
        await asyncio.wait_for(finished.wait(), 2)
        assert (await harness.server._handle_close_session(body))["status"] == "success"
        assert "same" not in caches._sessions
        assert (await request("same", [4, 5], epoch=2))["status"] == "success"
        current = caches._sessions["same"]
        assert current is not old and current._publication_lease is not old._publication_lease
        stamp = current.last_activity_monotonic
        assert stamp is not None

        deliver.set()
        assert (await pending)["status"] == "ok"
        assert old.last_activity_monotonic == old_stamp and current.last_activity_monotonic == stamp
        for input_, code in [(body, "STALE_EPOCH"),
                             (dict(body, epoch=2, phase="unknown"), "INVALID_PHASE"),
                             (dict(body, epoch=2, kv_ticket={}), "INVALID_KV_TICKET")]:
            assert (await signal(input_))["code"] == code
            assert current.last_activity_monotonic == stamp
        before = time.monotonic()
        assert (await signal(dict(body, epoch=2)))["status"] == "ok"
        assert before <= current.last_activity_monotonic <= time.monotonic()
    finally:
        deliver.set()
        if pending is not None:
            await pending
        harness.shutdown()


@pytest.mark.asyncio
async def test_unknown_phase_ids_leave_no_recency_or_kv_manager(monkeypatch, model):
    from djinn.server import session_manager
    from djinn.server.multi_tenant import kv_session_manager

    harness, _, _ = _handler(monkeypatch, model)
    monkeypatch.setattr(session_manager, "get_session_manager", lambda: harness.manager)
    monkeypatch.setattr(kv_session_manager, "_global_kv_session_manager", None)
    try:
        for index in range(12):
            result = await harness.server._handle_signal_phase(
                {"session_id": f"unopened-{index}", "epoch": 1, "phase": "COMPUTE"})
            assert result["code"] == "SESSION_LEASE_INVALID"
        malformed = await harness.server._handle_signal_phase({"session_id": [], "phase": "x"})
        assert malformed["code"] == "SESSION_ID_REQUIRED"
        assert kv_session_manager.peek_kv_session_manager() is None
        assert "_session_activity" not in vars(harness.server)
        assert getattr(harness.server, "_idle_park_task", None) is None
    finally:
        harness.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("first_releases_bytes", [True, False])
async def test_after_a_flush_that_frees_too_little_the_pass_parks_the_shortfall_then_flushes_again(monkeypatch, model, first_releases_bytes):
    if not first_releases_bytes:
        monkeypatch.setenv("DJINN_KV_PHYSICAL_PLACEMENT", "1")
    harness, caches, request = _handler(monkeypatch, model)
    try:
        for sid in ("a", "b", "c", "d"):
            assert (await request(sid, [1, 2, 3]))["status"] == "success"
            caches._sessions[sid].last_access, caches._sessions[sid].bytes_used = time.time() - 60, 100
        calls = _idle_rig(monkeypatch, harness, free=[10_000], demand=250)  # cached bytes "cover" it
        driver = [50]
        monkeypatch.setattr(harness.server, "_idle_park_driver_free", lambda: driver[0])

        flushes = []
        import djinn.server.owned_phase as owned_phase

        async def committing(server, req, *, origin="client"):     # the park commits, as joined
            calls.append((req["session_id"], req.get("kv_park"), origin))
            session = caches._sessions[req["session_id"]]
            session.is_swapped = True
            session.background_park = ("p", "moved", None)
            released = session.bytes_used if first_releases_bytes or req["session_id"] != "a" else 0
            session.last_park_release = ("p", released)
            return {"status": "ok", "kv_action": "parking", "kv_placement": {"park_id": "p"}}
        monkeypatch.setattr(owned_phase, "handle_owned_phase", committing)

        async def flush(demand, stats, force=False):
            flushes.append(force)
            return 60                                    # ran, but freed almost nothing
        monkeypatch.setattr(harness.server, "_idle_park_flush", flush)
        await _idle_pass(harness.server)
        # Shortfall 250 - 60 = 190 bytes: two parks of 100, then one more flush, then stop -
        # never every idle session (re-review: parks free into the cache, not the driver).
        expected = ["a", "b"] if first_releases_bytes else ["a", "b", "c"]
        assert [c[0] for c in calls] == expected, calls
        assert flushes == [False, True]
        assert harness.server._idle_park_stats["flush_short"] == 1
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_no_idle_flush_while_the_gpu_lock_is_held_or_awaited(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    try:
        import djinn.server.gpu_serialization as serial
        flushes = []
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: flushes.append(1))
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
        monkeypatch.setattr(harness.server, "_idle_park_driver_free", lambda: 10)
        monkeypatch.setattr(serial, "gpu_guard_idle", lambda: False)
        stats = {}
        assert await harness.server._idle_park_flush(100, stats) is None
        assert flushes == [] and stats["flush_busy"] == 1
        monkeypatch.setattr(serial, "gpu_guard_idle", lambda: True)

        @contextlib.asynccontextmanager
        async def guard(*, phase="unknown", timeout_seconds=None):
            yield
        monkeypatch.setattr(serial, "gpu_execution_guard", guard)
        assert await harness.server._idle_park_flush(100, stats) == 10
        assert flushes == [1]
        # It freed nothing: further flushes back off.
        assert await harness.server._idle_park_flush(100, stats) is None and stats["flush_backoff"] == 1
    finally:
        harness.shutdown()



# --- busywait_20261201: each test below failed at 7192a0b ---

@pytest.mark.asyncio
async def test_pressure_parking_prefers_long_idle_sessions_over_one_whose_request_just_ended(monkeypatch, model):
    """KV last_access is set when a request STARTS: a session whose long request just ended
    looked idle and was parked under its returning client (every Djinn run's first-step BUSY)."""
    harness, caches, request = _handler(monkeypatch, model)
    calls = []

    async def evict(server, req, *, origin="client"):
        calls.append(req["session_id"])
        return _committed_pressure_park(caches, req)
    import djinn.server.owned_phase as owned_phase
    monkeypatch.setattr(owned_phase, "handle_owned_phase", evict)
    try:
        for sid in ("just_done", "idle", "me"):
            assert (await request(sid, [1, 2, 3]))["status"] == "success"
        caches._sessions["just_done"].last_access = time.time() - 6.5    # its 6.5 s request started then...
        caches._sessions["idle"].last_access = time.time() - 3
        caches._sessions["idle"].last_activity_monotonic = None
        caches._sessions["just_done"].last_activity_monotonic = time.monotonic()  # ...and ended now
        record = {}
        assert await harness.server._pressure_park(exclude_session="me", record=record) == "idle"
        # A preference, not a filter: only when nothing longer-idle is left is it parked.
        assert await harness.server._pressure_park(exclude_session="me", record=record) == "just_done"
        assert harness.server._pressure_park_report()["skipped"].get("recently_active", 0) >= 1
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_a_request_waits_for_a_server_park_of_its_session_instead_of_busy(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    from djinn.server.owned_phase import server_park_holds
    try:
        assert (await request("s", [1, 2, 3]))["status"] == "success"
        park = harness.manager.admit_request("s", 1, "phase:x", time.monotonic() + 30)
        server_park_holds(harness.server).add(park)

        async def finish_park():
            await asyncio.sleep(0.05)
            park.release()
        releaser = asyncio.ensure_future(finish_park())
        out = await request("s", [4])
        await releaser
        assert out["status"] == "success", out
        assert harness.server._pressure_park_report()["server_park_waits"]["waits"] >= 1
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_a_request_still_gets_busy_at_once_when_a_client_holds_its_session(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    try:
        assert (await request("s", [1, 2, 3]))["status"] == "success"
        other = harness.manager.admit_request("s", 1, "phase:client", time.monotonic() + 30)
        started = time.monotonic()
        out = await request("s", [4])
        assert out["status"] == "error" and "SESSION_BUSY" in str(out), out
        assert time.monotonic() - started < 0.5
        other.release()
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_the_wait_for_a_server_park_is_bounded(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    from djinn.server.owned_phase import server_park_holds
    monkeypatch.setenv("DJINN_SERVER_PARK_WAIT_MS", "100")
    try:
        assert (await request("s", [1, 2, 3]))["status"] == "success"
        park = harness.manager.admit_request("s", 1, "phase:stuck", time.monotonic() + 30)
        server_park_holds(harness.server).add(park)
        started = time.monotonic()
        out = await request("s", [4])
        waited = time.monotonic() - started
        assert out["status"] == "error" and "SESSION_BUSY" in str(out), out
        assert 0.09 <= waited < 1.0, waited
        park.release()
    finally:
        harness.shutdown()



# --- busywait review fixes ---

@pytest.mark.asyncio
async def test_a_client_chosen_hold_id_cannot_pose_as_a_server_park(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    try:
        assert (await request("s", [1, 2, 3]))["status"] == "success"
        forged = harness.manager.admit_request("s", 1, "phase-server:forged", time.monotonic() + 30)
        started = time.monotonic()
        out = await request("s", [4])
        assert out["status"] == "error" and "SESSION_BUSY" in str(out) and time.monotonic() - started < 0.5
        forged.release()
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_a_server_park_plus_a_client_holder_still_gives_busy_at_once(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    from djinn.server.owned_phase import server_park_holds
    try:
        assert (await request("s", [1, 2, 3]))["status"] == "success"
        park = harness.manager.admit_request("s", 1, "phase:p", time.monotonic() + 30)
        server_park_holds(harness.server).add(park)
        lease = harness.manager.sessions["s"]
        from djinn.server.session_manager import RequestResourceHold
        other = RequestResourceHold(manager=harness.manager, lease=lease, epoch=1, request_id="client",
                                    deadline_monotonic=time.monotonic() + 30)
        lease.request_holds["client"] = other            # a second live holder that is not a park
        started = time.monotonic()
        out = await request("s", [4])
        assert out["status"] == "error" and "SESSION_BUSY" in str(out) and time.monotonic() - started < 0.5
        other.release()
        park.release()
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_the_wait_is_bounded_by_the_request_deadline(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    from djinn.server.owned_phase import server_park_holds
    try:
        assert (await request("s", [1, 2, 3]))["status"] == "success"
        park = harness.manager.admit_request("s", 1, "phase:stuck", time.monotonic() + 30)
        server_park_holds(harness.server).add(park)
        started = time.monotonic()
        out = await request("s", [4], _request_timeout_ms=150)
        waited = time.monotonic() - started
        assert out["code"] == "REQUEST_DEADLINE_EXCEEDED", out
        assert not harness.server._server_park_waiters
        assert waited < 1.0, waited                       # not the 5 s cap
        park.release()
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_park_wait_and_execution_share_the_ingress_deadline(monkeypatch, model):
    from djinn.server.owned_phase import server_park_holds
    harness, _, request = _handler(monkeypatch, model)
    try:
        assert (await request("s", [1, 2, 3]))["status"] == "success"
        park = harness.manager.admit_request("s", 1, "park", time.monotonic() + 30)
        server_park_holds(harness.server).add(park)
        deadlines = []
        original = harness.server._v1_deadline
        def deadline(*args, **kwargs):
            deadlines.append(original(*args, **kwargs))
            return deadlines[-1]
        monkeypatch.setattr(harness.server, "_v1_deadline", deadline)
        owner_deadlines = []
        async def blocked_execution(packet):
            owner_deadlines.append(packet["_v1_hold"].deadline_monotonic)
            await asyncio.Event().wait()
        monkeypatch.setattr(harness.server, "_run_with_qos", blocked_execution)
        task = asyncio.create_task(request("s", [4], _request_timeout_ms=150))
        async with asyncio.timeout(2):
            while "s" not in getattr(harness.server, "_server_park_waiters", {}):
                await asyncio.sleep(0)
        park.release()
        out = await asyncio.wait_for(task, 2)
        assert out["code"] == "REQUEST_DEADLINE_EXCEEDED"
        assert len(deadlines) == 1 and owner_deadlines == deadlines
        assert not harness.server._server_park_waiters
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_cancellation_while_waiting_leaves_only_the_park_holder(monkeypatch, model):
    from djinn.server.owned_phase import server_park_holds
    harness, _, request = _handler(monkeypatch, model)
    try:
        assert (await request("s", [1, 2, 3]))["status"] == "success"
        park = harness.manager.admit_request("s", 1, "park", time.monotonic() + 30)
        server_park_holds(harness.server).add(park)
        task = asyncio.create_task(request("s", [4]))
        async with asyncio.timeout(2):
            while "s" not in getattr(harness.server, "_server_park_waiters", {}):
                await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not harness.server._server_park_waiters
        assert list(park.lease.request_holds.values()) == [park]
        park.release()
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_last_completed_request_schedules_one_eligible_idle_park(monkeypatch, model):
    from djinn.server import owned_phase
    harness, caches, request = _handler(monkeypatch, model)
    try:
        monkeypatch.setenv("DJINN_IDLE_PARK_MIN_IDLE_MS", "50")
        calls = _idle_rig(monkeypatch, harness, free=[0], demand=100)
        moved = asyncio.Event()
        phase = owned_phase.handle_owned_phase
        async def observe(*args, **kwargs):
            result = await phase(*args, **kwargs)
            moved.set()
            return result
        monkeypatch.setattr(owned_phase, "handle_owned_phase", observe)
        assert (await request("quiet", [1, 2, 3]))["status"] == "success"
        await harness.server._idle_park_task
        assert not calls
        wakeup = harness.server._idle_park_wakeup
        caches._sessions["quiet"].last_activity_monotonic = time.monotonic()
        await _idle_pass(harness.server)
        assert wakeup.cancelled()
        # No second request or explicit hint is required to trigger the park.
        await asyncio.wait_for(moved.wait(), 2)
        await harness.server._idle_park_task
        assert calls == [("quiet", "background", "idle")]
        assert caches._sessions["quiet"].is_swapped
        assert harness.server._idle_park_stats["parks"] == 1
        assert getattr(harness.server, "_idle_park_wakeup", None) is None
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_timer_requires_demand_and_an_otherwise_quiescent_candidate(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    try:
        assert (await request("s", [1, 2, 3]))["status"] == "success"
        caches._sessions["s"].bytes_used = 100
        free = [0]
        _idle_rig(monkeypatch, harness, free=free, demand=100)
        monkeypatch.setenv("DJINN_IDLE_PARK_MIN_IDLE_MS", "2000")
        caches._sessions["s"].last_activity_monotonic = time.monotonic()
        hold = harness.manager.admit_request("s", 1, "busy", time.monotonic() + 30)
        await _idle_pass(harness.server)
        assert getattr(harness.server, "_idle_park_wakeup", None) is None
        hold.release()
        free[0] = 150  # admission demand fits; a speculative spare alone cannot arm a timer
        await _idle_pass(harness.server)
        assert getattr(harness.server, "_idle_park_wakeup", None) is None
        free[0] = 0
        await _idle_pass(harness.server)
        wakeup = harness.server._idle_park_wakeup
        harness.server._v1_stopping = True
        harness.server._kick_idle_park()
        assert wakeup.cancelled()
        assert getattr(harness.server, "_idle_park_wakeup", None) is None
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_rejected_background_park_never_credits_the_ticket(monkeypatch, model):
    from djinn.server import owned_phase
    harness, caches, request = _handler(monkeypatch, model)
    try:
        assert (await request("s", [1, 2, 3]))["status"] == "success"
        caches._sessions["s"].last_access = time.time() - 60
        _idle_rig(monkeypatch, harness, free=[0], demand=100)
        async def reject_after_mint(server, req, *, origin):
            caches._sessions["s"].background_park = ("p", "refused", "slab_exhausted")
            return {"status": "ok", "kv_action": "parking", "kv_placement": {"park_id": "p"}}
        monkeypatch.setattr(owned_phase, "handle_owned_phase", reject_after_mint)
        await _idle_pass(harness.server)
        await _idle_pass(harness.server)
        stats = harness.server._idle_park_stats
        assert (stats["scheduled"], stats["parks"], stats["bytes"], stats["failed"]) == (1, 0, 0, 1)
        assert not harness.server._idle_parking and not caches._sessions["s"].is_swapped
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_a_session_whose_request_is_waiting_is_not_a_park_victim(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    calls = []

    async def evict(server, req, *, origin="client"):
        calls.append(req["session_id"])
        return _committed_pressure_park(caches, req)
    import djinn.server.owned_phase as owned_phase
    monkeypatch.setattr(owned_phase, "handle_owned_phase", evict)
    try:
        for sid in ("waiting", "me"):
            assert (await request(sid, [1, 2, 3]))["status"] == "success"
        caches._sessions["waiting"].last_access = time.time() - 60
        _use_wall_clock(caches)
        harness.server._server_park_waiters = {"waiting": 1}
        assert await harness.server._pressure_park(exclude_session="me", record={}) is None and calls == []
        assert harness.server._pressure_park_report()["skipped"].get("request_waiting") == 1
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_recently_active_sessions_are_still_parked_when_nothing_else_relieves_pressure(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    calls = []

    async def evict(server, req, *, origin="client"):
        calls.append(req["session_id"])
        return _committed_pressure_park(caches, req)
    import djinn.server.owned_phase as owned_phase
    monkeypatch.setattr(owned_phase, "handle_owned_phase", evict)
    try:
        for sid in ("busy_a", "busy_b", "me"):
            assert (await request(sid, [1, 2, 3]))["status"] == "success"
        now = time.monotonic()
        caches._sessions["busy_a"].last_activity_monotonic = now - 0.05
        caches._sessions["busy_b"].last_activity_monotonic = now - 0.01
        assert await harness.server._pressure_park(exclude_session="me", record={}) == "busy_a"
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_shutdown_during_the_wait_returns_server_draining(monkeypatch, model):
    harness, caches, request = _handler(monkeypatch, model)
    from djinn.server.owned_phase import server_park_holds
    try:
        assert (await request("s", [1, 2, 3]))["status"] == "success"
        park = harness.manager.admit_request("s", 1, "phase:p", time.monotonic() + 30)
        server_park_holds(harness.server).add(park)

        async def stop_soon():
            await asyncio.sleep(0.05)
            harness.server._v1_stopping = True
        stopper = asyncio.ensure_future(stop_soon())
        out = await request("s", [4])
        await stopper
        assert out["status"] == "error" and "SERVER_DRAINING" in str(out), out
        assert not getattr(harness.server, "_server_park_waiters", {})      # marker released
        harness.server._v1_stopping = False
        park.release()
    finally:
        harness.shutdown()


@pytest.mark.asyncio
async def test_idle_park_kicks_coalesce_before_the_pass(monkeypatch):
    """A kick starts the pass only after the coalescing delay; later kicks join it."""
    import asyncio as _asyncio
    from djinn.server.server import DjinnServer
    monkeypatch.setenv("DJINN_IDLE_PARK_COALESCE_MS", "30")
    server = object.__new__(DjinnServer)
    seen = []
    monkeypatch.setattr(DjinnServer, "_idle_park_free_bytes", lambda self: seen.append("read") or None)
    server._kick_idle_park()
    first = server._idle_park_task
    await _asyncio.sleep(0.005)
    server._kick_idle_park()
    assert server._idle_park_task is first and seen == []
    await first
    assert seen == ["read"]
