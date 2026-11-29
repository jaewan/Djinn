"""Adversarial lifecycle schedules for the V1 request/session lifetime profile.

These controls run against the harness in ``tests/request_lifetime_harness.py``:
the real SessionManager, the real server close coordinator, the real cleanup
loop and an arena-tracking VMU.  The numbered schedules follow §4 of
``docs/REQUEST_LEASE_LIFETIME_DECISION_20260914.md``.
"""

import asyncio
import threading
import time

import pytest

from djinn.server.session_manager import SessionState
from tests.request_lifetime_harness import (
    ArenaUseAfterFree, barrier_body, build_harness, enable_real_scheduler,
)


@pytest.fixture
def harness(monkeypatch):
    value = build_harness(monkeypatch)
    yield value
    value.shutdown()


# --- Schedule 3: STARTED outlives heartbeat expiry -------------------------
@pytest.mark.asyncio
async def test_schedule3_started_request_outlives_heartbeat_without_losing_arena(
        harness):
    """A healthy started request must finish across soft expiry, arena intact.

    This is the H1 incident inverted: the arena must still be live when the
    model publishes, and the free must land after the borrow is gone.
    """
    entered, release = asyncio.Event(), asyncio.Event()
    harness.server._execute_model_impl = barrier_body(
        harness, entered=entered, release=release, session_id="s")
    await harness.start_cleanup_loop()
    try:
        request = asyncio.create_task(harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {}}))
        await asyncio.wait_for(entered.wait(), 2)

        harness.expire("s")
        killer = harness.kill_in_thread("s", only_if_expired=True)
        assert await harness.wait_state("s", SessionState.EXPIRY_DRAINING)

        # Soft expiry must not have reclaimed anything yet.
        assert "s" in harness.vmu.live_generations()
        assert harness.trace.index("arena_free") == -1

        release.set()
        result = await asyncio.wait_for(request, 2)
        assert result["status"] == "success"

        assert await harness.join_thread(killer)
    finally:
        release.set()
        await harness.stop_cleanup_loop()

    assert harness.trace.happened_before("request_release", "arena_free")
    assert harness.trace.happened_before("arena_touch", "arena_free")
    assert harness.manager.sessions["s"].state == SessionState.CLEANED
    assert "s" not in harness.vmu.live_generations()


@pytest.mark.asyncio
async def test_schedule3_variant_real_scheduler_grants_started_then_survives(harness):
    """Same ordering through the actual BasicQosScheduler child/slot join."""
    enable_real_scheduler(harness)
    entered, release = asyncio.Event(), asyncio.Event()
    harness.server._execute_model_impl = barrier_body(
        harness, entered=entered, release=release, session_id="sched")
    await harness.start_cleanup_loop()
    try:
        request = asyncio.create_task(harness.server._handle_execute_model(
            {"session_id": "sched", "epoch": 1, "fingerprint": "fp", "inputs": {}}))
        await asyncio.wait_for(entered.wait(), 2)
        harness.expire("sched")
        killer = harness.kill_in_thread("sched", only_if_expired=True)
        assert await harness.wait_state("sched", SessionState.EXPIRY_DRAINING)
        release.set()
        assert (await asyncio.wait_for(request, 2))["status"] == "success"
        assert await harness.join_thread(killer)
    finally:
        release.set()
        await harness.stop_cleanup_loop()

    assert harness.server.qos_scheduler._inflight_total == 0
    assert harness.tenant.usage() == 0.0
    assert harness.manager.sessions["sched"].state == SessionState.CLEANED


# --- Schedule 6: soft expiry upgraded to explicit close --------------------
@pytest.mark.asyncio
async def test_schedule6_explicit_close_upgrades_a_running_expiry_drain(harness):
    """A hard CLOSE arriving mid-expiry-drain must revoke, not merely observe.

    The graceful coordinator is already waiting for a borrow that only the hard
    close is authorized to take away.  If CLOSE just joins that wait, the two
    block each other for the whole cleanup budget.
    """
    entered, release = asyncio.Event(), asyncio.Event()

    async def body(request):
        request["_v1_hold"].grant_started()
        harness.vmu.touch("s", who="model_entry")
        entered.set()
        await asyncio.Event().wait()  # never finishes on its own

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()
    try:
        request = asyncio.create_task(harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {}}))
        await asyncio.wait_for(entered.wait(), 2)

        harness.expire("s")
        killer = harness.kill_in_thread("s", only_if_expired=True)
        assert await harness.wait_state("s", SessionState.EXPIRY_DRAINING)

        lease = harness.manager.sessions["s"]
        closed = await asyncio.wait_for(
            harness.server._close_v1_session("s", 1, expected_lease=lease), 5)
        assert closed is not None

        assert lease.hard_revoked, "CLOSE must upgrade the graceful drain"
        assert await harness.join_thread(killer)
        assert lease.state == SessionState.CLEANED
        assert "s" not in harness.vmu.live_generations()
        await asyncio.wait_for(asyncio.gather(request, return_exceptions=True), 2)
    finally:
        release.set()
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)
        await harness.stop_cleanup_loop()


# --- Schedule 9 / D4: CLEANED requires discharged terminal obligations -----
@pytest.mark.asyncio
async def test_schedule9_cleaned_only_after_terminal_outcome_is_recorded(harness):
    """Phase 2 must gate CLEANED on the retained outcome, not just the arena.

    D4 is explicit that marking CLEANED at the end of phase 1 lets a fresh
    incarnation claim the public id before the previous one's result exists.
    """
    key = ("s", 1, "e1")
    observation = {}

    async def body(request):
        request["_v1_hold"].grant_started()
        harness.vmu.touch("s", who="model_entry")
        return {"status": "success", "result": "candidate"}

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()

    async def watcher():
        while True:
            lease = harness.manager.sessions.get("s")
            state = None if lease is None else lease.state
            if state == SessionState.STATE_DRAINED and "drained_reopen" not in observation:
                # Storage is gone, but the outcome is not yet recorded: the
                # public identifier must still be unavailable here.
                observation["drained_result_present"] = (
                    key in harness.server._task_results)
                try:
                    harness.manager.admit_request(
                        "s", 2, "next", time.monotonic() + 10)
                    observation["drained_reopen"] = True
                except Exception:
                    observation["drained_reopen"] = False
            if state == SessionState.CLEANED:
                observation["result_present"] = key in harness.server._task_results
                return
            await asyncio.sleep(0)

    watch = asyncio.create_task(watcher())
    try:
        queued = await harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {},
             "_async_mode": True, "execution_id": "e1", "_session_finalize": True})
        assert queued["status"] == "queued"
        await asyncio.wait_for(watch, 5)
    finally:
        watch.cancel()
        await asyncio.gather(watch, return_exceptions=True)
        await harness.stop_cleanup_loop()

    assert observation["result_present"], (
        "session reached CLEANED before its terminal outcome was recorded")
    assert observation.get("drained_reopen") is False, (
        "a replacement incarnation was admitted while the previous outcome "
        "was still unwritten")
    assert observation.get("drained_result_present") is False, (
        "schedule did not actually observe the window it claims to test")


# --- Schedule 4: total request deadline is a revocation authority ----------
@pytest.mark.asyncio
async def test_schedule4_request_deadline_revokes_without_destroying_session(
        harness, monkeypatch):
    """The deadline must actively revoke the request, then leave the lease usable.

    Deadline is per-request authority: it cancels the offending work and records
    a terminal disposition, but it must not tear down a healthy incarnation that
    a retry can still use.
    """
    monkeypatch.setenv("DJINN_REQUEST_TIMEOUT_DEFAULT_MS", "120")
    entered = asyncio.Event()

    async def body(request):
        request["_v1_hold"].grant_started()
        harness.vmu.touch("s", who="model_entry")
        entered.set()
        await asyncio.Event().wait()  # exceeds the total deadline

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()
    try:
        request = asyncio.create_task(harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {}}))
        await asyncio.wait_for(entered.wait(), 2)

        # No external close, no cancellation: the deadline alone must end it.
        result = await asyncio.wait_for(request, 3)
        assert result["status"] == "error"
        assert result["code"] == "REQUEST_DEADLINE_EXCEEDED"

        lease = harness.manager.sessions["s"]
        assert lease.resource_borrows == 0, "deadline must release the hold"
        assert lease.state == SessionState.ACTIVE, (
            "per-request deadline must not destroy the incarnation")
        assert harness.tenant.usage() == 0.0, "deadline must release quota"

        # The surviving incarnation still admits work at the same epoch.
        retry = harness.manager.admit_request("s", 1, "retry", time.monotonic() + 10)
        retry.release()
    finally:
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)
        await harness.stop_cleanup_loop()


# --- Schedule 16: output ownership, aliasing and honest accounting ---------
def _slab_vmu(capacity=1 << 20, device="cpu"):
    """Minimal stand-in for the VMU Data segment: one slab, lazily held."""
    import torch
    from types import SimpleNamespace

    buffer = torch.zeros(capacity, dtype=torch.uint8, device=device)
    return SimpleNamespace(data_segment=SimpleNamespace(buffer=buffer))


def _session_view(vmu, offset_bytes, count, dtype=None):
    """A view into the slab, exactly as DataSegment.get_session_view builds one."""
    import torch

    dtype = dtype or torch.float32
    width = torch.empty(0, dtype=dtype).element_size()
    buffer = vmu.data_segment.buffer
    return buffer[offset_bytes:offset_bytes + count * width].view(dtype)


def test_schedule16_arena_view_is_copied_and_survives_reclamation():
    """A response aliasing the arena must outlive the arena being overwritten."""
    import torch
    from djinn.server.server import _detach_v1_output, _plan_v1_detach

    vmu = _slab_vmu()
    view = _session_view(vmu, 0, 8)
    view.copy_(torch.arange(8, dtype=torch.float32))

    plan = _plan_v1_detach({"logits": view}, vmu)
    assert plan.host_bytes == 32, "charge must equal the view, not the whole slab"
    detached = _detach_v1_output({"logits": view}, plan)

    # Reclaim: the arena bytes are handed to someone else.
    vmu.data_segment.buffer.zero_()
    assert torch.equal(detached["logits"], torch.arange(8, dtype=torch.float32))
    assert detached["logits"].data_ptr() != view.data_ptr()


def test_schedule16_non_arena_output_is_not_copied():
    """Caching-allocator tensors are already independent; copying them is waste."""
    import torch
    from djinn.server.server import _detach_v1_output, _plan_v1_detach

    vmu = _slab_vmu()
    logits = torch.randn(512, 1024)  # 2 MiB, allocated outside the arena
    plan = _plan_v1_detach({"logits": logits}, vmu)

    assert plan.cuda_bytes == 0 and plan.host_bytes == 0
    detached = _detach_v1_output({"logits": logits}, plan)
    assert detached["logits"].data_ptr() == logits.data_ptr()


def test_schedule16_shared_view_is_copied_once_and_stays_aliased():
    """Two references to one view must not become two independently charged copies."""
    import torch
    from djinn.server.server import _detach_v1_output, _plan_v1_detach

    vmu = _slab_vmu()
    view = _session_view(vmu, 0, 16)
    payload = {"a": view, "b": view, "nested": [view]}

    plan = _plan_v1_detach(payload, vmu)
    assert plan.host_bytes == 64, "one view charged once, not three times"

    detached = _detach_v1_output(payload, plan)
    assert detached["a"].data_ptr() == detached["b"].data_ptr()
    assert detached["nested"][0].data_ptr() == detached["a"].data_ptr()
    assert detached["a"].data_ptr() != view.data_ptr()


def test_schedule16_overlapping_views_are_each_charged():
    """Overlapping detachment storage must be admitted within the budget."""
    import torch
    from djinn.server.server import _plan_v1_detach

    vmu = _slab_vmu()
    whole = _session_view(vmu, 0, 32)
    half = _session_view(vmu, 0, 16)

    plan = _plan_v1_detach({"whole": whole, "half": half}, vmu)
    # Distinct views get distinct copies, and the charge says so rather than
    # deduplicating them down to the storage they happen to share.
    assert plan.host_bytes == 32 * 4 + 16 * 4


def test_schedule16_without_a_vmu_every_tensor_is_copied():
    """Unprovable origin must fail towards independence, not towards speed."""
    import torch
    from djinn.server.server import _detach_v1_output, _plan_v1_detach

    original = torch.ones(4)
    plan = _plan_v1_detach({"x": original}, None)
    assert plan.host_bytes == 16
    detached = _detach_v1_output({"x": original}, plan)
    assert detached["x"].data_ptr() != original.data_ptr()


# --- Schedule 1: admission versus close has exactly one winner -------------
@pytest.mark.asyncio
async def test_schedule1_admission_losing_to_close_leaks_no_provisional_hold(harness):
    """A refused admission must leave nothing behind for the close to wait on."""
    hold = harness.manager.admit_request("s", 1, "first", time.monotonic() + 10)
    hold.grant_started()
    hold.release()
    lease = harness.manager.sessions["s"]

    await harness.start_cleanup_loop()
    try:
        closed = await asyncio.wait_for(
            harness.server._close_v1_session("s", 1, expected_lease=lease), 5)
        assert closed is not None
    finally:
        await harness.stop_cleanup_loop()

    assert lease.state == SessionState.CLEANED
    # Same epoch is now permanently inadmissible; a strictly newer one is not.
    with pytest.raises(Exception):
        harness.manager.admit_request("s", 1, "late", time.monotonic() + 10)
    assert lease.request_holds == {}
    assert lease.resource_borrows == 0
    assert lease.terminal_obligations == set()


# --- Schedule 5: monitor passes while the event loop is blocked ------------
@pytest.mark.asyncio
async def test_schedule5_monitor_coalesces_and_frees_nothing_while_loop_blocked(
        harness):
    """A blocked loop must delay cleanup, never authorize it.

    The model body here blocks the loop itself, which is what an inline forward
    does. Every observation about that window therefore has to be made from
    another thread -- a coroutine could not run to make it.
    """
    entered = threading.Event()
    release = threading.Event()
    observed = {}

    async def body(request):
        request["_v1_hold"].grant_started()
        harness.vmu.touch("s", who="model_entry")
        entered.set()
        release.wait(5)  # blocking on purpose: the event loop stops here
        harness.vmu.touch("s", who="model_publish")
        return {"status": "success", "result": "ok"}

    def watchdog():
        """Drive expiry and monitor passes while the loop cannot run."""
        if not entered.wait(3):
            return
        harness.expire("s")
        killers = [harness.kill_in_thread("s", only_if_expired=True)
                   for _ in range(3)]
        time.sleep(0.2)
        lease = harness.manager.sessions["s"]
        observed["arena_free_index"] = harness.trace.index("arena_free")
        observed["arena_live"] = "s" in harness.vmu.live_generations()
        observed["borrows"] = lease.resource_borrows
        observed["state"] = lease.state
        observed["killers"] = killers
        release.set()

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()
    watcher = threading.Thread(target=watchdog, daemon=True)
    watcher.start()
    request = asyncio.create_task(harness.server._handle_execute_model(
        {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {}}))
    try:
        assert (await asyncio.wait_for(request, 6))["status"] == "success"
        assert await harness.join_thread(watcher)
        for killer in observed.get("killers", []):
            assert await harness.join_thread(killer)
    finally:
        release.set()
        await harness.stop_cleanup_loop()

    # Nothing was reclaimed while the borrow was live and the loop was stuck.
    assert observed["arena_free_index"] == -1
    assert observed["arena_live"] is True
    assert observed["borrows"] == 1
    assert observed["state"] == SessionState.EXPIRY_DRAINING
    # Repeated passes coalesced onto one close: one free, one accounted kill.
    assert harness.trace.count("arena_free") == 1
    assert harness.manager.stats["sessions_killed"] == 1
    assert harness.manager.sessions["s"].state == SessionState.CLEANED


# --- Schedule 10: phase-1 failure cannot become terminal SUCCESS -----------
@pytest.mark.asyncio
async def test_schedule10_cleanup_failure_refuses_success_and_reuse(harness):
    """Cleanup that failed must not be reported as a clean self-finalization."""
    async def failing_close(session_id):
        raise RuntimeError("injected KV release failure")

    harness.kv.close_session = failing_close

    async def body(request):
        request["_v1_hold"].grant_started()
        harness.vmu.touch("s", who="model_entry")
        return {"status": "success", "result": "candidate"}

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()
    try:
        result = await asyncio.wait_for(harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {},
             "_session_finalize": True}), 10)
    finally:
        await harness.stop_cleanup_loop()

    assert result["status"] == "error"
    assert result["code"] == "SESSION_CLEANUP_FAILED"
    lease = harness.manager.sessions["s"]
    assert lease.state == SessionState.FAILED
    # The arena it could not safely reclaim is still owned, not orphaned.
    assert "s" in harness.vmu.live_generations()
    assert harness.trace.index("arena_free") == -1
    with pytest.raises(Exception):
        harness.manager.admit_request("s", 2, "after", time.monotonic() + 10)


# --- Schedule 8: a committed outcome is immutable under late close ---------
@pytest.mark.asyncio
async def test_schedule8_close_after_commit_cannot_rewrite_the_result(harness):
    """Once an outcome is chosen and stored, a later close may not reclassify it."""
    key = ("s", 1, "e1")

    async def body(request):
        request["_v1_hold"].grant_started()
        harness.vmu.touch("s", who="model_entry")
        return {"status": "success", "result": "committed"}

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()
    try:
        await harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {},
             "_async_mode": True, "execution_id": "e1"})
        deadline = time.monotonic() + 3
        while key not in harness.server._task_results and time.monotonic() < deadline:
            await asyncio.sleep(0.005)
        assert harness.server._task_results[key]["result"] == "committed"

        closed = await asyncio.wait_for(
            harness.server._handle_close_session({"session_id": "s", "epoch": 1}), 5)
        assert closed["status"] == "success"

        queried = await harness.server._handle_query_result(
            {"session_id": "s", "epoch": 1, "execution_id": "e1"})
        assert queried["result"] == "committed"
    finally:
        await harness.stop_cleanup_loop()

    assert harness.manager.sessions["s"].state == SessionState.CLEANED


# --- Schedule 2: queued work is cancelled without ever reaching the model --
@pytest.mark.asyncio
async def test_schedule2_queued_request_is_cancelled_before_any_model_call(harness):
    """Closing a session must cancel its queued work with zero model calls."""
    enable_real_scheduler(harness, max_concurrent=1)
    calls = []
    occupied, release = asyncio.Event(), asyncio.Event()

    async def body(request):
        request["_v1_hold"].grant_started()
        session_id = request["session_id"]
        calls.append(session_id)
        if session_id == "a":
            occupied.set()
            await release.wait()
        return {"status": "success", "result": session_id}

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()
    try:
        blocker = asyncio.create_task(harness.server._handle_execute_model(
            {"session_id": "a", "epoch": 1, "fingerprint": "fp", "inputs": {}}))
        await asyncio.wait_for(occupied.wait(), 2)

        queued = await harness.server._handle_execute_model(
            {"session_id": "b", "epoch": 1, "fingerprint": "fp", "inputs": {},
             "_async_mode": True, "execution_id": "qb"})
        assert queued["status"] == "queued"
        await asyncio.sleep(0.05)  # let it reach the scheduler queue
        assert "b" not in calls

        closed = await asyncio.wait_for(
            harness.server._handle_close_session({"session_id": "b", "epoch": 1}), 5)
        assert closed["status"] == "success"

        assert "b" not in calls, "a cancelled queued request must never execute"
        outcome = await harness.server._handle_query_result(
            {"session_id": "b", "epoch": 1, "execution_id": "qb"})
        assert outcome["code"] == "REQUEST_CANCELLED"
        assert harness.manager.sessions["b"].state == SessionState.CLEANED

        release.set()
        assert (await asyncio.wait_for(blocker, 3))["status"] == "success"
    finally:
        release.set()
        await harness.stop_cleanup_loop()

    assert harness.server.qos_scheduler._inflight_total == 0
    assert harness.tenant.usage() == 0.0


# --- Schedule 7: repeated cancellation yields one terminal disposition -----
@pytest.mark.asyncio
async def test_schedule7_repeated_close_yields_one_terminal_outcome(harness):
    """Close is idempotent: a second call acknowledges, it does not re-tear-down."""
    entered = asyncio.Event()

    async def body(request):
        request["_v1_hold"].grant_started()
        harness.vmu.touch("s", who="model_entry")
        entered.set()
        await asyncio.Event().wait()

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()
    try:
        await harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {},
             "_async_mode": True, "execution_id": "e1"})
        await asyncio.wait_for(entered.wait(), 2)

        first = await asyncio.wait_for(
            harness.server._handle_close_session({"session_id": "s", "epoch": 1}), 5)
        second = await asyncio.wait_for(
            harness.server._handle_close_session({"session_id": "s", "epoch": 1}), 5)
        assert first["status"] == "success" and second["status"] == "success"
    finally:
        await harness.stop_cleanup_loop()

    assert harness.trace.count("arena_free") == 1
    assert harness.manager.stats["sessions_killed"] == 1
    outcome = await harness.server._handle_query_result(
        {"session_id": "s", "epoch": 1, "execution_id": "e1"})
    assert outcome["code"] == "REQUEST_CANCELLED"


# --- Schedule 11: a second distinct mutation is refused -------------------
@pytest.mark.asyncio
async def test_schedule11_second_distinct_mutation_is_refused(harness):
    """V1 admits one mutating request per session; the second must not queue."""
    entered, release = asyncio.Event(), asyncio.Event()
    harness.server._execute_model_impl = barrier_body(
        harness, entered=entered, release=release, session_id="s")
    await harness.start_cleanup_loop()
    try:
        first = asyncio.create_task(harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {}}))
        await asyncio.wait_for(entered.wait(), 2)

        second = await harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {}})
        assert second["status"] == "error"
        assert second["code"] == "REQUEST_ADMISSION_REFUSED"
        assert "BUSY" in second["message"]

        release.set()
        assert (await asyncio.wait_for(first, 3))["status"] == "success"
    finally:
        release.set()
        await harness.stop_cleanup_loop()

    # The refusal took no borrow and left no obligation behind.
    lease = harness.manager.sessions["s"]
    assert lease.resource_borrows == 0
    assert lease.terminal_obligations == set()


# --- Schedule 14: an old incarnation's close cannot touch its replacement --
@pytest.mark.asyncio
async def test_schedule14_old_coordinator_cannot_affect_the_replacement(harness):
    """Exact-lease identity, not the public id, decides what a close may act on."""
    await harness.start_cleanup_loop()
    try:
        hold = harness.manager.admit_request("s", 1, "r1", time.monotonic() + 10)
        hold.grant_started()
        hold.release()
        old_lease = harness.manager.sessions["s"]
        await asyncio.wait_for(
            harness.server._close_v1_session("s", 1, expected_lease=old_lease), 5)
        assert old_lease.state == SessionState.CLEANED
        old_coordinator = harness.manager.close_coordinator_for(old_lease)

        replacement = harness.manager.admit_request(
            "s", 2, "r2", time.monotonic() + 10)
        new_lease = harness.manager.sessions["s"]
        assert new_lease is not old_lease
        # Replacing the incarnation releases the old exact coordinator.
        assert harness.manager.close_coordinator_for(old_lease) is None

        # A delayed close for the retired incarnation must refuse, not act.
        with pytest.raises(Exception):
            await harness.server._close_v1_session(
                "s", 1, expected_lease=old_lease)

        assert new_lease.state == SessionState.ACTIVE
        assert new_lease.resource_borrows == 1
        assert "s" in harness.vmu.live_generations()
        replacement.release()
        harness.manager.discharge_terminal_obligation(replacement)
        if old_coordinator is not None:
            assert old_coordinator.phase2_done.is_set()
    finally:
        await harness.stop_cleanup_loop()


# --- Schedule 17: a stopped loop cannot be told the close succeeded --------
def test_schedule17_stopped_loop_waiter_does_not_break_completion():
    """Completion must survive a waiter whose loop is gone, without falling back."""
    from djinn.server.session_manager import (
        PHASE_STATE_DRAINED, SessionCloseCoordinator, SessionLease,
    )

    lease = SessionLease(session_id="s", created_at=time.time(),
                         last_heartbeat=time.time(),
                         last_heartbeat_monotonic=time.monotonic())
    coordinator = SessionCloseCoordinator(lease=lease, cause="close")

    loop = asyncio.new_event_loop()

    async def register():
        return coordinator.waiter(PHASE_STATE_DRAINED)

    future = loop.run_until_complete(register())
    loop.close()

    # The close still completes for thread-side waiters; the dead loop simply
    # never learns, which is correct: it cannot acknowledge anything.
    coordinator.complete(PHASE_STATE_DRAINED)
    assert coordinator.phase1_done.is_set()
    assert not future.done()


# --- Schedule 18: bulk teardown honors protected ownership -----------------
@pytest.mark.asyncio
async def test_schedule18_cleanup_all_retains_a_protected_live_incarnation(harness):
    """cleanup_all must not free an arena a live request still borrows."""
    hold = harness.manager.admit_request("s", 1, "r", time.monotonic() + 10)
    hold.grant_started()

    # kill_session bounds its drain wait, so this reports failure rather than
    # reclaiming storage a started request is still entitled to use.
    await asyncio.to_thread(
        lambda: pytest.raises(Exception, harness.manager.cleanup_all))

    lease = harness.manager.sessions["s"]
    assert lease.state == SessionState.FAILED
    assert "s" in harness.vmu.live_generations()
    assert harness.trace.index("arena_free") == -1
    assert lease.resource_borrows == 1
    hold.release()
    harness.manager.discharge_terminal_obligation(hold)


# --- Schedule 20: public dispatch preserves the lifetime identity ----------
@pytest.mark.asyncio
async def test_schedule20_public_execute_query_close_round_trip(harness):
    """Identity must survive the real wire encodings, not just direct calls.

    EXECUTE carries session/epoch/total-deadline through the binary metadata;
    QUERY_RESULT and CLOSE_SESSION carry them through SecureSerializer. A
    control that only calls server methods directly proves none of that.
    """
    import torch
    from djinn.core.model_execution_serializer import ModelExecutionSerializer
    from djinn.core.secure_serializer import SecureSerializer

    # EXECUTE: binary metadata round trip, exactly as the coordinator builds it.
    payload = ModelExecutionSerializer.serialize_execute_request(
        "fp", {"x": torch.ones(1)},
        extra_metadata={"session_id": "s", "epoch": 1, "execution_id": "e1",
                        "request_timeout_ms": 45000})
    fingerprint, inputs, _, extras = (
        ModelExecutionSerializer.deserialize_execute_request(payload))
    assert extras["session_id"] == "s"
    assert extras["epoch"] == 1
    assert extras["request_timeout_ms"] == 45000

    async def body(request):
        request["_v1_hold"].grant_started()
        harness.vmu.touch("s", who="model_entry")
        return {"status": "success", "result": "wire"}

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()
    try:
        submitted = await harness.server._handle_execute_model({
            "fingerprint": fingerprint, "inputs": inputs,
            "session_id": extras["session_id"], "epoch": extras["epoch"],
            "request_timeout_ms": extras["request_timeout_ms"],
            "_async_mode": True, "execution_id": extras["execution_id"],
        })
        assert submitted["status"] == "queued"
        key = ("s", 1, "e1")
        deadline = time.monotonic() + 3
        while key not in harness.server._task_results and time.monotonic() < deadline:
            await asyncio.sleep(0.005)

        # QUERY_RESULT through the serializer the client actually uses.
        query = SecureSerializer.deserialize_request(
            SecureSerializer.serialize_request(
                {"type": "QUERY_RESULT", "execution_id": "e1",
                 "session_id": "s", "epoch": 1}))
        queried = await harness.server._handle_query_result(query)
        assert queried["result"] == "wire"

        # CLOSE_SESSION likewise, including its epoch.
        close = SecureSerializer.deserialize_request(
            SecureSerializer.serialize_request({"session_id": "s", "epoch": 1}))
        closed = await asyncio.wait_for(
            harness.server._handle_close_session(close), 5)
        assert closed["status"] == "success"

        # A delayed CLOSE for the retired epoch refuses through the same path.
        stale = SecureSerializer.deserialize_request(
            SecureSerializer.serialize_request({"session_id": "s", "epoch": 0}))
        refused = await harness.server._handle_close_session(stale)
        assert refused["status"] == "error"
        assert refused["code"] in ("STALE_EPOCH", "SESSION_CLOSE_FAILED")

        # Historical lookup still works after close, without reviving anything.
        after = await harness.server._handle_query_result(query)
        assert after["result"] == "wire"
        assert harness.manager.sessions["s"].state == SessionState.CLEANED
    finally:
        await harness.stop_cleanup_loop()


# --- Schedule 16b: host-side retained output is charged to the host ledger --
@pytest.fixture
def host_budget(monkeypatch):
    """A private host payload budget, so a limit can be exercised in isolation."""
    from djinn.backend.runtime import host_memory

    def make(limit_bytes=None):
        budget = host_memory.HostMemoryBudget(limit_bytes)
        monkeypatch.setattr(host_memory, "_budget", budget)
        return budget

    return make


@pytest.mark.asyncio
async def test_schedule16b_host_output_is_reserved_committed_and_released(
        harness, host_budget):
    """Host copies belong to the host payload ledger, not the VRAM quota."""
    import torch

    budget = host_budget()
    vmu = _slab_vmu()
    harness.server._v1_detach_vmu = lambda: vmu
    view = _session_view(vmu, 0, 64)  # 256 host bytes inside the arena

    async def body(request):
        request["_v1_hold"].grant_started()
        return {"status": "success", "result": view}

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()
    try:
        result = await asyncio.wait_for(harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {},
             "_async_mode": True, "execution_id": "e1"}), 5)
        assert result["status"] == "queued"
        key = ("s", 1, "e1")
        deadline = time.monotonic() + 3
        while key not in harness.server._task_results and time.monotonic() < deadline:
            await asyncio.sleep(0.005)

        snapshot = budget.snapshot()
        assert snapshot["categories"]["v1_retained_output"]["owned_storage_bytes"] == 256
        assert snapshot["pending_bytes"] == 0, "the reservation must be committed"
        # A host copy must not have been billed to the VRAM policy.
        assert harness.tenant.usage() == 0.0

        await harness.server._release_v1_output_charge(key)
        assert budget.snapshot()["reserved_bytes"] == 0
    finally:
        await harness.stop_cleanup_loop()


@pytest.mark.asyncio
async def test_schedule16b_host_limit_refuses_the_output_before_copying(
        harness, host_budget):
    """An owner at the host limit is refused, not discovered over budget after."""
    budget = host_budget(limit_bytes=64)
    vmu = _slab_vmu()
    harness.server._v1_detach_vmu = lambda: vmu
    view = _session_view(vmu, 0, 64)  # 256 bytes, over the 64-byte limit

    async def body(request):
        request["_v1_hold"].grant_started()
        return {"status": "success", "result": view}

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()
    try:
        result = await asyncio.wait_for(harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {}}), 5)
    finally:
        await harness.stop_cleanup_loop()

    assert result["status"] == "error"
    assert "V1_OUTPUT_ADMISSION_REFUSED" in str(result.get("message", ""))
    # The refusal left no reservation behind.
    assert budget.snapshot()["reserved_bytes"] == 0
    assert harness.manager.sessions["s"].resource_borrows == 0


# --- Schedule 16c: the charge follows delivery, not the handler frame ------
@pytest.mark.asyncio
async def test_schedule16c_transport_owned_charge_outlives_the_handler(
        harness, host_budget):
    """A blocking response stays charged while serialization still reads it.

    D6 keeps pending response delivery charged to its surviving owner. Dropping
    the charge at handler return would report the memory free while the
    serializer is still copying out of it.
    """
    budget = host_budget()
    vmu = _slab_vmu()
    harness.server._v1_detach_vmu = lambda: vmu
    view = _session_view(vmu, 0, 64)

    async def body(request):
        request["_v1_hold"].grant_started()
        return {"status": "success", "result": view}

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()
    try:
        request = {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {},
                   "_v1_transport_owned": True}
        result = await asyncio.wait_for(
            harness.server._handle_execute_model(request), 5)
        assert result["status"] == "success"

        # Handler has returned; the bytes have not been written yet.
        key = request["_v1_record_key"]
        assert request.get("_v1_transport_release_key") == key
        assert key in harness.server._v1_output_charges
        assert budget.snapshot()["categories"]["v1_retained_output"][
            "owned_storage_bytes"] == 256

        # The dispatcher's outer finally, after the response is written.
        await harness.server._release_v1_output_charge(
            request["_v1_transport_release_key"])
        assert key not in harness.server._v1_output_charges
        assert budget.snapshot()["reserved_bytes"] == 0
    finally:
        await harness.stop_cleanup_loop()


@pytest.mark.asyncio
async def test_schedule16c_without_a_transport_owner_the_charge_ends_at_return(
        harness, host_budget):
    """Direct callers have no later boundary, so they must not defer the release."""
    budget = host_budget()
    vmu = _slab_vmu()
    harness.server._v1_detach_vmu = lambda: vmu
    view = _session_view(vmu, 0, 64)

    async def body(request):
        request["_v1_hold"].grant_started()
        return {"status": "success", "result": view}

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()
    try:
        request = {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {}}
        assert (await asyncio.wait_for(
            harness.server._handle_execute_model(request), 5))["status"] == "success"
        assert "_v1_transport_release_key" not in request
        deadline = time.monotonic() + 2
        while budget.snapshot()["reserved_bytes"] and time.monotonic() < deadline:
            await asyncio.sleep(0.005)
        assert budget.snapshot()["reserved_bytes"] == 0
    finally:
        await harness.stop_cleanup_loop()


# --- Panel findings: drain budget, coordinator reuse, cooperative stop ------
@pytest.mark.asyncio
async def test_drain_budget_expiry_is_not_a_failure_while_the_owner_is_entitled(
        harness, monkeypatch):
    """Exceeding the drain budget is not the same event as a failed drain.

    D1 entitles a STARTED request to finish under its own total deadline. The
    cleanup budget is a fixed 120 s in production while that deadline defaults
    to 1,800 s, so a healthy long request -- H1's real forward ran 648.5 s --
    would otherwise quarantine its own session and register a cleanup failure
    for doing exactly what it was licensed to do.
    """
    monkeypatch.setenv("DJINN_REQUEST_CLEANUP_TIMEOUT_SECONDS", "0.2")
    hold = harness.manager.admit_request("s", 1, "r", time.monotonic() + 600)
    hold.grant_started()
    harness.manager.register_terminal_obligation(hold)
    harness.expire("s")
    lease = harness.manager.sessions["s"]

    killer = harness.kill_in_thread("s", only_if_expired=True)
    assert await harness.join_thread(killer, 5)

    assert lease.state == SessionState.EXPIRY_DRAINING, "healthy drain must not fail"
    assert harness.manager.stats["cleanup_failures"] == 0
    assert "s" in harness.vmu.live_generations()
    assert lease.resource_borrows == 1

    # The request finishes as it was always entitled to; cleanup then completes.
    hold.release()
    harness.manager.discharge_terminal_obligation(hold)
    await harness.start_cleanup_loop()
    try:
        retry = harness.kill_in_thread("s", only_if_expired=True)
        assert await harness.join_thread(retry, 5)
    finally:
        await harness.stop_cleanup_loop()
    assert lease.state == SessionState.CLEANED
    assert harness.manager.stats["cleanup_failures"] == 0


@pytest.mark.asyncio
async def test_drain_budget_expiry_is_a_failure_once_the_owner_is_past_deadline(
        harness, monkeypatch):
    """An owner past its own deadline is genuinely unaccounted for."""
    monkeypatch.setenv("DJINN_REQUEST_CLEANUP_TIMEOUT_SECONDS", "0.2")
    hold = harness.manager.admit_request("s", 1, "r", time.monotonic() + 0.05)
    hold.grant_started()
    harness.expire("s")
    lease = harness.manager.sessions["s"]
    await asyncio.sleep(0.1)  # the request is now past its deadline

    errors = []

    def kill():
        try:
            harness.manager.kill_session("s", only_if_expired=True)
        except BaseException as exc:
            errors.append(type(exc).__name__)

    killer = threading.Thread(target=kill, daemon=True)
    killer.start()
    assert await harness.join_thread(killer, 5)

    assert errors == ["TimeoutError"]
    assert lease.state == SessionState.FAILED
    assert harness.manager.stats["cleanup_failures"] == 1
    assert "s" in harness.vmu.live_generations(), "quarantine retains the arena"
    hold.release()


@pytest.mark.asyncio
async def test_a_resolved_coordinator_is_not_inherited_by_the_next_closer(
        harness, monkeypatch):
    """A close that can now succeed must not fail on a previous attempt's error.

    A drain that failed resolves phase 1 with that error. Reusing the
    coordinator handed the next closer a stale failure, so an explicit CLOSE
    with nothing left to wait for failed and left the arena held.
    """
    monkeypatch.setenv("DJINN_REQUEST_CLEANUP_TIMEOUT_SECONDS", "0.2")
    hold = harness.manager.admit_request("s", 1, "r", time.monotonic() + 0.05)
    hold.grant_started()
    harness.expire("s")
    lease = harness.manager.sessions["s"]
    await asyncio.sleep(0.1)

    errors = []
    def expected_timeout():
        try:
            harness.manager.kill_session("s", only_if_expired=True)
        except BaseException as exc:
            errors.append(exc)
    killer = threading.Thread(target=expected_timeout)
    killer.start()
    assert await harness.join_thread(killer, 5)
    assert len(errors) == 1 and isinstance(errors[0], TimeoutError)
    assert lease.state == SessionState.FAILED
    assert harness.manager.close_coordinator_for(lease).phase1_error is not None

    # Whatever was holding the borrow is gone; CLOSE should now succeed.
    hold.release()
    await harness.start_cleanup_loop()
    try:
        closed = await asyncio.wait_for(
            harness.server._close_v1_session("s", 1, expected_lease=lease), 5)
        assert closed is not None
    finally:
        await harness.stop_cleanup_loop()

    assert lease.state == SessionState.CLEANED
    assert "s" not in harness.vmu.live_generations()


def test_generation_loop_stops_between_tokens_on_revocation():
    """The decode loop is the only place a long generation can honor a deadline.

    Without this the deadline is unenforceable for the case that motivated the
    package: the loop blocks its thread for the whole generation, so no timer
    fires and no cancellation lands until it finishes on its own.
    """
    import torch
    from djinn.server.hybrid_executor import run_generation_loop

    steps = []

    class ToyModel:
        device = "cpu"

        def __call__(self, input_ids=None, past_key_values=None, **kwargs):
            steps.append(1)
            from types import SimpleNamespace
            batch = input_ids.shape[0]
            return SimpleNamespace(
                logits=torch.zeros(batch, 1, 8),
                past_key_values=(("k", "v"),))

    stop_after = 3

    def revocation_check():
        return "deadline" if len(steps) >= stop_after else None

    out = run_generation_loop(
        ToyModel(),
        {"input_ids": torch.zeros(1, 4, dtype=torch.long)},
        {"max_new_tokens": 64, "_revocation_check": revocation_check},
    )

    assert out["stop_reason"] == "deadline"
    assert len(steps) == stop_after, "must stop between steps, not after the loop"
    assert out["generated_token_count"] == stop_after
    assert out["requested_new_tokens"] == 64


def test_generation_loop_without_a_revocation_check_is_unchanged():
    """The hook is opt-in; the existing contract must not move."""
    import torch
    from djinn.server.hybrid_executor import run_generation_loop
    from types import SimpleNamespace

    class ToyModel:
        device = "cpu"

        def __call__(self, input_ids=None, past_key_values=None, **kwargs):
            batch = input_ids.shape[0]
            return SimpleNamespace(
                logits=torch.zeros(batch, 1, 8),
                past_key_values=(("k", "v"),))

    out = run_generation_loop(
        ToyModel(), {"input_ids": torch.zeros(1, 4, dtype=torch.long)},
        {"max_new_tokens": 5})
    assert out["stop_reason"] == "max_new_tokens"
    assert out["generated_token_count"] == 5


def test_schedule16_rewrapped_arena_storage_is_still_detached():
    """Aliasing the arena through a separate storage must still be copied.

    ``frombuffer``/``from_numpy``/``set_()`` can wrap arena bytes in their own
    StorageImpl, which compares unequal to the slab's while pointing into it. An
    identity test passes such a response through untouched, and it then reads
    back as whatever the arena's next owner wrote.
    """
    import torch
    from djinn.server.server import _detach_v1_output, _plan_v1_detach

    vmu = _slab_vmu()
    slab = vmu.data_segment.buffer
    rewrapped = torch.frombuffer(
        memoryview(slab.numpy())[4096:4096 + 256], dtype=torch.float32)
    rewrapped.copy_(torch.arange(64, dtype=torch.float32))

    plan = _plan_v1_detach({"x": rewrapped}, vmu)
    assert plan.host_bytes == 256, "a re-wrapped arena alias must be planned"
    detached = _detach_v1_output({"x": rewrapped}, plan)

    slab.zero_()  # the arena is reclaimed and reused
    assert torch.equal(detached["x"], torch.arange(64, dtype=torch.float32))


# --- Panel follow-ups: arena barrier scope, fence watchdog, thread state ----
def test_free_session_data_refuses_a_per_stream_barrier():
    """Session work spans several streams, so only a device barrier is sound.

    No caller has ever passed a stream. The parameter is retained so that the
    tempting "optimization" of a device barrier into a stream barrier fails
    loudly instead of silently reintroducing cross-session arena corruption.
    """
    from djinn.backend.runtime.unified_vmu import UnifiedVMU

    class Segment:
        def __init__(self):
            self.calls = []

        def free_session(self, sid, stream=None):
            self.calls.append((sid, stream))
            return True

    vmu = UnifiedVMU.__new__(UnifiedVMU)
    vmu.data_segment = Segment()

    with pytest.raises(ValueError, match="does not accept a per-session stream"):
        vmu.free_session_data("s", object())
    assert vmu.data_segment.calls == [], "refusal must precede any release"

    assert vmu.free_session_data("s") is True
    assert vmu.data_segment.calls == [("s", None)]


def test_overdue_terminal_fence_is_reported_without_being_abandoned(monkeypatch):
    """A hung fence must become visible; it still may not be abandoned.

    torch.cuda.synchronize takes no timeout and its thread is deliberately
    uninterruptible, so a hung kernel used to block there forever without ever
    raising -- never reaching the quarantine path, so the worker neither
    recovered nor reported.
    """
    import djinn.server.completion_safe_launch as csl

    monkeypatch.setenv("DJINN_GPU_FENCE_WATCHDOG_SECONDS", "0.05")
    released = threading.Event()
    observed = {}

    def slow_fence():
        # Stand-in for a kernel that has not finished. It is waited out.
        deadline = time.monotonic() + 2
        while not observed.get("seen") and time.monotonic() < deadline:
            time.sleep(0.01)
        released.set()

    def run():
        with csl._fence_watchdog("cuda:0"):
            slow_fence()

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    deadline = time.monotonic() + 2
    while not csl.overdue_gpu_fences() and time.monotonic() < deadline:
        time.sleep(0.005)

    overdue = csl.overdue_gpu_fences()
    assert overdue, "an over-budget fence must be reported"
    assert overdue[0]["label"] == "cuda:0"
    # Reporting must not poison the process fault gate: an overdue fence is a
    # long kernel until proven otherwise, not a lost one.
    csl.assert_gpu_completion_known()

    observed["seen"] = True
    assert released.wait(3)
    worker.join(3)
    assert not worker.is_alive()
    assert csl.overdue_gpu_fences() == [], "the record clears once it returns"


def test_thread_state_captures_the_thread_local_cuda_stream():
    """Current stream is thread-local and must be carried, not assumed."""
    import djinn.server.completion_safe_launch as csl

    import torch
    device = torch.cuda.current_device() if torch_cuda_available() else None
    state = csl._TorchThreadState.capture(device)
    assert hasattr(state, "cuda_stream")
    if not torch_cuda_available():
        assert state.cuda_stream is None
        # activate() must remain a no-op for the stream on a CPU-only host.
        with state.activate(None):
            pass
    else:  # pragma: no cover - exercised only on a GPU host
        import torch
        assert state.cuda_stream == torch.cuda.current_stream()


def torch_cuda_available() -> bool:
    import torch
    return torch.cuda.is_available()
