"""Causal mutation controls for the V1 request/session lifetime profile.

§4 of ``docs/REQUEST_LEASE_LIFETIME_DECISION_20260914.md`` requires that a
listed set of deliberate defects each make their intended invariant fail. A
suite that passes is evidence of nothing unless removing the protection is
shown to break it; these controls are what make the schedules in
``tests/test_request_lease_schedules_v1.py`` load-bearing rather than decorative.

Each control reintroduces one defect against an isolated copy of the affected
behavior, exercises the same schedule, and asserts the violation is observable.
The baseline is never modified: every mutation is a monkeypatch scoped to one
test.
"""

import asyncio
import threading
import time

import pytest
from types import SimpleNamespace

import djinn.server.server as server_module
import djinn.server.session_manager as lease_module
from djinn.server.session_manager import SessionState
from tests.request_lifetime_harness import barrier_body, build_harness


@pytest.fixture
def harness(monkeypatch):
    value = build_harness(monkeypatch)
    yield value
    value.shutdown()


# --- M1: callback return treated as cleanup completion --------------------
def test_mutation_callback_return_as_completion_breaks_acknowledgement(monkeypatch):
    """A queued callback is not a completed cleanup (D4, D7)."""
    monkeypatch.setattr(lease_module, "get_memory_metrics", lambda: None)
    monkeypatch.setenv("DJINN_REQUEST_CLEANUP_TIMEOUT_SECONDS", "3")
    manager = lease_module.SessionManager(
        vmu=None, heartbeat_timeout_secs=10, monitor_interval_secs=60)

    class ReturnIsCompletion(lease_module.SessionCleanupTicket):
        """Mutation: constructing the ticket already counts as acknowledged."""

        def __post_init__(self):  # pragma: no cover - dataclass hook
            self.callback_completed.set()

    def mutated(lease, cause):
        ticket = ReturnIsCompletion(lease=lease, cause=cause)
        ticket.callback_completed.set()
        return ticket

    monkeypatch.setattr(
        lease_module, "SessionCleanupTicket",
        lambda lease, cause: mutated(lease, cause))

    try:
        second_done = threading.Event()

        def slow(ticket):
            def finish():
                time.sleep(0.05)
                second_done.set()
                ticket.acknowledge()
            threading.Thread(target=finish, daemon=True).start()

        manager.register_acknowledged_cleanup_callback(slow)
        hold = manager.admit_request("s", 1, "r", time.monotonic() + 10)
        hold.grant_started()
        hold.release()
        manager.kill_session("s", expected_epoch=1, timeout_secs=1)

        assert manager.sessions["s"].state == SessionState.CLEANED
        assert not second_done.is_set(), (
            "mutation did not take effect: the callback really did finish")
    finally:
        manager.close(timeout=2.0)


# --- M2: public-ID-only cleanup -------------------------------------------
@pytest.mark.asyncio
async def test_mutation_public_id_cleanup_acts_on_the_replacement(harness, monkeypatch):
    """Coordinators keyed by public id let a retired close answer for its successor.

    The previous version of this control closed the *live* incarnation at its
    *current* epoch and asserted it became revoked -- which a close does whether
    or not the protection exists, so it passed either way. This one keys the
    coordinator registry by public id instead of exact lease, which is the real
    defect, and observes the consequence: the replacement's close returns the
    retired incarnation's completed result and never reclaims anything.
    """
    await harness.start_cleanup_loop()
    try:
        # Retire one incarnation completely.
        first = harness.manager.admit_request("s", 1, "r1", time.monotonic() + 60)
        first.grant_started()
        first.release()
        old_lease = harness.manager.sessions["s"]
        await asyncio.wait_for(
            harness.server._close_v1_session("s", 1, expected_lease=old_lease), 5)
        assert old_lease.state == SessionState.CLEANED

        # A successor takes the identifier at a strictly newer epoch.
        replacement = harness.manager.admit_request("s", 2, "r2", time.monotonic() + 60)
        replacement.grant_started()
        replacement.release()
        new_lease = harness.manager.sessions["s"]
        assert new_lease is not old_lease
        assert "s" in harness.vmu.live_generations()

        # Mutation: resolve coordinators by public id rather than exact lease,
        # so the retired incarnation's finished coordinator answers for the live
        # one. The old coordinator was dropped on reuse, so re-register it to
        # model a registry that never distinguished them in the first place.
        harness.manager._close_coordinators[id(old_lease)] = (
            harness.manager._close_coordinators.get(id(old_lease))
            or _finished_coordinator(old_lease))

        def by_public_id(lease):
            with harness.manager.lock:
                for coordinator in harness.manager._close_coordinators.values():
                    if coordinator.lease.session_id == lease.session_id:
                        return coordinator
            return None

        monkeypatch.setattr(harness.manager, "close_coordinator_for", by_public_id)

        await asyncio.wait_for(
            harness.server._close_v1_session("s", 2, expected_lease=new_lease), 5)
    finally:
        await harness.stop_cleanup_loop()

    assert new_lease.state != SessionState.CLEANED, (
        "mutation did not take effect: the replacement was closed properly anyway")
    assert "s" in harness.vmu.live_generations(), (
        "mutation did not take effect: the replacement's arena was reclaimed")


def _finished_coordinator(lease):
    """A coordinator standing for an already-completed close of ``lease``."""
    coordinator = lease_module.SessionCloseCoordinator(lease=lease, cause="close")
    coordinator.complete(lease_module.PHASE_STATE_DRAINED)
    coordinator.complete(lease_module.PHASE_CLEANED)
    return coordinator


# --- M3: terminal marked before result insertion --------------------------
@pytest.mark.asyncio
async def test_mutation_terminal_before_insertion_exposes_the_id_too_early(
        harness, monkeypatch):
    """Discharging the obligation early lets CLEANED precede the outcome (D4)."""
    key = ("s", 1, "e1")
    observed = {}

    async def body(request):
        request["_v1_hold"].grant_started()
        return {"status": "success", "result": "candidate"}

    # Mutation: the obligation is discharged when execution stops, not when the
    # outcome is durably recorded.
    original_run = server_module.DjinnServer._run_v1_owned

    async def early_discharge(self, request, record):
        result = await original_run(self, request, record)
        harness.manager.discharge_terminal_obligation(record.hold)
        # Observe here rather than from a polling task: the real insertion
        # follows on an uncontended lock with no yield point, so a watcher
        # coroutine would never be scheduled inside the window being tested.
        observed["state"] = harness.manager.sessions["s"].state
        observed["result_present"] = key in harness.server._task_results
        try:
            harness.manager.admit_request("s", 2, "next", time.monotonic() + 10)
            observed["reopened"] = True
        except Exception:
            observed["reopened"] = False
        return result

    monkeypatch.setattr(server_module.DjinnServer, "_run_v1_owned", early_discharge)
    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()

    try:
        await harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {},
             "_async_mode": True, "execution_id": "e1", "_session_finalize": True})
        deadline = time.monotonic() + 5
        while "state" not in observed and time.monotonic() < deadline:
            await asyncio.sleep(0.005)
    finally:
        await harness.stop_cleanup_loop()

    assert observed["state"] == SessionState.CLEANED
    assert observed["result_present"] is False, (
        "mutation did not take effect: the outcome was recorded in time anyway")
    assert observed["reopened"] is True, (
        "the identifier was not actually released early")


# --- M4: an expired queue is allowed to START -----------------------------
@pytest.mark.asyncio
async def test_mutation_expired_lease_may_start_runs_the_model_it_should_refuse(
        harness, monkeypatch):
    """Dropping the liveness half of the STARTED guard must run work that cannot.

    The previous version replaced ``grant_request_started`` with a body that set
    ``state="started"`` and then asserted the state was "started" -- it checked
    that the replacement did what it was written to do, without any schedule
    failing. This one counts real model entries: with the guard intact an
    expiring lease's request never reaches the model, and with it removed the
    model runs against an incarnation that is already draining.
    """
    calls = []

    async def body(request):
        request["_v1_hold"].grant_started()
        calls.append(request["session_id"])
        return {"status": "success", "result": "ran"}

    harness.server._execute_model_impl = body

    # Baseline: the session is expiring, so the request must be refused before
    # the model is entered.
    hold = harness.manager.admit_request("s", 1, "probe", time.monotonic() + 60)
    lease = hold.lease
    lease.last_heartbeat_monotonic = time.monotonic() - lease.timeout_secs - 1
    lease.state = SessionState.EXPIRY_DRAINING
    with pytest.raises(lease_module.SessionLeaseInvalid):
        hold.grant_started()
    assert calls == [], "baseline already ran the model it should have refused"
    hold.release()
    harness.manager.discharge_terminal_obligation(hold)

    # Mutation: keep the whole transition except the liveness check.
    original = lease_module.SessionManager.grant_request_started

    def without_liveness(self, held):
        with self.lock:
            if held.released:
                raise lease_module.SessionLeaseInvalid(
                    held.lease.session_id, "request_hold_not_live")
            held.state = "started"

    monkeypatch.setattr(
        lease_module.SessionManager, "grant_request_started", without_liveness)

    mutated = harness.manager.admit_request("s2", 1, "r", time.monotonic() + 60)
    lease2 = mutated.lease
    lease2.last_heartbeat_monotonic = time.monotonic() - lease2.timeout_secs - 1
    lease2.state = SessionState.EXPIRY_DRAINING
    mutated.grant_started()
    await body({"_v1_hold": mutated, "session_id": "s2"})
    mutated.release()

    assert calls == ["s2"], (
        "mutation did not take effect: the expiring lease still refused to start")


# --- M5: heartbeat staleness treated as revocation ------------------------
@pytest.mark.asyncio
async def test_mutation_heartbeat_guard_kills_a_valid_started_request(
        harness, monkeypatch):
    """A started request must survive soft expiry; heartbeat is not the authority."""
    entered, release = asyncio.Event(), asyncio.Event()
    harness.server._execute_model_impl = barrier_body(
        harness, entered=entered, release=release, session_id="s")

    # Mutation: publication authority reverts to heartbeat freshness, which is
    # exactly the H1 behavior the profile replaced.
    original = lease_module.SessionManager.check_request_authority

    def heartbeat_only(self, hold):
        with self.lock:
            if not hold.lease.is_alive:
                raise lease_module.SessionLeaseInvalid(
                    hold.lease.session_id, "session_lease_not_live")

    monkeypatch.setattr(
        lease_module.SessionManager, "check_request_authority", heartbeat_only)

    await harness.start_cleanup_loop()
    try:
        request = asyncio.create_task(harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {}}))
        await asyncio.wait_for(entered.wait(), 2)
        harness.expire("s")
        release.set()
        result = await asyncio.wait_for(request, 3)
    finally:
        release.set()
        await harness.stop_cleanup_loop()

    assert result["status"] == "error", (
        "mutation did not take effect: the request published successfully")
    assert result.get("reason") == "session_lease_not_live"


# --- M6: the borrow is released before the model is done ------------------
@pytest.mark.asyncio
async def test_mutation_early_borrow_release_permits_use_after_free(
        harness, monkeypatch):
    """Releasing the borrow before the work joins is what freed H1's arena."""
    from tests.request_lifetime_harness import ArenaUseAfterFree

    entered, release = asyncio.Event(), asyncio.Event()

    async def body(request):
        # Deliberately does not call grant_started: _run_with_qos already did,
        # and under this mutation the hold is gone by the time we get here.
        harness.vmu.touch("s", who="model_entry")
        entered.set()
        await release.wait()
        harness.vmu.touch("s", who="model_publish")
        return {"status": "success", "result": "ok"}

    harness.server._execute_model_impl = body

    # Mutation: hand the borrow back at STARTED instead of at completion.
    original_grant = lease_module.SessionManager.grant_request_started

    def release_at_start(self, hold):
        original_grant(self, hold)
        self.release_request_hold(hold)

    monkeypatch.setattr(
        lease_module.SessionManager, "grant_request_started", release_at_start)

    await harness.start_cleanup_loop()
    try:
        request = asyncio.create_task(harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {}}))
        await asyncio.wait_for(entered.wait(), 2)
        harness.expire("s")
        killer = harness.kill_in_thread("s", only_if_expired=True)
        assert await harness.join_thread(killer, 5)

        release.set()
        outcome = await asyncio.gather(request, return_exceptions=True)
    finally:
        release.set()
        await harness.stop_cleanup_loop()

    assert harness.trace.index("arena_free") >= 0
    assert harness.trace.index("arena_use_after_free") >= 0, (
        "mutation did not take effect: the arena outlived the request anyway")
    assert isinstance(outcome[0], ArenaUseAfterFree) or (
        isinstance(outcome[0], dict) and outcome[0].get("status") == "error")


# --- M7: result expiry keyed by public id only ----------------------------
@pytest.mark.asyncio
async def test_mutation_public_key_expiry_deletes_pending_work(harness, monkeypatch):
    """An old result timer must never delete a replacement's pending task (D6)."""
    harness.server.execution_result_retention_seconds = 0.01

    # Mutation: expiry matches on the public session id instead of the exact
    # (session, epoch, execution) identity, and does not spare pending work.
    expiry_tasks = []
    owner = None
    async def public_key_expiry(self, execution_key):
        expiry_tasks.append(asyncio.current_task())
        await asyncio.sleep(self.execution_result_retention_seconds)
        async with self._task_lock:
            for key in list(self._task_results) + list(self._pending_tasks):
                if key[0] == execution_key[0]:
                    self._task_results.pop(key, None)
                    self._pending_tasks.pop(key, None)

    monkeypatch.setattr(
        server_module.DjinnServer, "_cleanup_task", public_key_expiry)

    entered = asyncio.Event()

    async def body(request):
        request["_v1_hold"].grant_started()
        entered.set()
        await asyncio.Event().wait()

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()
    try:
        harness.server._task_results[("s", 1, "old")] = {"status": "success"}
        asyncio.create_task(harness.server._cleanup_task(("s", 1, "old")))

        await harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {},
             "_async_mode": True, "execution_id": "live"})
        await asyncio.wait_for(entered.wait(), 2)
        assert ("s", 1, "live") in harness.server._pending_tasks
        owner = harness.server._pending_tasks[("s", 1, "live")]

        await asyncio.sleep(0.1)  # let the mutated timer fire
        assert ("s", 1, "live") not in harness.server._pending_tasks, (
            "mutation did not take effect: pending work survived the old timer")
    finally:
        # The mutation deliberately deletes this owner from the public map.
        # Keep the test's own reference so teardown still cancels and joins it.
        if owner is not None:
            owner.cancel()
            await asyncio.gather(owner, return_exceptions=True)
        await asyncio.sleep(0)  # allow its result-expiry task to enter
        await asyncio.gather(*expiry_tasks, return_exceptions=True)
        await harness.stop_cleanup_loop()


# --- M8: an arena alias presented as a detached output --------------------
def test_mutation_unfindable_arena_span_lets_an_alias_through_as_detached():
    """If the arena span stops resolving, a response silently keeps aliasing it.

    The previous version emptied ``plan.views``, which makes ``_detach_v1_output``
    return its input by construction -- it asserted that an early return returns
    early. This one mutates the real predicate input instead: the Data slab
    becomes unfindable, exactly as it would if the segment layout changed under
    the predicate, and the consequence is a response that reads back as whatever
    the arena's next owner wrote.
    """
    import torch

    from djinn.server.server import _detach_v1_output, _plan_v1_detach
    from tests.test_request_lease_schedules_v1 import _session_view, _slab_vmu

    vmu = _slab_vmu()
    view = _session_view(vmu, 0, 8)
    view.copy_(torch.arange(8, dtype=torch.float32))

    # Baseline: the view is recognised, copied, and survives reclamation.
    honest = _detach_v1_output({"logits": view}, _plan_v1_detach({"logits": view}, vmu))

    # Mutation: the Data slab is no longer discoverable, so nothing looks like
    # arena storage any more.
    blind = SimpleNamespace(data_segment=SimpleNamespace(buffer=None))
    mutated_plan = _plan_v1_detach({"logits": view}, blind)
    assert mutated_plan.host_bytes == 0, "mutation did not blind the predicate"
    mutated = _detach_v1_output({"logits": view}, mutated_plan)

    vmu.data_segment.buffer.zero_()  # the arena is handed to its next owner

    assert torch.equal(honest["logits"], torch.arange(8, dtype=torch.float32))
    assert torch.equal(mutated["logits"], torch.zeros(8)), (
        "mutation did not take effect: the response was independent anyway")
