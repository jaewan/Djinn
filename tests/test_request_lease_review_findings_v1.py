"""Controls for defects found by the 2026-09-15 independent systems review.

Kept in their own file deliberately. These did not come from the author of the
implementation, and several of them exist because a control written earlier was
weaker than it looked. Keeping them separable makes it obvious which properties
are guarded by independently-derived schedules.

Each test is named for the property, not the defect, so it stays meaningful once
the defect is a memory.
"""

import asyncio
import threading
import time

import pytest

import djinn.server.server as server_module
import djinn.server.session_manager as lease_module
from djinn.server.session_manager import SessionState
from tests.request_lifetime_harness import build_harness


@pytest.fixture
def harness(monkeypatch):
    value = build_harness(monkeypatch)
    yield value
    value.shutdown()


# --- R1: cancellation during result insertion still records a terminal -----
@pytest.mark.asyncio
async def test_cancel_during_result_insertion_still_records_and_releases(harness):
    """A cancel landing inside the insertion window may not strand the identifier.

    D6 requires a tombstone for "cancellation during result insertion". The
    stronger requirement is the obligation ledger: if the discharge is skipped,
    phase 2 can never mark CLEANED, the public identifier is permanently
    unusable, and an external CLOSE waits on phase 2 forever.

    The schedule holds ``_task_lock`` so the owner parks inside its insertion
    block, then issues a CLOSE, which cancels the owner exactly there.
    """
    key = ("s", 1, "e1")
    entered, release = asyncio.Event(), asyncio.Event()

    async def body(request):
        request["_v1_hold"].grant_started()
        harness.vmu.touch("s", who="model_entry")
        entered.set()
        await release.wait()
        return {"status": "success", "result": "committed"}

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()
    try:
        queued = await harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {},
             "_async_mode": True, "execution_id": "e1"})
        assert queued["status"] == "queued"
        await asyncio.wait_for(entered.wait(), 2)

        # Park the owner inside its insertion block by holding the lock.
        await harness.server._task_lock.acquire()
        release.set()
        for _ in range(50):
            await asyncio.sleep(0)
        owner = harness.server._pending_tasks[key]
        assert not owner.done(), "owner should be parked on the task lock"

        close = asyncio.create_task(
            harness.server._handle_close_session({"session_id": "s", "epoch": 1}))
        for _ in range(50):
            await asyncio.sleep(0)   # let the close cancel the owner
        harness.server._task_lock.release()

        closed = await asyncio.wait_for(close, 10)
        assert closed["status"] == "success"
    finally:
        await harness.stop_cleanup_loop()

    lease = harness.manager.sessions["s"]
    assert lease.terminal_obligations == set(), "obligation was never discharged"
    assert lease.state == SessionState.CLEANED
    assert key not in harness.server._v1_requests, "logical record leaked"
    assert key not in harness.server._pending_tasks

    outcome = await harness.server._handle_query_result(
        {"session_id": "s", "epoch": 1, "execution_id": "e1"})
    assert outcome.get("code") != "EXECUTION_NOT_FOUND", (
        "cancellation during insertion left no terminal record at all")


# --- R2: no protocol may advance or revive a protected incarnation --------
def _dispatch_referenced_handlers():
    """Every ``self._handle_*`` the connection dispatch can actually reach.

    Derived by parsing the two dispatch methods -- ``_handle_connection`` (the
    raw-framed routes) and ``_handle_message_type_protocol`` (the typed chain)
    -- rather than by listing names. Two earlier versions of this control were
    hand lists: the first enumerated exactly the handlers that had been guarded,
    the second claimed to be derived but was a literal that named a method
    which does not exist. A hand list can only ever find what its author
    already knew about; this finds whatever dispatch finds.
    """
    import ast
    import inspect

    names = set()
    for method in ("_handle_connection", "_handle_message_type_protocol"):
        source = inspect.getsource(getattr(server_module.DjinnServer, method))
        tree = ast.parse(__import__("textwrap").dedent(source))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "self"
                    and node.attr.startswith("_handle_")):
                names.add(node.attr)
    return sorted(names)


# Handlers that cannot create, advance or revive a session by construction:
# read-only queries, model lifecycle, and the two V1-native entry points whose
# guarding is the subject of other controls. Anything dispatch can reach that
# is NOT listed here is called below and must refuse without mutation.
_NON_MUTATING_HANDLERS = {
    "_handle_get_capabilities", "_handle_cache_query", "_handle_cache_query_raw",
    "_handle_resource_report", "_handle_query_result", "_handle_warmup_gpu",
    "_handle_init_model", "_handle_register_model", "_handle_register_model_binary",
    "_handle_register_model_chunked", "_handle_register_model_finalize",
    "_handle_execute_model", "_handle_close_session", "_handle_fence",
    "_handle_signal_phase", "_handle_message_type_protocol", "_handle_connection",
}
# Raw-framed handlers take (reader, writer, addr); they get their own control.
_RAW_HANDLERS = {"_handle_execute_subgraph_raw", "_handle_cache_query_raw"}


def _v1_mutating_handlers():
    reachable = _dispatch_referenced_handlers()
    assert reachable, "dispatch parse found nothing; the derivation is broken"
    missing = [name for name in reachable
               if not hasattr(server_module.DjinnServer, name)]
    assert not missing, f"dispatch references handlers that do not exist: {missing}"
    return [name for name in reachable
            if name not in _NON_MUTATING_HANDLERS and name not in _RAW_HANDLERS]


def test_dispatch_derivation_sees_the_raw_subgraph_route():
    """The route a hand list missed must be visible to the derived audit."""
    assert "_handle_execute_subgraph_raw" in _dispatch_referenced_handlers()


@pytest.mark.asyncio
async def test_no_unguarded_protocol_can_mutate_a_protected_incarnation(harness):
    """Every mutating entry point must refuse V1 sessions before touching state.

    D2 requires validation "before the existing _accept_request_epoch helper can
    create/advance/revive state", and D7 warns against fixing one bypass while
    leaving another callable. This asserts the property over the audited set, so
    a newly added handler that forgets the guard fails here.
    """
    hold = harness.manager.admit_request("protected", 1, "r", time.monotonic() + 60)
    hold.grant_started()
    lease = harness.manager.sessions["protected"]
    before_epoch, before_state = lease.epoch, lease.state

    offenders = []
    for name in _v1_mutating_handlers():
        handler = getattr(harness.server, name)
        request = {"session_id": "protected", "epoch": 99, "session_epoch": 99,
                   "state_id": "s", "fingerprint": "fp", "inputs": {},
                   "program": {}, "state_program": {}}
        try:
            if name == "_handle_persistent_state":
                from djinn.server.transport.protocol import MessageType
                await handler(MessageType.WRITE_STATE, dict(request))
            else:
                await handler(dict(request))
        except Exception:
            pass  # an exception is an acceptable refusal; state change is not
        if lease.epoch != before_epoch or lease.state != before_state:
            offenders.append((name, lease.epoch, lease.state.value))
            lease.epoch, lease.state = before_epoch, before_state

    assert offenders == [], (
        f"these protocols mutated a protected incarnation: {offenders}")
    assert lease.resource_borrows == 1, "the in-flight request lost its borrow"
    hold.release()
    harness.manager.discharge_terminal_obligation(hold)


@pytest.mark.asyncio
async def test_no_unguarded_protocol_can_revive_a_cleaned_identifier(harness):
    """A retired identifier must not be resurrected at its retired epoch."""
    hold = harness.manager.admit_request("retired", 4, "r", time.monotonic() + 60)
    hold.grant_started()
    hold.release()
    harness.manager.discharge_terminal_obligation(hold)
    await harness.start_cleanup_loop()
    try:
        await asyncio.to_thread(
            harness.manager.kill_session, "retired", expected_epoch=4)
    finally:
        await harness.stop_cleanup_loop()
    old_lease = harness.manager.sessions["retired"]
    assert old_lease.state == SessionState.CLEANED

    revived = []
    for name in _v1_mutating_handlers():
        handler = getattr(harness.server, name)
        request = {"session_id": "retired", "epoch": 4, "session_epoch": 4,
                   "state_id": "s", "fingerprint": "fp", "inputs": {},
                   "program": {}, "state_program": {}}
        try:
            if name == "_handle_persistent_state":
                from djinn.server.transport.protocol import MessageType
                await handler(MessageType.WRITE_STATE, dict(request))
            else:
                await handler(dict(request))
        except Exception:
            pass
        current = harness.manager.sessions.get("retired")
        if current is not None and current.state == SessionState.ACTIVE:
            revived.append(name)
            harness.manager.sessions["retired"] = old_lease

    assert revived == [], f"these protocols revived a retired identifier: {revived}"


# --- R3: retained-output accounting on a realistic mixed response ----------
@pytest.mark.asyncio
async def test_mixed_response_charges_only_what_detachment_allocated(
        harness, monkeypatch):
    """The canonical prefill shape: an arena-backed view plus allocator logits.

    The reservation covers only the views detachment will copy, so committing
    every CPU tensor in the response hands the budget tensors it never reserved
    for. That made an ordinary response exceed its own reservation and raised
    HostMemoryRejected -- a MemoryError -- straight out of the handler.
    """
    import torch
    from djinn.backend.runtime import host_memory
    from tests.test_request_lease_schedules_v1 import _session_view, _slab_vmu

    budget = host_memory.HostMemoryBudget(None)
    monkeypatch.setattr(host_memory, "_budget", budget)
    vmu = _slab_vmu()
    harness.server._v1_detach_vmu = lambda: vmu
    arena_view = _session_view(vmu, 0, 64)          # 256 bytes, must be copied
    logits = torch.randn(4096)                      # 16 KiB, already independent

    async def body(request):
        request["_v1_hold"].grant_started()
        return {"status": "success",
                "result": {"kv": arena_view, "logits": logits}}

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()
    # Transport-owned, so the charge is still held when the handler returns and
    # the ledger can be inspected at the moment that matters.
    request = {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {},
               "_v1_transport_owned": True}
    try:
        result = await asyncio.wait_for(
            harness.server._handle_execute_model(request), 10)
    finally:
        await harness.stop_cleanup_loop()

    assert result["status"] == "success", result
    # Only the arena view was copied; the allocator tensor passed through.
    assert result["result"]["logits"].data_ptr() == logits.data_ptr()
    assert result["result"]["kv"].data_ptr() != arena_view.data_ptr()
    snapshot = budget.snapshot()
    assert snapshot["categories"]["v1_retained_output"]["owned_storage_bytes"] == 256, (
        "the ledger must hold exactly the bytes detachment allocated")
    await harness.server._release_v1_output_charge(
        request["_v1_transport_release_key"])
    assert budget.snapshot()["reserved_bytes"] == 0


@pytest.mark.asyncio
async def test_output_commit_refusal_releases_both_charges(harness, monkeypatch):
    """A refused commit must not strand the tenant VRAM reservation.

    The entry was popped while only the host lease was released, so
    `_release_v1_output_charge` could no longer find the VRAM charge and it
    leaked for the lifetime of the worker.
    """
    import torch
    from djinn.backend.runtime import host_memory
    from tests.test_request_lease_schedules_v1 import _session_view, _slab_vmu

    budget = host_memory.HostMemoryBudget(None)
    monkeypatch.setattr(host_memory, "_budget", budget)
    vmu = _slab_vmu()
    harness.server._v1_detach_vmu = lambda: vmu
    view = _session_view(vmu, 0, 64)

    # Force the commit to fail after both charges have been taken.
    def refuse(self, tensors):
        raise host_memory.HostMemoryRejected("injected commit refusal")

    monkeypatch.setattr(host_memory.HostMemoryLease, "commit", refuse)
    # Make the CUDA side non-zero so there is a tenant charge to strand.
    monkeypatch.setattr(server_module, "_plan_v1_detach",
                        _plan_with_fake_cuda_bytes(vmu))

    async def body(request):
        request["_v1_hold"].grant_started()
        return {"status": "success", "result": {"kv": view}}

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()
    try:
        result = await asyncio.wait_for(harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {}}), 10)
    finally:
        await harness.stop_cleanup_loop()

    assert result["status"] == "error"
    assert result["code"] == "V1_OUTPUT_ADMISSION_REFUSED", result
    assert harness.tenant.usage() == 0.0, "tenant VRAM charge was stranded"
    assert budget.snapshot()["reserved_bytes"] == 0, "host reservation was stranded"


def _plan_with_fake_cuda_bytes(vmu):
    """Plan wrapper that reports CUDA bytes so a tenant charge is taken on CPU."""
    original = server_module._plan_v1_detach

    def wrapper(value, supplied_vmu):
        plan = original(value, supplied_vmu if supplied_vmu is not None else vmu)
        if plan.host_bytes:
            plan.cuda_bytes = plan.host_bytes
        return plan

    return wrapper


# --- R4: the real _execute_model_impl honours the admitted V1 session ------
@pytest.mark.asyncio
async def test_ordinary_forward_does_not_create_a_second_session(
        harness, monkeypatch):
    """A V1 forward must use the session it was admitted against, and only that.

    This drives the REAL `_execute_model_impl`, which every harness schedule
    replaces wholesale -- which is why nothing caught a fall-through that
    allocated a second, anonymous, unprotected session and arena for every
    ordinary forward, then used it for everything downstream.

    The model cache lookup is made to raise so execution stops immediately after
    the session-selection branch: the branch is the subject, not the model.
    """
    import djinn.server.model_cache_v23 as model_cache_module

    monkeypatch.setattr(
        model_cache_module, "get_model_cache_v23",
        lambda: (_ for _ in ()).throw(RuntimeError("stop after session selection")))
    harness.server.capabilities = None

    hold = harness.manager.admit_request("s", 1, "r1", time.monotonic() + 600)
    hold.grant_started()
    before = set(harness.manager.sessions)
    before_arenas = dict(harness.vmu.live_generations())

    request = {"session_id": "s", "_session_id": "s", "epoch": 1,
               "fingerprint": "fp", "inputs": {}, "_v1_hold": hold}
    try:
        await harness.server._execute_model_impl(request)
    except Exception:
        pass  # the leaf failure is expected and irrelevant

    after = set(harness.manager.sessions)
    hold.release()
    harness.manager.discharge_terminal_obligation(hold)

    assert after == before, f"ordinary forward created extra sessions: {after - before}"
    assert harness.vmu.live_generations() == before_arenas, (
        "ordinary forward reserved an extra arena")


# --- R5: an external CLOSE may not cancel the elected self-finalizer -------
@pytest.mark.asyncio
async def test_external_close_does_not_cancel_the_elected_finalizer(harness):
    """D5: later CLOSE callers join phase 2; they cannot cancel the finalizer.

    The finalizer parks inside its own phase-1 close. A CLOSE arriving after
    election used to cancel it along with every other owner, so a terminal
    outcome that had already been chosen was erased, the finalizing client got
    no response at all, and the closer inherited the cancellation through its
    own join and died too.
    """
    in_kv_close, let_kv_close = asyncio.Event(), asyncio.Event()

    async def slow_close_session(session_id):
        in_kv_close.set()
        await let_kv_close.wait()
        return 0

    harness.kv.close_session = slow_close_session

    async def body(request):
        request["_v1_hold"].grant_started()
        return {"status": "success", "result": "committed"}

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()
    try:
        finalizer = asyncio.create_task(harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {},
             "_session_finalize": True}))
        await asyncio.wait_for(in_kv_close.wait(), 5)
        record = next(iter(harness.server._v1_requests.values()))
        # The owner is the request's own child task, deliberately not the
        # caller (see R8); what matters here is that election has happened.
        assert record.self_finalizing
        assert record.owner is not None and not record.owner.done()

        closer = asyncio.create_task(
            harness.server._handle_close_session({"session_id": "s", "epoch": 1}))
        for _ in range(50):
            await asyncio.sleep(0)
        let_kv_close.set()

        finalizer_out = (await asyncio.gather(finalizer, return_exceptions=True))[0]
        closer_out = (await asyncio.gather(closer, return_exceptions=True))[0]
    finally:
        let_kv_close.set()
        await harness.stop_cleanup_loop()

    assert not isinstance(finalizer_out, BaseException), (
        f"the elected finalizer was destroyed by an external CLOSE: {finalizer_out!r}")
    assert finalizer_out["status"] == "success", finalizer_out
    assert finalizer_out["result"] == "committed", "a committed outcome was erased"
    assert not isinstance(closer_out, BaseException), (
        f"the CLOSE inherited the finalizer's cancellation: {closer_out!r}")
    assert closer_out["status"] == "success", closer_out
    assert harness.manager.sessions["s"].state == SessionState.CLEANED


# --- R6: a second cancellation may not strand an accounting release --------
@pytest.mark.asyncio
async def test_second_cancellation_does_not_strand_the_tenant_charge(harness):
    """Mandatory accounting cleanup must be joined, not abandoned (D3).

    Two CLOSEs for one incarnation deliver two cancellations into the same
    owner. The second used to land on the tenant release inside
    ``_run_with_qos``'s finally, so the VRAM reservation was never returned --
    while both closes still reported success. Repeat that per session and the
    policy eventually refuses every admission against zero real usage.
    """
    entered, release = asyncio.Event(), asyncio.Event()
    in_release, let_release = asyncio.Event(), asyncio.Event()
    original_release = harness.tenant.release_resources

    async def slow_release(tenant_id, amount_gb):
        in_release.set()
        await let_release.wait()
        await original_release(tenant_id, amount_gb)

    async def body(request):
        request["_v1_hold"].grant_started()
        entered.set()
        await release.wait()
        return {"status": "success", "result": "ok"}

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()
    try:
        request = asyncio.create_task(harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {}}))
        await asyncio.wait_for(entered.wait(), 5)
        assert harness.tenant.usage() > 0.0, "no charge was taken to strand"
        harness.tenant.release_resources = slow_release

        first = asyncio.create_task(
            harness.server._handle_close_session({"session_id": "s", "epoch": 1}))
        await asyncio.wait_for(in_release.wait(), 5)   # owner parked in its finally
        second = asyncio.create_task(
            harness.server._handle_close_session({"session_id": "s", "epoch": 1}))
        for _ in range(50):
            await asyncio.sleep(0)
        let_release.set()
        release.set()
        await asyncio.gather(request, first, second, return_exceptions=True)
    finally:
        let_release.set()
        release.set()
        await harness.stop_cleanup_loop()

    assert harness.tenant.usage() == 0.0, (
        "the execution tenant reservation was stranded by a second cancellation")


# --- R7: the monitor never re-runs a close an explicit closer owns ---------
@pytest.mark.asyncio
async def test_monitor_does_not_duplicate_an_explicit_close(harness):
    """Leaf resources must be released once, by one authority (D7).

    Excluding CLOSE_DRAINING from the monitor's candidate scan is not enough on
    its own: the scan is a snapshot taken under the lock while ``kill_session``
    runs outside it, so a lease that was ACTIVE-and-expired when listed can be
    CLOSE_DRAINING by the time the monitor kills it. The refusal has to be at
    the destruction linearization point, not only at candidate selection.
    """
    kv_calls = []
    in_kv_close, let_kv_close = asyncio.Event(), asyncio.Event()

    async def slow_close_session(session_id):
        kv_calls.append(session_id)
        in_kv_close.set()
        await let_kv_close.wait()
        return 0

    harness.kv.close_session = slow_close_session

    hold = harness.manager.admit_request("s", 1, "r", time.monotonic() + 600)
    hold.grant_started()
    hold.release()
    harness.manager.discharge_terminal_obligation(hold)
    harness.expire("s")
    lease = harness.manager.sessions["s"]

    await harness.start_cleanup_loop()
    try:
        closer = asyncio.create_task(
            harness.server._handle_close_session({"session_id": "s", "epoch": 1}))
        await asyncio.wait_for(in_kv_close.wait(), 5)
        assert lease.state == SessionState.CLOSE_DRAINING

        # A monitor pass that listed this lease while it was still expired+ACTIVE
        # now reaches kill_session with the explicit closer already in charge.
        monitor = harness.kill_in_thread("s", only_if_expired=True)
        await asyncio.sleep(0.05)

        let_kv_close.set()
        closed = await asyncio.wait_for(closer, 10)
        assert await harness.join_thread(monitor, 10)
    finally:
        let_kv_close.set()
        await harness.stop_cleanup_loop()

    assert kv_calls == ["s"], f"leaf resources released more than once: {kv_calls}"
    assert harness.trace.count("persistent_release") == 1
    assert harness.trace.count("activity_unregister") == 1
    assert harness.trace.count("arena_free") == 1
    assert closed["status"] == "success"


# --- R8: cancellation is scoped to the request, not the connection --------
@pytest.mark.asyncio
async def test_close_revokes_the_request_without_touching_the_connection_task(harness):
    """In blocking mode the caller of ``_handle_execute_model`` is the connection.

    The owner used to be ``asyncio.current_task()`` -- the connection handler.
    CLOSE therefore cancelled a whole connection, then joined it, then waited on
    that client's response write before returning. D6: slow-client transport
    completion is separate from session resource release.
    """
    entered = asyncio.Event()
    after_request_started = asyncio.Event()
    let_connection_finish = asyncio.Event()

    async def body(request):
        request["_v1_hold"].grant_started()
        entered.set()
        await asyncio.Event().wait()  # blocked until revoked

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()

    async def connection():
        """Stand-in for _handle_connection: request, then a slow response write."""
        response = await harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {}})
        after_request_started.set()
        await let_connection_finish.wait()   # the slow client
        return response

    conn = asyncio.create_task(connection())
    try:
        await asyncio.wait_for(entered.wait(), 5)
        close_started = time.monotonic()
        closed = await asyncio.wait_for(
            harness.server._handle_close_session({"session_id": "s", "epoch": 1}), 5)
        close_elapsed = time.monotonic() - close_started

        # CLOSE must have returned while the connection is still mid-write.
        assert closed["status"] == "success", closed
        assert after_request_started.is_set(), "request never returned to its caller"
        assert not conn.done(), "CLOSE waited for the connection to finish"
        assert not conn.cancelled(), "CLOSE cancelled the connection task"

        let_connection_finish.set()
        response = await asyncio.wait_for(conn, 5)
    finally:
        let_connection_finish.set()
        await harness.stop_cleanup_loop()

    assert response["status"] == "error"
    assert response["code"] == "REQUEST_CANCELLED", response
    assert harness.manager.sessions["s"].state == SessionState.CLEANED


# --- R9: shutdown reports its outcome and stops admission on failure --------
@pytest.mark.asyncio
async def test_stop_returns_true_on_a_complete_shutdown(harness):
    """A caller must be able to tell a complete shutdown from an incomplete one.

    ``stop()`` returned ``False`` on failure and fell off the end -- ``None`` --
    on success, so both were falsy and D7's "report incomplete shutdown" was a
    log line only.
    """
    closed = []
    _preset_shutdown_surfaces(harness.server, closed)
    assert await harness.server.stop() is True
    assert closed == ["closed"]
    assert not harness.manager._acknowledged_cleanup_callbacks, (
        "a complete shutdown unregisters the cleanup service")


@pytest.mark.asyncio
async def test_stop_on_incomplete_drain_stops_admission_but_retains_owners(
        harness, monkeypatch):
    """Incomplete shutdown: refuse new work, keep ownership, say so (D7).

    The early ``return False`` used to skip closing the listener, so a worker
    that failed its V1 drain kept accepting connections; and it must NOT
    unregister the cleanup service, because the owners it could not drain are
    still live and D7 forbids surrendering them on a timeout.
    """
    monkeypatch.setenv("DJINN_REQUEST_SHUTDOWN_TIMEOUT_SECONDS", ".05")
    hold = harness.manager.admit_request("stuck", 1, "r", time.monotonic() + 60)
    hold.grant_started()
    closed = []
    _preset_shutdown_surfaces(harness.server, closed)

    async def stuck_close(*args, **kwargs):
        await asyncio.Event().wait()

    harness.server._close_v1_session = stuck_close
    started = time.monotonic()
    result = await harness.server.stop()
    assert time.monotonic() - started < 2.0

    assert result is False
    assert closed == ["closed"], "incomplete shutdown must still stop admission"
    assert harness.server._lease_cleanup_callback in (
        harness.manager._acknowledged_cleanup_callbacks), (
        "owners are retained, so their cleanup service must stay registered")
    assert hold.lease.resource_borrows == 1
    hold.release()
    harness.manager.discharge_terminal_obligation(hold)


class _capture_server_log:
    """Attach a handler directly to ``djinn.server.server`` at the level asked.

    A control asserting a message is *absent* passed vacuously here, and the
    reason first recorded -- that this logger does not propagate to root -- is
    wrong: it does propagate, and nothing in ``djinn/`` disables that. The
    actual cause is the capture level. Root defaults to WARNING, so a bare
    ``caplog`` drops every ``logger.info`` record without ``at_level``, and an
    absence assertion over an empty capture is trivially true. Hence this
    helper and, more importantly, the ``assert log.records`` at each use site:
    a capture that saw nothing proves nothing.
    """

    def __init__(self, level=None):
        import logging
        self.level = level if level is not None else logging.INFO
        self.records = []
        self.logger = logging.getLogger("djinn.server.server")

    def __enter__(self):
        import logging

        class Handler(logging.Handler):
            def emit(inner, record):
                self.records.append(record.getMessage())

        self.handler = Handler(self.level)
        self.previous_level = self.logger.level
        self.logger.setLevel(min(self.level, self.previous_level or self.level))
        self.logger.addHandler(self.handler)
        return self

    def __exit__(self, *exc):
        self.logger.removeHandler(self.handler)
        self.logger.setLevel(self.previous_level)

    @property
    def text(self):
        return "\n".join(self.records)


def _preset_shutdown_surfaces(server, closed_log):
    """Give a ``__new__``-built server the attributes ``stop()`` tears down.

    Set here, in the test, rather than guarded with more ``hasattr`` in
    production: the server should not grow defensive code to tolerate a
    half-constructed test double.
    """
    server.tcp_server = _FakeListener(closed_log)
    server._stop_registration_backend = _noop
    server._stop_diagnostics_server = _noop
    server._health_reporter = None
    server.transport = None
    server.result_transport = None


class _FakeListener:
    def __init__(self, log):
        self.log = log

    def close(self):
        self.log.append("closed")

    async def wait_closed(self):
        return None


async def _noop(*args, **kwargs):
    return None


# --- R10: the raw-framed subgraph route refuses protected sessions ---------
@pytest.mark.asyncio
async def test_raw_subgraph_route_refuses_under_v1_before_touching_state(harness):
    """EXECUTE_SUBGRAPH bypasses the typed dispatch chain entirely.

    It reads its own frame and borrows persistent state by a client-supplied
    session id, so a guard on the typed handlers never sees it. Under V1 it must
    write an ERROR reply and return before any borrow.
    """
    from djinn.wire.transport.protocol import SubgraphReplyType

    borrowed = []

    class Store:
        def borrow_for_execution(self, *args, **kwargs):
            borrowed.append((args, kwargs))
            raise AssertionError("store must not be touched")

    import djinn.server.persistent_state_store as store_module
    original = store_module.get_persistent_state_store
    store_module.get_persistent_state_store = lambda: Store()

    payload = b"{}"

    class Reader:
        def __init__(self):
            self.chunks = [len(payload).to_bytes(8, "big"), payload]

        async def readexactly(self, n):
            chunk = self.chunks.pop(0)
            assert len(chunk) == n
            return chunk

    class Writer:
        def __init__(self):
            self.buffer = bytearray()

        def write(self, data):
            self.buffer.extend(data)

        async def drain(self):
            return None

    writer = Writer()
    try:
        await harness.server._handle_execute_subgraph_raw(
            Reader(), writer, ("127.0.0.1", 1))
    finally:
        store_module.get_persistent_state_store = original

    assert borrowed == [], "protected state was borrowed before the refusal"
    assert writer.buffer, "no reply was written"
    assert writer.buffer[0] == int(SubgraphReplyType.ERROR)
    assert b"REQUEST_LIFETIME_UNSUPPORTED" in bytes(writer.buffer)


# --- R11: no interruptible await inside V1 cleanup -------------------------
_V1_CLEANUP_OWNERS = (
    "_run_v1_owned", "_handle_execute_model_v1", "_run_and_record_execution",
    "_store_v1_outcome", "_close_v1_session", "_run_with_qos",
    "_commit_v1_output_charge", "_release_v1_output_charge",
    "_execute_model_impl",
)


def test_v1_cleanup_blocks_contain_no_interruptible_await():
    """Three separate defects were a cancellation landing on an await in cleanup.

    This makes the rule mechanical: inside a ``finally`` of any V1-owning
    method, an ``await`` may only appear as ``await _await_uninterruptibly(...)``
    or under a documented ``uninterruptible-exempt:`` marker; ``async with``
    and ``async for`` in a finally are flagged outright. From a finally the walk
    does not descend into nested function bodies, but a ``try/finally`` that is
    itself inside a nested coroutine is still audited on its own -- the rule is
    stricter than "top-level finally blocks only", deliberately.
    """
    import ast
    import inspect
    import textwrap

    offenders = []
    for name in _V1_CLEANUP_OWNERS:
        source = textwrap.dedent(inspect.getsource(getattr(server_module.DjinnServer, name)))
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Try) or not node.finalbody:
                continue
            for stmt in node.finalbody:
                for sub in _walk_skipping_nested_defs(stmt):
                    if isinstance(sub, (ast.AsyncWith, ast.AsyncFor)):
                        # No ast.Await node, but every bit as interruptible.
                        offenders.append(f"{name}:{sub.lineno}")
                    if isinstance(sub, ast.Await):
                        call = sub.value
                        wrapped = (isinstance(call, ast.Call)
                                   and isinstance(call.func, ast.Name)
                                   and call.func.id == "_await_uninterruptibly")
                        exempt = _is_exempt_legacy_await(sub, source)
                        if not wrapped and not exempt:
                            offenders.append(f"{name}:{sub.lineno}")
    assert offenders == [], (
        f"interruptible await inside V1 cleanup finally: {offenders}")


def _is_exempt_legacy_await(node, source):
    """An await explicitly marked as interruptible-by-contract.

    The uninterruptible helper runs its argument in a NEW task, so it cannot
    wrap any callee that reads ``asyncio.current_task()`` for identity -- the
    legacy self-finalize close does exactly that, and wrapping it made the
    close cancel and join itself. Such an await carries a marker comment on the
    line above naming the reason, and this rule honours it instead of forcing a
    shape that deadlocks.
    """
    lines = source.splitlines()
    index = node.lineno - 2
    # Walk up through the contiguous comment block directly above the await;
    # the marker heads that block and its reason may run to several lines.
    while index >= 0 and lines[index].strip().startswith("#"):
        if "uninterruptible-exempt:" in lines[index]:
            return True
        index -= 1
    return False


def _walk_skipping_nested_defs(node):
    """Yield ``node`` and its descendants, never entering a nested function body.

    A nested ``def``/``async def``/``lambda`` is not executed by the enclosing
    block, so nothing inside it is reachable from the finally being audited.
    The nested definition itself is skipped, not just its children.
    """
    import ast

    nested = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
    if isinstance(node, nested):
        return
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        for child in ast.iter_child_nodes(current):
            if not isinstance(child, nested):
                stack.append(child)


# --- R12: fence watchdog cost is fixed, not per request --------------------
def test_fence_watchdog_does_not_spawn_a_thread_per_fence(monkeypatch):
    """Fifty armed fences must share one watchdog thread.

    The first implementation armed a ``threading.Timer`` per fence -- a thread
    per in-flight request under load, each doing nothing but waiting to be
    cancelled.
    """
    import contextlib
    import djinn.server.completion_safe_launch as csl

    monkeypatch.setenv("DJINN_GPU_FENCE_WATCHDOG_SECONDS", "30")
    before = threading.active_count()
    with contextlib.ExitStack() as stack:
        for index in range(50):
            stack.enter_context(csl._fence_watchdog(f"cuda:{index}"))
        extra = threading.active_count() - before
    assert extra <= 1, f"{extra} threads for 50 fences; the watchdog must be shared"
    assert csl.overdue_gpu_fences() == []


# --- R13/R14: deferred cancellation survives cleanup failure; errors win ---
@pytest.mark.asyncio
async def test_deferred_cancellation_survives_a_failing_cleanup():
    """If the uninterruptible cleanup fails, the cancellation is still delivered.

    The helper deferred a cancel and then re-entered ``await shield(task)``; a
    failing task raised out of that await, unwound the loop, and the deferred
    cancellation was never re-raised. A cancelled request then ended as an
    unrelated error, with the cancel requested but never acknowledged.
    """
    started, let_fail = asyncio.Event(), asyncio.Event()
    outcome = {}

    async def failing_cleanup():
        started.set()
        await let_fail.wait()
        raise RuntimeError("TENANT_RELEASE_FAILED")

    async def worker():
        try:
            await server_module._await_uninterruptibly(failing_cleanup())
        except asyncio.CancelledError as exc:
            outcome["cancelled"] = True
            outcome["cause"] = type(exc.__cause__).__name__ if exc.__cause__ else None
            raise
        except Exception as exc:
            outcome["other"] = repr(exc)

    task = asyncio.create_task(worker())
    await asyncio.wait_for(started.wait(), 2)
    task.cancel()
    for _ in range(5):
        await asyncio.sleep(0)
    let_fail.set()
    await asyncio.gather(task, return_exceptions=True)

    assert outcome.get("cancelled") is True, f"cancellation was dropped: {outcome}"
    assert outcome.get("cause") == "RuntimeError", "cleanup failure must be chained"
    assert task.cancelled()


@pytest.mark.asyncio
async def test_a_real_execution_error_is_not_masked_as_cancelled(harness):
    """A cancel coinciding with cleanup must not overwrite the model's failure.

    Raising the deferred cancellation from ``_run_with_qos``'s finally replaced
    the exception in flight, so a genuine ``RuntimeError`` from the model was
    reported to the client as REQUEST_CANCELLED and silently dropped.
    """
    in_release, let_release = asyncio.Event(), asyncio.Event()
    original_release = harness.tenant.release_resources

    async def slow_release(tenant_id, amount_gb):
        in_release.set()
        await let_release.wait()
        await original_release(tenant_id, amount_gb)

    async def body(request):
        request["_v1_hold"].grant_started()
        raise RuntimeError("REAL_MODEL_FAILURE")

    harness.server._execute_model_impl = body
    harness.tenant.release_resources = slow_release
    await harness.start_cleanup_loop()
    try:
        request = asyncio.create_task(harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {}}))
        await asyncio.wait_for(in_release.wait(), 5)
        closer = asyncio.create_task(
            harness.server._handle_close_session({"session_id": "s", "epoch": 1}))
        for _ in range(50):
            await asyncio.sleep(0)
        let_release.set()
        response, _ = await asyncio.gather(request, closer, return_exceptions=True)
    finally:
        let_release.set()
        await harness.stop_cleanup_loop()

    # The blocking path surfaces a model failure by raising; the dispatcher
    # turns that into an ERROR frame. Either form is acceptable -- what is not
    # acceptable is the failure being reported as a cancellation.
    if isinstance(response, dict):
        assert response.get("code") != "REQUEST_CANCELLED", (
            "the model's real failure was masked as a cancellation")
        assert "REAL_MODEL_FAILURE" in response.get("message", ""), response
    else:
        assert not isinstance(response, asyncio.CancelledError), (
            "the model's real failure was masked as a cancellation")
        assert "REAL_MODEL_FAILURE" in repr(response), repr(response)
    assert harness.tenant.usage() == 0.0
    assert harness.manager.sessions["s"].state == SessionState.CLEANED


# --- R15: the detach fence must not block the event loop -------------------
@pytest.mark.asyncio
async def test_detach_fence_runs_off_the_event_loop():
    """A host-blocking CUDA wait belongs on an executor, not the loop thread.

    ``_detach_v1_output`` narrowed its fence from device scope to an event on
    the current stream -- correct -- but still called ``event.synchronize()``
    inline from the loop. The whole package exists to reduce loop-blocking
    waits; this one was added by it. The fence is now a separate awaitable
    step that synchronizes on an executor thread.
    """
    loop_thread = threading.get_ident()
    seen = {}

    class FakeEvent:
        def synchronize(self):
            seen["thread"] = threading.get_ident()

    await server_module._fence_detached_outputs([FakeEvent()])

    assert "thread" in seen, "the event was never synchronized"
    assert seen["thread"] != loop_thread, "fence synchronized on the event loop thread"


# --- R16: a scheduled KV restore is joined on every exit, never orphaned -----
@pytest.mark.asyncio
async def test_failed_model_lookup_does_not_orphan_an_inflight_restore(
        harness, monkeypatch):
    """Between scheduling the restore and awaiting it sits a model-cache lookup.

    If that lookup raises, the restore task used to be abandoned -- never
    awaited, never cancelled -- while the request unwound and released its
    borrow. An H2D restore could then still be writing into an arena that had
    just become reclaimable. This drives the REAL ``_execute_model_impl``
    through exactly that gap.
    """
    from types import SimpleNamespace
    import djinn.server.model_cache_v23 as model_cache_module

    restore_started = asyncio.Event()
    restore_release = asyncio.Event()
    restore = {}

    class FakeKv:
        async def get_or_create(self, session_id, gpu_index, publication_guard=None):
            return SimpleNamespace(is_swapped=True)

        def restore_kv_from_host(self, session_id, publication_guard=None):
            # Plain function on purpose: it runs synchronously when the server
            # builds the coroutine to schedule, so "scheduled" is observable even
            # when the task is cancelled before its body ever executes.
            restore["scheduled"] = True

            async def run():
                restore_started.set()
                try:
                    await restore_release.wait()
                except asyncio.CancelledError:
                    restore["cancelled"] = True
                    raise
                restore["completed"] = True
                return 1

            return run()

        async def cleanup_orphaned_resources(self):
            return None

    monkeypatch.setattr(server_module, "get_kv_session_manager", lambda: FakeKv())
    monkeypatch.setattr(
        model_cache_module, "get_model_cache_v23",
        lambda: (_ for _ in ()).throw(RuntimeError("model evicted mid-request")))
    harness.server.capabilities = None

    hold = harness.manager.admit_request("s", 1, "r1", time.monotonic() + 600)
    hold.grant_started()
    request = {"session_id": "s", "_session_id": "s", "epoch": 1,
               "fingerprint": "fp", "inputs": {}, "_v1_hold": hold,
               "_execution_phase": "decode"}

    before = set(asyncio.all_tasks())
    try:
        await asyncio.wait_for(harness.server._execute_model_impl(request), 5)
    except Exception:
        pass
    finally:
        hold.release()
        harness.manager.discharge_terminal_obligation(hold)

    # The property is "joined, not orphaned": every restore task the handler
    # scheduled must be finished by the time it returns -- whether it ran and
    # was cancelled, ran to completion, or was cancelled before its first step
    # (the model lookup raises synchronously, so the last is the common case).
    scheduled = [task for task in asyncio.all_tasks() - before
                 if "restore_kv_from_host" in repr(task.get_coro())]
    assert restore.get("scheduled"), "schedule did not reach the restore"
    pending = [task for task in scheduled if not task.done()]
    assert pending == [], (
        f"the in-flight restore was orphaned: {pending}")
    restore_release.set()


# --- R17: the uninterruptible helper's edge cases -----------------------------
def test_uninterruptible_helper_does_not_swallow_generator_exit():
    """Closing the helper coroutine must not be 'ignored'.

    ``except BaseException: pass`` caught the GeneratorExit that ``close()``
    throws in, then re-entered the await -- which Python reports as
    ``RuntimeError: coroutine ignored GeneratorExit``. This is what happens at
    loop teardown to any helper still parked on its shield. The helper only
    needs to catch the *task's* failure, which it reads from
    ``task.exception()`` regardless.
    """
    async def never():
        await asyncio.Event().wait()

    async def scenario():
        coro = server_module._await_uninterruptibly(never())
        coro.send(None)          # park it on the shield
        coro.close()             # throws GeneratorExit at the await
        return "clean"

    assert asyncio.run(scenario()) == "clean"


@pytest.mark.asyncio
async def test_suppress_mode_never_raises_a_cancellation():
    """In suppress mode the caller's in-flight error must win, always.

    If the wrapped cleanup task was itself cancelled, ``task.result()``
    re-raised CancelledError after ``uncancel()`` -- masking the very error the
    flag exists to preserve.
    """
    async def self_cancelling():
        raise asyncio.CancelledError()

    async def body():
        try:
            raise RuntimeError("REAL")
        finally:
            await server_module._await_uninterruptibly(
                self_cancelling(), reraise_deferred=False)

    with pytest.raises(RuntimeError, match="REAL"):
        await body()


# --- R18: stop() reporting edge cases ---------------------------------------
@pytest.mark.asyncio
async def test_incomplete_shutdown_does_not_log_success(harness, monkeypatch, caplog):
    """'Server stopped' must not be logged when stop() returns False."""
    import logging

    monkeypatch.setenv("DJINN_REQUEST_SHUTDOWN_TIMEOUT_SECONDS", ".05")
    hold = harness.manager.admit_request("stuck", 1, "r", time.monotonic() + 60)
    hold.grant_started()
    _preset_shutdown_surfaces(harness.server, [])

    async def stuck_close(*args, **kwargs):
        await asyncio.Event().wait()

    harness.server._close_v1_session = stuck_close
    with _capture_server_log(logging.INFO) as log:
        assert await harness.server.stop() is False
    assert log.records, "capture saw nothing; the control would be vacuous"
    assert "Server stopped" not in log.text
    hold.release()
    harness.manager.discharge_terminal_obligation(hold)


@pytest.mark.asyncio
async def test_cancelling_stop_itself_is_not_reported_as_incomplete_drain(
        harness, monkeypatch):
    """A cancellation delivered to stop() must propagate, not become False."""
    monkeypatch.setenv("DJINN_REQUEST_SHUTDOWN_TIMEOUT_SECONDS", "30")
    hold = harness.manager.admit_request("s", 1, "r", time.monotonic() + 60)
    hold.grant_started()
    closed = []
    _preset_shutdown_surfaces(harness.server, closed)
    entered = asyncio.Event()

    async def parked_close(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    harness.server._close_v1_session = parked_close
    stopper = asyncio.create_task(harness.server.stop())
    await asyncio.wait_for(entered.wait(), 2)
    stopper.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopper
    assert closed == ["closed"], "admission must still stop on a cancelled shutdown"
    hold.release()
    harness.manager.discharge_terminal_obligation(hold)


# --- R19: the detach fence is uninterruptible -------------------------------
@pytest.mark.asyncio
async def test_cancel_during_detach_fence_still_waits_for_the_copy(harness, monkeypatch):
    """A cancel landing on the fence must not abandon an in-flight copy.

    Drives the REAL call site in ``_run_with_qos``: on CPU no device event is
    ever recorded, so a slow fake event is injected onto the plan after detach
    and a CLOSE cancels the request while the fence is pending. The earlier
    version of this control called the helper directly and so could not fail
    when the call sites were bare awaits.
    """
    finished = {"value": False}
    entered = threading.Event()

    class SlowEvent:
        def synchronize(self):
            entered.set()
            time.sleep(0.3)
            finished["value"] = True

    original_detach = server_module._detach_v1_output

    def detach_with_slow_fence(value, plan=None):
        result = original_detach(value, plan)
        if plan is not None:
            plan.fence_events.append(SlowEvent())
        return result

    monkeypatch.setattr(server_module, "_detach_v1_output", detach_with_slow_fence)

    async def body(request):
        request["_v1_hold"].grant_started()
        return {"status": "success", "result": "ok"}

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()
    try:
        request = asyncio.create_task(harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {}}))
        await asyncio.to_thread(entered.wait, 5)
        closer = asyncio.create_task(
            harness.server._handle_close_session({"session_id": "s", "epoch": 1}))
        await asyncio.gather(request, closer, return_exceptions=True)
    finally:
        await harness.stop_cleanup_loop()

    assert finished["value"], "the fence was abandoned with the copy in flight"


def test_fence_helper_is_awaited_uninterruptibly_at_every_call_site():
    """Mechanical: every ``_fence_detached_outputs`` await is wrapped.

    The finally-only AST rule could not see this one because the fence is on
    the normal path. Uninterruptibility here is semantic, so it is pinned
    syntactically at the call sites instead.
    """
    import ast
    import inspect
    import textwrap

    source = textwrap.dedent(inspect.getsource(server_module.DjinnServer._run_with_qos))
    tree = ast.parse(source)
    bare = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Await):
            continue
        call = node.value
        if not isinstance(call, ast.Call):
            continue
        names = [n.id for n in ast.walk(call) if isinstance(n, ast.Name)]
        if "_fence_detached_outputs" in names and "_await_uninterruptibly" not in names:
            bare.append(node.lineno)
    assert bare == [], f"bare fence awaits at lines {bare}"


# --- R20: suppress-mode accounting counts requests, not deliveries ----------
@pytest.mark.asyncio
async def test_back_to_back_cancels_are_all_acknowledged():
    """Cancels in one loop pass deliver one CancelledError but count N.

    The earlier control interleaved sleeps between cancels, which is the only
    arrangement in which counting *delivered* exceptions matched *requested*
    cancels. A deadline timer and a CLOSE can both cancel the same owner in a
    single ``_run_once`` pass.
    """
    started, release = asyncio.Event(), asyncio.Event()

    async def cleanup():
        started.set()
        await release.wait()
        return "done"

    async def body():
        return await server_module._await_uninterruptibly(
            cleanup(), reraise_deferred=False)

    task = asyncio.create_task(body())
    await asyncio.wait_for(started.wait(), 2)
    task.cancel(); task.cancel(); task.cancel()   # no yields between them
    release.set()
    assert await task == "done"
    assert task.cancelling() == 0, f"residual cancel count {task.cancelling()}"


@pytest.mark.asyncio
async def test_third_party_cancellation_of_the_cleanup_is_not_the_callers():
    """Someone cancelling the wrapped cleanup task did not cancel the caller.

    ``shield()`` surfaces the inner task's cancellation as a CancelledError at
    the caller's await. Filing that as a caller cancel raised CancelledError
    into a caller that was never cancelled (which a TaskGroup treats as a
    cancelled child and discards), or consumed an ``uncancel()`` that belonged
    to a genuine cancel.
    """
    inner = {}

    async def cleanup():
        inner["task"] = asyncio.current_task()
        await asyncio.Event().wait()

    async def caller():
        try:
            await server_module._await_uninterruptibly(cleanup())
        except asyncio.CancelledError:
            return "misattributed-as-cancel"
        except Exception as exc:
            return f"failure:{type(exc).__name__}"

    task = asyncio.create_task(caller())
    while "task" not in inner:
        await asyncio.sleep(0)
    inner["task"].cancel()          # third party, not the caller
    outcome = await task
    assert outcome.startswith("failure:"), outcome
    assert task.cancelling() == 0
    assert not task.cancelled()


# --- R21: stop() covers its whole drain; the restore join keeps the error ---
@pytest.mark.asyncio
async def test_cancel_during_output_charge_drain_still_stops_admission(harness):
    """The charge drain in stop() must sit inside the same cancellation guard."""
    closed = []
    _preset_shutdown_surfaces(harness.server, closed)
    entered = asyncio.Event()

    async def parked_release(key):
        entered.set()
        await asyncio.Event().wait()

    harness.server._v1_output_charges = {("s", 1, "x"): ("p", "t", 0.0, None)}
    harness.server._release_v1_output_charge = parked_release
    stopper = asyncio.create_task(harness.server.stop())
    await asyncio.wait_for(entered.wait(), 2)
    stopper.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopper
    assert closed == ["closed"]
    assert harness.server.is_running is False


@pytest.mark.asyncio
async def test_suppress_mode_join_inside_an_except_keeps_the_original_error():
    """A cancel on a suppress-mode join inside ``except`` keeps the error.

    This is the helper mode the restore join relies on. It is tested at the
    helper level deliberately: in the production shape the model-cache lookup
    raises synchronously, so the restore is cancelled before its first step and
    its join completes immediately -- a control that claimed to cancel *during*
    that join was asserting on an outcome produced with no cancellation at all.
    """
    joining, release = asyncio.Event(), asyncio.Event()

    async def slow_join():
        joining.set()
        await release.wait()

    async def body():
        try:
            raise RuntimeError("MODEL_EVICTED")
        except BaseException:
            await server_module._await_uninterruptibly(
                slow_join(), reraise_deferred=False)
            raise

    task = asyncio.create_task(body())
    await asyncio.wait_for(joining.wait(), 2)
    task.cancel()
    release.set()
    outcome = (await asyncio.gather(task, return_exceptions=True))[0]
    assert isinstance(outcome, RuntimeError) and "MODEL_EVICTED" in str(outcome), (
        f"the original error was downgraded: {outcome!r}")


# --- R22: the explicit in-flight capture, not sys.exc_info(), decides -------
@pytest.mark.asyncio
async def test_normal_path_release_reraises_cancel_even_inside_an_except(harness):
    """On a normal return, a deferred cancel must be re-raised -- even when the
    caller happens to be running inside an ``except`` handler.

    ``sys.exc_info()`` in the finally would report that outer handled
    exception, wrongly select keep-original, and swallow a real cancellation.
    """
    entered, release = asyncio.Event(), asyncio.Event()
    original_release = harness.tenant.release_resources

    async def slow_release(tenant_id, amount_gb):
        entered.set()
        await release.wait()
        await original_release(tenant_id, amount_gb)

    async def body(request):
        request["_v1_hold"].grant_started()
        return {"status": "success", "result": "ok"}

    harness.server._execute_model_impl = body
    harness.tenant.release_resources = slow_release

    async def caller():
        try:
            raise KeyError("outer handled exception")
        except KeyError:
            hold = harness.manager.admit_request("s", 1, "r", time.monotonic() + 60)
            request = {"session_id": "s", "epoch": 1, "fingerprint": "fp",
                       "inputs": {}, "_v1_hold": hold}
            try:
                return await harness.server._run_with_qos(request)
            finally:
                hold.release()
                harness.manager.discharge_terminal_obligation(hold)

    task = asyncio.create_task(caller())
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert harness.tenant.usage() == 0.0


# --- R23: the last duplicate shield loop closes cleanly ----------------------
def test_run_owned_thread_coroutine_closes_cleanly():
    """close() on a parked run_owned_thread must not raise."""
    from djinn.server.owned_thread import run_owned_thread

    gate = threading.Event()

    async def scenario():
        coro = run_owned_thread(gate.wait, 5)
        coro.send(None)          # parked on the shield
        coro.close()
        gate.set()
        return "clean"

    assert asyncio.run(scenario()) == "clean"


# --- R24: a callee that reads current_task() must not be wrapped ------------
_DEADLOCK_DEMO = r"""
import asyncio, os, sys
sys.path.insert(0, os.environ["DJINN_REPO"])
from tests.request_lifetime_harness import build_harness
import djinn.server.server as server_module

class Patch:
    def setenv(self, k, v): os.environ[k] = v
    def setattr(self, target, name, value, raising=True): setattr(target, name, value)

async def main(wrapped):
    h = build_harness(Patch())
    h.manager.create_session(session_id="legacy")
    key = ("legacy", "self")
    h.server._pending_tasks[key] = asyncio.current_task()
    if wrapped:
        await server_module._await_uninterruptibly(
            h.server._close_session_resources("legacy"))
    else:
        await h.server._close_session_resources("legacy")
    print("returned")

asyncio.run(main(sys.argv[1] == "wrapped"))
"""


def _run_deadlock_demo(shape):
    import os
    import subprocess
    import sys

    env = dict(os.environ, DJINN_REPO=os.getcwd(), CUDA_VISIBLE_DEVICES="",
               PYTHONDONTWRITEBYTECODE="1")
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _DEADLOCK_DEMO, shape],
            env=env, capture_output=True, text=True, timeout=8)
    except subprocess.TimeoutExpired:
        return "hung"
    return "returned" if "returned" in proc.stdout else f"error:{proc.stderr[-300:]}"


def test_self_finalize_through_a_new_task_would_deadlock():
    """Demonstrates why the legacy finalize close is NOT wrapped.

    The close path excludes "the finalizing request's own task" from the set it
    cancels and joins, by identity. Run through a new task, that identity is the
    helper's, the exclusion misses, and the close cancels and joins itself under
    a shield that absorbs the cancel -- an uncancellable hang on the normal
    self-finalize path. Uncancellable means it cannot be demonstrated in-process
    either, so each shape runs in a subprocess with a timeout.
    """
    assert _run_deadlock_demo("direct") == "returned"
    assert _run_deadlock_demo("wrapped") == "hung", (
        "the wrapped form no longer deadlocks; revisit the exemption")


def test_legacy_finalize_close_is_not_wrapped_in_a_new_task():
    """Pins the production line: the legacy close is awaited directly."""
    import inspect
    import re

    source = inspect.getsource(server_module.DjinnServer._execute_model_impl)
    wrapped = re.findall(
        r"_await_uninterruptibly\(\s*self\._close_session_resources\(", source)
    assert wrapped == [], "legacy finalize close must not run in a new task"
    assert "uninterruptible-exempt:" in source


def test_close_offloop_session_coroutine_closes_cleanly():
    """close() on a parked close_offloop_session must not raise."""
    from types import SimpleNamespace
    from djinn.server.completion_safe_launch import close_offloop_session

    async def scenario():
        server = SimpleNamespace(_offloop_request_owners={}, _offloop_execution_children={})

        async def body(caller):
            await asyncio.Event().wait()

        coro = close_offloop_session(server, "s", body)
        coro.send(None)          # parked on the shield
        coro.close()
        return "clean"

    assert asyncio.run(scenario()) == "clean"


@pytest.mark.asyncio
async def test_malformed_watchdog_budget_does_not_fail_the_request(monkeypatch):
    """A bad DJINN_GPU_FENCE_WATCHDOG_SECONDS must degrade, not refuse work."""
    import djinn.server.completion_safe_launch as csl

    monkeypatch.setenv("DJINN_GPU_FENCE_WATCHDOG_SECONDS", "not-a-number")

    class Event:
        def synchronize(self):
            return None

    await server_module._fence_detached_outputs([Event()])
    assert csl.overdue_gpu_fences() == []


# --- R25: fifth-check findings -------------------------------------------------
@pytest.mark.asyncio
async def test_stranded_log_names_the_charge_that_was_actually_in_flight(
        harness, caplog):
    """The in-flight release is popped before it awaits; the log must still see it.

    ``_release_v1_output_charge`` removes the key first, so a cancel landing on
    the awaited tenant release left a charge that was invisible to a log built
    from the dict -- with one charge the warning printed nothing at all. The
    earlier control stubbed the release and asserted nothing about the log.
    """
    import logging

    _preset_shutdown_surfaces(harness.server, [])
    entered = asyncio.Event()

    class ParkingPolicy:
        async def release_resources(self, tenant_id, amount_gb):
            entered.set()
            await asyncio.Event().wait()

    harness.server._v1_output_charges = {("s", 1, "x"): (ParkingPolicy(), "t", 1.0, None)}
    with _capture_server_log(logging.WARNING) as log:
        stopper = asyncio.create_task(harness.server.stop())
        await asyncio.wait_for(entered.wait(), 2)
        stopper.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stopper
    assert "('s', 1, 'x')" in log.text, (
        f"the in-flight charge was stranded silently: {log.text!r}")


# --- R26: sixth-check residuals ------------------------------------------------
@pytest.mark.asyncio
async def test_drain_survives_a_failing_release_and_leaves_no_stale_key(harness):
    """A release that *fails* must not abort the drain or strand the key.

    The cancellation path was covered; the non-cancellation path was not. A
    tenant policy that raises aborted the loop at that key, so every later
    charge was neither released nor logged, and ``_v1_draining_key`` stayed
    set -- which is the stale value a *later* shutdown's cancel handler then
    reported as a stranded charge that had nothing to do with it. Asserting
    the key is cleared is what makes that false report impossible.
    """
    import logging

    _preset_shutdown_surfaces(harness.server, [])
    released = []

    class FailingFirstPolicy:
        async def release_resources(self, tenant_id, amount_gb):
            released.append(tenant_id)
            if tenant_id == "first":
                raise RuntimeError("tenant release exploded")

    policy = FailingFirstPolicy()
    harness.server._v1_output_charges = {
        ("s", 1, "first"): (policy, "first", 1.0, None),
        ("s", 2, "second"): (policy, "second", 1.0, None),
    }
    with _capture_server_log(logging.WARNING) as log:
        result = await harness.server.stop()

    assert result is False, "a failed drain is an incomplete shutdown"
    assert released == ["first", "second"], (
        f"the drain stopped at the failing charge: {released}")
    assert harness.server._v1_output_charges == {}, (
        f"charges after the failing one were never released: "
        f"{harness.server._v1_output_charges}")
    assert "('s', 1, 'first')" in log.text, (
        f"the charge that failed to release was not named: {log.text!r}")
    assert getattr(harness.server, "_v1_draining_key", None) is None, (
        "a stale draining key makes the next shutdown report a charge that "
        "belongs to this one")


@pytest.mark.asyncio
async def test_a_base_exception_mid_drain_still_stops_admission(harness):
    """A KeyboardInterrupt out of a tenant policy is not a reason to keep serving.

    The drain and ``stop()``'s handler both catch only ``Exception``. Anything
    outside that -- KeyboardInterrupt, SystemExit, a library's own BaseException
    -- escaped both: the listener stayed open, ``is_running`` stayed True, and
    the worker went on accepting connections through a shutdown it had already
    failed. The in-flight key survived too, so the *next* shutdown reported this
    one's charge as stranded. The error must still propagate; everything else
    about the shutdown must still happen.
    """
    class _Abort(BaseException):
        pass

    closed = []
    _preset_shutdown_surfaces(harness.server, closed)

    class AbortingPolicy:
        async def release_resources(self, tenant_id, amount_gb):
            raise _Abort("interrupted")

    harness.server._v1_output_charges = {
        ("s", 1, "x"): (AbortingPolicy(), "t", 1.0, None)}

    with pytest.raises(_Abort):
        await harness.server.stop()

    assert closed == ["closed"], "admission stayed open through a failed shutdown"
    assert harness.server.is_running is False
    assert getattr(harness.server, "_v1_draining_key", None) is None, (
        "the in-flight key outlived this shutdown and will be reported by the next")


@pytest.mark.asyncio
async def test_a_stale_draining_key_is_cleared_by_a_non_drain_failure(harness):
    """Pin the handler's own reset, which the drain's reset otherwise hides.

    Every failure injected into the drain is one the drain itself recovers
    from, so its ``_v1_draining_key = None`` satisfied an assertion meant for
    ``stop()``'s handler. This raises somewhere else entirely, with a key
    already set, so only the handler can clear it.
    """
    import logging

    _preset_shutdown_surfaces(harness.server, [])
    harness.server._v1_output_charges = {}
    harness.server._v1_draining_key = ("earlier", 1, "ghost")

    async def _boom(*args, **kwargs):
        raise ValueError("close failed for an unrelated reason")

    hold = harness.manager.admit_request("s", 1, "r1", time.monotonic() + 600)
    hold.grant_started()
    harness.server._close_v1_session = _boom

    with _capture_server_log(logging.WARNING) as log:
        result = await harness.server.stop()

    assert result is False
    assert getattr(harness.server, "_v1_draining_key", None) is None, (
        "a key from an earlier drain survives to be misreported later")
    assert "('earlier', 1, 'ghost')" in log.text, (
        f"the surviving in-flight key was not reported: {log.text!r}")
    hold.release()
    harness.manager.discharge_terminal_obligation(hold)


def test_a_disarming_fence_removes_only_its_own_overdue_record(monkeypatch):
    """Containment by equality can evict a different fence's record.

    ``_overdue_fences`` held plain dicts and ``disarm`` used ``in``/``remove``,
    which compare by value. Two fences with the same label and budget that went
    overdue in the same instant produce equal dicts, so one returning would
    clear the other's report and leave its own in place -- a hang reported
    against the wrong request, and a returned fence reported as hung.
    """
    import djinn.server.completion_safe_launch as csl

    watchdog = csl._FenceWatchdog()
    monkeypatch.setattr(csl, "_overdue_fences", [])

    fields = {"label": "twin", "started_monotonic": 1.0, "budget_seconds": 0.5}
    mine = dict(fields)
    # A peer that has already returned but whose record has not yet been
    # removed -- the window `disarm` itself runs in. Marked up front so the two
    # records stay equal even after `disarm` marks its own, which is what makes
    # equality the wrong test rather than merely a fragile one.
    theirs = dict(fields, returned=True)
    csl._overdue_fences.extend([theirs, mine])

    seq = watchdog.arm(mine, time.monotonic() + 3600)
    assert watchdog.disarm(seq, mine) is True
    assert mine == theirs and mine is not theirs, "the premise: equal, not identical"

    remaining = list(csl._overdue_fences)
    assert len(remaining) == 1 and remaining[0] is theirs, (
        "disarm removed a record belonging to another fence")


def test_fence_returning_during_the_overdue_append_is_not_left_stale(monkeypatch):
    """A fence that returns while it is being recorded overdue must not stick.

    The firing path pops the heap and ``_live`` and then appends to
    ``_overdue_fences``. When the append sat under a different lock from the one
    ``disarm`` takes, a fence returning in that window found nothing to remove,
    and the append that followed left an entry no one would ever clear. The
    fix put both mutations under the watchdog's own lock and marked the record
    ``returned`` before the containment test. This forces exactly that
    interleaving: the append is held open while a second thread disarms.
    """
    import threading
    import djinn.server.completion_safe_launch as csl

    watchdog = csl._FenceWatchdog()
    monkeypatch.setattr(csl._FenceWatchdog, "_fire", staticmethod(lambda record: None))

    in_append = threading.Event()
    finish_append = threading.Event()

    class BlockingList(list):
        def append(self, item):
            in_append.set()
            finish_append.wait(5)
            super().append(item)

    monkeypatch.setattr(csl, "_overdue_fences", BlockingList())

    record = {"label": "victim", "started_monotonic": time.monotonic(),
              "budget_seconds": 0.01}
    seq = watchdog.arm(record, time.monotonic() - 1.0)  # already over budget
    assert in_append.wait(5), "the watchdog never reached the overdue append"

    outcome = {}
    disarmer = threading.Thread(
        target=lambda: outcome.__setitem__("returned", watchdog.disarm(seq, record)),
        daemon=True)
    disarmer.start()
    disarmer.join(0.3)
    assert disarmer.is_alive(), (
        "disarm did not serialize against the overdue append; a fence that "
        "returns in this window leaves a permanent stale entry")

    finish_append.set()
    disarmer.join(5)
    assert not disarmer.is_alive(), "disarm never completed"
    assert outcome["returned"] is True, (
        "the returning fence did not find its own overdue record")
    assert list(csl._overdue_fences) == [], (
        f"a fence that returned is still reported overdue: {list(csl._overdue_fences)}")


def test_overdue_fence_list_is_mutated_only_under_the_watchdog_lock():
    """Syntactic pin for the fix above.

    The behavioural control needs a forced interleaving; this one simply
    refuses the shape that made the interleaving lossy, so moving either
    mutation back out of ``self._cv`` fails here rather than in production.
    """
    import ast
    import inspect
    import textwrap
    import djinn.server.completion_safe_launch as csl

    tree = ast.parse(textwrap.dedent(inspect.getsource(csl._FenceWatchdog)))

    def guarded_by_cv(node):
        return (isinstance(node, ast.With)
                and any(isinstance(item.context_expr, ast.Attribute)
                        and item.context_expr.attr == "_cv"
                        and isinstance(item.context_expr.value, ast.Name)
                        and item.context_expr.value.id == "self"
                        for item in node.items))

    protected = set()
    for node in ast.walk(tree):
        if guarded_by_cv(node):
            for inner in ast.walk(node):
                protected.add(id(inner))

    mutations = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"append", "remove"}
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "_overdue_fences"):
            mutations.append(node)

    assert mutations, "the overdue-list mutations moved; this pin is now vacuous"
    unguarded = [ast.unparse(node) for node in mutations if id(node) not in protected]
    assert not unguarded, (
        f"_overdue_fences mutated outside `with self._cv`: {unguarded}")


def test_watchdog_budget_rejects_non_finite_and_absurd_values(monkeypatch):
    """inf killed the watchdog thread (OverflowError in wait); nan fired always."""
    import math
    import djinn.server.completion_safe_launch as csl

    for raw in ("inf", "nan", "1e400", "1e12", "-5", "0", "junk"):
        monkeypatch.setenv("DJINN_GPU_FENCE_WATCHDOG_SECONDS", raw)
        value = csl.gpu_fence_watchdog_seconds()
        assert math.isfinite(value) and 0 < value <= 86400, (raw, value)


def test_watchdog_thread_survives_a_bad_deadline(monkeypatch):
    """A firing failure must never retire the shared watchdog thread."""
    import djinn.server.completion_safe_launch as csl

    monkeypatch.setenv("DJINN_GPU_FENCE_WATCHDOG_SECONDS", "0.05")
    wd = csl._fence_watchdog_thread
    # Arm one fence directly with an absurd deadline, as a bad value once could.
    seq = wd.arm({"label": "poison", "started_monotonic": time.monotonic(),
                  "budget_seconds": 1e12}, time.monotonic() + 1e12)
    time.sleep(0.05)
    wd.disarm(seq)
    # A normal fence must still be reported overdue afterwards.
    with csl._fence_watchdog("after-poison"):
        deadline = time.monotonic() + 2
        while not csl.overdue_gpu_fences() and time.monotonic() < deadline:
            time.sleep(0.005)
        assert any(r["label"] == "after-poison" for r in csl.overdue_gpu_fences()), (
            "watchdog thread is dead")
    assert csl.overdue_gpu_fences() == []


def test_restore_join_is_awaited_in_suppress_mode():
    """Pins the call site: the restore join must keep the lookup's error."""
    import ast
    import inspect
    import textwrap

    source = textwrap.dedent(inspect.getsource(server_module.DjinnServer._execute_model_impl))
    tree = ast.parse(source)
    found = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "_await_uninterruptibly"):
            continue
        text = ast.unparse(node)
        if "restore_task" not in text:
            continue
        suppress = any(k.arg == "reraise_deferred"
                       and isinstance(k.value, ast.Constant) and k.value.value is False
                       for k in node.keywords)
        found.append(suppress)
    assert found == [True], f"restore join wraps: {found}"


# --- R27: independent review of 228b9fc ---------------------------------------
@pytest.mark.asyncio
async def test_cancelling_close_does_not_strand_the_session(harness):
    """Close ownership must begin with the transition, not after the drain.

    `_close_v1_session` calls `begin_close` -- which moves the lease into
    CLOSE_DRAINING -- then cancels the request owners and AWAITS them, and only
    afterwards creates the independently owned cleanup task. A cancellation
    landing in that await leaves the session draining with its arena allocated
    and nobody responsible for finishing: the owners are gone, no close task
    exists, and the lease monitor deliberately skips CLOSE_DRAINING candidates,
    so nothing ever reclaims it.

    Reported by an independent review of 228b9fc and reproduced here.
    """
    entered, release = asyncio.Event(), asyncio.Event()
    owner_parked = asyncio.Event()

    async def body(request):
        request["_v1_hold"].grant_started()
        harness.vmu.touch("s", who="model_entry")
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            owner_parked.set()
            # Slow to die, so the closer is still inside its owner gather when
            # the cancellation arrives.
            await asyncio.sleep(0.3)
            raise
        return {"status": "success", "result": "ok"}

    harness.server._execute_model_impl = body
    await harness.start_cleanup_loop()
    try:
        queued = await harness.server._handle_execute_model(
            {"session_id": "s", "epoch": 1, "fingerprint": "fp", "inputs": {},
             "_async_mode": True, "execution_id": "e1"})
        assert queued["status"] == "queued"
        await asyncio.wait_for(entered.wait(), 2)

        lease = harness.manager.sessions["s"]
        closer = asyncio.create_task(
            harness.server._close_v1_session("s", 1, expected_lease=lease))
        await asyncio.wait_for(owner_parked.wait(), 2)   # inside the owner gather
        closer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closer

        # Whoever owns the close must still finish it.
        for _ in range(400):
            if "s" not in harness.vmu.live_generations():
                break
            await asyncio.sleep(0.01)
    finally:
        release.set()
        await harness.stop_cleanup_loop()

    assert "s" not in harness.vmu.live_generations(), (
        "the arena is still allocated after a cancelled CLOSE; the session is "
        f"stranded in {harness.manager.sessions['s'].state} and the monitor "
        "excludes that state, so nothing will ever reclaim it")


def test_a_retained_output_needing_no_copy_is_still_charged():
    """Accounting must cover the payload, not only detachment's copies.

    `_reserve_v1_output_charge` sized the copy plan and returned early when the
    plan copied nothing. An ordinary forward's largest tensor is its logits,
    which the caching allocator already owns and which no arena release can
    invalidate -- so it needs no copy, was charged nothing, and was then held
    for the whole retention window. Avoiding the copy is right; excluding the
    payload from the budget is not.
    """
    import torch

    class _Vmu:
        """A VMU whose arena covers nothing, so nothing needs copying."""
        def get_session_data_span(self):
            return None

    plan = server_module._plan_v1_detach({"logits": torch.zeros(4096)}, None)
    plan.conservative = False          # allocator-owned: detachment copies nothing
    plan.views.clear()
    plan.cuda_bytes = plan.host_bytes = 0

    value = {"logits": torch.zeros(4096, dtype=torch.float32)}      # 16 KiB
    cuda, host = server_module._v1_retained_footprint(value, plan)
    assert plan.cuda_bytes == 0 and plan.host_bytes == 0, "premise: nothing to copy"
    assert host == 4096 * 4, (
        f"a retained 16 KiB payload was accounted as {host} bytes; an output "
        "that needs no copy still occupies memory while it is retained")


def test_two_views_of_one_allocation_are_charged_once():
    """Unique storage only -- charging each view would refuse owners that fit."""
    import torch

    plan = server_module._plan_v1_detach({}, None)
    plan.conservative = False
    plan.views.clear()

    base = torch.zeros(4096, dtype=torch.float32)
    value = {"a": base[:100], "b": base[100:200], "whole": base}
    _, host = server_module._v1_retained_footprint(value, plan)
    assert host == base.untyped_storage().nbytes(), (
        f"three views of one 16 KiB allocation were charged {host} bytes")


@pytest.mark.asyncio
async def test_the_deadline_check_reaches_a_normal_generation_request(harness, monkeypatch):
    """Through the real path, not by injecting the hook into the inputs.

    `install_v1_revocation` wrote into `request['inputs']['_generation_params']`
    and ran BEFORE `_execute_model_impl` builds that dict from top-level hints
    -- which is the shape every real generation client sends. So the per-token
    check was absent from exactly the requests it exists for, and ordinary
    generation could run past its deadline to completion. Every control for it
    injected the hook directly and so could not see the gap.
    """
    import contextlib
    from types import SimpleNamespace

    import djinn.server.model_cache_v23 as model_cache_module
    import djinn.server.hybrid_executor as executor_module

    seen = {}

    class _Cache:
        def get_model(self, fingerprint):
            return object()

        @contextlib.contextmanager
        def placement_lease(self, fingerprint, expected_model=None):
            yield

    class _Executor:
        async def execute_with_lazy_outputs(self, *, model, inputs, session_id,
                                            return_lazy, execution_phase):
            params = inputs.get('_generation_params') or {}
            seen['revocation'] = params.get('_revocation_check')
            return ({"generated_ids": None},
                    SimpleNamespace(memory_peak_mb=0.0, duration_ms=0.0))

    for module in (model_cache_module, server_module):
        monkeypatch.setattr(module, "get_model_cache_v23", lambda: _Cache(), raising=False)
    for module in (executor_module, server_module):
        monkeypatch.setattr(module, "get_hybrid_executor", lambda: _Executor(), raising=False)
    monkeypatch.setattr(server_module, "get_vmu",
                        lambda: SimpleNamespace(get_stats=lambda: {}), raising=False)
    harness.server.capabilities = None

    # A normal generation request through the real V1 entry point, so a hold
    # exists: top-level hints, no pre-built _generation_params dict.
    await harness.server._handle_execute_model({
        "session_id": "s", "_session_id": "s", "epoch": 1, "fingerprint": "fp",
        "inputs": {}, "execution_id": "e1",
        "use_generate": True, "max_new_tokens": 8,
    })

    assert callable(seen.get('revocation')), (
        "the generation loop was handed no revocation check, so a deadline "
        "cannot stop this request between tokens -- it can only be noticed "
        "after the work is already done")
