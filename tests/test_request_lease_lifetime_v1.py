"""CPU controls for the opt-in exact request/session lifetime profile."""

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

import djinn.server.server as server_module
import djinn.server.session_manager as lease_module
from djinn.server.qos import BasicQosScheduler, QoSClass


@pytest.fixture
def manager(monkeypatch):
    monkeypatch.setattr(lease_module, "get_memory_metrics", lambda: None)
    value = lease_module.SessionManager(
        vmu=None, heartbeat_timeout_secs=10, monitor_interval_secs=60)
    yield value
    value.close()


def expire(lease):
    lease.last_heartbeat_monotonic = time.monotonic() - lease.timeout_secs - 1


def test_started_hold_survives_soft_expiry_until_release(manager):
    delivered = threading.Event()
    ticket_box = []

    def cleanup(ticket):
        ticket_box.append(ticket)
        delivered.set()
        ticket.acknowledge()

    manager.register_acknowledged_cleanup_callback(cleanup)
    hold = manager.admit_request("s", 1, "r", time.monotonic() + 10)
    hold.grant_started()
    expire(hold.lease)
    killer = threading.Thread(
        target=manager.kill_session,
        kwargs={"session_id": "s", "only_if_expired": True})
    killer.start()
    try:
        deadline = time.monotonic() + 2
        while hold.lease.state == lease_module.SessionState.ACTIVE and time.monotonic() < deadline:
            time.sleep(.005)
        assert hold.lease.state == lease_module.SessionState.EXPIRY_DRAINING
        assert not delivered.is_set()
        hold.check()  # heartbeat staleness is not hard revocation after STARTED
    finally:
        hold.release()
        killer.join(2)
    assert not killer.is_alive()
    assert delivered.is_set() and ticket_box[0].completed.is_set()
    assert hold.lease.state == lease_module.SessionState.CLEANED


def test_expiry_wins_pending_to_started_race(manager):
    hold = manager.admit_request("s", 2, "r", time.monotonic() + 10)
    expire(hold.lease)
    # No acknowledged callback is required for this manager-only control.
    killer = threading.Thread(
        target=manager.kill_session,
        kwargs={"session_id": "s", "only_if_expired": True})
    killer.start()
    deadline = time.monotonic() + 2
    while hold.lease.state == lease_module.SessionState.ACTIVE and time.monotonic() < deadline:
        time.sleep(.005)
    with pytest.raises(lease_module.SessionLeaseInvalid, match="expired_before_start"):
        hold.grant_started()
    hold.release()
    killer.join(2)
    assert hold.lease.state == lease_module.SessionState.CLEANED


def test_total_deadline_refuses_start_and_failed_cleanup_is_not_clean(manager):
    expired = manager.admit_request("deadline", 1, "r", time.monotonic() - .001)
    with pytest.raises(lease_module.SessionLeaseInvalid, match="deadline_exceeded"):
        expired.grant_started()
    expired.release()

    def fail(ticket):
        ticket.acknowledge(RuntimeError("injected phase-1 failure"))

    manager.register_acknowledged_cleanup_callback(fail)
    with pytest.raises(RuntimeError, match="cleanup failed"):
        manager.kill_session("deadline", expected_epoch=1)
    lease = manager.sessions["deadline"]
    assert lease.state == lease_module.SessionState.FAILED
    assert manager.close_coordinator_for(lease).phase1_error is not None


def test_server_preclose_state_is_still_first_cleanup_and_releases_refs(manager):
    hold = manager.admit_request("close-refs", 1, "r", time.monotonic() + 10)
    assert manager.register_ref("close-refs", "tensor-A")
    hold.grant_started()
    hold.release()
    lease = hold.lease

    # DjinnServer revokes owners before entering SessionManager.kill_session.
    lease.state = lease_module.SessionState.CLOSE_DRAINING
    assert manager.kill_session(
        "close-refs", expected_epoch=1,
        skip_acknowledged_callbacks=True) == 1

    assert lease.state == lease_module.SessionState.CLEANED
    assert lease.refs == set() and lease.reference_count == {}
    assert manager.stats["sessions_killed"] == 1
    assert manager.stats["cleanup_retries"] == 0


def test_each_acknowledged_cleanup_callback_must_complete(manager):
    hold = manager.admit_request("callbacks", 1, "r", time.monotonic() + 10)
    hold.grant_started()
    hold.release()
    second_done = threading.Event()

    def first(ticket):
        ticket.acknowledge()

    def second(ticket):
        def finish():
            time.sleep(.05)
            second_done.set()
            ticket.acknowledge()
        threading.Thread(target=finish, daemon=True).start()

    manager.register_acknowledged_cleanup_callback(first)
    manager.register_acknowledged_cleanup_callback(second)
    manager.kill_session("callbacks", expected_epoch=1, timeout_secs=1)
    assert second_done.is_set()
    assert manager.sessions["callbacks"].state == lease_module.SessionState.CLEANED


def test_cleanup_timeout_retains_owners_and_reports_failure(manager):
    hold = manager.admit_request("stuck", 1, "r", time.monotonic() + 10)
    assert manager.register_ref("stuck", "tensor-A")
    hold.grant_started()

    with pytest.raises(TimeoutError, match="resource drain timed out"):
        manager.kill_session("stuck", expected_epoch=1, timeout_secs=.02)

    lease = manager.sessions["stuck"]
    assert lease.state == lease_module.SessionState.FAILED
    assert lease.refs == {"tensor-A"}
    assert lease.resource_borrows == 1
    hold.release()


def test_failed_cleanup_callback_does_not_fall_through_to_arena_free(manager):
    hold = manager.admit_request("callback-fail", 1, "r", time.monotonic() + 10)
    hold.grant_started()
    hold.release()
    frees = []
    manager.vmu = SimpleNamespace(
        free_session_data=lambda *args, **kwargs: frees.append((args, kwargs)))

    def fail(ticket):
        ticket.acknowledge(RuntimeError("injected callback failure"))

    manager.register_acknowledged_cleanup_callback(fail)
    with pytest.raises(RuntimeError, match="cleanup failed"):
        manager.kill_session("callback-fail", expected_epoch=1)
    assert frees == []
    assert manager.sessions["callback-fail"].state == lease_module.SessionState.FAILED

    # Let the fixture close without retaining the injected failure behavior.
    manager.unregister_acknowledged_cleanup_callback(fail)
    manager.vmu = None


def test_reopening_epoch_reclaims_old_exact_close_coordinator(manager):
    manager.register_acknowledged_cleanup_callback(lambda ticket: ticket.acknowledge())
    hold = manager.admit_request("reuse", 1, "r1", time.monotonic() + 10)
    hold.grant_started()
    hold.release()
    old_lease = hold.lease
    manager.kill_session("reuse", expected_epoch=1)
    assert manager.close_coordinator_for(old_lease) is not None

    replacement = manager.admit_request("reuse", 2, "r2", time.monotonic() + 10)
    assert manager.close_coordinator_for(old_lease) is None
    replacement.release()


def test_cleaned_identifier_requires_strictly_newer_epoch(manager):
    hold = manager.admit_request("s", 4, "r", time.monotonic() + 10)
    hold.grant_started()
    hold.release()
    manager.kill_session("s", expected_epoch=4)
    with pytest.raises(Exception, match="must exceed cleaned high-water"):
        manager.admit_request("s", 4, "again", time.monotonic() + 10)
    replacement = manager.admit_request("s", 5, "new", time.monotonic() + 10)
    assert replacement.lease.epoch == 5
    replacement.release()


def test_protected_vmu_arena_refuses_identifier_only_free(monkeypatch):
    from djinn.backend.runtime.unified_vmu import UnifiedVMU

    class Segment:
        def __init__(self):
            self.calls = []
        def free_session(self, sid, stream=None):
            self.calls.append(sid)
            return True

    vmu = UnifiedVMU.__new__(UnifiedVMU)
    vmu.data_segment = Segment()
    authority = object()
    vmu.protect_session_data("s", authority)
    with pytest.raises(RuntimeError, match="ARENA_PROTECTED"):
        vmu.free_session_data("s")
    assert vmu.free_session_data("s", authority=authority)
    assert vmu.data_segment.calls == ["s"]


@pytest.fixture
def server(monkeypatch, manager):
    monkeypatch.setenv("DJINN_REQUEST_LIFETIME_V1", "1")
    monkeypatch.setattr(server_module, "get_session_manager", lambda: manager)
    value = server_module.DjinnServer.__new__(server_module.DjinnServer)
    value._task_lock = asyncio.Lock()
    value._pending_tasks = {}
    value._task_results = {}
    value._execution_tombstones = {}
    value._v1_requests = {}
    value.execution_result_retention_seconds = .01
    value.test_manager = manager
    return value


@pytest.mark.asyncio
async def test_v1_blocking_normalizes_explicit_session_and_uses_hold(server):
    seen = []

    async def run(request):
        hold = request["_v1_hold"]
        hold.grant_started()
        seen.append((request["session_id"], request["_session_id"], hold.epoch))
        return {"status": "success", "result": "ok"}

    server._run_with_qos = run
    result = await server._handle_execute_model({"session_id": "s", "epoch": 3})
    assert result["status"] == "success"
    assert seen == [("s", "s", 3)]
    assert server.test_manager.sessions["s"].resource_borrows == 0


@pytest.mark.asyncio
async def test_v1_conflicting_identity_refuses_before_admission(server, manager):
    result = await server._handle_execute_model(
        {"session_id": "a", "_session_id": "b", "epoch": 0})
    assert result["code"] == "SESSION_ID_CONFLICT"
    assert manager.sessions == {}


@pytest.mark.asyncio
async def test_v1_background_protocols_refuse_before_epoch_mutation(server, manager):
    from djinn.server.transport.protocol import MessageType

    hold = manager.admit_request("protected", 3, "r", time.monotonic() + 10)
    hold.grant_started()
    before = hold.lease.epoch
    request = {"session_id": "protected", "epoch": 99,
               "session_epoch": 99, "state_id": "state"}

    results = [
        await server._handle_export_state(dict(request)),
        await server._handle_import_state(dict(request)),
        await server._handle_persistent_state(MessageType.WRITE_STATE, dict(request)),
        await server._handle_tensor_process_adopt(dict(request)),
        await server._handle_tensor_process_execute(dict(request)),
        await server._handle_execute_with_breakpoint(dict(request)),
    ]
    assert {result["code"] for result in results} == {"REQUEST_LIFETIME_UNSUPPORTED"}
    assert hold.lease.epoch == before
    hold.release()


@pytest.mark.asyncio
async def test_v1_server_shutdown_returns_incomplete_at_its_bound(
        server, manager, monkeypatch):
    monkeypatch.setenv("DJINN_REQUEST_SHUTDOWN_TIMEOUT_SECONDS", ".02")
    hold = manager.admit_request("shutdown", 1, "r", time.monotonic() + 10)
    hold.grant_started()
    server.node_id = "test-worker"

    async def stuck_close(*args, **kwargs):
        await asyncio.Event().wait()

    server._close_v1_session = stuck_close
    wakeup = asyncio.get_running_loop().call_later(10, server._kick_idle_park)
    server._idle_park_wakeup = wakeup
    started = time.monotonic()
    assert await server.stop() is False
    assert time.monotonic() - started < .5
    assert wakeup.cancelled()
    assert hold.lease.resource_borrows == 1
    hold.release()


@pytest.mark.asyncio
async def test_new_epoch_reclaims_only_obsolete_compact_tombstones(server, manager):
    first = manager.admit_request("reuse", 1, "old", time.monotonic() + 10)
    first.grant_started()
    first.release()
    manager.kill_session("reuse", expected_epoch=1)
    server._execution_tombstones[("reuse", 1, "old")] = time.monotonic()
    server._execution_tombstones[("other", 1, "keep")] = time.monotonic()

    async def run(request):
        request["_v1_hold"].grant_started()
        return {"status": "success", "result": "ok"}

    server._run_with_qos = run
    result = await server._handle_execute_model({"session_id": "reuse", "epoch": 2})
    assert result["status"] == "success"
    assert ("reuse", 1, "old") not in server._execution_tombstones
    assert ("other", 1, "keep") in server._execution_tombstones


@pytest.mark.asyncio
async def test_reclaimable_old_epoch_marker_does_not_exhaust_replay_capacity(
        server, manager, monkeypatch):
    monkeypatch.setenv("DJINN_EXECUTION_REPLAY_MAX_ENTRIES", "1")
    first = manager.admit_request("reuse", 1, "old", time.monotonic() + 10)
    first.grant_started()
    first.release()
    manager.kill_session("reuse", expected_epoch=1)
    server._execution_tombstones[("reuse", 1, "old")] = time.monotonic()

    async def run(request):
        request["_v1_hold"].grant_started()
        return {"status": "success", "result": "ok"}

    server._run_with_qos = run
    queued = await server._handle_execute_model({
        "session_id": "reuse", "epoch": 2, "_async_mode": True,
        "execution_id": "new",
    })
    assert queued["status"] == "queued"
    # Owner entry is acknowledged before QUEUED; an immediate body may already
    # have published its result by the time the submitting handler resumes.
    pending = server._pending_tasks.get(("reuse", 2, "new"))
    if pending is not None:
        await pending
    result = await server._handle_query_result(
        {"session_id": "reuse", "epoch": 2, "execution_id": "new"})
    assert result["status"] == "success" and result["result"] == "ok"
    assert ("reuse", 1, "old") not in server._execution_tombstones


@pytest.mark.asyncio
async def test_async_identity_includes_epoch_and_query_does_not_revive(server, manager):
    gate = asyncio.Event()
    calls = []

    async def run(request):
        request["_v1_hold"].grant_started()
        calls.append(request["epoch"])
        await gate.wait()
        return {"status": "success", "result": request["epoch"]}

    server._run_with_qos = run
    request = {"session_id": "s", "epoch": 7, "_async_mode": True,
               "execution_id": "x"}
    assert (await server._handle_execute_model(dict(request)))["status"] == "queued"
    assert (await server._handle_execute_model(dict(request)))["status"] == "queued"
    gate.set()
    task = next(iter(server._pending_tasks.values()))
    await task
    manager.kill_session("s", expected_epoch=7)
    before = manager.sessions["s"]
    result = await server._handle_query_result(
        {"session_id": "s", "epoch": 7, "execution_id": "x"})
    assert result["result"] == 7 and calls == [7]
    assert manager.sessions["s"] is before


@pytest.mark.asyncio
async def test_v1_scheduler_grants_started_at_callback_entry(server, monkeypatch):
    import torch
    events = []
    original = torch.tensor([1.0])
    server.qos_scheduler = BasicQosScheduler(1)
    server._default_qos_class = QoSClass.INTERACTIVE
    server._classify_qos = lambda request: QoSClass.INTERACTIVE
    server._estimate_vram_usage = lambda fingerprint, inputs: .01
    server.tenant_resource_policy = SimpleNamespace(
        admit_and_reserve=lambda *a, **k: asyncio.sleep(0, result=(True, "ok")),
        release_resources=lambda *a, **k: asyncio.sleep(0),
        get_current_usage=lambda *a, **k: asyncio.sleep(0, result={"vram_used_gb": 0}),
    )

    async def body(request):
        events.append(request["_v1_hold"].state)
        return {"status": "success", "result": original}

    server._execute_model_impl = body
    result = await server._handle_execute_model(
        {"session_id": "sched", "epoch": 1, "fingerprint": "fp", "inputs": {}})
    assert result["status"] == "success"
    assert result["result"].data_ptr() != original.data_ptr()
    assert events == ["started"]
    assert server.qos_scheduler._inflight_total == 0


def test_binary_request_preserves_total_lifetime_budget():
    import torch
    from djinn.core.model_execution_serializer import ModelExecutionSerializer

    payload = ModelExecutionSerializer.serialize_execute_request(
        "fp", {"x": torch.ones(1)},
        extra_metadata={"session_id": "s", "epoch": 1,
                        "request_timeout_ms": 12345})
    *_, extras = ModelExecutionSerializer.deserialize_execute_request(payload)
    assert extras["request_timeout_ms"] == 12345


@pytest.mark.asyncio
async def test_soft_expiry_callback_waits_for_actual_started_request(server, manager):
    entered = asyncio.Event()
    release = asyncio.Event()
    cleanup = []
    server._lease_cleanup_queue = __import__("queue").SimpleQueue()
    server._lease_cleanup_callback = server._lease_cleanup_queue.put
    manager.register_acknowledged_cleanup_callback(server._lease_cleanup_callback)

    async def run(request):
        request["_v1_hold"].grant_started()
        entered.set()
        await release.wait()
        return {"status": "success", "result": "safe"}

    async def cleanup_body(sid, **kwargs):
        assert kwargs["cleanup_ticket"]
        cleanup.append(sid)
        return {"pending_executions_cancelled": 0}

    server._run_with_qos = run
    server._close_session_resources_impl = cleanup_body
    server._lease_cleanup_task = asyncio.create_task(server._lease_cleanup_loop())
    request_task = asyncio.create_task(
        server._handle_execute_model({"session_id": "s", "epoch": 1}))
    await entered.wait()
    lease = manager.sessions["s"]
    expire(lease)
    killer = threading.Thread(target=manager.kill_session,
        kwargs={"session_id": "s", "only_if_expired": True})
    killer.start()
    try:
        deadline = time.monotonic() + 2
        while lease.state == lease_module.SessionState.ACTIVE and time.monotonic() < deadline:
            await asyncio.sleep(.005)
        assert lease.state == lease_module.SessionState.EXPIRY_DRAINING
        assert cleanup == []
        release.set()
        assert (await request_task)["result"] == "safe"
        while killer.is_alive() and time.monotonic() < deadline:
            await asyncio.sleep(.005)
        assert cleanup == ["s"] and lease.state == lease_module.SessionState.CLEANED
    finally:
        release.set()
        killer.join(2)
        server._lease_cleanup_task.cancel()
        await asyncio.gather(server._lease_cleanup_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_self_finalize_joins_predating_expiry_without_cycle(server, manager):
    entered = asyncio.Event()
    release = asyncio.Event()
    server._lease_cleanup_queue = __import__("queue").SimpleQueue()
    server._lease_cleanup_callback = server._lease_cleanup_queue.put
    manager.register_acknowledged_cleanup_callback(server._lease_cleanup_callback)

    async def run(request):
        request["_v1_hold"].grant_started()
        entered.set()
        await release.wait()
        return {"status": "success", "result": "candidate"}

    async def cleanup_body(sid, **kwargs):
        assert kwargs["cleanup_ticket"]
        return {"pending_executions_cancelled": 0}

    server._run_with_qos = run
    server._close_session_resources_impl = cleanup_body
    server._lease_cleanup_task = asyncio.create_task(server._lease_cleanup_loop())
    owner = asyncio.create_task(server._handle_execute_model(
        {"session_id": "s", "epoch": 1, "_session_finalize": True}))
    await entered.wait()
    lease = manager.sessions["s"]
    expire(lease)
    killer = threading.Thread(target=manager.kill_session,
        kwargs={"session_id": "s", "only_if_expired": True})
    killer.start()
    try:
        deadline = time.monotonic() + 2
        while lease.state == lease_module.SessionState.ACTIVE and time.monotonic() < deadline:
            await asyncio.sleep(.005)
        release.set()
        result = await asyncio.wait_for(owner, 2)
        assert result["result"] == "candidate"
        killer.join(2)
        assert not killer.is_alive() and lease.state == lease_module.SessionState.CLEANED
    finally:
        release.set()
        killer.join(2)
        server._lease_cleanup_task.cancel()
        await asyncio.gather(server._lease_cleanup_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_hard_close_cancels_started_owner_and_records_async_tombstone(server, manager):
    entered = asyncio.Event()

    async def run(request):
        request["_v1_hold"].grant_started()
        entered.set()
        await asyncio.Event().wait()

    async def cleanup_body(sid, *, expected_epoch=None, graceful=False, **kwargs):
        await asyncio.to_thread(manager.kill_session, sid,
            expected_epoch=expected_epoch, skip_acknowledged_callbacks=True,
            graceful=graceful)
        return {"pending_executions_cancelled": 0}

    server._run_with_qos = run
    server._close_session_resources_impl = cleanup_body
    request = {"session_id": "s", "epoch": 1, "_async_mode": True,
               "execution_id": "cancel-me"}
    await server._handle_execute_model(request)
    await entered.wait()
    close = await server._handle_close_session({"session_id": "s", "epoch": 1})
    assert close["status"] == "success"
    outcome = await server._handle_query_result(
        {"session_id": "s", "epoch": 1, "execution_id": "cancel-me"})
    assert outcome["code"] == "REQUEST_CANCELLED"
    assert manager.sessions["s"].state == lease_module.SessionState.CLEANED
