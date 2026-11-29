"""Actual server EXECUTE/close seams composed with CPU launch barriers."""
import asyncio
import threading

import pytest

import djinn.server.completion_safe_launch as launch_module
import djinn.server.gpu_serialization as serialization
from djinn.server.server import DjinnServer
from tests.test_completion_safe_launch import isolated_worker, wait_thread_event


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("DJINN_OFFLOOP_MODEL_LAUNCH", "1")
    import djinn.server.model_turnover as turnover
    monkeypatch.setattr(turnover, "execution_refusal", lambda request: None)
    server = DjinnServer.__new__(DjinnServer)
    server._accept_request_epoch = lambda request, session_id: None
    return server


def request(session_id="owner"):
    return {"_session_id": session_id, "fingerprint": "cpu-control"}


@pytest.mark.asyncio
async def test_actual_close_repeated_cancel_drains_launch_then_cleanup(server):
    entered, release = threading.Event(), threading.Event()
    cleaned, finish_cleanup = asyncio.Event(), asyncio.Event()
    observations = []

    def launch():
        entered.set()
        assert release.wait(2)

    async def execute(_request):
        async with serialization.gpu_execution_guard():
            await launch_module.run_completion_safe(launch, lambda: observations.append("joined"))
        observations.append("published")

    async def cleanup(session_id, *, closing_task=None):
        assert observations == ["joined"]
        assert execution.done() and not serialization.get_gpu_execution_lock().locked()
        assert closing_task is close_task
        cleaned.set()
        await finish_cleanup.wait()
        observations.append("cleaned")
        return {"pending_executions_cancelled": 0}

    server._run_with_qos = execute
    server._close_session_resources_impl = cleanup
    execution = asyncio.create_task(server._handle_execute_model(request()))
    await wait_thread_event(entered)
    close_task = asyncio.create_task(server._close_session_resources("owner"))
    await asyncio.sleep(0.005)
    for _ in range(3):
        close_task.cancel()
        await asyncio.sleep(0)
        assert not close_task.done() and not cleaned.is_set()
        assert server._offloop_request_owners["owner"] is execution
    with pytest.raises(RuntimeError, match="OFFLOOP_SESSION_BUSY"):
        await server._handle_execute_model(request())
    fence = await server._handle_fence({"session_id": "owner", "epoch": 10})
    assert fence["code"] == "OFFLOOP_SESSION_BUSY"
    phase = await server._handle_signal_phase({"session_id": "owner", "phase": "IDLE"})
    assert phase["code"] == "OFFLOOP_SESSION_BUSY"
    release.set()
    await cleaned.wait()
    close_task.cancel()
    await asyncio.sleep(0)
    assert not close_task.done()
    assert launch_module.offloop_session_busy(server, "owner")
    finish_cleanup.set()
    with pytest.raises(asyncio.CancelledError):
        await close_task
    with pytest.raises(asyncio.CancelledError):
        await execution
    assert observations == ["joined", "cleaned"]
    assert not server._offloop_request_owners and not server._offloop_closing_sessions


@pytest.mark.asyncio
async def test_close_owns_postlaunch_state_publication_interval(server):
    at_publication = asyncio.Event()
    observations = []

    async def execute(_request):
        async with serialization.gpu_execution_guard():
            await launch_module.run_completion_safe(lambda: None, lambda: None)
        at_publication.set()
        await asyncio.Event().wait()
        observations.append("published-after-close")

    async def cleanup(*args, **kwargs):
        observations.append("cleaned")
        return {"pending_executions_cancelled": 0}

    server._run_with_qos = execute
    server._close_session_resources_impl = cleanup
    execution = asyncio.create_task(server._handle_execute_model(request()))
    await at_publication.wait()
    phase = await server._handle_signal_phase({"session_id": "owner", "phase": "IDLE"})
    assert phase["code"] == "OFFLOOP_SESSION_BUSY"
    closed = await server._close_session_resources("owner")
    assert closed["pending_executions_cancelled"] == 1
    assert execution.cancelled() and observations == ["cleaned"]


@pytest.mark.asyncio
async def test_finalizing_execution_can_close_itself(server):
    async def execute(_request):
        async with serialization.gpu_execution_guard():
            await launch_module.run_completion_safe(lambda: None, lambda: None)
        result = await server._close_session_resources("owner")
        assert not asyncio.current_task().cancelling()
        return result

    async def cleanup(*args, **kwargs):
        return {"pending_executions_cancelled": 0}

    server._run_with_qos = execute
    server._close_session_resources_impl = cleanup
    result = await server._handle_execute_model(request())
    assert result == {"pending_executions_cancelled": 0}
    assert not server._offloop_request_owners and not server._offloop_closing_sessions


@pytest.mark.asyncio
async def test_unknown_completion_refuses_close_without_releasing_state(server):
    async def execute(_request):
        async with serialization.gpu_execution_guard():
            await launch_module.run_completion_safe(lambda: None, fail_fence)

    def fail_fence():
        raise RuntimeError("cannot establish completion")

    async def cleanup(*args, **kwargs):
        pytest.fail("unknown work's state released")

    server._run_with_qos = execute
    server._close_session_resources_impl = cleanup
    with pytest.raises(launch_module.GpuCompletionUnknown):
        await server._handle_execute_model(request())
    with pytest.raises(launch_module.GpuCompletionUnknown):
        await server._close_session_resources("owner")
    assert "owner" in server._offloop_request_owners


@pytest.mark.asyncio
async def test_stale_epoch_refuses_real_execute_before_launch(server, monkeypatch):
    from djinn.server.session_manager import SessionManager
    import djinn.server.session_manager as sessions
    import djinn.server.server as server_module
    monkeypatch.setattr(SessionManager, "_try_get_vmu", lambda self: None)
    monkeypatch.setattr(sessions, "get_memory_metrics", lambda: None)
    manager = SessionManager(heartbeat_timeout_secs=60, monitor_interval_secs=60)
    monkeypatch.setattr(server_module, "get_session_manager", lambda: manager)
    server._accept_request_epoch = DjinnServer._accept_request_epoch.__get__(server)

    async def execute(_request):
        pytest.fail("stale request launched")

    server._run_with_qos = execute
    try:
        manager.create_session(session_id="owner")
        manager.accept_epoch("owner", 3)
        result = await server._handle_execute_model(dict(request(), epoch=2))
        assert result["code"] == "STALE_EPOCH"
        assert not server._offloop_request_owners
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_same_owner_refuses_and_other_owner_can_enter(server):
    ready = asyncio.Event()
    release = asyncio.Event()

    async def execute(message):
        if message["_session_id"] == "owner":
            ready.set()
            await release.wait()
        return "completed"

    server._run_with_qos = execute
    task = asyncio.create_task(server._handle_execute_model(request()))
    await ready.wait()
    with pytest.raises(RuntimeError, match="OFFLOOP_SESSION_BUSY"):
        await server._handle_execute_model(request())
    assert await server._handle_execute_model(request("other-owner")) == "completed"
    release.set()
    assert await task == "completed"


@pytest.mark.asyncio
async def test_default_route_keeps_implicit_session_support(server, monkeypatch):
    monkeypatch.setenv("DJINN_OFFLOOP_MODEL_LAUNCH", "0")

    async def execute(message):
        return "legacy"

    server._run_with_qos = execute
    assert await server._handle_execute_model({}) == "legacy"
    monkeypatch.setenv("DJINN_OFFLOOP_MODEL_LAUNCH", "1")
    with pytest.raises(RuntimeError, match="OFFLOOP_SESSION_REQUIRED"):
        await server._handle_execute_model({})


@pytest.mark.asyncio
async def test_duplicate_close_coalesces_and_cancelled_finalizer_cannot_deadlock(server):
    at_execution = asyncio.Event()
    at_cleanup = asyncio.Event()
    release_cleanup = asyncio.Event()
    cleanup_calls = []

    async def execute(_request):
        try:
            at_execution.set()
            await asyncio.Event().wait()
        finally:
            # Mirrors the real _execute_model_impl session_finalize finally.
            await server._close_session_resources("owner")

    async def cleanup(*args, **kwargs):
        cleanup_calls.append(True)
        at_cleanup.set()
        await release_cleanup.wait()
        return {"pending_executions_cancelled": 0}

    server._run_with_qos = execute
    server._close_session_resources_impl = cleanup
    execution = asyncio.create_task(server._handle_execute_model(request()))
    await at_execution.wait()
    first = asyncio.create_task(server._close_session_resources("owner"))
    second = asyncio.create_task(server._close_session_resources("owner"))
    await asyncio.wait_for(at_cleanup.wait(), 2)
    first.cancel()
    await asyncio.sleep(0)
    assert cleanup_calls == [True] and not first.done() and not second.done()
    release_cleanup.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert await second == {"pending_executions_cancelled": 1}
    assert execution.cancelled()
    assert not server._offloop_close_tasks and not server._offloop_request_owners
