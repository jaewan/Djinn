"""Actual QoS/server cancellation boundaries; CPU barriers are not CUDA proof."""
import asyncio
import contextvars
import threading
from types import SimpleNamespace

import pytest

import djinn.server.completion_safe_launch as launches
import djinn.server.gpu_serialization as serialization
import djinn.server.model_turnover as turnover
from djinn.server.qos.basic_scheduler import BasicQosScheduler, QoSClass
from djinn.server.server import DjinnServer
from tests.test_completion_safe_launch import (
    isolated_worker, CpuModel, placement_fixture, wait_thread_event)


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("DJINN_OFFLOOP_MODEL_LAUNCH", "1")
    monkeypatch.setattr(turnover, "execution_refusal", lambda _: None)
    server = DjinnServer.__new__(DjinnServer)
    server._accept_request_epoch = lambda *args: None
    server._estimate_vram_usage = lambda *args: 0.01
    server._classify_qos = lambda _: QoSClass.INTERACTIVE
    server._default_qos_class = QoSClass.INTERACTIVE
    server.qos_scheduler = BasicQosScheduler(1)
    server.charges = []
    server.cleanup_calls = []

    async def admit(tenant, amount, **kwargs):
        server.charges.append(tenant)
        return True, "ok"

    async def release(tenant, amount):
        server.charges.remove(tenant)

    async def usage(tenant):
        return {"vram_used_gb": len(server.charges) * .01}

    async def cleanup(*args, **kwargs):
        server.cleanup_calls.append(True)
        return {"pending_executions_cancelled": 0}

    server.tenant_resource_policy = SimpleNamespace(
        admit_and_reserve=admit, release_resources=release, get_current_usage=usage)
    server._close_session_resources_impl = cleanup
    return server


def request(owner="owner"):
    return {"_session_id": owner, "fingerprint": "fp", "tenant_id": owner}


async def reached(predicate):
    async def poll():
        while not predicate():
            await asyncio.sleep(0)
    await asyncio.wait_for(poll(), 2)


def assert_drained(server):
    assert not server.charges
    assert not server._offloop_request_owners
    assert not getattr(server, "_offloop_execution_children", {})
    assert server.qos_scheduler._inflight_total == 0
    assert not any(server.qos_scheduler._inflight_per_class.values())
    assert not any(server.qos_scheduler._queues.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("external_close", [False, True])
async def test_actual_qos_repeated_cancel_owns_launch_and_registration(server, external_close, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    model = CpuModel(lambda: None)
    cache = placement_fixture(model)
    cache.models = {"fp": model}
    import djinn.server.model_cache_v23 as caches
    monkeypatch.setattr(caches, "get_model_cache_v23", lambda: cache)
    published, registered = [], []

    def launch():
        entered.set()
        assert release.wait(2)

    async def execute(_request):
        async with serialization.gpu_execution_guard():
            with cache.placement_lease("fp", expected_model=model):
                await launches.run_completion_safe(launch, lambda: None)
        published.append(True)

    async def register(_request):
        registered.append(True)
        return {"status": "error", "code": "CPU_CONTROL_NO_MUTATION"}

    server._execute_model_impl = execute
    execution = asyncio.create_task(server._handle_execute_model(request()))
    await wait_thread_event(entered)
    registration = asyncio.create_task(turnover.run_registration(server, {
        "model_id": "cpu-control", "revision": "a" * 40}, register))
    for _ in range(3):
        execution.cancel()
        await asyncio.sleep(0)
    closes = []
    if external_close:
        closes = [asyncio.create_task(server._close_session_resources("owner")) for _ in range(2)]
        for _ in range(3):
            await asyncio.sleep(0)
            closes[0].cancel()
    await asyncio.sleep(.005)
    assert not execution.done() and not any(close.done() for close in closes)
    assert server.charges == ["owner"] and not server.cleanup_calls
    assert server._offloop_request_owners["owner"] is execution
    assert len(server._offloop_execution_children) == 1
    assert cache._placement_borrows == {1: 1}
    assert serialization.get_gpu_execution_lock().locked() and not registered
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await execution
    await registration
    results = await asyncio.gather(*closes, return_exceptions=True)
    if external_close:
        assert isinstance(results[0], asyncio.CancelledError)
        assert results[1]["pending_executions_cancelled"] == 1
        assert server.cleanup_calls == [True]
    assert not cache._placement_borrows and not published and registered == [True]
    assert_drained(server)


@pytest.mark.asyncio
async def test_actual_qos_self_finalize_and_cancelled_finalizer_identity(server):
    async def successful(_request):
        return await server._close_session_resources("owner")

    server._execute_model_impl = successful
    assert await asyncio.wait_for(server._handle_execute_model(request()), 2) == {
        "pending_executions_cancelled": 0}
    assert_drained(server)
    server.cleanup_calls.clear()
    entered = asyncio.Event()

    async def cancelled(_request):
        try:
            entered.set()
            await asyncio.Event().wait()
        finally:
            await server._close_session_resources("owner")

    server._execute_model_impl = cancelled
    execution = asyncio.create_task(server._handle_execute_model(request()))
    await entered.wait()
    closes = [asyncio.create_task(server._close_session_resources("owner")) for _ in range(2)]
    assert await asyncio.wait_for(asyncio.gather(*closes), 2) == [
        {"pending_executions_cancelled": 1}, {"pending_executions_cancelled": 1}]
    assert execution.cancelled() and server.cleanup_calls == [True]
    assert_drained(server)


@pytest.mark.asyncio
async def test_queued_cancel_never_runs_and_releases_only_its_charge(server):
    entered, release = asyncio.Event(), asyncio.Event()
    ran = []

    async def execute(message):
        ran.append(message["_session_id"])
        entered.set()
        await release.wait()
        return "ok"

    server._execute_model_impl = execute
    active = asyncio.create_task(server._handle_execute_model(request("first")))
    await entered.wait()
    queued = asyncio.create_task(server._handle_execute_model(request("second")))
    await reached(lambda: bool(server.qos_scheduler._queues[QoSClass.INTERACTIVE]))
    queued.cancel()
    with pytest.raises(asyncio.CancelledError):
        await queued
    assert ran == ["first"] and server.charges == ["first"]
    assert server.qos_scheduler._inflight_total == 1
    assert not any(server.qos_scheduler._queues.values())
    release.set()
    assert await active == "ok"
    assert_drained(server)


@pytest.mark.asyncio
async def test_dispatched_prestart_cancel_releases_charged_slot(monkeypatch):
    scheduler = BasicQosScheduler(1)
    original = scheduler._execute_work
    dispatched, release = asyncio.Event(), asyncio.Event()
    captured = []

    async def delayed(qos, work):
        captured.append(work)
        dispatched.set()
        await release.wait()
        await original(qos, work)

    async def forbidden():
        pytest.fail("cancelled before start but body ran")

    monkeypatch.setattr(scheduler, "_execute_work", delayed)
    task = asyncio.create_task(scheduler.run(QoSClass.INTERACTIVE, forbidden, completion_safe=True))
    await dispatched.wait()
    task.cancel()
    await reached(lambda: captured[0].cancel_requested)
    assert not task.done() and scheduler._inflight_total == 1
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert scheduler._inflight_total == 0 and captured[0].task.done()


@pytest.mark.asyncio
async def test_response_publication_cannot_bypass_blocked_qos_finalizer(monkeypatch):
    scheduler = BasicQosScheduler(1)
    entered, release = asyncio.Event(), asyncio.Event()
    original = scheduler._start_work
    captured = []

    def capture(qos, work):
        captured.append(work)
        original(qos, work)

    monkeypatch.setattr(scheduler, "_start_work", capture)

    async def body():
        entered.set()
        await release.wait()
        return "published response"

    task = asyncio.create_task(scheduler.run(QoSClass.INTERACTIVE, body, completion_safe=True))
    await entered.wait()
    await scheduler._lock.acquire()
    try:
        release.set()
        await reached(lambda: captured[0].future.done())
        assert captured[0].future.result() == "published response"
        for _ in range(3):
            task.cancel()
            await asyncio.sleep(0)
        assert not task.done() and scheduler._inflight_total == 1
        assert not captured[0].task.done()
    finally:
        scheduler._lock.release()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert scheduler._inflight_total == 0 and captured[0].task.done()


@pytest.mark.asyncio
async def test_queued_work_keeps_submission_context_in_child_and_thread():
    scheduler = BasicQosScheduler(1)
    identity = contextvars.ContextVar("request_identity", default="missing")
    entered, release = asyncio.Event(), asyncio.Event()

    async def first():
        assert identity.get() == "first"
        entered.set()
        await release.wait()

    async def second():
        assert identity.get() == "second"
        async with serialization.gpu_execution_guard():
            return await launches.run_completion_safe(identity.get, lambda: None)

    identity.set("first")
    active = asyncio.create_task(scheduler.run(QoSClass.INTERACTIVE, first, completion_safe=True))
    await entered.wait()
    identity.set("second")
    queued = asyncio.create_task(scheduler.run(QoSClass.INTERACTIVE, second, completion_safe=True))
    await reached(lambda: bool(scheduler._queues[QoSClass.INTERACTIVE]))
    identity.set("outside")
    release.set()
    await active
    assert await queued == "second"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_body", [False, True])
async def test_repeated_cancel_joins_blocked_tenant_cleanup(server, cancel_body):
    entered, release_entered, release_finish = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def execute(_request):
        entered.set()
        if cancel_body:
            await asyncio.Event().wait()
        return "ok"

    async def release(tenant, amount):
        release_entered.set()
        await release_finish.wait()
        server.charges.remove(tenant)

    server._execute_model_impl = execute
    server.tenant_resource_policy.release_resources = release
    execution = asyncio.create_task(server._handle_execute_model(request()))
    await entered.wait()
    if cancel_body:
        execution.cancel()
    await release_entered.wait()
    close = asyncio.create_task(server._close_session_resources("owner"))
    for _ in range(3):
        execution.cancel()
        await asyncio.sleep(0)
    assert not execution.done() and not close.done()
    assert server.charges == ["owner"] and not server.cleanup_calls
    assert server._offloop_request_owners["owner"] is execution
    release_finish.set()
    with pytest.raises(asyncio.CancelledError):
        await execution
    assert (await close)["pending_executions_cancelled"] == 1
    assert server.cleanup_calls == [True]
    assert_drained(server)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_qos_fault_retains_quota_placement_and_owner_and_wins_cancel(server, cancel):
    entered, release = threading.Event(), threading.Event()
    cache = placement_fixture(CpuModel(lambda: None))
    launch_failure = ValueError("partial model launch failed")
    fence_failure = RuntimeError("terminal fence failed")

    def launch():
        entered.set()
        assert release.wait(2)
        raise launch_failure

    def fence():
        raise fence_failure

    async def execute(_request):
        async with serialization.gpu_execution_guard():
            with cache.placement_lease("fp"):
                await launches.run_completion_safe(launch, fence)

    server._execute_model_impl = execute
    execution = asyncio.create_task(server._handle_execute_model(request()))
    await wait_thread_event(entered)
    if cancel:
        for _ in range(3):
            execution.cancel()
            await asyncio.sleep(0)
    release.set()
    with pytest.raises(launches.GpuCompletionUnknown) as raised:
        await execution
    assert raised.value.launch_error is launch_failure
    assert raised.value.completion_error is fence_failure
    assert server.charges == ["owner"] and cache._placement_borrows == {1: 1}
    assert "owner" in server._offloop_request_owners
    assert len(server._offloop_execution_children) == 1
    assert server.qos_scheduler._inflight_total == 0
    with pytest.raises(launches.GpuCompletionUnknown):
        await server._close_session_resources("owner")
    assert not server.cleanup_calls


@pytest.mark.asyncio
async def test_actual_qos_preserves_model_error_after_cleanup(server):
    failure = ValueError("model rejected input")

    async def execute(_request):
        async with serialization.gpu_execution_guard():
            def launch():
                raise failure
            await launches.run_completion_safe(launch, lambda: None)

    server._execute_model_impl = execute
    with pytest.raises(ValueError) as raised:
        await server._handle_execute_model(request())
    assert raised.value is failure
    assert_drained(server)


@pytest.mark.asyncio
@pytest.mark.parametrize("safe", [False, True])
async def test_scheduler_healthy_decode_and_queued_dispatch_compatible(safe):
    scheduler = BasicQosScheduler(1)
    async def body():
        return {"metrics": {}, "result": "ok"}
    for metadata in ({"execution_phase": "decode"}, {}):
        result = await scheduler.run(QoSClass.INTERACTIVE, body, metadata, completion_safe=safe)
        assert result["result"] == "ok" and result["metrics"]["queue_latency_ms"] >= 0
        assert scheduler._inflight_total == 0
