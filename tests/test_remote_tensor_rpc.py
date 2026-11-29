"""Real protocol + dispatch tests; no CUDA required for the worker fixture."""
from dataclasses import replace


import asyncio
from types import SimpleNamespace
import pytest
import torch
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
from djinn.server.remote_tensor_runtime import RemoteTensorRuntime
from djinn.server.session_manager import SessionManager
from djinn.server.server import DjinnServer
from djinn.server.flow_control import get_flow_controller
from tests.test_tensor_process_vertical_slice import TensorProcessLoopback


@pytest.fixture
def completed_delivery(worker, monkeypatch):
    """Wait for the owned one-response connection task, not just peer receipt.

    The client may finish decoding while the server still owns its output
    reservation. Tests asserting final budget drain need that later boundary.
    """
    import threading
    completed = {}
    lock = threading.Lock()
    handler = worker.transport.server._handle_remote_tensor

    async def observe(request):
        event = threading.Event()
        with lock:
            completed[(request.get("session_id"), request.get("op"))] = event
        asyncio.current_task().add_done_callback(lambda _task: event.set())
        return await handler(request)

    monkeypatch.setattr(worker.transport.server, "_handle_remote_tensor", observe)

    def wait(session_id, operation):
        with lock:
            event = completed[(session_id, operation)]
        assert event.wait(5), "server delivery task did not finish"

    return wait


@pytest.fixture
def worker(monkeypatch):
    # Production has one worker loop per process. Each loopback fixture makes
    # a new loop in this pytest process; a previously contended asyncio lock
    # retains the old loop even after that fixture has shut down.
    from djinn.server import gpu_serialization
    monkeypatch.setattr(gpu_serialization, "_lock", None)
    monkeypatch.setattr(gpu_serialization, "_owner_task", None)
    monkeypatch.setenv("DJINN_REMOTE_TENSOR", "1")
    monkeypatch.setenv("DJINN_REQUEST_LIFETIME_V1", "1")
    monkeypatch.setenv("DJINN_SERIALIZE_GPU_EXECUTION", "1")
    manager = SessionManager(vmu=None, monitor_interval_secs=60)
    runtime = RemoteTensorRuntime(manager, "cpu")
    server = DjinnServer.__new__(DjinnServer)
    server.node_id = "remote-tensor-test"
    server.flow_controller = get_flow_controller()
    server._remote_tensor_runtime = runtime

    async def close(sid, expected_epoch=None, expected_lease=None):
        if expected_lease is not None:
            with manager.lock:
                if manager.sessions.get(sid) is not expected_lease:
                    raise RuntimeError('SESSION_INCARNATION_CHANGED')
        return await asyncio.to_thread(manager.kill_session, sid, expected_epoch=expected_epoch)

    server._close_session_resources = close
    transport = TensorProcessLoopback(server)
    address = transport.start()
    try:
        yield SimpleNamespace(address=address, runtime=runtime, manager=manager, transport=transport)
    finally:
        transport.stop()
        manager.cleanup_all()
        manager.close()


def test_remote_arithmetic_alias_mutation_and_out(worker):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.arange(12.0).reshape(3, 4))
        view = x.view(4, 3)
        assert view.storage_id == x.storage_id
        assert view.add_(2) is view
        expected = torch.arange(12.0).reshape(3, 4) + 2
        assert torch.equal(x.materialize(), expected)
        assert x.remote_view.version == view.remote_view.version == 1
        out = s.tensor(torch.zeros(3, 4))
        assert torch.add(x, x, out=out) is out
        assert torch.equal(out.materialize(), expected * 2)
        result = torch.relu(x @ s.tensor(torch.ones(4, 2)))
        assert torch.equal(result.materialize(), expected @ torch.ones(4, 2))
    assert worker.runtime.stats()["unique_tensor_bytes"] == 0


def test_shared_backing_is_immutable_through_aliases_and_close(worker):
    a = RemoteTensorSession(worker.address)
    b = RemoteTensorSession(worker.address)
    try:
        w1 = a.tensor(torch.ones(4, 4), immutable=True)
        w2 = b.tensor(torch.ones(4, 4), immutable=True)
        assert w1.storage_id == w2.storage_id
        assert a.stats()["shared_bytes"] == 64
        assert a.stats()["logical_tensor_bytes"] == 128
        with pytest.raises(RemoteTensorV2Error, match="immutable"):
            w1.t().add_(3)
        cloned = w1.clone()
        cloned.add_(3)
        assert torch.equal(w2.materialize(), torch.ones(4, 4))
        a.close()
        assert b.stats()["shared_bytes"] == 64
        assert torch.equal((w2 + w2).materialize(), torch.full((4, 4), 2.0))
    finally:
        a.close()
        b.close()
    assert worker.runtime.stats()["shared_bytes"] == 0


def test_refusals_preserve_state_and_foreign_handles_fail(worker):
    with RemoteTensorSession(worker.address) as a, RemoteTensorSession(worker.address) as b:
        x = a.tensor(torch.arange(4.0))
        foreign = b.tensor(torch.ones(4))
        with pytest.raises(RemoteTensorV2Error):
            x + foreign
        with pytest.raises(RemoteTensorV2Error, match="foreign"):
            a._call("materialize", handle=foreign.handle_id)
        with pytest.raises(RemoteTensorV2Error, match="unsupported"):
            torch.sin(x)
        with pytest.raises(RemoteTensorV2Error):
            torch.add(x, x, out=a.tensor(torch.zeros(2)))
        assert torch.equal(x.materialize(), torch.arange(4.0))
        assert x.remote_view.version == 0


def test_failed_staged_write_does_not_publish(worker, monkeypatch):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.arange(4.0))
        view = x.view(2, 2)
        original = worker.runtime._prepare

        def prepare(record, request):
            prepared = original(record, request)
            operation = prepared.operation

            def fail_after_write():
                operation()
                raise RuntimeError("injected after staged mutation")

            return replace(prepared, operation=fail_after_write)

        monkeypatch.setattr(worker.runtime, "_prepare", prepare)
        with pytest.raises(RemoteTensorV2Error, match="injected"):
            view.add_(9)
        monkeypatch.setattr(worker.runtime, "_prepare", original)
        assert torch.equal(x.materialize(), torch.arange(4.0))
        assert torch.equal(view.materialize(), torch.arange(4.0).reshape(2, 2))
        assert x.remote_view.version == 0


def test_cancel_waits_for_completion_and_does_not_publish(monkeypatch):
    import threading
    from djinn.core.remote_tensor_contract import SCHEMA

    monkeypatch.setenv("DJINN_REQUEST_LIFETIME_V1", "1")
    manager = SessionManager(vmu=None, monitor_interval_secs=60)
    runtime = RemoteTensorRuntime(manager, "cpu")
    started, release = threading.Event(), threading.Event()
    original = runtime._prepare

    def prepare(record, request, **kwargs):
        prepared = original(record, request, **kwargs)

        def delayed():
            candidate = prepared.operation()
            started.set()
            assert release.wait(5)
            return candidate

        return replace(prepared, operation=delayed)

    monkeypatch.setattr(runtime, "_prepare", prepare)

    async def scenario():
        base = dict(schema=SCHEMA, session_id="cancel", epoch=1)
        opened = await runtime.handle(dict(base, op="open"))
        credentials = {k: opened[k] for k in ("token", "worker_epoch")}
        task = asyncio.create_task(
            runtime.handle(
                dict(base, **credentials, op="upload", sequence=1, shape=[4], data=torch.arange(4.0).numpy().tobytes())
            )
        )
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        await asyncio.sleep(0.02)
        assert not task.done()
        assert not runtime.sessions["cancel"].handles
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not runtime.sessions["cancel"].handles

    try:
        asyncio.run(scenario())
    finally:
        release.set()
        manager.cleanup_all()
        manager.close()


def test_production_close_releases_remote_storage(worker, monkeypatch):
    import djinn.server.server as server_module
    import djinn.server.multi_tenant.kv_session_manager as kv_module
    import djinn.server.persistent_state_store as state_module

    # Exercise the production close path that deliberately skips callbacks.
    server = worker.transport.server if hasattr(worker, "transport") else None
    assert server is not None
    del server._close_session_resources
    server._v1_requests = {}
    monkeypatch.setattr(server_module, "get_session_manager", lambda: worker.manager)

    async def close_kv(_):
        return 0

    kv_owner = SimpleNamespace(close_session=close_kv)
    state_owner = SimpleNamespace(release_session=lambda _: 0)
    monkeypatch.setattr(kv_module, '_global_kv_session_manager', kv_owner)
    monkeypatch.setattr(kv_module, "get_kv_session_manager", lambda: kv_owner)
    monkeypatch.setattr(state_module, '_store', state_owner)
    monkeypatch.setattr(state_module, "get_persistent_state_store", lambda: state_owner)
    with RemoteTensorSession(worker.address) as s:
        s.tensor(torch.ones(4), immutable=True)
        assert worker.runtime.stats()["shared_bytes"] == 16
    assert worker.runtime.stats()["unique_tensor_bytes"] == 0
    assert not worker.runtime.sessions


def test_quota_refuses_before_launch_and_stale_capability(worker):
    with RemoteTensorSession(worker.address) as s:
        x = s.tensor(torch.ones(4))
        before = s.stats()["executions"]
        worker.runtime.max_bytes = 20
        with pytest.raises(RemoteTensorV2Error, match="quota"):
            x + x
        assert s.stats()["executions"] == before
        assert torch.equal(x.materialize(), torch.ones(4))
        token = s._credentials["token"]
        s._credentials["token"] = "stale"
        with pytest.raises(RemoteTensorV2Error, match="stale"):
            s.stats()
        s._credentials["token"] = token
        # A refused authentication didn't consume server sequence.
        s._sequence -= 1


def test_unknown_completion_retains_storage_and_refuses_new_work(worker, monkeypatch):
    import djinn.server.completion_safe_launch as completion
    import djinn.server.remote_tensor_runtime as runtime_module

    async def unknown(*args, **kwargs):
        completion.mark_gpu_completion_unknown(RuntimeError("injected fence failure"))

    s = RemoteTensorSession(worker.address)
    try:
        x = s.tensor(torch.ones(4))
        monkeypatch.setattr(runtime_module, "run_completion_safe", unknown)
        with pytest.raises(RemoteTensorV2Error, match="synchronization"):
            x + x
        assert worker.runtime.sessions[s.session_id].handles
        assert worker.runtime.sessions[s.session_id].lease.resource_borrows == 1
        with pytest.raises(RemoteTensorV2Error):
            RemoteTensorSession(worker.address)
    finally:
        # Test-only reset after proving quarantine, before fixture teardown.
        with completion._fault_lock:
            completion._completion_fault = None
            owners = list(completion._quarantine)
            completion._quarantine.clear()
        for owner in owners:
            if isinstance(owner, tuple) and len(owner) == 3 and owner[0] is worker.runtime:
                owner[1].release()
        s.close()


def test_production_close_joins_inflight_operator(worker, monkeypatch):
    import concurrent.futures
    import threading
    import time
    import djinn.server.server as server_module
    import djinn.server.multi_tenant.kv_session_manager as kv_module
    import djinn.server.persistent_state_store as state_module

    server = worker.transport.server
    del server._close_session_resources
    server._v1_requests = {}
    monkeypatch.setattr(server_module, "get_session_manager", lambda: worker.manager)

    async def close_kv(_):
        return 0

    kv_owner = SimpleNamespace(close_session=close_kv)
    state_owner = SimpleNamespace(release_session=lambda _: 0)
    monkeypatch.setattr(kv_module, '_global_kv_session_manager', kv_owner)
    monkeypatch.setattr(kv_module, "get_kv_session_manager", lambda: kv_owner)
    monkeypatch.setattr(state_module, '_store', state_owner)
    monkeypatch.setattr(state_module, "get_persistent_state_store", lambda: state_owner)
    s = RemoteTensorSession(worker.address)
    x = s.tensor(torch.ones(4))
    lease = worker.runtime.sessions[s.session_id].lease
    entered, release = threading.Event(), threading.Event()
    original = worker.runtime._prepare

    def prepare(record, request):
        prepared = original(record, request)

        def delayed():
            output = prepared.operation()
            entered.set()
            assert release.wait(5)
            return output

        return replace(prepared, operation=delayed)

    monkeypatch.setattr(worker.runtime, "_prepare", prepare)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        operation = pool.submit(x.add_, 2)
        try:
            assert entered.wait(5)
            # Bypass the frontend's one-in-flight lock to emulate another CLOSE connection.
            closer = pool.submit(s._call, "close")
            deadline = time.monotonic() + 5
            while not lease.hard_revoked and time.monotonic() < deadline:
                time.sleep(0.001)
            assert lease.hard_revoked
            assert not closer.done()
            assert lease.resource_borrows == 1
            assert torch.equal(worker.runtime.sessions[s.session_id].handles[x.handle_id][1], torch.ones(4))
        finally:
            release.set()
        with pytest.raises(RemoteTensorV2Error):
            operation.result(timeout=5)
        assert closer.result(timeout=5)["status"] == "success"
    s._closed = True
    assert not worker.runtime.sessions
    assert lease.resource_borrows == 0


def test_old_cleanup_cannot_release_reopened_incarnation(worker):
    a = RemoteTensorSession(worker.address, session_id="reopen", epoch=1)
    a.tensor(torch.ones(4), immutable=True)
    old = worker.runtime.sessions["reopen"].lease
    a.close()
    with RemoteTensorSession(worker.address, session_id="reopen", epoch=2) as b:
        x = b.tensor(torch.ones(4) * 3, immutable=True)
        worker.runtime.release_lease(old)
        assert torch.equal(x.materialize(), torch.ones(4) * 3)
        assert b.stats()["shared_bytes"] == 16


def test_open_cannot_adopt_another_protocols_live_session(worker):
    import time

    hold = worker.manager.admit_request("owned-elsewhere", 1, "existing-request", time.monotonic() + 10)
    hold.release()
    with pytest.raises(RemoteTensorV2Error, match="another protocol"):
        RemoteTensorSession(worker.address, session_id="owned-elsewhere")
    assert "owned-elsewhere" not in worker.runtime.sessions
