"""Actual CUDA completion/cancellation controls for retained phase publication."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import gc
import threading
import weakref

import pytest
import torch

from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from tests.test_remote_tensor_rpc import worker  # noqa: F401


def _warm_pending_kernel(device, errors):
    # Keep this instrumentation-only launch off the long-lived test thread.
    # Matched native controls reproduce retained Python frames under memcheck
    # after main-thread _sleep warmup, even without Djinn or cancellation.
    try:
        with torch.cuda.device(device):
            torch.cuda._sleep(1)
            torch.cuda.synchronize(device)
    except BaseException as error:
        errors.append(f"{type(error).__name__}: {error}")


def _cuda_worker(worker):
    if not torch.cuda.is_available():
        pytest.skip("requires actual CUDA")
    worker.runtime.device = torch.device("cuda:0")
    worker.runtime.residency.store.device = worker.runtime.device
    errors = []
    warm = threading.Thread(target=_warm_pending_kernel,
                            args=(worker.runtime.device, errors), daemon=True)
    warm.start()
    warm.join(10)
    assert not warm.is_alive(), "pending-kernel warmup did not join"
    assert not errors, errors


@pytest.mark.gpu
@pytest.mark.parametrize("retire", [False, True])
def test_cuda_retain_exact_alias_out_and_retired_backing_without_cyclic_gc(worker, monkeypatch, retire):
    import djinn.server.remote_tensor_runtime as runtime

    _cuda_worker(worker)
    with RemoteTensorSession(worker.address) as session:
        native = torch.arange(16.).reshape(4, 4)
        x = session.tensor(native)
        alias = x.t()
        out = session.tensor(torch.zeros(4, 4))
        w = session.tensor(torch.ones(4, 4), immutable=True)
        original_handles, original_storages = set(session._views), set(session._versions)
        completion = runtime.run_completion_safe
        refs = []

        async def observe(operation, synchronize, **kwargs):
            def launch():
                result = operation()
                private = result[0]
                refs.extend(weakref.ref(value) for sid, value in private.handles.values()
                            if sid not in original_storages)
                return result

            def fence():
                assert refs and all(ref() is not None for ref in refs)
                synchronize()

            return await completion(launch, fence, **kwargs)

        gc_enabled = gc.isenabled()
        gc.disable()
        try:
            for turn in range(3):
                refs.clear()
                with monkeypatch.context() as patch:
                    patch.setattr(runtime, "run_completion_safe", observe)
                    with session.phase(x, terminal_placement="retain", retire_outputs=retire) as phase:
                        temporary = x + w
                        new_view = temporary.view(4, 4)
                        assert x.copy_(new_view) is x
                        assert torch.add(x, w, out=out) is out
                expected = native + turn + 1
                assert torch.equal(phase.materialized, expected)
                assert torch.equal(alias.materialize(), expected.t())
                assert torch.equal(out.materialize(), expected + 1)
                assert x.remote_view.version == alias.remote_view.version == turn + 1
                if retire:
                    assert refs and all(ref() is None for ref in refs)
                    assert set(session._views) == original_handles
                    assert set(session._versions) == original_storages
                    assert set(worker.runtime.sessions[session.session_id].handles) == original_handles
                else:
                    assert torch.equal(temporary.materialize(), expected)
                    assert torch.equal(new_view.materialize(), expected)
                    session.release(temporary, new_view)
        finally:
            if gc_enabled:
                gc.enable()


@pytest.mark.gpu
@pytest.mark.parametrize("retire", [False, True])
@pytest.mark.parametrize("omit_fence", [False, True], ids=["joined", "missing_fence_control"])
def test_cancelled_cuda_retain_joins_pending_snapshot_before_follower(worker, monkeypatch, retire, omit_fence):
    import djinn.server.remote_tensor_runtime as runtime
    from djinn.server.gpu_serialization import gpu_execution_guard

    _cuda_worker(worker)
    issued, release, finished = threading.Event(), threading.Event(), threading.Event()
    event = torch.cuda.Event()
    owners, after, refs = [], [], []
    snapshot = runtime._materialized_cpu_snapshot
    completion = runtime.run_completion_safe
    handler = worker.transport.server._handle_remote_tensor

    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.zeros(1024))
        original_handles = set(session._views)

        def delayed_snapshot(value):
            result = snapshot(value)
            # D2H above blocks. The pending witness must be queued AFTER it,
            # otherwise D2H itself hides a deliberately missing final fence.
            # The unsafe negative sleeps only and never touches freed backing.
            torch.cuda._sleep(400_000_000)
            event.record(torch.cuda.current_stream(worker.runtime.device))
            refs.extend((weakref.ref(value), weakref.ref(result)))
            issued.set()
            assert release.wait(10), "test did not release CUDA copy worker"
            return result

        async def without_terminal(operation, synchronize, **kwargs):
            return await completion(operation, lambda: None, **kwargs)

        async def track(request):
            if request.get("op") == "phase":
                task = asyncio.current_task()
                owners.append(task)
                task.add_done_callback(lambda _: finished.set())
            return await handler(request)

        async def cancel_and_follow():
            task = owners[0]
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            assert not task.done()

            async def follower():
                async with gpu_execution_guard():
                    after.append(event.query())
            return asyncio.create_task(follower())

        def invoke():
            with session.phase(x, terminal_placement="retain", retire_outputs=retire):
                temporary = x + 1
                x.copy_(temporary)

        with monkeypatch.context() as patch:
            patch.setattr(runtime, "_materialized_cpu_snapshot", delayed_snapshot)
            patch.setattr(worker.transport.server, "_handle_remote_tensor", track)
            if omit_fence:
                patch.setattr(runtime, "run_completion_safe", without_terminal)
            with ThreadPoolExecutor(1) as pool:
                result = pool.submit(invoke)
                follower = None
                try:
                    assert issued.wait(10)
                    assert not event.query(), "must witness actual outstanding CUDA work"
                    assert refs and all(ref() is not None for ref in refs)
                    follower = asyncio.run_coroutine_threadsafe(
                        cancel_and_follow(), worker.transport._loop).result(timeout=5)
                    assert not after and not result.done()
                finally:
                    release.set()
                with pytest.raises((EOFError, ConnectionError)):
                    result.result(timeout=15)
                assert finished.wait(10)

                async def join_follower():
                    await asyncio.wait_for(follower, timeout=10)
                asyncio.run_coroutine_threadsafe(
                    join_follower(), worker.transport._loop).result(timeout=12)
                assert after == ([False] if omit_fence else [True]), (
                    "negative failed to witness premature guard entry" if omit_fence else
                    "guard reused before actual terminal completion")
        # Always finish the sleep-only negative before touching any CUDA state
        # or allowing fixture teardown. Cancellation must not publish values.
        event.synchronize()
        assert session._ambiguous
        record = worker.runtime.sessions[session.session_id]
        assert set(record.handles) == original_handles
        assert record.versions[x.storage_id] == 0
        assert torch.equal(record.handles[x.handle_id][1].cpu(), torch.zeros(1024))
        assert record.lease.resource_borrows == 0


@pytest.mark.gpu
def test_failed_cuda_retain_snapshot_joins_real_pending_work_without_publication(worker, monkeypatch):
    import djinn.server.remote_tensor_runtime as runtime
    from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error

    _cuda_worker(worker)
    event = torch.cuda.Event()
    pending = []
    with RemoteTensorSession(worker.address) as session:
        x = session.tensor(torch.zeros(1024))

        def failed_snapshot(value):
            # A launch error does not cancel previously issued GPU work.
            torch.cuda._sleep(400_000_000)
            event.record(torch.cuda.current_stream(worker.runtime.device))
            pending.append(not event.query())
            raise RuntimeError("snapshot failed with outstanding CUDA work")

        with monkeypatch.context() as patch:
            patch.setattr(runtime, "_materialized_cpu_snapshot", failed_snapshot)
            with pytest.raises(RemoteTensorV2Error, match="outstanding CUDA work"):
                with session.phase(x, terminal_placement="retain", retire_outputs=True):
                    temporary = x + 1
                    x.copy_(temporary)
        assert pending == [True], "launch-failure control must witness real pending work"
        assert event.query(), "failed snapshot returned before terminal completion"
        assert not session._ambiguous
        assert x.remote_view.version == 0
        assert torch.equal(x.materialize(), torch.zeros(1024))
        with session.phase(x, terminal_placement="retain", retire_outputs=True) as phase:
            x.add_(2)
        assert torch.equal(phase.materialized, torch.full((1024,), 2.))


@pytest.mark.gpu
def test_failed_cuda_retain_fence_quarantines_after_real_completion(worker, monkeypatch):
    import djinn.server.remote_tensor_runtime as runtime
    import djinn.server.completion_safe_launch as completion
    from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error

    _cuda_worker(worker)
    session = RemoteTensorSession(worker.address)
    try:
        x = session.tensor(torch.zeros(1024))
        launch = runtime.run_completion_safe
        snapshot = runtime._materialized_cpu_snapshot
        event = torch.cuda.Event()
        refs, pending, fenced = [], [], []

        def delayed_snapshot(value):
            result = snapshot(value)
            torch.cuda._sleep(400_000_000)
            event.record(torch.cuda.current_stream(worker.runtime.device))
            pending.append(not event.query())
            refs.extend((weakref.ref(value), weakref.ref(result)))
            return result

        async def fail_after_join(operation, synchronize, **kwargs):
            def fence():
                synchronize()
                fenced.append(event.query())
                raise RuntimeError("injected error after actual CUDA fence")
            return await launch(operation, fence, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(completion, "_completion_fault", None)
            patch.setattr(completion, "_quarantine", [])
            patch.setattr(runtime, "_materialized_cpu_snapshot", delayed_snapshot)
            patch.setattr(runtime, "run_completion_safe", fail_after_join)
            with pytest.raises(RemoteTensorV2Error, match="synchronization"):
                with session.phase(x, terminal_placement="retain", retire_outputs=True):
                    temporary = x + 1
                    x.copy_(temporary)
            assert pending == [True] and fenced == [True]
            assert refs and all(ref() is not None for ref in refs)
            assert completion._quarantine
            assert worker.runtime.output_admission._outstanding_bytes > 0
            record = worker.runtime.sessions[session.session_id]
            assert record.versions[x.storage_id] == 0
            with pytest.raises(completion.GpuCompletionUnknown):
                completion.assert_gpu_completion_known()
            # This control deliberately raised AFTER an actual successful
            # fence. Only that proof permits test-only quarantine drain here.
            assert event.query() and fenced == [True]
            retained = list(completion._quarantine)
            completion._completion_fault = None
            completion._quarantine.clear()
            for owner in retained:
                if isinstance(owner, tuple) and len(owner) == 3 and owner[0] is worker.runtime:
                    owner[1].release()
                    owner[2][1].release()
    finally:
        session.close()
