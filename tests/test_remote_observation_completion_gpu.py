"""Real CUDA pending snapshot, cancellation, and subsequent guard reuse."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading
import time
import weakref

import pytest
import torch

from djinn.frontend.core.remote_tensor_plan import RemoteTensorPlan
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from tests.test_remote_tensor_rpc import worker  # noqa: F401


@pytest.mark.gpu
@pytest.mark.parametrize("many", [False, True])
@pytest.mark.parametrize("omit_fence", [False, True], ids=["joined", "missing_fence_control"])
def test_cancelled_observation_joins_cuda_snapshot_before_guard_reuse(worker, monkeypatch, many, omit_fence):
    if not torch.cuda.is_available():
        pytest.skip("requires actual CUDA")
    import djinn.server.remote_tensor_runtime as runtime
    from djinn.server.gpu_serialization import gpu_execution_guard
    worker.runtime.device = torch.device("cuda:0")
    worker.runtime.residency.store.device = worker.runtime.device
    worker.runtime.region_executor = "fx"
    issued, release, finished = threading.Event(), threading.Event(), threading.Event()
    event = torch.cuda.Event()
    owners, after, refs = [], [], []
    original_pack = runtime._pack_cpu_snapshots
    original_completion = runtime.run_completion_safe
    original_handler = worker.transport.server._handle_remote_tensor

    with RemoteTensorSession(worker.address) as session:
        value = session.tensor(torch.arange(1024.))
        plan = RemoteTensorPlan.capture(session, lambda x: x + 1, value)
        plan.observe(session, value)

        def delayed_pack(rows):
            packed = original_pack(rows)
            # Queue the witness AFTER blocking D2H. Otherwise the snapshot
            # itself joins the delay and a missing terminal fence is invisible.
            torch.cuda._sleep(400_000_000)
            event.record(torch.cuda.current_stream(worker.runtime.device))
            refs.extend(weakref.ref(value) for row in rows for value in row)
            issued.set()
            assert release.wait(10), "test failed to release copy worker"
            return packed

        async def omit_terminal(operation, synchronize, **kwargs):
            return await original_completion(operation, lambda: None, **kwargs)

        async def track(request):
            if request.get("op") == ("observe_many" if many else "observe"):
                task = asyncio.current_task()
                owners.append(task)
                task.add_done_callback(lambda _: finished.set())
            return await original_handler(request)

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

        with monkeypatch.context() as patch:
            patch.setattr(runtime, "_pack_cpu_snapshots", delayed_pack)
            patch.setattr(worker.transport.server, "_handle_remote_tensor", track)
            if omit_fence:
                patch.setattr(runtime, "run_completion_safe", omit_terminal)
            with ThreadPoolExecutor(1) as pool:
                result = pool.submit(plan.observe_many, session, [(value,)] * 2) if many else pool.submit(plan.observe, session, value)
                follower = None
                try:
                    assert issued.wait(10)
                    assert not event.query(), "must witness actual outstanding GPU work"
                    assert refs and all(ref() is not None for ref in refs)
                    follower = asyncio.run_coroutine_threadsafe(
                        cancel_and_follow(), worker.transport._loop).result(timeout=5)
                    assert not after and not result.done()
                finally:
                    release.set()
                with pytest.raises((EOFError, ConnectionError)):
                    result.result(timeout=15)
                assert finished.wait(10)
                deadline = time.monotonic() + 10
                while not after and time.monotonic() < deadline:
                    time.sleep(.001)
                if omit_fence:
                    # Deliberately unsafe completion reporting is caught. The
                    # outstanding control only sleeps; it does not access freed
                    # tensor backing. Always join it before teardown below.
                    assert after == [False], "negative must witness actual premature guard reuse"
                else:
                    assert after == [True], "guard reused before terminal completion"
        assert session._ambiguous
        assert worker.runtime.stats()["handles"] == 1
        assert worker.runtime.sessions[session.session_id].lease.resource_borrows == 0
        event.synchronize()
