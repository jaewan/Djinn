"""Known joins retire private and original traceback roots without cyclic GC."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import gc
import threading
import weakref

import pytest
import torch

from djinn.frontend.core.remote_tensor_plan import RemoteTensorPlan
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from tests.test_remote_tensor_rpc import worker  # noqa: F401


CANCEL_ROUTES = ("group", "execute", "upload_shared", "observe_interpreted",
                 "observe_fx", "observe_many", "materialize", "retain",
                 "phase_snapshot", "phase_park")


def _custody_reference_diagnostics(refs, public):
    """Failure-only scalar referrer graph; do not retain or retire owners."""
    import json
    import sys
    import types

    active = {}
    thread_names = {thread.ident: thread.name for thread in threading.enumerate()}
    for thread_id, active_frame in sys._current_frames().items():
        while active_frame is not None:
            active[id(active_frame)] = {"thread_id": thread_id,
                                        "thread_name": thread_names.get(thread_id)}
            active_frame = active_frame.f_back
    active_frame = None

    def label(owner):
        result = {"id": id(owner), "type": type(owner).__name__}
        if isinstance(owner, types.FrameType):
            result.update(file=owner.f_code.co_filename, function=owner.f_code.co_name,
                          line=owner.f_lineno, back=id(owner.f_back) if owner.f_back else None,
                          active=active.get(id(owner)), tracked=gc.is_tracked(owner),
                          trace_type=type(owner.f_trace).__name__)
        elif isinstance(owner, types.FunctionType):
            result.update(file=owner.__code__.co_filename, function=owner.__qualname__)
        elif isinstance(owner, types.TracebackType):
            result.update(frame=id(owner.tb_frame), line=owner.tb_lineno)
        elif type(owner) is dict:
            result["keys"] = [key for key in owner if type(key) is str][:24]
        elif type(owner) in (list, tuple):
            result["length"] = len(owner)
        elif isinstance(owner, BaseException):
            result.update(message=str(owner), traceback=id(owner.__traceback__) if owner.__traceback__ else None)
        elif isinstance(owner, types.GeneratorType):
            result.update(function=owner.gi_code.co_name,
                          frame=id(owner.gi_frame) if owner.gi_frame else None)
        return result

    for reference in refs:
        value = reference()
        if value is None or value.untyped_storage()._cdata in public:
            continue
        objects = {id(value): value}
        frontier = [id(value)]
        ignored = {id(objects), id(sys._getframe()), id(locals())}
        seen, graph = set(), []
        for depth in range(14):
            following = []
            for identity in frontier:
                if identity in seen:
                    continue
                seen.add(identity)
                current = objects[identity]
                node = label(current)
                parents = gc.get_referrers(current)
                ignored.add(id(parents))
                node["parents"] = []
                for parent in parents:
                    if id(parent) in ignored:
                        continue
                    node["parents"].append(id(parent))
                    if len(objects) < 160 and not isinstance(parent, types.ModuleType):
                        objects[id(parent)] = parent
                        following.append(id(parent))
                graph.append(node)
                parent = parents = current = None
            frontier = following
            if not frontier:
                break
        print("CUSTODY_RETAINED_REFERENCE_GRAPH=" + json.dumps(graph), flush=True)
        value = objects = None
        break


def _cancelled_route(worker, monkeypatch, route, *, cuda=False):
    from djinn.server import owned_thread
    from djinn.server import remote_tensor_runtime as runtime
    from djinn.server.gpu_serialization import gpu_execution_guard

    session = RemoteTensorSession(worker.address)
    follower_session = None
    held, cancellations, refs, after, tasks = [], [], [], [], []
    done, issued, release = threading.Event(), threading.Event(), threading.Event()
    event = torch.cuda.Event() if cuda else None
    x = session.tensor(torch.zeros(8))
    record = worker.runtime.sessions[session.session_id]
    originals = [weakref.ref(t) for _, t in record.handles.values()]
    original_tokens = {t.untyped_storage()._cdata for _, t in record.handles.values()}
    plan = None
    if route.startswith("observe"):
        worker.runtime.region_executor = "off" if route == "observe_interpreted" else "fx"
        plan = RemoteTensorPlan.capture(session, lambda z: z + 1, x)
        plan.observe(session, x)
    worker.runtime.worker_capacity_bytes = 96
    owned = owned_thread.run_owned_thread_in
    completion = runtime.run_completion_safe
    handler = worker.transport.server._handle_remote_tensor

    def target(value):
        if route == "phase_park":
            return type(value) is dict and value.get("phase") == "idle"
        if route in ("execute", "upload_shared", "materialize", "phase_snapshot"):
            return torch.is_tensor(value)
        if route == "group":
            return hasattr(value, "handles")
        return type(value) is tuple and len(value) == (2 if route == "retain" else 3)

    def watch(value):
        if torch.is_tensor(value):
            tensors = [value]
        elif hasattr(value, "handles"):
            tensors = [t for _, t in value.handles.values()]
        elif type(value) is tuple:
            private = value[0]
            tensors = ([t for _, t in private.handles.values()] if hasattr(private, "handles")
                       else [t for row in private for t in row])
            tensors.append(value[1])
        else:
            tensors = []
        refs.extend(weakref.ref(t) for t in tensors
                    if t.untyped_storage()._cdata not in original_tokens)

    async def retain_outcome(executor, function, *args, **kwargs):
        outcome, cancellation = await owned(executor, function, *args, **kwargs)
        if target(outcome.value):
            watch(outcome.value)
            held.append(outcome)
            assert outcome.completion_error is None
            if not cuda:
                cancellation = asyncio.CancelledError("after real terminal CPU join")
            assert cancellation is not None
            cancellations.append(cancellation)
        return outcome, cancellation

    async def pending_completion(operation, synchronize, **kwargs):
        def launch():
            result = operation()
            if target(result):
                watch(result)
                # Queue the witness after snapshot/compute so the terminal
                # fence, rather than a blocking D2H, proves this completion.
                torch.cuda._sleep(400_000_000)
                event.record(torch.cuda.current_stream(worker.runtime.device))
                issued.set()
                assert release.wait(10)
            return result
        return await completion(launch, synchronize, **kwargs)

    async def track(request):
        if request.get("session_id") == session.session_id:
            tasks.append(asyncio.current_task())
            asyncio.current_task().add_done_callback(lambda _: done.set())
        return await handler(request)

    async def cancel_and_follow():
        tasks[-1].cancel()
        await asyncio.sleep(0)
        tasks[-1].cancel()
        assert not tasks[-1].done()
        async def follower():
            async with gpu_execution_guard():
                after.append(event.query())
        return asyncio.create_task(follower())

    def invoke():
        if route == "group":
            with session.group():
                y = x + 1
                x.copy_(y)
        elif route == "execute":
            x.add_(1)
        elif route == "upload_shared":
            session.tensor(torch.ones(8), immutable=True)
        elif route.startswith("observe"):
            if route == "observe_many":
                plan.observe_many(session, [(x,), (x,)])
            else:
                plan.observe(session, x)
        elif route == "materialize":
            x.materialize()
        else:
            options = (dict(terminal_placement="retain", retire_outputs=True)
                       if route == "retain" else {})
            with session.phase(x, **options):
                y = x + 1
                x.copy_(y)

    enabled = gc.isenabled()
    gc.disable()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(owned_thread, "run_owned_thread_in", retain_outcome)
            patch.setattr(worker.transport.server, "_handle_remote_tensor", track)
            if cuda:
                patch.setattr(runtime, "run_completion_safe", pending_completion)
                with ThreadPoolExecutor(1) as pool:
                    call = pool.submit(invoke)
                    try:
                        assert issued.wait(10)
                        assert not event.query(), "must witness actual pending CUDA work"
                        follower = asyncio.run_coroutine_threadsafe(
                            cancel_and_follow(), worker.transport._loop).result(timeout=5)
                        assert not after and not call.done()
                    finally:
                        release.set()
                    with pytest.raises((EOFError, ConnectionError)):
                        call.result(timeout=15)
                    assert done.wait(10)
                    async def join():
                        await asyncio.wait_for(follower, timeout=10)
                    asyncio.run_coroutine_threadsafe(join(), worker.transport._loop).result(timeout=12)
                    assert after == [True]
            else:
                with pytest.raises((EOFError, ConnectionError)):
                    invoke()
                assert done.wait(5)
        assert held and all(outcome.value is None for outcome in held)
        assert cancellations and cancellations[0].__traceback__ is not None
        public = {t.untyped_storage()._cdata for rec in worker.runtime.sessions.values()
                  for _, t in rec.handles.values() if t.device.type != "meta"}
        _custody_reference_diagnostics(refs, public)
        assert all(ref() is None or ref().untyped_storage()._cdata in public for ref in refs)
        assert record.lease.resource_borrows == 0
        assert not record.lease.request_holds
        assert worker.runtime.output_admission._outstanding_bytes == 0
        # Legacy phase publishes before its later snapshot/park. Cancellation
        # there must keep that committed value rather than pretending rollback.
        assert record.versions[x.storage_id] == (1 if route.startswith("phase_") else 0)
        follower_session = RemoteTensorSession(worker.address)
        follower_session.tensor(torch.ones((96 - worker.runtime.resident_bytes()) // 4))
        assert worker.runtime.resident_bytes() <= 96
        record = None
        session.close()
        session = None
        assert all(ref() is None for ref in originals)
        assert all(ref() is None for ref in refs)
        assert cancellations[0].__traceback__ is not None
    finally:
        release.set()
        if event is not None:
            event.synchronize()
        held.clear()
        cancellations.clear()
        tasks.clear()
        if enabled:
            gc.enable()
        if follower_session is not None:
            follower_session.close()
        if session is not None:
            session.close()


@pytest.mark.parametrize("route", CANCEL_ROUTES)
def test_completed_cancel_retires_private_and_closed_originals(worker, monkeypatch, route):
    _cancelled_route(worker, monkeypatch, route)


@pytest.mark.parametrize("stage", ["restore_main", "phase_snapshot", "phase_park", "publication_causal"])
def test_later_unknown_stage_retains_owners_and_accounting(worker, monkeypatch, stage):
    from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2Error
    from djinn.server import completion_safe_launch as completion
    from djinn.server import remote_tensor_runtime as runtime

    session = RemoteTensorSession(worker.address)
    x = session.tensor(torch.zeros(8))
    if stage == "restore_main":
        session.park()
    record = worker.runtime.sessions[session.session_id]
    launch, publication = runtime.run_completion_safe, runtime.prepare_publication
    refs, calls = [], []
    fail_at = 3 if stage == "phase_park" else 2

    async def later_unknown(operation, synchronize, **kwargs):
        calls.append(True)
        number = len(calls)
        def run():
            result = operation()
            values = ([result] if torch.is_tensor(result) else
                      [t for _, t in result.handles.values()] if hasattr(result, "handles") else [])
            refs.extend(weakref.ref(t) for t in values)
            return result
        def fence():
            synchronize()
            if number == fail_at:
                raise RuntimeError("later stage terminal fence failure")
        return await launch(run, fence, **kwargs)

    def causal_publication(*args, **kwargs):
        candidate = publication(*args, **kwargs)
        refs.extend(weakref.ref(t) for _, t in candidate.handles.values())
        raise RuntimeError("postjoin wrapped unknown") from completion.GpuCompletionUnknown("inner unknown")

    enabled = gc.isenabled()
    gc.disable()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(completion, "_completion_fault", None)
            patch.setattr(completion, "_quarantine", [])
            patch.setattr(runtime, "run_completion_safe", later_unknown)
            if stage == "publication_causal":
                patch.setattr(runtime, "prepare_publication", causal_publication)
            try:
                with pytest.raises(RemoteTensorV2Error, match="GPU_COMPLETION_UNKNOWN"):
                    if stage.startswith("phase_"):
                        with session.phase(x):
                            y = x + 1
                            x.copy_(y)
                    else:
                        x.add_(1)
                assert refs and all(ref() is not None for ref in refs)
                assert record.lease.resource_borrows > 0
                assert record.lease.request_holds
                if stage.startswith("phase_"):
                    assert record.versions[x.storage_id] == 1
                    assert worker.runtime.output_admission._outstanding_bytes > 0
                else:
                    assert record.versions[x.storage_id] == 0
                with pytest.raises(completion.GpuCompletionUnknown):
                    completion.assert_gpu_completion_known()
                assert completion._quarantine
            finally:
                # This CPU fault has no outstanding device work. Production
                # deliberately provides no reset or recovery for this poison.
                retained = list(completion._quarantine)
                completion._completion_fault = None
                completion._quarantine.clear()
                for owner in retained:
                    if type(owner) is tuple and len(owner) == 3 and owner[0] is worker.runtime:
                        owner[1].release()
                        output = owner[2]
                        if type(output) is tuple and len(output) == 2:
                            output[1].release()
    finally:
        if enabled:
            gc.enable()
        session.close()
