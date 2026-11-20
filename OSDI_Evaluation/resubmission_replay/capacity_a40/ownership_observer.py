"""Process-local observer on the capacity harness's real model worker.

No extra CUDA fences, transfers or slab allocation in ordinary capture. Fault
controls are selected only by the short-schedule harness in its own directory.
"""
from contextvars import ContextVar
import functools
import itertools
import json
import os
from pathlib import Path
import sys
import threading
import time
import uuid


def install():
    import torch
    import psutil
    from djinn.backend.runtime.unified_vmu import DataSegment
    from djinn.server import completion_safe_launch as completion, hybrid_executor as hybrid
    from djinn.server.gpu_serialization import gpu_guard_owned_by_current_task
    from djinn.server.server import DjinnServer
    from djinn.server.session_manager import SessionManager, RequestResourceHold

    path = Path(os.environ["DJINN_OWNERSHIP_TRACE"])
    stream = path.open("a", buffering=1)
    generation = uuid.uuid4().hex
    serial = itertools.count(1)
    lock = threading.RLock()
    arenas, identities, event_owners = {}, {}, {}
    current = ContextVar("observed_model_owner", default=None)
    controls = os.environ.get("DJINN_OWNERSHIP_CONTROLS")

    def emit(kind, sid=None, **values):
        with lock:
            row = {**arenas.get(sid, {}), **identities.get(sid, {}), **values,
                   "event": kind, "session": sid, "worker": generation,
                   "pid": os.getpid(), "time_ns": time.monotonic_ns()}
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    def barrier(kind, sid):
        if not controls:
            return
        flag = Path(controls) / f"{sid}.{kind}"
        if not flag.exists():
            return
        emit("barrier", sid, boundary=kind)
        deadline = time.monotonic() + 60
        while not flag.with_suffix(flag.suffix + ".go").exists():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"controlled {kind} barrier timed out")
            time.sleep(.005)

    start = DjinnServer.start

    @functools.wraps(start)
    async def report(server, *args, **kwargs):
        result = await start(server, *args, **kwargs)
        profile = server._deployment_profile
        emit("worker_ready", profile=profile.name, lifetime_v1=profile.lifetime_v1,
             serialized_gpu=profile.serialized_gpu, process_created=psutil.Process().create_time(),
             configured_ring_gib=float(os.environ["GENIE_VMU_RING_BUFFER_GB"]),
             modules={k: v.__file__ for k, v in sys.modules.copy().items()
                      if (k == "djinn" or k.startswith("djinn.")) and getattr(v, "__file__", None)})
        return result

    DjinnServer.start = report
    reserve = DataSegment.reserve_arena

    @functools.wraps(reserve)
    def allocate(segment, sid, size_bytes):
        arena = reserve(segment, sid, size_bytes)
        with lock:
            identities.pop(sid, None)
            arenas[sid] = dict(allocation=next(serial), segment=id(segment),
                               offset=arena.base_offset, bytes=arena.capacity,
                               device=str(segment.device), address=(None if segment.buffer is None
                               else segment.buffer.data_ptr() + arena.base_offset))
            emit("reserve", sid)
        return arena

    DataSegment.reserve_arena = allocate
    free = DataSegment.free_session

    @functools.wraps(free)
    def retire(segment, sid, *args, **kwargs):
        token = current.set(sid)
        try:
            result = free(segment, sid, *args, **kwargs)
            if result:
                emit("free", sid)
            return result
        finally:
            current.reset(token)

    DataSegment.free_session = retire
    record = SessionManager._record

    @functools.wraps(record)
    def history(manager, op, sid, **fields):
        if op == "request_admit":
            lease = manager.sessions[sid]
            hold = lease.request_holds[fields["request_id"]]
            identities[sid] = dict(epoch=lease.epoch, incarnation=id(lease), request_id=hold.request_id)
            fields.update(lease_s=lease.timeout_secs, request_deadline=hold.deadline_monotonic,
                          request_time_remaining_s=hold.deadline_monotonic-time.monotonic(),
                          execution_rpc_timeout_s=float(os.environ.get("DJINN_MODEL_EXECUTION_TIMEOUT_S", 300)),
                          client_response_timeout_s=float(os.environ.get("DJINN_MODEL_EXECUTION_TIMEOUT_S", 300)))
        if op == "session_kill" and fields.get("only_if_expired"):
            fields.update(expired=manager.sessions[sid].is_expired,
                          borrows=manager.sessions[sid].resource_borrows)
        emit(op, sid, **fields)
        return record(manager, op, sid, **fields)

    SessionManager._record = history
    grant = RequestResourceHold.grant_started

    @functools.wraps(grant)
    def grant_start(hold):
        barrier("before_start", hold.lease.session_id)
        return grant(hold)

    RequestResourceHold.grant_started = grant_start
    run = hybrid.HybridExecutor.execute_with_lazy_outputs

    @functools.wraps(run)
    async def observe_call(executor, *args, **kwargs):
        sid = kwargs["session_id"]
        token = current.set(sid)
        model = kwargs["model"]
        placement = getattr(model, "_djinn_ring_streaming", None)
        emit("executor_enter", sid, guard_owned=gpu_guard_owned_by_current_task(),
             ring_bytes=placement.ring_buffer.buffer.numel() if placement else None)
        count = 0

        def forward_issued(module, inputs, output):
            nonlocal count
            count += 1
            logits = output.logits
            cache = output.past_key_values
            first_key = cache[0][0]
            emit("model_forward", sid, step=count, device=str(logits.device),
                 first_key_address=first_key.data_ptr(), first_key_device=str(first_key.device),
                 logits_address=logits.data_ptr(), logits_bytes=logits.numel()*logits.element_size())
            if count == 1:
                barrier("during_forward", sid)

        handle = model.register_forward_hook(forward_issued)
        try:
            return await run(executor, *args, **kwargs)
        finally:
            handle.remove()
            current.reset(token)

    hybrid.HybridExecutor.execute_with_lazy_outputs = observe_call
    rec_event = torch.cuda.Event.record
    sync_event = torch.cuda.Event.synchronize

    @functools.wraps(rec_event)
    def observed_record(event, *args, **kwargs):
        result = rec_event(event, *args, **kwargs)
        frame = sys._getframe(1)
        sid = current.get()
        if sid and frame.f_code.co_name == "launch" and frame.f_code.co_filename == hybrid.__file__:
            with lock:
                event_owners[id(event)] = sid
            emit("last_device_issue", sid, event_id=id(event), stream=args[0].cuda_stream)
        return result

    def inject(sid):
        return controls and (Path(controls) / f"{sid}.unknown").is_file()

    @functools.wraps(sync_event)
    def observed_join(event):
        with lock:
            sid = event_owners.pop(id(event), None)
        if sid and inject(sid):
            emit("injected_event_join_failure", sid)
            raise RuntimeError("qualification terminal event unconfirmed")
        result = sync_event(event)
        if sid:
            emit("cuda_complete", sid, event_id=id(event), query=event.query())
        return result

    torch.cuda.Event.record = observed_record
    torch.cuda.Event.synchronize = observed_join
    device_sync = torch.cuda.synchronize

    @functools.wraps(device_sync)
    def observe_device_join(*args, **kwargs):
        frame = sys._getframe(1)
        sid = current.get()
        if frame.f_code.co_filename == hybrid.__file__ and frame.f_code.co_name == "<lambda>":
            # The error join is transferred to a helper thread; its closure is
            # bound to the sole launch inside the serialized GPU guard.
            if not sid and controls:
                for known in identities:
                    if inject(known):
                        sid = known
                        break
            if sid and inject(sid):
                emit("injected_device_join_failure", sid)
                raise RuntimeError("qualification fallback device fence unconfirmed")
        result = device_sync(*args, **kwargs)
        if sid and frame.f_code.co_name == "free_session" and frame.f_globals.get("DataSegment") is DataSegment:
            emit("arena_fence_complete", sid)
        return result

    torch.cuda.synchronize = observe_device_join
    quarantine = completion.quarantine_if_completion_unknown

    @functools.wraps(quarantine)
    def observed_quarantine(owner):
        result = quarantine(owner)
        if result and isinstance(owner, RequestResourceHold):
            emit("hold_quarantined", owner.lease.session_id, released=owner.released)
        return result

    completion.quarantine_if_completion_unknown = observed_quarantine
    check = SessionManager.check_request_authority

    @functools.wraps(check)
    def authority(manager, hold):
        caller = sys._getframe(1).f_code.co_name
        try:
            result = check(manager, hold)
        except BaseException as error:
            emit("authority_refused", hold.lease.session_id, caller=caller, reason=str(error))
            raise
        emit("authority_granted", hold.lease.session_id, caller=caller)
        return result

    SessionManager.check_request_authority = authority
    execute = DjinnServer._handle_execute_model_v1

    @functools.wraps(execute)
    async def disposition(server, request):
        sid = request.get("session_id") or request.get("_session_id")
        result = await execute(server, request)
        emit("decision", sid, status=result.get("status"), code=result.get("code"),
             message=result.get("message"), requested_epoch=request.get("epoch", request.get("_epoch")))
        return result

    DjinnServer._handle_execute_model_v1 = disposition
    close = DjinnServer._handle_close_session

    @functools.wraps(close)
    async def close_ack(server, request, **kwargs):
        result = await close(server, request, **kwargs)
        emit("close_ack", request.get("session_id"), status=result.get("status"),
             requested_epoch=request.get("epoch"))
        return result

    DjinnServer._handle_close_session = close_ack
