"""Record ownership transitions and serve the development peer operation."""

import contextvars
import asyncio
import gc
import json
import time
import os
from pathlib import Path
import runpy
import sys
import torch

from djinn.server import kv_placement_policy as policy
from djinn.server.gpu_reservation import get_gpu_reservation_controller
from djinn.server.gpu_serialization import gpu_execution_guard
from djinn.server.multi_tenant.kv_session_manager import get_kv_session_manager, kv_seq_length
from djinn.server.server import DjinnServer

deferred_dispatch_trace = []
root = Path(__file__).resolve().parents[3]
harness = (
    root
    / "eval_shared_state_gate_20261204/OSDI_Evaluation/resubmission_continuation/pause_share_20261128/eval_harness_20261130"
)
sys.path[:0] = [str(harness), str(harness / "factual_patch")]


def snapshot(kv):
    from djinn.server.state_publication import state_tensors

    rows = {}
    for sid, s in kv._sessions.items():
        if s.kv_cache is None and not s.is_swapped:
            continue
        stores = (
            {
                str(t.untyped_storage().data_ptr()): t.untyped_storage().nbytes()
                for t in state_tensors(s.kv_cache)
                if t.device.type == "cuda"
            }
            if s.kv_cache is not None
            else {}
        )
        obj = s.public_opening
        rows[sid] = dict(
            version=s.content_version,
            parked=s.is_swapped,
            kv_length=kv_seq_length(s.kv_cache),
            logical=s.bytes_used,
            stores=stores,
            release=policy.recoverable_bytes(s) if not s.is_swapped else 0,
            busy=kv.session_operation_busy(sid),
            owners=obj.owners if obj else None,
            pending=obj.pending if obj else None,
            grant=get_gpu_reservation_controller().guaranteed(sid),
        )
    return rows


original = DjinnServer._handle_resource_report


async def report(self, request):
    if request.get('flush_dispatch_trace'):
        path = Path(os.environ['PILOT_WORKER_META']).with_name('deferred-transfers.jsonl')
        with path.open('a') as stream:
            for row in deferred_dispatch_trace:
                stream.write(json.dumps(row) + '\n')
        count = len(deferred_dispatch_trace)
        deferred_dispatch_trace.clear()
        return {'flushed': count}
    if 'contract_witness' in request:
        return await witness(self, request['contract_witness'])
    if request.get("shared_state_peer"):
        from workspace import execute
        async with gpu_execution_guard(phase="peer_tensor"):
            return execute(get_gpu_reservation_controller(), request["shared_state_peer"])
    if request.get("shared_state_observe"):
        return dict(owners=snapshot(get_kv_session_manager()), free=torch.cuda.mem_get_info()[0])
    return await original(self, request)


def install_lifetime_trace():
    from functools import wraps
    from djinn.server.multi_tenant.kv_session_manager import KVSessionManager

    trace = Path(os.environ["PILOT_WORKER_META"]).with_name("backing-lifetime.jsonl")
    openings = {}
    worker_epoch = None
    original_steps = DjinnServer._execute_model_steps_inner
    request_session = contextvars.ContextVar("traced_session", default=None)

    @wraps(original_steps)
    async def steps(server, request, *args, **kwargs):
        nonlocal worker_epoch
        worker_epoch = server._resource_reporter.process_epoch
        if not hasattr(server, '_idle_park_observer'):
            def observe(event, sid, **details):
                if hasattr(server, '_witness_decisions'):
                    server._witness_decisions.append(dict(event=event, sid=sid, **details))
                if event == 'skip_shared':
                    members = details.pop('members')
                    details['owner_count'] = details.pop('owners')
                    record('retained', get_kv_session_manager(), sid,
                           peers=[name for name in members if name != sid], **details)
            server._idle_park_observer = observe
        token = request_session.set(request.get("_session_id"))
        try:
            return await original_steps(server, request, *args, **kwargs)
        finally:
            request_session.reset(token)

    DjinnServer._execute_model_steps_inner = steps
    if os.environ.get("DJINN_REMOTE_PATH_QUALIFY") == "1":
        from djinn.core import choice_read
        select = choice_read.select_choice_scores

        def select_with_trace(scores, choices):
            chosen, scores = select(scores, choices)
            record("choice_scores", get_kv_session_manager(), request_session.get(),
                   chosen=chosen, scores=scores.tolist())
            return chosen, scores

        choice_read.select_choice_scores = select_with_trace
    import weakref
    from djinn.server.session_manager import get_session_manager

    def record(event, kv, sid, **details):
        ctl = get_gpu_reservation_controller()
        manager = get_session_manager()
        owners = {}
        for name, session in kv._sessions.items():
            opening = session.public_opening
            parked = session.parked_opening
            identity = opening or (parked[1]() if parked else None)
            backing = None
            if identity is not None:
                key = id(identity)
                entry = openings.get(key)
                if entry is None or entry[0]() is not identity:
                    entry = openings[key] = (weakref.ref(identity), len(openings) + time.monotonic_ns())
                backing = entry[1]
            lease = manager.sessions.get(name)
            owners[name] = dict(
                backing=backing, resident=session.kv_cache is not None and not session.is_swapped,
                generation=session.incarnation, version=session.content_version,
                kv_length=kv_seq_length(session.kv_cache),
                stores=identity.stores if identity else None, pending=identity.pending if identity else 0,
                operation_busy=kv.session_operation_busy(name),
                request_borrows=lease.resource_borrows if lease else 0,
                guaranteed=ctl.guaranteed(name), logical_bytes=session.bytes_used,
                recoverable=policy.recoverable_bytes(session) if session.kv_cache is not None else 0,
                origin=session.park_origin, release=session.last_park_release,
                restore_source=session.last_restore_source,
            )
        with trace.open("a") as stream:
            stream.write(json.dumps(dict(t_ns=time.monotonic_ns(), event=event, sid=sid,
                                         owners=owners, worker_epoch=worker_epoch, **details)) + "\n")

    def trace_operation(name):
        original = getattr(KVSessionManager, name)

        @wraps(original)
        async def wrapped(kv, session_id, *args, **kwargs):
            record(name + "_begin", kv, session_id, origin=kwargs.get("origin"))
            value = await original(kv, session_id, *args, **kwargs)
            record(name + "_end", kv, session_id,
                   bytes=getattr(value, "moved_bytes", None), outcome=getattr(value, "outcome", None))
            return value

        setattr(KVSessionManager, name, wrapped)

    for name in ("_park_under_gate", "restore_kv_from_host", "update_kv", "close_session"):
        trace_operation(name)


def install_dispatch_timing():
    from functools import wraps
    from contextlib import contextmanager
    from djinn.server.multi_tenant.kv_session_manager import KVSessionManager
    from djinn.server import prefill_handoff

    handle = DjinnServer._handle_execute_model
    owned = DjinnServer._run_v1_owned

    @wraps(handle)
    async def ingress(server, request):
        request['_study_ingress'] = time.monotonic()
        return await handle(server, request)

    @wraps(owned)
    async def terminal(server, request, record):
        result = await owned(server, request, record)
        if isinstance(result, dict):
            result.setdefault('metrics', {})['worker_timing'] = {
                'ingress': request.get('_study_ingress'), 'terminal': time.monotonic()}
        return result

    DjinnServer._handle_execute_model = ingress
    DjinnServer._run_v1_owned = terminal

    park = KVSessionManager._park_under_gate
    restore = KVSessionManager.restore_kv_from_host

    @wraps(park)
    async def count_park(manager, session_id, **kwargs):
        result = await park(manager, session_id, **kwargs)
        deferred_dispatch_trace.append(dict(event='placement_transfer', direction='d2h',
                                            sid=session_id, bytes=result.moved_bytes,
                                            outcome=result.outcome))
        return result

    @wraps(restore)
    async def count_restore(manager, session_id, **kwargs):
        moved = await restore(manager, session_id, **kwargs)
        deferred_dispatch_trace.append(dict(event='placement_transfer', direction='h2d',
                                            sid=session_id, bytes=moved))
        return moved

    KVSessionManager._park_under_gate = count_park
    KVSessionManager.restore_kv_from_host = count_restore

    original_window = prefill_handoff.Window.open
    original_grant = prefill_handoff.Window._grant
    original_retire = prefill_handoff.Window._retire

    def grant_snapshot():
        controller = get_gpu_reservation_controller()
        with controller._lock:
            return {sid: list(value) for sid, value in controller._guaranteed.items()}

    def traced_grant(window, index, resume):
        before = grant_snapshot()
        original_grant(window, index, resume)
        if window.pending is not None and window.pending[4] is resume:
            window.pending[0]['grants_at_cut'] = before

    def traced_retire(window, ready):
        if window.used and window.pending is not None and window.pending[1] is ready:
            window.pending[0]['grants_before_resume'] = grant_snapshot()
        return original_retire(window, ready)

    prefill_handoff.Window._grant = traced_grant
    prefill_handoff.Window._retire = traced_retire

    @contextmanager
    def trace_window(window):
        try:
            with original_window(window):
                yield
        finally:
            deferred_dispatch_trace.append(dict(event='handoff_window', **window.record))

    prefill_handoff.Window.open = trace_window


def install_witness_barriers():
    from functools import wraps
    owned = DjinnServer._run_v1_owned

    @wraps(owned)
    async def blocked(server, request, record):
        barriers = getattr(server, '_witness_barriers', {})
        sid = record.hold.lease.session_id
        if sid in barriers:
            entered, release = barriers[sid]
            entered.set()
            await release.wait()
        return await owned(server, request, record)

    DjinnServer._run_v1_owned = blocked


async def witness(server, request):
    """A controlled peer creates real demand; parked KV and grants are real."""
    from workspace import execute

    action = request['action']
    if action == 'arm':
        server._witness_barriers = {sid: (asyncio.Event(), asyncio.Event()) for sid in request['sessions']}
        server._witness_decisions = []
        return {'status': 'ok'}
    if action == 'wait':
        await asyncio.wait_for(asyncio.gather(*(events[0].wait()
                                               for events in server._witness_barriers.values())), 30)
        return {'status': 'ok'}
    if action == 'release':
        os.environ['DJINN_IDLE_PARK'] = '0'
        server._witness_buffer = None
        for _, release in getattr(server, '_witness_barriers', {}).values():
            release.set()
        server._witness_barriers = {}
        return {'status': 'ok'}
    if action != 'pressure':
        raise ValueError('unknown witness action')

    kv = get_kv_session_manager()
    ctl = get_gpu_reservation_controller()
    members = request['members']
    rows = snapshot(kv)
    assert all(sid in rows and rows[sid]['owners'] == len(members) for sid in members), rows
    size = rows[members[0]]['logical']
    await asyncio.sleep(0.25)  # allow the configured idle threshold to elapse
    async with gpu_execution_guard(phase='witness_seed'):
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        before = torch.cuda.mem_get_info()[0]
        workspace, growth = ctl._ledger()
        room = before - ctl.safety_margin_bytes - workspace - growth - (64 << 20)
        held_bytes = min(size // 2, max(0, room))
        if held_bytes < 16 << 20:
            raise RuntimeError('insufficient headroom for a grant-preserving pressure witness')
        gap = min(8 << 20, held_bytes // 4)
        need = before - ctl.safety_margin_bytes - gap
        if not 0 < need < 20 << 30:
            raise RuntimeError('pressure witness demand outside the configured envelope')
        seeded = execute(ctl, need)
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        with ctl.reservation(phase='witness_held_peer', required_bytes=0,
                             durable_bytes=held_bytes, device=0):
            server._witness_buffer = torch.empty(held_bytes, dtype=torch.uint8, device='cuda')
            server._witness_buffer.fill_(1)
            torch.cuda.synchronize()
    observed_free = server._idle_park_free_bytes()
    demand = ctl.recent_demand()
    assert observed_free < demand, (observed_free, demand)
    from djinn.server.gpu_reservation import GpuReservationRejected
    async with gpu_execution_guard(phase='witness_entrant_attempt'):
        try:
            execute(ctl, need)
        except GpuReservationRejected as exc:
            refusal = {'required': exc.required_bytes, 'free': exc.free_bytes,
                       'margin': exc.safety_margin_bytes}
        else:
            raise AssertionError('the entrant unexpectedly fit before parking')
    grants = {sid: ctl.guaranteed(sid) for sid in request.get('protected', [])}
    server._witness_decisions.clear()
    os.environ['DJINN_IDLE_PARK'] = '1'
    server._kick_idle_park()
    await server._idle_park_task
    decisions = list(server._witness_decisions)
    after = snapshot(kv)
    grant_after = {sid: ctl.guaranteed(sid) for sid in grants}
    assert grants == grant_after, (grants, grant_after)
    peer_bytes = need if request.get('require_entrant') else 64 << 20
    async with gpu_execution_guard(phase='witness_independent_peer'):
        peer = execute(ctl, peer_bytes)
    return dict(status='ok', before=before, held=held_bytes, seed=seeded,
                demand=demand, free=observed_free, refusal=refusal, decisions=decisions,
                before_owners=rows, after_owners=after, grants=grants,
                grants_after=grant_after, peer=peer)


if __name__ == "__main__":
    sys.path.append(str(root / "workload_validation_20261203/physical_placement_a40"))
    if os.environ.get('DJINN_STUDY_DISPATCH') == '1':
        install_dispatch_timing()
        sys.path.insert(0, str(harness / 'runners/djinn'))
        import owner
        owner.emit = deferred_dispatch_trace.append
        DjinnServer._handle_resource_report = report
        owner.main()
    else:
        install_lifetime_trace()
        if os.environ.get('DJINN_STUDY_WITNESS') == '1':
            install_witness_barriers()
        DjinnServer._handle_resource_report = report
        runpy.run_path(str(harness / "factual_patch/worker.py"), run_name="__main__")
