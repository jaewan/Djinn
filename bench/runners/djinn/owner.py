"""Djinn model-v1 worker launcher for the realistic-pressure pilot.

No allocator cap (pressure comes from a co-tenant balloon). Adds two harness-side
observers (no Djinn source change): allocator counters + host-pool stats on
RESOURCE_REPORT, and a KV content digest logged around every park and restore,
so a restored cache can be checked bit-for-bit against what was parked.
"""
import asyncio
import functools
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import torch

_log = open(os.environ["PILOT_KV_DIGESTS"], "a", buffering=1)
_lock = threading.Lock()


DIGESTS = os.environ.get("PILOT_KV_DIGEST", "0") == "1"


def kv_digest(cache):
    if cache is None or not DIGESTS:
        return None
    from djinn.server.host_swap_pool_v2 import _supported_dynamic_cache
    layers = _supported_dynamic_cache(cache) if not isinstance(cache, (tuple, list)) else cache
    h = hashlib.blake2b(digest_size=16)
    for layer in layers:
        for t in layer:
            h.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def emit(row):
    with _lock:
        _log.write(json.dumps(row) + "\n")


def install():
    from djinn.server.multi_tenant.kv_session_manager import KVSessionManager
    from djinn.server.server import DjinnServer
    park, restore = KVSessionManager._park_under_gate, KVSessionManager.restore_kv_from_host

    @functools.wraps(park)
    async def park_logged(self, session_id, **kw):
        sess = self._sessions.get(session_id)
        before = kv_digest(sess.kv_cache) if sess is not None and not sess.is_swapped else None
        result = await park(self, session_id, **kw)
        # confirm77: which copy path the park used (prefix layout = pitched copy applies).
        from djinn.server.host_swap_pool_v2 import peek_swap_pool
        pool = peek_swap_pool()
        mapping = pool.swapped_sessions.get(session_id) if pool is not None else None
        emit({"op": "park", "session": session_id, "t": time.monotonic_ns(), "digest": before,
              "outcome": result.outcome, "park_id": getattr(result.ticket, "park_id", None),
              "prefix_layout": getattr(mapping, "prefix_layout", None),
              # exactidle_20261201: who asked for the park ('idle' is written when an idle park
              # mints its own ticket; client/pressure labels are set before/after this row).
              "origin": getattr(sess, "park_origin", None) if sess is not None else None})
        return result

    @functools.wraps(restore)
    async def restore_logged(self, session_id, **kw):
        moved = await restore(self, session_id, **kw)
        sess = self._sessions.get(session_id)
        if moved:
            emit({"op": "restore", "session": session_id, "t": time.monotonic_ns(),
                  "digest": kv_digest(sess.kv_cache) if sess is not None else None})
        return moved

    history = os.environ.get("PILOT_MEMORY_HISTORY")
    if history:
        # D1b (diagnostic): CUDA allocation history around the first step whose
        # input has >= 2,048 tokens; snapshot pickled for analyze_snapshot.py.
        from djinn.server.hybrid_executor import HybridExecutor
        step = HybridExecutor.execute_with_lazy_outputs
        done = {"v": False}

        @functools.wraps(step)
        async def recorded(self, *args, **kw):
            ids = (kw.get("inputs") or {}).get("input_ids")
            if done["v"] or ids is None or ids.shape[-1] < 2048:
                return await step(self, *args, **kw)
            done["v"] = True
            torch.cuda.memory._record_memory_history(max_entries=500000)
            try:
                return await step(self, *args, **kw)
            finally:
                torch.cuda.synchronize()
                import pickle
                with open(history, "wb") as f:
                    pickle.dump(torch.cuda.memory._snapshot(), f)
                torch.cuda.memory._record_memory_history(enabled=None)

        HybridExecutor.execute_with_lazy_outputs = recorded
    KVSessionManager._park_under_gate = park_logged
    KVSessionManager.restore_kv_from_host = restore_logged
    original_report = DjinnServer._handle_resource_report

    whole_run = os.environ.get("PILOT_MEMORY_SNAPSHOT")
    if whole_run:
        # Diagnostic: allocation history for the whole run; every resource
        # report pickles a snapshot of live allocations with their stacks.
        torch.cuda.memory._record_memory_history(max_entries=300_000)

    async def report(server, request):
        result = await original_report(server, request)
        if whole_run:
            import pickle
            torch.cuda.synchronize()
            with open(whole_run, "wb") as f:
                pickle.dump(torch.cuda.memory._snapshot(), f)
        from djinn.server.host_swap_pool_v2 import peek_swap_pool
        from djinn.server import copy2d
        try:
            from djinn.server import transfer_chunks
            chunks = dict(transfer_chunks.STATS)
        except ImportError:
            chunks = None
        pool = peek_swap_pool()
        try:
            # nsweep_20261206: captures stayed on the GPU unnoticed; report persistent-state
            # residency (resident vs parked bytes, host tier use) beside the KV pool.
            from djinn.server.persistent_state_store import peek_persistent_state_store
            store = peek_persistent_state_store()
            persistent = None if store is None else {
                k: v for k, v in store.stats().items()
                if k in ("entries", "sessions", "resident_states", "parked_states", "resident_bytes",
                         "parked_bytes", "pinned_parked_bytes", "host_capacity_bytes",
                         "host_reserved_bytes", "max_host_reserved_bytes", "borrow_restores")}
        except Exception as exc:  # noqa: BLE001 - diagnostics must never fail a report
            persistent = {"error": repr(exc)[:200]}
        try:
            from djinn.server.memory_wait import peek_memory_wait_queue
            queue = peek_memory_wait_queue()
            waits = None if queue is None else dict(queue.stats)
        except ImportError:
            waits = None
        result["pilot"] = {"persistent_state": persistent, "memory_wait": waits, "transfer_chunks": chunks, "copy2d": {"copies": copy2d.STATS["copies"], "fallback": dict(copy2d.STATS["fallback"]),
                                      "enabled": copy2d.enabled()},"allocated": int(torch.cuda.memory_allocated(0)),
                           "reserved": int(torch.cuda.memory_reserved(0)),
                           "device_free": int(torch.cuda.mem_get_info(0)[0]),
                           "swap_pool": pool.get_stats() if pool is not None else None,
                           "host_memory": {k: v for k, v in torch.cuda.host_memory_stats().items()
                                           if k.startswith(("allocated_bytes", "reserved_bytes"))}}
        # At N=128 the whole report exceeds the RPC's 10 MiB metadata limit and the reply fails
        # (final_h100 DF-128: "Metadata too large"), so the worker also writes the parts the
        # harness reads to a file (J, 7 Dec).
        out = os.environ.get("PILOT_RESOURCE_REPORT")
        if out:
            try:
                with open(out + ".tmp", "w") as f:
                    json.dump({k: result.get(k) for k in ("pressure_park", "pilot")}, f, indent=1, default=str)
                os.replace(out + ".tmp", out)
            except Exception:  # noqa: BLE001 - diagnostics must never fail a report
                pass
        return result

    DjinnServer._handle_resource_report = report


def install_guard_log():
    """parkyield7b (C1): one row per GPU-guard entry and per guard yield.

    Harness-side observer, no Djinn source change. Times are CLOCK_MONOTONIC
    ns, the clock the clients log. Callers resolve these names at call time
    (function-level imports), so replacing the module attributes is enough for
    the forward, park, restore and owned-phase paths the pilot uses.
    """
    path = os.environ.get("PILOT_GUARD_LOG")
    if not path:
        return
    import contextlib
    from djinn.server import gpu_serialization as gs
    log = open(path, "a", buffering=1)
    guard_lock = threading.Lock()
    original, original_yield = gs.gpu_execution_guard, gs.yield_gpu_guard

    def write(row):
        with guard_lock:
            log.write(json.dumps(row) + "\n")

    @contextlib.asynccontextmanager
    async def logged(*, phase="unknown", timeout_seconds=None):
        requested, acquired = time.monotonic_ns(), None
        task = id(asyncio.current_task())
        try:
            async with original(phase=phase, timeout_seconds=timeout_seconds):
                acquired = time.monotonic_ns()
                yield
        finally:
            write({"k": "g", "task": task, "phase": phase, "req": requested, "acq": acquired,
                   "rel": time.monotonic_ns()})

    async def logged_yield(**kwargs):
        released = time.monotonic_ns()
        result = await original_yield(**kwargs)
        if result[0] is not None:
            write({"k": "y", "task": id(asyncio.current_task()), "rel": released, "acq": time.monotonic_ns()})
        return result

    gs.gpu_execution_guard, gs.yield_gpu_guard = logged, logged_yield


def install_transfer_probe():
    """parkhead7b: time the parts of a KV transfer on its thread (harness only).

    One row per event in transfer-probe.jsonl, CLOCK_MONOTONIC ns. ``tid`` is
    the thread id; a transfer runs on one thread and the GPU guard is
    exclusive, so rows join to guard-log rows by time.
    """
    path = os.environ.get("PILOT_TRANSFER_PROBE")
    if not path:
        return
    from djinn.server import host_swap_pool_v2 as pools, transfer_chunks as chunks
    log = open(path, "a", buffering=1)
    probe_lock = threading.Lock()

    def write(row):
        row["tid"] = threading.get_ident()
        with probe_lock:
            log.write(json.dumps(row) + "\n")

    def timed(name, function):
        @functools.wraps(function)
        def wrapper(self, *args, **kwargs):
            start = time.monotonic_ns()
            try:
                return function(self, *args, **kwargs)
            finally:
                write({"k": name, "t0": start, "t1": time.monotonic_ns(),
                       "session": args[0] if args and isinstance(args[0], str) else None})
        return wrapper

    pools.HostSwapPool.allocate_and_swap = timed("park", pools.HostSwapPool.allocate_and_swap)
    pools.HostSwapPool.restore_and_copy = timed("restore", pools.HostSwapPool.restore_and_copy)
    before = chunks.ChunkYield.before_copy

    @functools.wraps(before)
    def before_copy(self, nbytes, stream=None):
        if not getattr(self, "_probe_first", False):
            self._probe_first = True
            write({"k": "first_copy", "t0": time.monotonic_ns(), "hook": id(self)})
        return before(self, nbytes, stream)

    complete = chunks.ChunkYield._complete_chunk

    def complete_chunk(stream):
        start = time.monotonic_ns()
        try:
            return complete(stream)
        finally:
            write({"k": "chunk_sync", "t0": start, "t1": time.monotonic_ns()})

    ask = chunks.ChunkYield._ask_to_yield

    @functools.wraps(ask)
    def ask_to_yield(self):
        start = time.monotonic_ns()
        try:
            return ask(self)
        finally:
            write({"k": "ask", "t0": start, "t1": time.monotonic_ns(), "hook": id(self)})

    chunks.ChunkYield.before_copy = before_copy
    chunks.ChunkYield._complete_chunk = staticmethod(complete_chunk)
    # bounded7b: with an in-flight bound the transfer waits through
    # _timed_wait(event, reason): "bound" (limit) or "drain" (before a yield).
    if hasattr(chunks.ChunkYield, "_timed_wait"):
        timed_wait = chunks.ChunkYield._timed_wait

        @functools.wraps(timed_wait)
        def logged_wait(self, event, reason="bound"):
            start = time.monotonic_ns()
            try:
                return timed_wait(self, event, reason)
            finally:
                write({"k": "chunk_sync" if reason == "drain" else "bound_wait",
                       "t0": start, "t1": time.monotonic_ns()})

        chunks.ChunkYield._timed_wait = logged_wait
    chunks.ChunkYield._ask_to_yield = ask_to_yield


def install_request_log():
    """harness1: per-request server timestamps (harness only, no source change).

    conn: DjinnServer._handle_connection entry (the loop picked up the
    connection) and exit (reply written, connection done). exec:
    _handle_execute_model entry/exit with the session id. CLOCK_MONOTONIC ns.
    """
    path = os.environ.get("PILOT_REQUEST_LOG")
    if not path:
        return
    from djinn.server.server import DjinnServer
    log = open(path, "a", buffering=1)
    request_lock = threading.Lock()

    def write(row):
        with request_lock:
            log.write(json.dumps(row) + "\n")

    connection = DjinnServer._handle_connection

    @functools.wraps(connection)
    async def handle_connection(self, reader, writer):
        start = time.monotonic_ns()
        try:
            return await connection(self, reader, writer)
        finally:
            write({"k": "conn", "t0": start, "t1": time.monotonic_ns()})

    execute = DjinnServer._handle_execute_model

    @functools.wraps(execute)
    async def handle_execute(self, request):
        start = time.monotonic_ns()
        sid = request.get("_session_id") or request.get("session_id")
        try:
            return await execute(self, request)
        finally:
            write({"k": "exec", "session": sid, "t0": start, "t1": time.monotonic_ns()})

    DjinnServer._handle_connection = handle_connection
    DjinnServer._handle_execute_model = handle_execute


def install_public_trace():
    """Diagnostic (share_a40 amendment 2): why a declared public opening is or is not shared.
    PILOT_PUBLIC_TRACE=<jsonl>: one row per public_prefix.match / execution_key call with the
    inputs each condition reads, and the public-prefix fields of each model-step reply."""
    out = os.environ.get("PILOT_PUBLIC_TRACE")
    if not out:
        return
    from djinn.server import public_prefix
    from djinn.server.server import DjinnServer
    lock = threading.Lock()

    def log(row):
        with lock, open(out, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
    match, key = public_prefix.match, public_prefix.execution_key

    def traced_match(path, request):
        result = match(path, request)
        ids = (request.get("inputs") or {}).get("input_ids")
        step = request.get("_model_step_record")
        log({"fn": "match", "hit": result is not None, "fingerprint": request.get("fingerprint"),
             "phase": request.get("_execution_phase"), "reduction": request.get("_logits_reduction"),
             "inputs": sorted(request.get("inputs") or {}), "hold": request.get("_v1_hold") is not None,
             "base_version": getattr(getattr(step, "identity", None), "base_version", None),
             "session_prompt": request.get("_session_prompt", "delta"),
             "ids": None if not torch.is_tensor(ids) else [str(ids.device), str(ids.dtype), list(ids.shape)],
             "flags": [k for k in ("_kv_probe", "_activation_directives", "_continuation", "_capture_attempt",
                                   "_stage", "_state_handle", "_generation_response", "use_generate",
                                   "_session_finalize", "_stage_options") if request.get(k)]})
        return result

    def traced_key(public_id, model, device):
        result = key(public_id, model, device)
        if result is None:
            from torch.nn.modules import module
            ident = getattr(model, "_djinn_placement_identity", None)
            log({"fn": "execution_key", "ok": False, "type": type(model).__name__, "device": device,
                 "ident": sorted(ident) if isinstance(ident, dict) else ident,
                 "use_cache": model.config.use_cache, "training": model.training,
                 "global_hooks": bool(module._global_forward_hooks or module._global_forward_pre_hooks),
                 "hooked": [n for n, m in model.named_modules()
                            if m._forward_hooks or m._forward_pre_hooks][:5]})
        else:
            log({"fn": "execution_key", "ok": True})
        return result
    public_prefix.match, public_prefix.execution_key = traced_match, traced_key
    protect, opening_cls = public_prefix.protect_opening, public_prefix.ResidentOpening

    def traced_protect(plan, hit, prefix_bytes, *, physical=False):
        kw = dict(plan.reservation_kwargs)
        result = protect(plan, hit, prefix_bytes, physical=physical)
        log({"fn": "protect_opening", "ok": result, "hit": hit is not None,
             "owners": getattr(hit, "owners", None), "require_next": kw.get("require_next"),
             "next_turn": "next_turn" in kw, "physical": physical, "prefix_bytes": prefix_bytes})
        return result

    class TracedOpening(opening_cls):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            log({"fn": "ResidentOpening", "length": a[3] if len(a) > 3 else None})
    public_prefix.protect_opening, public_prefix.ResidentOpening = traced_protect, TracedOpening
    original = DjinnServer._execute_model_steps

    async def steps(self, request, parked=None):
        reply = await original(self, request, parked)
        if request.get("_execution_phase") in ("prefill", "llm_prefill"):
            fields = reply if isinstance(reply, dict) else {}
            metrics = fields.get("metrics") if isinstance(fields.get("metrics"), dict) else {}
            log({"fn": "reply", "session": request.get("session_id"), "status": fields.get("status"),
                 **{k: metrics.get(k, fields.get(k))
                    for k in ("public_prefix_hit", "public_prefix_private_fallback")},
                 "keys": sorted(fields)[:40]})
        return reply
    DjinnServer._execute_model_steps = steps


def main():
    # Tier 1: under host pressure the kernel kills this worker before other users.
    with open("/proc/self/oom_score_adj", "w") as stream:
        stream.write("1000")
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    Path(os.environ["PILOT_WORKER_META"]).write_text(json.dumps(
        {"affinity": sorted(os.sched_getaffinity(0)), "torch_threads": torch.get_num_threads()}) + "\n")
    install()
    install_guard_log()
    install_transfer_probe()
    install_request_log()
    install_public_trace()
    from djinn.server.server_main import main as server_main
    import loop_monitor

    async def serve():
        loop_monitor.start(os.environ.get("PILOT_LOOP_LAG"))   # harness1: worker loop stalls
        await server_main()

    asyncio.run(serve())


if __name__ == "__main__":
    main()
