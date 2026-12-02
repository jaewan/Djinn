"""Explicit, default-disabled known-model turnover for the R9-6 research PoC.

The selected profile is serialized immutable inference through REGISTER_MODEL
and EXECUTE_MODEL with explicit session close. It is not concurrent multi-model
streaming or a security boundary for untrusted code in the worker process.
Other tensor/legacy execution protocols are refused in this opt-in profile.
"""
from __future__ import annotations

import asyncio
import os
import re
import time
from contextlib import contextmanager

from djinn.wire.transport.protocol import MessageType
from .restore_diagnostics import diagnostics as restore_diagnostics


class RingTurnoverRefused(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def enabled():
    return os.environ.get("DJINN_ENABLE_RING_TURNOVER", "0") == "1"


def _error(code, message):
    return {"status": "error", "code": code, "message": message}


_ALLOWED = frozenset({
    MessageType.REGISTER_MODEL, MessageType.EXECUTE_MODEL,
    MessageType.CLOSE_SESSION, MessageType.SIGNAL_PHASE,
    MessageType.GET_CAPABILITIES, MessageType.RESOURCE_REPORT,
    MessageType.QUERY_RESULT, MessageType.FENCE,
})
_READ_ONLY = frozenset({MessageType.GET_CAPABILITIES,
                        MessageType.RESOURCE_REPORT, MessageType.QUERY_RESULT})


@restore_diagnostics.observe_ingress
@contextmanager
def wire_request_scope(server, message_type):
    """Track requests before payload reads/queues can retain a model reference.

    The control request itself may own the GPU guard; all OTHER outstanding
    requests must finish first. Keeping tracking through response delivery is
    conservative. Async EXECUTE_MODEL is separately refused in this profile.
    """
    if not enabled():
        yield
        return
    kind = MessageType(message_type)
    if kind not in _ALLOWED:
        raise RingTurnoverRefused(
            "RING_TURNOVER_PROFILE_UNSUPPORTED",
            f"{kind.name} is outside the bounded model-turnover profile")
    if kind in _READ_ONLY:
        yield
        return
    task = asyncio.current_task()
    if task is None:
        raise RingTurnoverRefused("RING_TURNOVER_BUSY", "worker task required")
    active = getattr(server, "_ring_turnover_requests", None)
    if active is None:
        active = server._ring_turnover_requests = {}
    active[task] = active.get(task, 0) + 1
    try:
        yield
    finally:
        active[task] -= 1
        if active[task] == 0:
            del active[task]


def assert_quiescent(server, cache, fingerprint):
    """No awaits; rechecked under cache/ring locks immediately before reuse.

    Do not call cache.get_model here: its non-reentrant mutex may be held by
    retirement. Zero live sessions is intentionally stricter than per-model
    reference counting; selective retirement with live owners is not qualified.
    """
    from .gpu_serialization import gpu_guard_owned_by_current_task
    from .session_manager import get_session_manager
    from .multi_tenant import kv_session_manager
    from .persistent_state_store import peek_persistent_state_store

    if not enabled() or not gpu_guard_owned_by_current_task():
        raise RingTurnoverRefused("RING_TURNOVER_BUSY", "GPU guard ownership required")
    current = asyncio.current_task()
    if any(task is not current for task in getattr(server, "_ring_turnover_requests", {})):
        raise RingTurnoverRefused("RING_TURNOVER_BUSY", "another model/lifecycle request is outstanding")
    if any(not task.done() for task in getattr(server, "_pending_tasks", {}).values()):
        raise RingTurnoverRefused("RING_TURNOVER_BUSY", "queued execution is outstanding")

    sessions = get_session_manager()
    with sessions.lock:
        live = [key for key, lease in sessions.sessions.items()
                if getattr(lease.state, "value", lease.state) != "cleaned"
                or lease.refs or lease.reference_count or lease.cleanup_in_progress]
    if live:
        raise RingTurnoverRefused("RING_TURNOVER_BUSY", "explicitly close every session before turnover")
    kv = kv_session_manager._global_kv_session_manager
    if kv is not None and kv._sessions:
        raise RingTurnoverRefused("RING_TURNOVER_BUSY", "KV ownership remains")
    store = peek_persistent_state_store()
    if store is not None:
        with store._lock:
            if store._entries:
                raise RingTurnoverRefused("RING_TURNOVER_BUSY", "persistent state remains")
            continuation = getattr(store, "_continuation_executor", None)
            if continuation is not None and continuation._records:
                raise RingTurnoverRefused("RING_TURNOVER_BUSY", "continuation records remain")

    # Config identity is the worker-loaded model's name, not a caller's label.
    model = cache.models.get(fingerprint)
    if model is None:
        model = getattr(cache, "_retired_ring_models", {}).get(fingerprint)
    allowed = {item.strip() for item in os.environ.get(
        "DJINN_RING_TURNOVER_ALLOWED_MODELS", "").split(",") if item.strip()}
    actual = getattr(getattr(model, "config", None), "_name_or_path", None)
    if model is None or not allowed or actual not in allowed:
        raise RingTurnoverRefused("RING_TURNOVER_UNKNOWN", "model is absent or outside the configured allowlist")
    revision = getattr(model.config, "_commit_hash", None)
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise RingTurnoverRefused("RING_TURNOVER_UNKNOWN", "worker model has no resolved immutable checkpoint revision")


async def handle_control(server, request):
    """Explicit retire/reactivate over the existing registration wire envelope."""
    if not enabled():
        return _error("RING_TURNOVER_DISABLED", "explicit model turnover is disabled")
    action = request.get("model_cache_action")
    fingerprint = request.get("fingerprint")
    if (action not in {"retire", "reactivate"}
            or not isinstance(fingerprint, str) or not fingerprint):
        return _error("RING_TURNOVER_UNKNOWN", "known fingerprint and retire/reactivate action required")
    from .gpu_serialization import gpu_execution_guard, gpu_serialization_enabled
    from .model_cache_v23 import get_model_cache_v23
    if not gpu_serialization_enabled():
        return _error("RING_TURNOVER_BUSY", "serialized GPU execution is required")
    cache = get_model_cache_v23()
    started = time.perf_counter()
    # turnover_elapsed_ms spans three things the service reports as one number:
    # waiting for the process-wide GPU guard, proving quiescence, and the
    # transition itself. Record them apart -- a retirement that is mostly guard
    # wait is a scheduling observation, not a cost of retiring.
    stamps = {}
    try:
        _t = time.perf_counter()
        async with gpu_execution_guard(phase="model_turnover"):
            stamps["guard_wait_ms"] = (time.perf_counter() - _t) * 1000.0
            _t = time.perf_counter()
            validator = lambda: assert_quiescent(server, cache, fingerprint)
            validator()
            stamps["quiescence_ms"] = (time.perf_counter() - _t) * 1000.0
            # Split the transition exhaustively rather than by hypothesis: entering
            # the scope, the call itself, and leaving the scope. These three must
            # sum to transition_ms, so nothing can hide between them.
            _t = time.perf_counter()
            _exit_began = None
            with cache.ring_turnover_scope(fingerprint, assert_quiescent=validator) as permit:
                stamps["scope_enter_ms"] = (time.perf_counter() - _t) * 1000.0
                method = cache.retire_ring_model if action == "retire" else cache.reactivate_ring_model
                _m = time.perf_counter()
                from .stall_watchdog import StallWatchdog
                with StallWatchdog(f"{action}:{fingerprint[:12]}", threshold_s=5.0,
                                   period_s=3.0) as _wd:
                    receipt = method(fingerprint, permit=permit)
                stamps["method_ms"] = (time.perf_counter() - _m) * 1000.0
                stamps["stall_samples"] = len(_wd.samples)
                _exit_began = time.perf_counter()
            stamps["scope_exit_ms"] = (time.perf_counter() - _exit_began) * 1000.0
            stamps["retire_inner_ms"] = (receipt or {}).get("retire_inner_s", 0.0) * 1000.0
            stamps["retire_after_with_ms"] = (receipt or {}).get("retire_after_with_s", 0.0) * 1000.0
            stamps["retire_gc_ms"] = (receipt or {}).get("retire_epilogue_gc_s", 0.0) * 1000.0
            stamps["transition_ms"] = (time.perf_counter() - _t) * 1000.0
            stamps["scope_lock_wait_ms"] = getattr(cache, "_last_scope_lock_wait_s", 0.0) * 1000.0
            stamps["scope_lock_contention"] = getattr(cache, "_last_scope_contention", None)
            stamps["permit_build_ms"] = getattr(cache, "_permit_build_s", 0.0) * 1000.0
            stamps["permit_validate_ms"] = getattr(cache, "_permit_validate_s", 0.0) * 1000.0
            from .ring_buffer_model_cache import RING_LOCK_WAITS
            stamps["ring_lock_waits"] = list(RING_LOCK_WAITS)
            RING_LOCK_WAITS.clear()
            return {"status": "success", "fingerprint": fingerprint,
                    "action": action, "turnover": receipt, **stamps,
                    "turnover_elapsed_ms": (time.perf_counter() - started) * 1000.0}
    except RingTurnoverRefused as exc:
        return _error(exc.code, str(exc))
    except (RuntimeError, ValueError, KeyError) as exc:
        return _error("RING_TURNOVER_REFUSED", str(exc))


async def run_registration(server, request, body):
    if "model_cache_action" in request:
        return await handle_control(server, request)
    if not enabled():
        return _registration_readiness(request, await body(request))
    from .model_cache_v23 import get_model_cache_v23
    from .gpu_serialization import gpu_execution_guard, gpu_serialization_enabled
    if not gpu_serialization_enabled():
        return _error("RING_TURNOVER_BUSY", "serialized GPU execution is required")
    cache = get_model_cache_v23()
    if _poisoned(cache, request.get("fingerprint")):
        return _error("RING_TURNOVER_RESTART_REQUIRED", "partial turnover requires worker restart")
    if request.get("fingerprint") in getattr(cache, "_retired_ring_models", {}):
        return _error("RING_MODEL_RETIRED", "explicitly reactivate the retained host model")
    allowed = {item.strip() for item in os.environ.get(
        "DJINN_RING_TURNOVER_ALLOWED_MODELS", "").split(",") if item.strip()}
    if request.get("model_id") not in allowed:
        return _error("RING_TURNOVER_UNKNOWN", "registration model is outside the configured allowlist")
    revision = request.get("revision")
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        return _error("RING_TURNOVER_UNKNOWN", "turnover registration requires a full immutable checkpoint revision")
    if "weights_binary" in request or request.get("architecture_data") is not None:
        return _error("RING_TURNOVER_PROFILE_UNSUPPORTED", "only pinned HuggingFace ghost registration is qualified")
    # Registration can mutate ring views too. In this finite profile its entire
    # load/attach interval is serialized and charged as registration, never decode.
    async with gpu_execution_guard(phase="model_registration"):
        return _registration_readiness(request, await body(request))


def _registration_readiness(request, response):
    """A successful service registration names the executable incarnation."""
    if response.get('status') != 'success':
        return response
    from .model_cache_v23 import get_model_cache_v23
    identity = get_model_cache_v23().get_placement_identity(request.get('fingerprint'))
    if identity is None:
        return _error('MODEL_PLACEMENT_STALE', 'registered placement is no longer READY')
    return dict(response, placement_identity=identity)


def execution_refusal(request):
    if not enabled():
        return None
    if request.get("_async_mode"):
        return _error("RING_TURNOVER_PROFILE_UNSUPPORTED", "async model execution is outside the turnover profile")
    from .model_cache_v23 import get_model_cache_v23
    cache = get_model_cache_v23()
    if _poisoned(cache, request.get("fingerprint")):
        return _error("RING_TURNOVER_RESTART_REQUIRED", "partial turnover requires worker restart")
    if request.get("fingerprint") in getattr(cache, "_retired_ring_models", {}):
        return _error("RING_MODEL_RETIRED", "retired model requires explicit reactivation")
    return None


def _poisoned(cache, fingerprint):
    model = cache.models.get(fingerprint)
    if model is None:
        model = getattr(cache, "_retired_ring_models", {}).get(fingerprint)
    return bool(getattr(model, "_djinn_ring_turnover_failed", False))
