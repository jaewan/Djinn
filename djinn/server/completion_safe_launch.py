"""Opt-in model launch on a thread, with completion owned by the caller task.

This is a single-GPU, serialized known-roster facility. It does not transfer
asyncio guard/placement ownership to the thread or introduce a work scheduler.
A failed terminal fence permanently stops guarded GPU work in this process:
unknown completion cannot authorize releasing/reusing the affected storage.
"""
from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
import os
import re
import threading
from typing import Any, Callable

import torch


class GpuCompletionUnknown(RuntimeError):
    """Issued work could not be joined; worker restart is required."""

    def __init__(self, message, *, launch_error=None, completion_error=None):
        super().__init__(f"GPU_COMPLETION_UNKNOWN: {message}; worker restart required")
        self.launch_error = launch_error
        self.completion_error = completion_error


_fault_lock = threading.Lock()
_completion_fault = None
_quarantine = []


def offloop_enabled():
    return os.environ.get("DJINN_OFFLOOP_MODEL_LAUNCH", "0") == "1"


def assert_gpu_completion_known():
    """Cheap process fault gate, including for already queued guard entrants."""
    with _fault_lock:
        fault = _completion_fault
    if fault is not None:
        raise GpuCompletionUnknown(str(fault), completion_error=fault) from fault


def quarantine_if_completion_unknown(owner) -> bool:
    """Retain an outstanding owner instead of releasing its accounting."""
    with _fault_lock:
        if _completion_fault is None:
            return False
        _quarantine.append(owner)
        return True


def offloop_launch_requested(model, inputs, *, return_lazy) -> bool:
    """Refuse unsupported opt-in before placement or thread submission."""
    if not offloop_enabled():
        return False
    from .gpu_serialization import gpu_guard_owned_by_current_task
    allowed = {name.strip() for name in os.environ.get(
        "DJINN_RING_TURNOVER_ALLOWED_MODELS", "").split(",") if name.strip()}
    config = getattr(model, "config", None)
    revision = getattr(config, "_commit_hash", None)
    if (os.environ.get("DJINN_ENABLE_RING_TURNOVER", "0") != "1"
            or getattr(config, "_name_or_path", None) not in allowed
            or not isinstance(revision, str)
            or re.fullmatch(r"[0-9a-f]{40}", revision) is None
            or not gpu_guard_owned_by_current_task()):
        raise RuntimeError(
            "OFFLOOP_PROFILE_REQUIRED: known-roster immutable-revision turnover "
            "profile and task-owned GPU guard are required")
    assert_gpu_completion_known()
    if (return_lazy or inputs.get("_activation_directives") is not None
            or inputs.get("_continuation") is not None
            or (inputs.get("_generation_params") or {}).get("generation_projection", "full") != "full"):
        raise RuntimeError(
            "OFFLOOP_INPUT_UNSUPPORTED: initial profile supports concrete outputs "
            "and ordinary full-projection forward/generation only")
    return True


def offloop_session_busy(server, session_id):
    """Loop-owned request/close state; workers never call these helpers."""
    return bool(
        session_id in getattr(server, "_offloop_request_owners", {})
        or session_id in getattr(server, "_offloop_closing_sessions", {}))


@contextlib.contextmanager
def offloop_request_scope(server, session_id):
    """One explicit session owner through execution AND result publication."""
    assert_gpu_completion_known()
    if not isinstance(session_id, str) or not session_id:
        raise RuntimeError("OFFLOOP_SESSION_REQUIRED: explicit session ID required")
    if offloop_session_busy(server, session_id):
        raise RuntimeError("OFFLOOP_SESSION_BUSY: session has an active request or close")
    owners = getattr(server, "_offloop_request_owners", None)
    if owners is None:
        owners = server._offloop_request_owners = {}
    task = asyncio.current_task()
    if task is None:
        raise RuntimeError("OFFLOOP_REQUEST_TASK_REQUIRED")
    owners[session_id] = task
    try:
        yield
    finally:
        if not quarantine_if_completion_unknown((server, session_id, task)):
            del owners[session_id]


@contextlib.contextmanager
def offloop_execution_scope(server, session_id, owner):
    """Bind a QoS child to its still-live logical request for self-finalize."""
    if getattr(server, "_offloop_request_owners", {}).get(session_id) is not owner:
        raise RuntimeError("OFFLOOP_REQUEST_OWNER_STALE: delegated request is no longer live")
    task = asyncio.current_task()
    children = getattr(server, "_offloop_execution_children", None)
    if children is None:
        children = server._offloop_execution_children = {}
    children[task] = (session_id, owner)
    try:
        yield
    finally:
        if not quarantine_if_completion_unknown((server, task, owner)):
            del children[task]


async def join_owned_cleanup(cleanup):
    """Finish loop-owned accounting cleanup before returning cancellation."""
    task = asyncio.create_task(cleanup)
    cancellation = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancellation = exc
        except Exception:
            break
    result = task.result()
    if cancellation is not None:
        raise cancellation
    return result


async def close_offloop_session(server, session_id, close_body):
    """Drain a full request before destroying session state, even on cancel.

The finalizing execution may close itself; all other callers cancel/join that
session's request first. Marking closing before the first await prevents another
request or fence from entering during drain or cleanup. Existing cleanup runs
on the asyncio loop and its completion is also joined before cancellation.
"""
    assert_gpu_completion_known()
    caller = asyncio.current_task()
    owner = getattr(server, "_offloop_request_owners", {}).get(session_id)
    delegated = getattr(server, "_offloop_execution_children", {}).get(caller)
    self_closing = owner is caller or (owner is not None and delegated == (session_id, owner))
    tasks = getattr(server, "_offloop_close_tasks", None)
    if tasks is None:
        tasks = server._offloop_close_tasks = {}
    future = tasks.get(session_id)
    if future is not None and self_closing:
        # An external close is already joining this execution. A cancelled
        # execution's finally block must not await its own join through close.
        raise asyncio.CancelledError("session close already owns this execution's drain")
    if future is None:
        closing = getattr(server, "_offloop_closing_sessions", None)
        if closing is None:
            closing = server._offloop_closing_sessions = {}
        closing[session_id] = 1

        async def finish():
            try:
                cancelled = owner is not None and not self_closing
                if cancelled:
                    owner.cancel()
                    await asyncio.gather(owner, return_exceptions=True)
                # A failed CUDA fence must not allow close to destroy quarantined
                # KV, host state or references. No best-effort cleanup in this case.
                assert_gpu_completion_known()
                result = await close_body(caller)
                result["pending_executions_cancelled"] += int(cancelled)
                return result
            finally:
                del closing[session_id]
                del tasks[session_id]

        future = asyncio.create_task(finish())
        tasks[session_id] = future
    cancellation = None
    while not future.done():
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError as exc:
            cancellation = exc
        except BaseException:
            break
    try:
        result = future.result()
    except BaseException as exc:
        if cancellation is not None and not isinstance(exc, GpuCompletionUnknown):
            raise cancellation from exc
        raise
    if cancellation is not None:
        raise cancellation
    return result


@dataclass(frozen=True)
class _TorchThreadState:
    grad: bool
    inference: bool
    default_device: Any
    cpu_autocast: bool
    cpu_dtype: Any
    cuda_autocast: bool
    cuda_dtype: Any
    autocast_cache: bool

    @classmethod
    def capture(cls):
        return cls(
            torch.is_grad_enabled(), torch.is_inference_mode_enabled(),
            torch.get_default_device(), torch.is_autocast_enabled("cpu"),
            torch.get_autocast_dtype("cpu"), torch.is_autocast_enabled("cuda"),
            torch.get_autocast_dtype("cuda"), torch.is_autocast_cache_enabled())

    @contextlib.contextmanager
    def activate(self, cuda_device):
        with contextlib.ExitStack() as stack:
            if cuda_device is not None:
                stack.enter_context(torch.cuda.device(cuda_device))
            stack.enter_context(torch.device(self.default_device))
            stack.enter_context(torch.inference_mode(self.inference))
            stack.enter_context(torch.set_grad_enabled(self.grad))
            stack.enter_context(torch.autocast(
                "cpu", enabled=self.cpu_autocast, dtype=self.cpu_dtype,
                cache_enabled=self.autocast_cache))
            stack.enter_context(torch.autocast(
                "cuda", enabled=self.cuda_autocast, dtype=self.cuda_dtype,
                cache_enabled=self.autocast_cache))
            yield


@dataclass
class _Outcome:
    value: Any = None
    launch_error: BaseException | None = None
    completion_error: BaseException | None = None


async def run_completion_safe(
    launch: Callable, synchronize: Callable, *, cuda_device=None
):
    """Launch and join its terminal fence despite repeated caller cancellation.

The caller must keep its placement lease and reservation around this await.
Only the synchronous launch callable executes in the thread. ContextVars and
explicit PyTorch thread state are copied; arbitrary application thread-locals
are outside this selected profile. The CUDA compute stream belongs to launch.
"""
    from .gpu_serialization import gpu_guard_owned_by_current_task
    if not gpu_guard_owned_by_current_task():
        raise RuntimeError("OFFLOOP_GPU_GUARD_REQUIRED: caller task must own GPU guard")
    assert_gpu_completion_known()
    state = _TorchThreadState.capture()

    def worker():
        global _completion_fault
        outcome = _Outcome()
        try:
            with state.activate(cuda_device):
                outcome.value = launch()
        except BaseException as exc:
            outcome.launch_error = exc
        # Always attempt the explicit fence, including after partial launch and
        # thread-state setup failure. No cancellation can interrupt this thread.
        try:
            with torch.cuda.device(cuda_device) if cuda_device is not None else contextlib.nullcontext():
                synchronize()
        except BaseException as exc:
            outcome.completion_error = exc
            with _fault_lock:
                if _completion_fault is None:
                    _completion_fault = exc
                # Keep closures, outputs, errors/frames and all captured model,
                # input and VMU owners alive; releasing them is unsafe now.
                _quarantine.append((launch, synchronize, outcome, state))
        return outcome

    from .owned_thread import run_owned_thread
    outcome, cancellation = await run_owned_thread(worker)
    if outcome.completion_error is not None:
        error = GpuCompletionUnknown(
            "terminal synchronization failed", launch_error=outcome.launch_error,
            completion_error=outcome.completion_error)
        error.cancellation = cancellation
        raise error from outcome.completion_error
    if cancellation is not None:
        raise cancellation from outcome.launch_error
    if outcome.launch_error is not None:
        raise outcome.launch_error
    return outcome.value
