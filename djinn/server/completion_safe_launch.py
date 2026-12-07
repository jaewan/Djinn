"""Opt-in model launch on a thread, with completion owned by the caller task.

This is a single-GPU, serialized known-roster facility. It does not transfer
asyncio guard/placement ownership to the thread or introduce a work scheduler.
A failed terminal fence permanently stops guarded GPU work in this process:
unknown completion cannot authorize releasing/reusing the affected storage.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import contextlib
from dataclasses import dataclass
import logging
import math
import os
import re
import threading
import time
from typing import Any, Callable

import torch

logger = logging.getLogger(__name__)


class GpuCompletionUnknown(RuntimeError):
    """Issued work could not be joined; worker restart is required."""

    def __init__(self, message, *, launch_error=None, completion_error=None):
        super().__init__(f"GPU_COMPLETION_UNKNOWN: {message}; worker restart required")
        self.launch_error = launch_error
        self.completion_error = completion_error


_fault_lock = threading.Lock()
_completion_fault = None
_quarantine = []
_overdue_fences = []
# A worker process already serializes GPU ownership. Give opt-in CUDA launches
# one stable submission thread independent of metadata and transport work in
# the loop's default pool. The executor starts its thread on first use.
_cuda_submission_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="djinn-cuda-submission")


_WATCHDOG_DEFAULT_SECONDS = 300.0
_WATCHDOG_MAX_SECONDS = 86400.0
_watchdog_env_warned = False


def gpu_fence_watchdog_seconds() -> float:
    """Watchdog budget; a malformed setting degrades to the default, loudly.

    The watchdog is observational. Refusing every retained-output request over
    a typo in an env var would turn a reporting aid into an outage.
    """
    global _watchdog_env_warned
    raw = os.environ.get("DJINN_GPU_FENCE_WATCHDOG_SECONDS", str(_WATCHDOG_DEFAULT_SECONDS))
    try:
        value = float(raw)
        # Finite and bounded: ``inf`` overflowed the condition wait and killed
        # the watchdog thread for the rest of the process, and ``nan`` made
        # every fence overdue at once. A day is already absurd for a fence.
        if not math.isfinite(value) or value <= 0 or value > _WATCHDOG_MAX_SECONDS:
            raise ValueError("must be finite, positive and at most a day")
        _watchdog_env_warned = False
        return value
    except ValueError as exc:
        if not _watchdog_env_warned:
            _watchdog_env_warned = True
            logger.error(
                "DJINN_GPU_FENCE_WATCHDOG_SECONDS=%r is invalid (%s); using %.0f s",
                raw, exc, _WATCHDOG_DEFAULT_SECONDS)
        return _WATCHDOG_DEFAULT_SECONDS


def overdue_gpu_fences() -> list:
    """Terminal fences that have outrun their budget and not yet returned.

    A fence that has simply not finished is neither success nor loss, so it is
    reported separately from ``_completion_fault``: an overdue entry must not
    make ``assert_gpu_completion_known`` refuse work, because the usual cause is
    a long kernel rather than a lost one.
    """
    with _fence_watchdog_thread._cv:
        return list(_overdue_fences)


class _FenceWatchdog:
    """One daemon thread that reports every over-budget terminal fence.

    The first version armed a ``threading.Timer`` per fence -- a thread per
    request under load, most of which do nothing but wait to be cancelled. One
    thread with a heap of deadlines gives the same observable behaviour at a
    fixed cost, and a fence that returns simply drops its entry.
    """

    def __init__(self):
        self._cv = threading.Condition()
        self._heap = []          # (deadline, seq, record)
        self._live = {}          # seq -> record, present while armed
        self._seq = 0
        self._thread = None

    def arm(self, record, deadline):
        import heapq
        with self._cv:
            self._seq += 1
            seq = self._seq
            self._live[seq] = record
            heapq.heappush(self._heap, (deadline, seq, record))
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="djinn-gpu-fence-watchdog", daemon=True)
                self._thread.start()
            self._cv.notify()
            return seq

    def disarm(self, seq, record=None):
        with self._cv:
            self._live.pop(seq, None)   # the heap entry is skipped when popped
            if record is not None:
                # Marked under the same lock the firing path checks, so a fence
                # that returns in the gap between "popped from the heap" and
                # "appended as overdue" cannot leak a stale overdue entry.
                record["returned"] = True
                # BY IDENTITY, never by equality: these are plain dicts, and two
                # fences with the same label and budget that go overdue together
                # compare equal. `remove()` would then evict whichever came
                # first -- reporting a hang against the wrong request while the
                # genuinely hung one silently disappeared from the report.
                for index, pending in enumerate(_overdue_fences):
                    if pending is record:
                        del _overdue_fences[index]
                        return True
        return False

    def _run(self):
        import heapq
        while True:
            try:
                with self._cv:
                    while not self._heap:
                        self._cv.wait()
                    deadline, seq, record = self._heap[0]
                    now = time.monotonic()
                    if seq not in self._live:
                        heapq.heappop(self._heap)
                        continue
                    if deadline > now:
                        # Bounded wait: an absurd deadline must never overflow
                        # the condition wait and take the thread with it.
                        self._cv.wait(min(deadline - now, 3600.0))
                        continue
                    heapq.heappop(self._heap)
                    self._live.pop(seq, None)
                    if record.get("returned"):
                        continue
                    _overdue_fences.append(record)
                self._fire(record)
            except Exception:  # pragma: no cover - defensive; the thread must live
                logger.exception("GPU fence watchdog iteration failed; continuing")
                time.sleep(0.05)

    @staticmethod
    def _fire(record):
        logger.error(
            "GPU terminal fence for %s has been outstanding for more than %.1f s. "
            "Issued work cannot be cancelled, so it is still being waited on and "
            "its owners are retained; this is a report, not a recovery.",
            record["label"], record["budget_seconds"],
        )


_fence_watchdog_thread = _FenceWatchdog()


@contextlib.contextmanager
def _fence_watchdog(label):
    """Make an over-budget terminal fence observable without abandoning it.

    ``torch.cuda.synchronize`` takes no timeout and the thread that calls it is
    deliberately uninterruptible, so a genuinely hung kernel blocked here
    forever: it never raised, so it never reached the quarantine path, and the
    worker neither recovered nor reported. Nothing here changes that the fence
    must be waited out -- no launched kernel can be cancelled -- but the shared
    watchdog thread can at least record and log that it is overdue, which turns
    a silent hang into a visible one.
    """
    budget = gpu_fence_watchdog_seconds()
    started = time.monotonic()
    record = {"label": str(label), "started_monotonic": started,
              "budget_seconds": budget}
    seq = _fence_watchdog_thread.arm(record, started + budget)
    try:
        yield record
    finally:
        if _fence_watchdog_thread.disarm(seq, record):
            logger.warning(
                "GPU terminal fence for %s returned after %.1f s",
                record["label"], time.monotonic() - started,
            )


if os.environ.get("DJINN_GIL_SWITCH_INTERVAL_MS"):
    # Opt-in: with the launch thread, Python dispatch of a forward holds the GIL
    # and yields it only every switch interval (5 ms by default); the event loop
    # then waits that long for each reply step. A shorter interval hands it over sooner.
    import sys as _sys
    _sys.setswitchinterval(float(os.environ["DJINN_GIL_SWITCH_INTERVAL_MS"]) / 1000.0)


def launch_thread_enabled():
    """General launch thread (ARCHITECTURE_20261130 step 3): ordinary model
    executions launch on a worker thread while the guard-owning asyncio task
    stays in charge, without the ring-turnover profile."""
    return os.environ.get("DJINN_LAUNCH_THREAD", "0") == "1"


def offloop_enabled():
    return os.environ.get("DJINN_OFFLOOP_MODEL_LAUNCH", "0") == "1" or launch_thread_enabled()


def assert_gpu_completion_known():
    """Cheap process fault gate, including for already queued guard entrants."""
    with _fault_lock:
        fault = _completion_fault
    if fault is not None:
        raise GpuCompletionUnknown(str(fault), completion_error=fault) from fault


def mark_gpu_completion_unknown(error, *, owners=()):
    """Poison admission before a failed terminal fence releases exclusion.

    Call inside the GPU guard (including its joined worker). Retain explicit
    storage owners and the exception frames, which may own partially produced
    buffers. A later queued guard entrant must refuse before touching storage.
    """
    global _completion_fault
    with _fault_lock:
        if _completion_fault is None:
            _completion_fault = error
        _quarantine.append((owners, error))
    raise GpuCompletionUnknown(
        "terminal synchronization failed", completion_error=error) from error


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
    if (launch_thread_enabled() and os.environ.get("DJINN_OFFLOOP_MODEL_LAUNCH", "0") != "1"
            and os.environ.get("DJINN_ENABLE_RING_TURNOVER", "0") != "1"):
        # General launch thread: weights are resident (no ring side-stream
        # copies). Inputs outside the qualified subset stay inline rather than
        # being refused: activation directives and continuations run hooks and
        # store publications that assume the loop thread; lazy outputs and
        # named projections are not qualified off-loop here.
        if not gpu_guard_owned_by_current_task():
            raise RuntimeError("OFFLOOP_GPU_GUARD_REQUIRED: caller task must own GPU guard")
        assert_gpu_completion_known()
        projection = (inputs.get("_generation_params") or {}).get("generation_projection", "full")
        # Activation directives qualify (DJINN_LAUNCH_THREAD_ACTIVATIONS=1, the
        # default under the launch thread): their hooks are installed and removed
        # inside the launch function, the module-owner table and the state store
        # are thread-locked, request authority rides the copied context, and this
        # task keeps the GPU guard until the worker has joined, so no other
        # forward or hook owner can interleave. Session close waits on the
        # off-loop request scope. Continuations stay inline.
        directives_ok = os.environ.get("DJINN_LAUNCH_THREAD_ACTIVATIONS", "1") == "1"
        return not (return_lazy
                    or (inputs.get("_activation_directives") is not None and not directives_ok)
                    or inputs.get("_continuation") is not None or projection != "full")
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
    projection = (inputs.get("_generation_params") or {}).get("generation_projection", "full")
    projected_profile = (projection == "qwen2_last_position_v1"
                         and os.environ.get("DJINN_OFFLOOP_QWEN2_PROJECTION", "0") == "1")
    if (return_lazy or inputs.get("_activation_directives") is not None
            or inputs.get("_continuation") is not None
            or (projection != "full" and not projected_profile)):
        raise RuntimeError(
            "OFFLOOP_INPUT_UNSUPPORTED: initial profile supports concrete outputs "
            "and ordinary full-projection forward/generation only")
    if projected_profile:
        # Validate before placement. The parent retains the GPU guard until the
        # worker has removed scoped hooks and joined every issued operation.
        from .generation_projection import validate_generation_projection_request
        validate_generation_projection_request(model, inputs['_generation_params'])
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


async def await_uninterruptibly(awaitable, *, reraise_deferred=True):
    """Drive ``awaitable`` to completion even if this task is cancelled meanwhile.

    For mandatory cleanup only. A release that hands back an accounting charge
    cannot be abandoned: a cancellation landing on it strands the reservation
    while the close that delivered the cancellation still reports success.

    Every cancellation that arrives while the work is in flight is *deferred*.
    With ``reraise_deferred`` (the default) the last one is re-raised once the
    work completes, chained to the work's own failure if it had one -- the
    caller was cancelled and must still observe that. With
    ``reraise_deferred=False`` the caller has declared that something better is
    already propagating (a genuine execution error outranks a cancellation that
    happened to coincide with its cleanup): this mode never raises, logs any
    cleanup failure, and acknowledges every absorbed cancellation with
    ``uncancel()`` so no residual count is left for an enclosing scope.

    The awaitable runs in a NEW task. Never wrap a callee that reads
    ``asyncio.current_task()`` for identity -- a close path that excludes "the
    request's own task" from what it cancels will see the helper's task
    instead, miss the exclusion, and cancel and join itself under a shield that
    absorbs the cancel. Thread the real task through explicitly in that case.

    Only ``Exception`` is absorbed from the shield. ``GeneratorExit`` and
    ``KeyboardInterrupt`` must propagate: catching ``BaseException`` here once
    swallowed the ``GeneratorExit`` that ``close()`` throws at loop teardown and
    re-entered the await, which Python reports as "coroutine ignored
    GeneratorExit". The task's own failure is read from ``task.exception()``
    afterwards, so nothing is lost by narrowing.
    """
    current = asyncio.current_task()
    counts = current is not None and hasattr(current, "cancelling")
    baseline = current.cancelling() if counts else 0
    task = asyncio.ensure_future(awaitable)
    deferred = []
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            if task.cancelled():
                # A third party cancelled the wrapped work; shield surfaces
                # that as CancelledError at this await, but the *caller* was
                # not cancelled. Filing it as a caller cancel raised into a
                # caller that a TaskGroup would then discard as a cancelled
                # child, or consumed an uncancel() that belonged to a real
                # cancel. The loop exits now that the task is done.
                continue
            deferred.append(exc)
        except Exception:
            pass  # the task failed; the loop exits now that it is done
    if task.cancelled():
        failure = RuntimeError("uninterruptible cleanup was cancelled by a third party")
    else:
        failure = task.exception()
    # Acknowledge cancel *requests*, not delivered exceptions: several
    # cancel() calls in one loop pass deliver one CancelledError but each
    # increments the task's count, and a residual count silently defeats any
    # asyncio.timeout or TaskGroup already open around this call.
    requested = (current.cancelling() - baseline) if counts else len(deferred)
    if requested < len(deferred):
        requested = len(deferred)

    if not reraise_deferred:
        if counts:
            for _ in range(requested):
                current.uncancel()
        if failure is not None:
            logging.getLogger(__name__).error(
                "Uninterruptible cleanup failed while a prior error was in flight; "
                "keeping the prior error: %r", failure)
            return None
        return task.result()

    if requested:
        exc = deferred[-1] if deferred else asyncio.CancelledError()
        if failure is not None:
            logging.getLogger(__name__).error(
                "Uninterruptible cleanup failed while a cancellation was pending: %r",
                failure)
            exc.__cause__ = failure
        raise exc
    if failure is not None:
        raise failure
    return task.result()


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
        except Exception:
            # Only the task's own failure, read back below. GeneratorExit must
            # propagate: absorbing it re-entered the await and then read an
            # unfinished future ("Result is not set").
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


class LaunchThreadStateChanged(RuntimeError):
    """A launched callback left a different torch default on the launch thread."""


def _restore_plain_cpu_default(expected):
    """Verify the launch thread still has a plain CPU default; restore and refuse if not."""
    from torch.overrides import _get_current_function_mode_stack
    if not _get_current_function_mode_stack() and torch.get_default_device() == expected:
        return
    torch.set_default_device(None)
    # torch 2.8 leaves device_context=None behind, which get_default_device()
    # then dereferences; the thread-local's absence is the pristine state.
    context = getattr(torch, "_GLOBAL_DEVICE_CONTEXT", None)
    if context is not None and hasattr(context, "device_context"):
        del context.device_context
    from torch.overrides import _pop_mode
    while _get_current_function_mode_stack():
        _pop_mode()
    raise LaunchThreadStateChanged(
        "LAUNCH_THREAD_STATE_CHANGED: the model callback changed the thread's default "
        "device or left a torch function mode; restored and refused")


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
    # Capture only the selected CUDA device's stream. CPU work must not acquire
    # a CUDA context merely because a GPU is visible, and the caller's ambient
    # device may differ from the explicit launch device.
    cuda_stream: Any = None

    @classmethod
    def capture(cls, cuda_device=None):
        # Failure to capture an explicit stream is a refusal before submission,
        # never permission to launch on an unordered worker-default stream.
        stream = (torch.cuda.current_stream(cuda_device)
                  if cuda_device is not None else None)
        return cls(
            torch.is_grad_enabled(), torch.is_inference_mode_enabled(),
            torch.get_default_device(), torch.is_autocast_enabled("cpu"),
            torch.get_autocast_dtype("cpu"), torch.is_autocast_enabled("cuda"),
            torch.get_autocast_dtype("cuda"), torch.is_autocast_cache_enabled(),
            stream)

    @contextlib.contextmanager
    def activate(self, cuda_device, *, cpu_default_is_immutable=False):
        with contextlib.ExitStack() as stack:
            if cuda_device is not None:
                stack.enter_context(torch.cuda.device(cuda_device))
            if self.cuda_stream is not None:
                # launch() may still enter a stream of its own inside this; that
                # is the documented arrangement and overriding here is harmless.
                stack.enter_context(torch.cuda.stream(self.cuda_stream))
            # Bounded tensor operators cannot mutate the persistent default.
            # Avoid installing a TorchFunctionMode over every metadata access
            # only for that explicit contract and a plain CPU worker context.
            # General model callbacks retain the original full restoration.
            from torch.overrides import _get_current_function_mode_stack
            plain_cpu = (
                self.default_device.type == "cpu"
                and self.default_device.index is None
                and not _get_current_function_mode_stack()
                and torch.get_default_device() == self.default_device
            )
            # A DeviceContext mode puts every torch call of the forward through
            # Python dispatch (about 2.4 ms on a GPT-2 small forward). With a
            # plain CPU default already in force on this thread there is nothing
            # to propagate; only restoration after a callback that changes the
            # thread default remains. Callers with the explicit immutable
            # contract skip the check; otherwise it is verified on exit and a
            # changed thread default fails the launch after being restored
            # (DJINN_LAUNCH_DEVICE_MODE=1 restores the always-install policy).
            if plain_cpu and os.environ.get("DJINN_LAUNCH_DEVICE_MODE", "0") != "1":
                if not cpu_default_is_immutable:
                    stack.callback(_restore_plain_cpu_default, self.default_device)
            else:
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


_completed_launch_proof = object()


def completion_cleanup_allowed(error=None) -> bool:
    """Check terminal error identity without granting a completion proof."""
    with _fault_lock:
        if _completion_fault is not None:
            return False
    pending, seen = ([error] if error is not None else []), set()
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, GpuCompletionUnknown):
            return False
        pending.extend(x for x in (item.__cause__, item.__context__) if x is not None)
        if isinstance(item, BaseExceptionGroup):
            pending.extend(item.exceptions)
    return True


def release_completed_error_frames(error: BaseException, *, completion_proven=False) -> bool:
    """Release logged, terminal errors only after this helper proved completion.

    The server calls this after translating the error to text, never while a
    caller may need its traceback. Exception/traceback/outcome cycles otherwise
    retain failed-forward GPU temporaries until cyclic GC. Unknown completion
    deliberately retains all owners in quarantine and must not take this path.
    A caller that just joined its terminal fence may also pass
    ``completion_proven=True`` for subsequent metadata/publication failures,
    but only while it still owns GPU exclusion. This is an internal custody
    assertion, not permission to infer completion from a healthy fault gate.
    """
    if type(completion_proven) is not bool or not completion_cleanup_allowed(error):
        return False
    if completion_proven:
        from .gpu_serialization import gpu_guard_owned_by_current_task
        if not gpu_guard_owned_by_current_task():
            return False
    elif getattr(error, '_djinn_completed_launch_proof', None) is not _completed_launch_proof:
        return False
    import traceback
    pending, seen = [error], set()
    # Inspect the chain before mutating anything; unknown completion anywhere
    # makes this conservative cleanup ineligible.
    chain = []
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item)); chain.append(item)
        if isinstance(item, GpuCompletionUnknown):
            return False
        pending.extend(x for x in (item.__cause__, item.__context__) if x is not None)
        if isinstance(item, BaseExceptionGroup):
            pending.extend(item.exceptions)
    error.__dict__.pop('_djinn_completed_launch_proof', None)
    for item in chain:
        traceback.clear_frames(item.__traceback__)
        item.__traceback__ = None
        item.__cause__ = None
        item.__context__ = None
    return True


@dataclass
class _Outcome:
    value: Any = None
    launch_error: BaseException | None = None
    completion_error: BaseException | None = None


async def join_inline_launch_error(error, synchronize, *, cuda_device=None):
    """Join an already-failed inline launch before granting terminal cleanup.

    The caller still owns the GPU guard, placement and request. The worker only
    carries the original exception to the existing completion protocol; it does
    not execute the model again. Failed fences retain its traceback owners in
    quarantine. A new cancellation propagates after the fence, as usual.
    """
    def carry_error():
        raise error

    try:
        await run_completion_safe(carry_error, synchronize, cuda_device=cuda_device)
    except BaseException as outcome:
        if outcome is not error:
            raise


async def run_completion_safe(
    launch: Callable, synchronize: Callable, *, cuda_device=None,
    cpu_default_is_immutable=False, dedicated_cuda_executor=False,
):
    """Launch and join its terminal fence despite repeated caller cancellation.

The caller must keep its placement lease and reservation around this await.
Only the synchronous launch callable executes in the thread. ContextVars and
explicit PyTorch thread state are copied; arbitrary application thread-locals
are outside this selected profile. The CUDA compute stream belongs to launch.
``cpu_default_is_immutable`` is a route contract, not a general speed switch:
the callable must not change the persistent PyTorch default device. Only the
bounded native-tensor route opts in; other callers retain full device scoping.
``dedicated_cuda_executor`` routes CUDA work through the worker's submission
thread. The caller task continues to own the guard, context and terminal join.
"""
    from .gpu_serialization import gpu_guard_owned_by_current_task
    if not gpu_guard_owned_by_current_task():
        raise RuntimeError("OFFLOOP_GPU_GUARD_REQUIRED: caller task must own GPU guard")
    assert_gpu_completion_known()
    try:
        state = _TorchThreadState.capture(cuda_device)
    except BaseException as error:
        # No worker or user launch exists yet. This is the same explicit
        # no-launch retirement proof as eager preparation/preflight refusal.
        if completion_cleanup_allowed(error):
            try:
                error._djinn_completed_launch_proof = _completed_launch_proof
            except Exception:
                pass
        raise
    # Resolve unindexed ``cuda`` in the caller. A fresh worker thread has its
    # own current device, including again after the launch scope restores it.
    cuda_device = state.cuda_stream.device if state.cuda_stream is not None else None

    def worker():
        global _completion_fault
        outcome = _Outcome()
        try:
            with state.activate(cuda_device, cpu_default_is_immutable=cpu_default_is_immutable):
                outcome.value = launch()
        except BaseException as exc:
            outcome.launch_error = exc
        # Always attempt the explicit fence, including after partial launch and
        # thread-state setup failure. No cancellation can interrupt this thread.
        try:
            with torch.cuda.device(cuda_device) if cuda_device is not None else contextlib.nullcontext():
                with _fence_watchdog(cuda_device):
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

    from .owned_thread import run_owned_thread, run_owned_thread_in
    if dedicated_cuda_executor and cuda_device is not None:
        outcome, cancellation = await run_owned_thread_in(_cuda_submission_executor, worker)
    else:
        outcome, cancellation = await run_owned_thread(worker)
    if outcome.completion_error is not None:
        error = GpuCompletionUnknown(
            "terminal synchronization failed", launch_error=outcome.launch_error,
            completion_error=outcome.completion_error)
        error.cancellation = cancellation
        raise error from outcome.completion_error
    # A completed Future or cancellation traceback can retain this frame and
    # worker's captured cells. The joined caller now owns the value; duplicate
    # launch/input captures must not outlive that custody. An inner unknown
    # completion still retains every capture, even if this outer fence passed.
    if (not completion_cleanup_allowed(outcome.launch_error)
            or not completion_cleanup_allowed(cancellation)):
        mark_gpu_completion_unknown(
            outcome.launch_error or cancellation,
            owners=(launch, synchronize, outcome, state),
        )
    launch = synchronize = state = worker = None
    if cancellation is not None:
        # A completed concurrent Future may outlive its awaiter. Discard the
        # unpublished value before raising; copying it to a local here would
        # instead retain it through the cancellation traceback.
        outcome.value = None
        try:
            cancellation._djinn_completed_launch_proof = _completed_launch_proof
        except Exception:
            pass
        raise cancellation from outcome.launch_error
    if outcome.launch_error is not None:
        outcome.value = None
        # Only the completed launch path grants permission for the terminal
        # protocol boundary to discard traceback-owned storage after logging.
        try:
            outcome.launch_error._djinn_completed_launch_proof = _completed_launch_proof
        except Exception:
            # Preserve application exception identity if it rejects metadata.
            pass
        raise outcome.launch_error
    # Transfer custody to the caller, rather than sharing it indefinitely with
    # the executor's completed _Outcome. Unknown completion returns above and
    # deliberately keeps the entire outcome in quarantine.
    value, outcome.value = outcome.value, None
    return value
