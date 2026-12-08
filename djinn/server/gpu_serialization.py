"""Process-wide GPU-work serialization for the single-GPU worker.

Djinn's worker serves many tenants over one GPU. HybridExecutor reuses a compute
stream; KV eviction/restoration has separate transfer streams. GPUs can overlap
compute and copies, but this implementation's shared scratch and allocation
lifetimes do not currently permit arbitrary cross-request overlap safely:

  * concurrent forwards interleave kernels over the shared VMU activation scratch;
  * an evict frees a session's KV back to the VMU allocator while another
    session's forward is being handed that same memory for activations, with the
    D2H copy still in flight -- and host_swap_pool's ``record_stream`` guards only
    protect torch's caching allocator, NOT the VMU-managed KV/weight memory.

The historical stress run observed device-side assertions disappear with
CUDA_LAUNCH_BLOCKING=1. This implicates ordering; it is not a proof that every
failure was a race or that all possible overlapping schedules are unsafe.

The current safety policy is therefore to serialize GPU work
-- forward, evict, and restore -- through one mutex, so exactly one of them touches
the GPU/VMU at a time. This module holds that single, process-wide lock, shared by
``server._execute_model_impl`` (forward) and
``kv_session_manager.evict_kv_to_host`` / ``restore_kv_from_host`` (copies).

Serialization may reduce service throughput and inflate queueing latency; no
zero-cost claim follows. Disabling ``DJINN_SERIALIZE_GPU_EXECUTION`` requires
independent lifetime/scheduling qualification, including on multi-GPU workers.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import threading
import time

from .bounded_dispatch import BoundedDispatchLock

_lock: "asyncio.Lock | None" = None
_lock_guard = threading.Lock()
_owner_task = None
logger = logging.getLogger(__name__)
# KV transfers (park/restore) may yield the guard between chunks, but only to
# other kinds of work: yielding to another transfer helps no decode.
TRANSFER_PHASES = frozenset({"kv_evict", "kv_restore"})
_priority_waiting = 0        # non-transfer tasks queued on the guard (loop thread only)


def gpu_serialization_enabled() -> bool:
    return os.environ.get("DJINN_SERIALIZE_GPU_EXECUTION", "1") not in ("0", "false", "False")


def get_gpu_execution_lock() -> asyncio.Lock:
    """Return the process-wide GPU-work lock (created lazily on first use).

    Must be called from the worker's asyncio loop; the lock binds to the running
    loop. All GPU-touching coroutines on that loop share this one instance.
    """
    global _lock
    if _lock is None:
        with _lock_guard:
            if _lock is None:
                if os.environ.get("DJINN_PARKED_PROBE") == "1":
                    _lock = BoundedDispatchLock()
                else:
                    _lock = asyncio.Lock()
    return _lock


def gpu_guard_owned_by_current_task() -> bool:
    """True only for the task inside the enabled process-wide guard.

    A locked mutex alone does not prove ownership: another task may hold it.
    Used by the opt-in quiescent model-turnover boundary, not as a security token.
    Child tasks do not inherit ownership.
    """
    try:
        task = asyncio.current_task()
    except RuntimeError:
        return False
    return bool(task is not None and task is _owner_task
                and _lock is not None and _lock.locked()
                and gpu_serialization_enabled())


async def _acquire_with_deadline(lock: asyncio.Lock, timeout_seconds: float) -> None:
    """Acquire without swallowing cancellation at the completion boundary.

    The pinned Python 3.11.0 ``wait_for`` can return a completed acquisition
    after its caller was cancelled (CPython #86296). A cancelled lease-cleanup
    task then continues forever, and server.stop() waits forever for it.

    ``wait`` propagates caller cancellation. An abandoned acquisition must be
    cancelled AND joined: it may already own the lock when cancellation or the
    deadline arrives. Release only when this acquisition returned success, never
    merely because some other task holds the lock. Uses APIs available on the
    package's older supported Python versions, not asyncio.timeout (3.11+).
    """
    task = asyncio.current_task()
    if task is None or not task.cancelling():
        if type(lock) is BoundedDispatchLock:
            # Its queue future belongs to this task. A deadline expires the
            # waiter itself, so release wakes the next owner directly.
            await lock.acquire(timeout_seconds=timeout_seconds)
            return
        waiters = getattr(lock, '_waiters', ())
        if (hasattr(lock, '_waiters') and not lock.locked()
                and (not waiters or all(w.cancelled() for w in waiters))):
            await lock.acquire()
            return
    acquisition = asyncio.create_task(lock.acquire())
    try:
        done, _ = await asyncio.wait({acquisition}, timeout=timeout_seconds)
        if not done:
            raise asyncio.TimeoutError()
        acquisition.result()
    except BaseException as error:
        acquisition.cancel()
        # return_exceptions separates cancellation of the acquisition from a
        # *new* cancellation of this caller. Shield keeps repeated caller
        # cancellation from interrupting the join and losing lock ownership.
        joined = asyncio.gather(acquisition, return_exceptions=True)
        cancellation = error if isinstance(error, asyncio.CancelledError) else None
        while not joined.done():
            try:
                await asyncio.shield(joined)
            except asyncio.CancelledError as exc:
                cancellation = exc
        if joined.result()[0] is True:
            lock.release()
        if cancellation is not None:
            raise cancellation
        raise


async def acquire_before_deadline(lock, deadline: float) -> None:
    """Take the lock only while the caller's absolute monotonic budget is live."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise asyncio.TimeoutError
    await _acquire_with_deadline(lock, remaining)
    # The waiter and timeout can both be ready after a delayed loop wakeup.
    if time.monotonic() >= deadline:
        lock.release()
        raise asyncio.TimeoutError


async def yield_gpu_guard(*, only_for_priority: bool = False):
    """Let GPU work already queued on the guard run, then hold the guard again.

    With ``only_for_priority`` the guard is released only if non-transfer
    work is queued (see TRANSFER_PHASES); otherwise for any live waiter.

    Only the task that owns the guard may call this (a chunked KV transfer
    between chunks, with nothing of its own in flight). Returns
    ``(waited_ms, deferred_cancellation)``; ``waited_ms`` is None when no live
    waiter was queued, in which case the guard is not released at all.

    Re-acquisition has NO deadline and defers cancellation: the caller is in
    the middle of a transfer that must complete or roll back with the guard
    held. (If re-acquisition fails with anything but a cancellation, the task
    no longer owns the guard and the guard context's exit does not release.)
    FIFO: work queued before the release runs first; work queued after this
    re-acquisition waits behind the transfer.
    """
    global _owner_task
    if not gpu_serialization_enabled():
        return None, None
    task = asyncio.current_task()
    lock = _lock
    if lock is None or task is None or task is not _owner_task or not lock.locked():
        raise RuntimeError("yield_gpu_guard requires the current task to own the GPU guard")
    waiters = getattr(lock, '_waiters', None) or ()
    if not any(not waiter.done() for waiter in waiters):
        return None, None
    if only_for_priority and _priority_waiting <= 0:
        return None, None
    started = time.monotonic()
    cancellation = None
    _owner_task = None
    lock.release()
    while True:
        try:
            await lock.acquire()
            break
        except asyncio.CancelledError as exc:
            # Lock.acquire never holds the lock when it raises; retry.
            cancellation = exc
        # Any other exception (e.g. GeneratorExit when the coroutine is
        # closed) propagates with the guard NOT held and _owner_task not this
        # task; gpu_execution_guard's exit then does not release.
    _owner_task = task
    return (time.monotonic() - started) * 1000.0, cancellation


def guard_has_priority_waiters() -> bool:
    """Whether non-transfer work is queued on the guard. A plain read that may
    be stale when called from a worker thread: a hint only."""
    return _priority_waiting > 0


def gpu_guard_idle() -> bool:
    """Nobody holds or waits for the GPU guard (loop thread; a snapshot)."""
    lock = _lock
    return lock is None or (not lock.locked() and not guard_has_waiters())


def guard_has_waiters() -> bool:
    """Whether live tasks are queued on the guard. May be read from a worker
    thread: the answer can be stale, so use it only as a hint."""
    lock = _lock
    waiters = getattr(lock, '_waiters', None) if lock is not None else None
    try:
        return any(not waiter.done() for waiter in tuple(waiters or ()))
    except RuntimeError:          # deque mutated during iteration: assume yes
        return True


def guard_available_for_maintenance() -> bool:
    """On the worker loop, exclude both queued work and an already woken owner."""
    if not gpu_serialization_enabled() or _priority_waiting:
        return False
    lock = get_gpu_execution_lock()
    return (not lock.locked() and hasattr(lock, "_waiters")
            and not any(not waiter.cancelled() for waiter in (lock._waiters or ())))


@contextlib.asynccontextmanager
async def try_maintenance_guard():
    task = asyncio.current_task()
    if not guard_available_for_maintenance() or (task is not None and task.cancelling()):
        yield False
        return
    # No suspension between this check and Lock.acquire's uncontended fast
    # path in _acquire_with_deadline. Never join the foreground FIFO.
    async with gpu_execution_guard(phase="close_reclaim"):
        yield True


@contextlib.asynccontextmanager
async def gpu_execution_guard(*, phase: str = "unknown", timeout_seconds=None, deadline=None, timing=None):
    """Async context manager that serializes GPU work when enabled, else a no-op.

        async with gpu_execution_guard():
            ...  # forward / evict / restore -- exactly one at a time on the GPU
    """
    global _owner_task, _priority_waiting
    from .completion_safe_launch import assert_gpu_completion_known
    assert_gpu_completion_known()
    if not gpu_serialization_enabled():
        yield
        return
    priority = phase not in TRANSFER_PHASES

    if timeout_seconds is None:
        timeout_seconds = float(
            os.environ.get("DJINN_GPU_QUEUE_TIMEOUT_SECONDS", "30")
        )
    timeout_seconds = float(timeout_seconds)
    if not (timeout_seconds > 0):
        raise ValueError("GPU queue timeout must be positive")

    lock = get_gpu_execution_lock()
    started = time.monotonic()
    if timing is not None:
        timing["queued"] = started
    if priority:
        _priority_waiting += 1
    try:
        if deadline is None:
            await _acquire_with_deadline(lock, timeout_seconds)
        else:
            deadline = min(deadline, started + timeout_seconds)
            timeout_seconds = max(0., deadline - started)
            await acquire_before_deadline(lock, deadline)
    except asyncio.TimeoutError as exc:
        from .gpu_reservation import GpuQueueRejected

        raise GpuQueueRejected(
            phase=phase,
            deadline_seconds=timeout_seconds,
            waited_seconds=time.monotonic() - started,
        ) from exc
    finally:
        if priority:
            _priority_waiting -= 1
    mine = _owner_task = asyncio.current_task()
    try:
        if timing is not None:
            timing["acquired"] = time.monotonic()
        # A prior holder can fault while this task waits for the mutex. Never
        # let that already queued registration/retirement/forward enter.
        assert_gpu_completion_known()
        yield
    finally:
        # Release only what this task owns. A chunked transfer that lost the
        # guard during a failed re-acquire (yield_gpu_guard) must not release
        # a lock another task now holds.
        if _owner_task is mine:
            _owner_task = None
            lock.release()
            if timing is not None:
                timing["released"] = time.monotonic()
        else:
            logger.error("GPU guard not released at exit of phase %s: this task no longer owns it", phase)


@contextlib.asynccontextmanager
async def parked_reader_guard(window, session, deadline, fits, *, phase, timeout_seconds,
                              fallback_deadline=True, timing=None):
    """Delegate the guard, charging time spent seeking a loan to the queue bound.

    The optional loan may have an earlier offer/lease deadline than the normal
    queue budget. A caller choosing ordinary-queue fallback may still complete
    after that loan deadline, but may not restart or discard its queue timeout.
    """
    global _owner_task
    queue_timeout = (float(timeout_seconds) if timeout_seconds is not None else
                     float(os.environ.get("DJINN_GPU_QUEUE_TIMEOUT_SECONDS", "30")))
    if not (queue_timeout > 0):
        raise ValueError("GPU queue timeout must be positive")
    queue_deadline = time.monotonic() + queue_timeout
    deadline = min(deadline, queue_deadline) if deadline is not None else queue_deadline
    if _owner_task is window.owner and not guard_has_waiters():
        if timing is not None:
            timing["queued"] = time.monotonic()
        async with window.borrow(session, deadline, fits) as granted:
            if granted:
                from .completion_safe_launch import assert_gpu_completion_known
                assert_gpu_completion_known()
                assert _owner_task is window.owner and _lock.locked()
                _owner_task = asyncio.current_task()
                try:
                    if timing is not None:
                        timing["acquired"] = time.monotonic()
                    yield
                finally:
                    _owner_task = window.owner
                    if timing is not None:
                        timing["released"] = time.monotonic()
                return
    async with gpu_execution_guard(phase=phase, timeout_seconds=timeout_seconds,
                                   deadline=deadline if fallback_deadline else queue_deadline, timing=timing):
        yield
