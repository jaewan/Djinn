"""Chunked KV transfers that let queued GPU work run between chunks.

A park or restore holds the process-wide GPU guard (gpu_serialization) for its
whole transfer, so another session's decode queued behind it waits for the
entire ~1 GiB copy. With DJINN_KV_TRANSFER_CHUNK_BYTES > 0 the transfer thread
stops after each chunk of that many bytes, waits for its own copies to
complete, and asks the task that owns the guard to yield it. Work already
queued on the guard then runs (FIFO), and the transfer resumes once the guard
is held again. Default 0: off, and the transfer path is the unchanged one.

Invariants (see chunked7b_20261130/PLAN.md):
* a transfer has nothing in flight while it does not hold the guard: the
  thread synchronizes its chunk's event before it asks to yield and issues
  nothing until the guard is re-acquired;
* re-acquisition has no deadline and defers cancellation, so the transfer
  always completes or rolls back with the guard held;
* if worker completion became unknown while yielded, the thread raises
  GpuCompletionUnknown instead of issuing more copies.
The caller keeps everything else: device memory is allocated before the first
yield (restore), the session operation gate excludes this session's steps, and
the pre/post fences are unchanged.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import os
import threading
import time
from typing import Any, Callable, Optional

import torch

ENV = "DJINN_KV_TRANSFER_CHUNK_BYTES"
MAX_YIELDED_ENV = "DJINN_KV_TRANSFER_MAX_YIELDED"
DEFAULT_MAX_YIELDED = 4
_stats_lock = threading.Lock()
STATS = {"transfers": 0, "boundaries": 0, "yields": 0, "yield_capped": 0,
         "boundary_no_waiter": 0, "disabled": 0,
         "reacquire_wait_ms_total": 0.0, "reacquire_wait_ms_max": 0.0}
# Transfers currently yielded (each keeps one executor thread blocked). Touched
# only on the event loop thread. Bounded by max_yielded(): without the bound,
# a burst of overlapping transfers exhausts the default executor and the guard
# holder can never start its thread (red-team D1).
_yielded = 0


def chunk_bytes() -> int:
    try:
        return max(0, int(os.environ.get(ENV, "0")))
    except (TypeError, ValueError):
        return 0


def max_yielded() -> int:
    try:
        return max(0, int(os.environ.get(MAX_YIELDED_ENV, DEFAULT_MAX_YIELDED)))
    except (TypeError, ValueError):
        return DEFAULT_MAX_YIELDED


def _bump(key, value=1):
    with _stats_lock:
        STATS[key] += value


class ChunkYield:
    """Thread-side hook: the pool calls ``before_copy`` before each tensor copy."""

    def __init__(self, loop: asyncio.AbstractEventLoop, limit: int,
                 has_waiters: Optional[Callable[[], bool]] = None):
        if limit <= 0:
            raise ValueError("chunk limit must be positive")
        self._loop, self._limit = loop, int(limit)
        self._has_waiters = has_waiters
        self._pending = 0
        self.disabled: Optional[str] = None
        self._requests: "asyncio.Queue[concurrent.futures.Future]" = asyncio.Queue()

    def disable(self, reason: str) -> None:
        """Never yield again in this transfer (e.g. a copy would stage a device
        temporary, which must not be allocated after other work was admitted)."""
        if self.disabled is None:
            self.disabled = reason
            _bump("disabled")

    def before_copy(self, nbytes: int, stream=None) -> None:
        """Called on the transfer thread before enqueueing a copy of ``nbytes``.

        If a full chunk is already enqueued and other work is queued on the
        guard, completes the chunk and yields the guard first. The first copy
        of a transfer never yields.
        """
        if self._pending >= self._limit:
            self._pending = 0
            _bump("boundaries")
            if self.disabled is None:
                # A racy read of the guard queue: a stale answer only delays a
                # yield by one chunk or makes the loop decline it.
                if self._has_waiters is not None and not self._has_waiters():
                    _bump("boundary_no_waiter")
                else:
                    self._complete_chunk(stream)
                    self._ask_to_yield()
        self._pending += max(0, int(nbytes))

    def _ask_to_yield(self) -> None:
        reply = concurrent.futures.Future()
        self._loop.call_soon_threadsafe(self._requests.put_nowait, reply)
        while True:
            try:
                reply.result(timeout=1.0)   # raises (e.g. GpuCompletionUnknown) to abort
                return
            except concurrent.futures.TimeoutError:
                # Nobody can grant the guard on a stopped loop: abort (the
                # pool rolls back) instead of blocking the executor forever.
                if not self._loop.is_running():
                    raise RuntimeError("event loop stopped during a chunked KV transfer")

    @staticmethod
    def _complete_chunk(stream) -> None:
        if not torch.cuda.is_available():
            return
        event = torch.cuda.Event()
        if stream is not None:
            event.record(stream)
        else:
            event.record()
        event.synchronize()


async def _serve(reply: concurrent.futures.Future) -> Optional[BaseException]:
    """Yield the guard for one chunk boundary; returns a deferred cancellation.

    Declines (the transfer keeps the guard) when max_yielded() transfers are
    already yielded. On any error the transfer thread is told to abort (it
    rolls back) and the error is re-raised to the caller, which joins the
    thread before propagating it.
    """
    global _yielded
    from .gpu_serialization import yield_gpu_guard
    from .completion_safe_launch import GpuCompletionUnknown, assert_gpu_completion_known
    if _yielded >= max_yielded():
        _bump("yield_capped")
        reply.set_result(None)
        return None
    _yielded += 1
    try:
        waited_ms, cancellation = await yield_gpu_guard()
    except BaseException as error:   # e.g. the caller does not own the guard
        reply.set_exception(error if isinstance(error, Exception) else RuntimeError(repr(error)))
        raise
    finally:
        _yielded -= 1
    if waited_ms is not None:
        _bump("yields")
        with _stats_lock:
            STATS["reacquire_wait_ms_total"] += waited_ms
            STATS["reacquire_wait_ms_max"] = max(STATS["reacquire_wait_ms_max"], waited_ms)
    try:
        # A holder that ran while this transfer waited may have faulted.
        assert_gpu_completion_known()
    except GpuCompletionUnknown as error:
        reply.set_exception(error)
        return cancellation
    reply.set_result(None)
    return cancellation


async def run_with_guard_yields(function: Callable[[Optional[ChunkYield]], Any]):
    """Run ``function(hook)`` on a worker thread inside the held GPU guard.

    Returns ``(result, deferred_cancellation)`` like run_owned_thread, and
    like it raises a deferred cancellation (chained from the error) when the
    transfer fails. The thread is always joined; between chunks the guard is
    yielded to queued work. With chunking off, ``function(None)`` runs exactly
    as before.
    """
    from .owned_thread import run_owned_thread
    from .gpu_serialization import guard_has_waiters
    limit = chunk_bytes()
    if limit <= 0:
        return await run_owned_thread(function, None)
    _bump("transfers")
    hook = ChunkYield(asyncio.get_running_loop(), limit, has_waiters=guard_has_waiters)
    thread = asyncio.ensure_future(run_owned_thread(function, hook))
    cancellation, error = None, None
    while True:
        getter = asyncio.ensure_future(hook._requests.get())
        try:
            while not (thread.done() or getter.done()):
                try:
                    await asyncio.wait({thread, getter}, return_when=asyncio.FIRST_COMPLETED)
                except asyncio.CancelledError as exc:
                    cancellation = exc          # never abandon the transfer
            if not getter.done():
                break                           # thread finished
            reply = getter.result()
            if error is not None:               # a previous yield failed: keep aborting
                reply.set_exception(RuntimeError("transfer aborted after a failed guard yield"))
                continue
            try:
                deferred = await _serve(reply)
                cancellation = cancellation or deferred
            except GeneratorExit:
                raise                           # the coroutine is being closed: cannot await
            except BaseException as exc:        # join the thread before raising
                error = exc
        finally:
            if not getter.done():
                getter.cancel()
    try:
        if error is not None:
            if not thread.cancelled():
                thread.exception()              # retrieved: the thread's own error is secondary
            raise error
        result, thread_cancellation = thread.result()
    except BaseException as failure:
        if cancellation is not None and failure is not cancellation:
            raise cancellation from failure     # as run_owned_thread (red-team D2)
        raise
    return result, cancellation or thread_cancellation
