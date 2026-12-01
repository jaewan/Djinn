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
import collections
import concurrent.futures
import dataclasses
import os
import threading
import time
from typing import Any, Callable, Optional

import torch

ENV = "DJINN_KV_TRANSFER_CHUNK_BYTES"
# Which transfers yield: "park" (default) = only parks. A park is background
# work for an idle session; a restore is on a client's critical path, and a
# yielding restore lets other sessions' decodes through (chunked7b: restore
# reply p99 236 -> 701 ms). "all" yields both kinds, "none" neither.
YIELD_ENV = "DJINN_KV_TRANSFER_YIELD"
# How many chunks a transfer may leave unfinished on its copy stream. Issuing
# a copy is ~2x faster than the copy engine, so without a bound most of a
# transfer is queued and the next yield first drains all of it (parkhead7b:
# p90 32 ms instead of one ~8 ms chunk). 2: boundary k waits for chunk k-1, so
# one chunk is always queued while the next is issued (no copy-engine idle).
# 0: unbounded (fb767b8 behaviour).
INFLIGHT_ENV = "DJINN_KV_TRANSFER_MAX_INFLIGHT_CHUNKS"
DEFAULT_INFLIGHT = 2
KINDS = ("park", "restore")
MAX_YIELDED_ENV = "DJINN_KV_TRANSFER_MAX_YIELDED"
DEFAULT_MAX_YIELDED = 4
_stats_lock = threading.Lock()
STATS = {"transfers": 0, "boundaries": 0, "yields": 0, "yield_capped": 0,
         "boundary_no_waiter": 0, "disabled": 0,
         "reacquire_wait_ms_total": 0.0, "reacquire_wait_ms_max": 0.0,
         "transfers_park": 0, "transfers_restore": 0, "yields_park": 0, "yields_restore": 0,
         "reacquire_wait_ms_total_park": 0.0, "reacquire_wait_ms_total_restore": 0.0,
         "inflight_waits": 0, "inflight_wait_ms_total": 0.0,
         "drain_waits": 0, "drain_wait_ms_total": 0.0}
# Transfers currently yielded (each keeps one transfer thread blocked). Written
# only on the event loop thread. Bounded by the cap: without a bound, a burst
# of overlapping transfers exhausts the executor and the guard holder can
# never start its thread (red-team D1).
_yielded = 0
# Chunked transfers run on their own executor of cap + 1 threads: at most
# ``cap`` yielded transfers keep a thread blocked, plus the guard holder's.
# The bound therefore does not depend on the default executor (re-review R1).
_executor = None
_executor_cap = None
_executor_lock = threading.Lock()


@dataclasses.dataclass(frozen=True)
class TransferConfig:
    """The four transfer knobs, parsed and validated together.

    All four stay configurable: they are the experiment's ablation arms
    (chunking on/off, yield policy, in-flight bound incl. 0 = unbounded,
    yield cap).
    """
    chunk_bytes: int = 0
    yield_policy: str = "park"
    max_inflight_chunks: int = DEFAULT_INFLIGHT
    max_yielded: int = DEFAULT_MAX_YIELDED

    def yields(self, kind: str) -> bool:
        if kind not in KINDS:
            raise ValueError(f"unknown KV transfer kind {kind!r}")
        return self.chunk_bytes > 0 and (
            self.yield_policy == "all" or (self.yield_policy == "park" and kind == "park"))

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def _int(raw, default: int) -> int:
    try:
        return max(0, int(default if raw is None else raw))
    except (TypeError, ValueError):
        return default


def _parse(raw) -> TransferConfig:
    chunk, policy, inflight, yielded = raw
    policy = (policy or "park").strip().lower()
    return TransferConfig(
        chunk_bytes=_int(chunk, 0),
        yield_policy=policy if policy in ("park", "all", "none") else "park",
        max_inflight_chunks=_int(inflight, DEFAULT_INFLIGHT),
        max_yielded=_int(yielded, DEFAULT_MAX_YIELDED))


_config_cache = (None, TransferConfig())


def config() -> TransferConfig:
    """The current transfer configuration, parsed once per distinct setting
    (the environment is only compared, not re-parsed, on each call)."""
    global _config_cache
    raw = (os.environ.get(ENV), os.environ.get(YIELD_ENV),
           os.environ.get(INFLIGHT_ENV), os.environ.get(MAX_YIELDED_ENV))
    key, parsed = _config_cache
    if key != raw:
        parsed = _parse(raw)
        _config_cache = (raw, parsed)
    return parsed


def _transfer_executor():
    """(executor, cap) for chunked transfers; recreated if the cap changed.

    A replaced executor is shut down without waiting (transfers already
    running on it finish; its idle threads exit instead of leaking).
    """
    global _executor, _executor_cap
    cap = max_yielded()
    with _executor_lock:
        if _executor is None or _executor_cap != cap:
            old = _executor
            _executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=cap + 1, thread_name_prefix="djinn-kv-transfer")
            _executor_cap = cap
            if old is not None:
                old.shutdown(wait=False)
        return _executor, cap


def chunk_bytes() -> int:
    return config().chunk_bytes


def yield_policy() -> str:
    return config().yield_policy


def yields(kind: str) -> bool:
    """Whether a transfer of ``kind`` may yield the guard under the policy."""
    return config().yields(kind)


def max_inflight_chunks() -> int:
    return config().max_inflight_chunks


def max_yielded() -> int:
    return config().max_yielded


def _bump(key, value=1):
    with _stats_lock:
        STATS[key] += value


class ChunkYield:
    """Thread-side hook: the pool calls ``before_copy`` before each tensor copy."""

    def __init__(self, loop: asyncio.AbstractEventLoop, limit: int,
                 has_waiters: Optional[Callable[[], bool]] = None, cap: Optional[int] = None,
                 inflight: Optional[int] = None):
        if limit <= 0:
            raise ValueError("chunk limit must be positive")
        self._loop, self._limit = loop, int(limit)
        self._has_waiters = has_waiters
        self.cap = max_yielded() if cap is None else int(cap)
        self.inflight = max_inflight_chunks() if inflight is None else max(0, int(inflight))
        self._chunk_events = collections.deque()   # recorded, not yet waited for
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

        At each boundary (a full chunk issued) the chunk gets an event and, with
        an in-flight bound, the transfer waits until at most ``inflight - 1``
        earlier chunks are unfinished. If non-transfer work is queued on the
        guard (and the yield cap is not reached), it also waits for the current
        chunk and yields the guard. The first copy of a transfer never yields.
        """
        if self._pending >= self._limit:
            self._pending = 0
            _bump("boundaries")
            if self.disabled is None:
                if self.inflight > 0:
                    self._chunk_events.append(self._record_chunk(stream))
                    while len(self._chunk_events) > self.inflight - 1:
                        self._timed_wait(self._chunk_events.popleft(), "bound")
                # Racy reads (hints): a stale answer only delays a yield by
                # one chunk or makes the loop decline it. No loop round trip
                # when the yield could not happen anyway.
                if self._has_waiters is not None and not self._has_waiters():
                    _bump("boundary_no_waiter")
                elif _yielded >= self.cap:
                    _bump("yield_capped")
                else:
                    if self.inflight > 0:
                        if self._chunk_events:             # drain: the stream is in order,
                            self._timed_wait(self._chunk_events[-1], "drain")   # so the newest suffices
                            self._chunk_events.clear()
                    else:
                        self._complete_chunk(stream)
                    self._ask_to_yield()
        self._pending += max(0, int(nbytes))

    def _timed_wait(self, event, reason: str = "bound") -> None:
        """Wait for a chunk event; ``reason`` is "bound" (in-flight limit) or
        "drain" (before a yield)."""
        start = time.monotonic()
        self._wait(event)
        waited = (time.monotonic() - start) * 1000.0
        with _stats_lock:
            if reason == "drain":
                STATS["drain_waits"] += 1
                STATS["drain_wait_ms_total"] += waited
            else:
                STATS["inflight_waits"] += 1
                STATS["inflight_wait_ms_total"] += waited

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
    def _record_chunk(stream):
        """An event after the copies issued so far on ``stream`` (None on CPU)."""
        if not torch.cuda.is_available():
            return None
        event = torch.cuda.Event()
        if stream is not None:
            event.record(stream)
        else:
            event.record()
        return event

    @staticmethod
    def _wait(event) -> None:
        if event is not None:
            event.synchronize()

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


async def _serve(reply: concurrent.futures.Future, cap: int, kind: str = "park") -> Optional[BaseException]:
    """Yield the guard for one chunk boundary; returns a deferred cancellation.

    Declines (the transfer keeps the guard) when ``cap`` transfers are already
    yielded, or when only other transfers are queued. On any error the transfer thread is told to abort (it
    rolls back) and the error is re-raised to the caller, which joins the
    thread before propagating it.
    """
    global _yielded
    from .gpu_serialization import yield_gpu_guard
    from .completion_safe_launch import GpuCompletionUnknown, assert_gpu_completion_known
    if _yielded >= cap:
        _bump("yield_capped")
        reply.set_result(None)
        return None
    _yielded += 1
    try:
        waited_ms, cancellation = await yield_gpu_guard(only_for_priority=True)
    except BaseException as error:   # e.g. the caller does not own the guard
        reply.set_exception(error if isinstance(error, Exception) else RuntimeError(repr(error)))
        raise
    finally:
        _yielded -= 1
    if waited_ms is not None:
        _bump("yields")
        with _stats_lock:
            STATS["yields_" + kind] += 1
            STATS["reacquire_wait_ms_total_" + kind] += waited_ms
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


async def run_with_guard_yields(function: Callable[[Optional[ChunkYield]], Any], kind: str = "park"):
    """Run ``function(hook)`` on a worker thread inside the held GPU guard.

    ``kind`` is "park" or "restore". A transfer that may not yield under the
    policy (see ``yields``) runs ``function(None)`` exactly as with chunking off.

    Returns ``(result, deferred_cancellation)`` like run_owned_thread, and
    like it raises a deferred cancellation (chained from the error) when the
    transfer fails. The thread is always joined; between chunks the guard is
    yielded to queued work. With chunking off, ``function(None)`` runs exactly
    as before.
    """
    from .owned_thread import run_owned_thread, run_owned_thread_in
    from .gpu_serialization import guard_has_priority_waiters
    settings = config()
    limit = settings.chunk_bytes
    if not settings.yields(kind):
        return await run_owned_thread(function, None)
    _bump("transfers")
    _bump("transfers_" + kind)
    executor, cap = _transfer_executor()
    hook = ChunkYield(asyncio.get_running_loop(), limit, has_waiters=guard_has_priority_waiters, cap=cap,
                      inflight=settings.max_inflight_chunks)
    thread = asyncio.ensure_future(run_owned_thread_in(executor, function, hook))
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
                deferred = await _serve(reply, cap, kind)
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
