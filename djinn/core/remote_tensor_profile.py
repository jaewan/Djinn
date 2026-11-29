"""Bounded, failure-isolated, process-local remote tensor diagnostics.

``emit`` never waits for filesystem I/O. Each enabled process owns at most one
writer and a bounded queue of encoded scalar snapshots. A successful operation
is independent of diagnostic delivery. Evidence collectors must call ``flush``
in every emitting process and reject incomplete summaries. Files retain the
existing component/PID JSONL format; recording does not promise crash durability.
"""

from __future__ import annotations

import atexit
import asyncio
from collections import deque
import json
import math
import os
from pathlib import Path
import stat
import threading
import time

ENV = "DJINN_REMOTE_TENSOR_PROFILE_DIR"
MAX_EVENT_BYTES = 4096
DEFAULT_MAX_EVENTS = 1024
DEFAULT_MAX_BYTES = 1024 * 1024
_MAX_FIELDS = 96
_MAX_STRING = 1024
_FORBIDDEN_FIELDS = frozenset({"token", "credentials", "capability", "lease", "workspace"})


def _encode(component, event, pid):
    # Exact builtins only: never call user serializers, traverse tensors, retain
    # frames, or stringify arbitrary objects on an execution path.
    if (type(component) is not str or not 1 <= len(component) <= 64
            or not component.replace("_", "").isalnum()):
        raise ValueError("invalid profile component")
    if type(event) is not dict or len(event) > _MAX_FIELDS:
        raise ValueError("profile event must be a bounded scalar dictionary")
    snapshot = {}
    for key, value in event.items():
        if (type(key) is not str or len(key) > 128
                or key.lower() in _FORBIDDEN_FIELDS):
            raise ValueError("invalid profile field")
        kind = type(value)
        if kind is str:
            if len(value) > _MAX_STRING:
                raise ValueError("oversized profile string")
        elif kind is int:
            if value.bit_length() > 64:
                raise ValueError("oversized profile integer")
        elif kind is float:
            if not math.isfinite(value):
                raise ValueError("nonfinite profile value")
        elif value is not None and kind is not bool:
            raise ValueError("profile values must be immutable scalars")
        snapshot[key] = value
    snapshot.update(component=component, pid=pid)
    payload = json.dumps(snapshot, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8") + b"\n"
    if len(payload) > MAX_EVENT_BYTES:
        raise ValueError("remote tensor profile event is too large")
    return payload


def _write_event(directory, component, pid, payload):
    # All potentially slow filesystem activity belongs to the one writer.
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY | os.O_NONBLOCK
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path / f"{component}-{pid}.jsonl", flags, 0o600)
    try:
        # Check the opened descriptor, not a racy pathname before a possibly
        # blocking FIFO open. O_NONBLOCK prevents that open from stalling.
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("profile destination must be a regular file")
        if os.write(descriptor, payload) != len(payload):
            raise OSError("short remote tensor profile write")
    finally:
        os.close(descriptor)


class _Sink:
    def __init__(self, directory, max_events, max_bytes):
        self.pid = os.getpid()
        self.directory = directory
        self.max_events, self.max_bytes = max_events, max_bytes
        self.condition = threading.Condition()
        self.queue = deque()
        self.accepted = self.written = self.dropped = self.failed = 0
        self.invalid = self.configuration_drops = 0
        self.pending_events = self.pending_bytes = 0
        self.closing = self.broken = False
        self.error_type = None
        self.thread = threading.Thread(target=self._run,
                                       name="djinn-profile-writer", daemon=True)
        self.thread.start()

    def drop(self, reason):
        with self.condition:
            self.dropped += 1
            self.invalid += reason == "invalid"
            self.configuration_drops += reason == "configuration"
            self.condition.notify_all()

    def enqueue(self, component, payload):
        # The condition protects only bounded bookkeeping, never serialization
        # or I/O. Capacity includes the event currently being written.
        with self.condition:
            if (self.closing or self.broken
                    or self.pending_events >= self.max_events
                    or self.pending_bytes + len(payload) > self.max_bytes):
                self.dropped += 1
                return
            self.queue.append((component, payload))
            self.accepted += 1
            self.pending_events += 1
            self.pending_bytes += len(payload)
            self.condition.notify_all()

    def _run(self):
        while True:
            with self.condition:
                while not self.queue and not self.closing:
                    self.condition.wait()
                if not self.queue:
                    return
                component, payload = self.queue.popleft()
            try:
                _write_event(self.directory, component, self.pid, payload)
            except Exception as error:
                with self.condition:
                    self.error_type = type(error).__name__
                    self.broken = True
                    self.failed += self.pending_events
                    self.queue.clear()
                    self.pending_events = self.pending_bytes = 0
                    self.condition.notify_all()
                return
            with self.condition:
                self.written += 1
                self.pending_events -= 1
                self.pending_bytes -= len(payload)
                self.condition.notify_all()
            del payload

    def snapshot(self):
        with self.condition:
            return dict(pid=self.pid, configured=True, directory=self.directory,
                        accepted_events=self.accepted, written_events=self.written,
                        dropped_events=self.dropped, failed_events=self.failed,
                        invalid_events=self.invalid,
                        configuration_drops=self.configuration_drops,
                        pending_events=self.pending_events, pending_bytes=self.pending_bytes,
                        max_events=self.max_events, max_bytes=self.max_bytes,
                        writer_alive=self.thread.is_alive(), closing=self.closing,
                        error_type=self.error_type,
                        complete=(self.accepted == self.written and not self.dropped
                                  and not self.failed and not self.pending_events))

    def flush(self, timeout):
        deadline = time.monotonic() + timeout
        with self.condition:
            while self.pending_events:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self.condition.wait(remaining)
            timed_out = bool(self.pending_events)
        result = self.snapshot()
        result["flush_timed_out"] = timed_out
        return result

    def stop(self, timeout):
        with self.condition:
            self.closing = True
            self.condition.notify_all()
        self.thread.join(timeout)
        result = self.snapshot()
        result["flush_timed_out"] = result["writer_alive"]
        return result


_sink = None
_configuration_lock = threading.Lock()
_startup_drops = 0
_fork_limits = (DEFAULT_MAX_EVENTS, DEFAULT_MAX_BYTES)


def _after_fork():
    # The child has no surviving writer thread. Never acquire parent locks or
    # flush inherited events (whose PID and custody belong to the parent).
    global _sink, _configuration_lock, _startup_drops, _fork_limits
    if _sink is not None:
        _fork_limits = (_sink.max_events, _sink.max_bytes)
    _sink = None
    _configuration_lock = threading.Lock()
    _startup_drops = 0


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def enabled() -> bool:
    return bool(os.environ.get(ENV))


def emit(component: str, event: dict) -> None:
    """Best-effort bounded emission; ordinary diagnostic errors never escape.

    Environment configuration is latched at first emission. A changed nonempty
    path drops events until explicit ``configure``; it never spawns extra writers.
    """
    global _sink, _startup_drops
    directory = os.environ.get(ENV)
    if not directory:
        return
    try:
        sink = _sink
        if sink is None:
            if not _configuration_lock.acquire(blocking=False):
                _startup_drops += 1
                return
            try:
                if _sink is None:
                    _sink = _Sink(directory, *_fork_limits)
                sink = _sink
            finally:
                _configuration_lock.release()
        if sink.directory != directory:
            sink.drop("configuration")
            return
        try:
            payload = _encode(component, event, sink.pid)
        except Exception:
            sink.drop("invalid")
            return
        sink.enqueue(component, payload)
    except Exception:
        # Includes inability to create a writer. Diagnostics cannot turn a
        # completed GPU operation into a transport or publication failure.
        _startup_drops += 1


def _timeout(value):
    if (type(value) not in (int, float) or value < 0
            or value > threading.TIMEOUT_MAX or not math.isfinite(value)):
        raise ValueError("profile timeout must be finite, nonnegative and within platform bounds")
    return value


def _finish_summary(sink, result):
    result["startup_drops"] = _startup_drops
    result["configuration_changed"] = sink is not _sink
    result["complete"] = (result["complete"] and not _startup_drops
                          and not result["configuration_changed"])
    return result


def status():
    """Return counters without waiting for filesystem activity."""
    sink = _sink
    if sink is None:
        result = dict(pid=os.getpid(), configured=False, accepted_events=0,
                      written_events=0, dropped_events=0, failed_events=0,
                      pending_events=0, pending_bytes=0, writer_alive=False,
                      complete=True)
    else:
        result = sink.snapshot()
    return _finish_summary(sink, result)


def flush(timeout=1.0):
    """Bounded drain outside timed work; ``complete`` is the evidence gate.

    Call in every emitter process after its producers have stopped. A snapshot
    cannot prove completeness while producers continue submitting events.
    """
    timeout = _timeout(timeout)
    sink = _sink
    result = sink.flush(timeout) if sink is not None else status()
    result.setdefault("flush_timed_out", False)
    return _finish_summary(sink, result)


async def flush_async(timeout=1.0):
    """Drain diagnostics from a control path without blocking its event loop.

    No thread/executor is created per collector. Producers must be quiescent;
    callers with producer tracking must include that state in their evidence.
    """
    timeout = _timeout(timeout)
    deadline = time.monotonic() + timeout
    sink = _sink
    if sink is None:
        result = status()
    else:
        while sink.snapshot()["pending_events"]:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            await asyncio.sleep(min(0.005, remaining))
        result = sink.snapshot()
    result["flush_timed_out"] = bool(result["pending_events"])
    return _finish_summary(sink, result)


def shutdown(timeout=0.1):
    """Stop accepting diagnostics and wait at most timeout for the one writer."""
    timeout = _timeout(timeout)
    sink = _sink
    result = sink.stop(timeout) if sink is not None else status()
    result.setdefault("flush_timed_out", False)
    return _finish_summary(sink, result)


def configure(directory, *, max_events=DEFAULT_MAX_EVENTS,
              max_bytes=DEFAULT_MAX_BYTES, timeout=0.1):
    """Explicitly replace a sink, returning the old and new evidence summaries.

    Refuse replacement while the previous writer is alive. This includes a
    blocked filesystem: repeated reconfiguration cannot grow thread count.
    ``None`` disables emission. Existing evidence loss is returned, not hidden.
    Quiesce producers before reconfiguration to obtain a final old-sink summary.
    """
    global _sink, _startup_drops, _fork_limits
    timeout = _timeout(timeout)
    if directory is not None and (type(directory) is not str or not directory):
        raise ValueError("profile directory must be a nonempty string or None")
    if (type(max_events) is not int or max_events <= 0
            or type(max_bytes) is not int or max_bytes <= 0):
        raise ValueError("profile queue limits must be positive integers")
    with _configuration_lock:
        previous = shutdown(timeout)
        if previous["writer_alive"]:
            return dict(reconfigured=False, previous=previous, current=status())
        _sink = None
        _startup_drops = 0
        if directory is None:
            _fork_limits = (DEFAULT_MAX_EVENTS, DEFAULT_MAX_BYTES)
            os.environ.pop(ENV, None)
        else:
            _fork_limits = (max_events, max_bytes)
            os.environ[ENV] = directory
            _sink = _Sink(directory, max_events, max_bytes)
        return dict(reconfigured=True, previous=previous, current=status())


atexit.register(shutdown)
