"""Opt-in phase timing for model registration.

The setup-cost comparison measures one wall-clock window around registration
and cannot say what inside it was spent on. That makes the most reviewer-visible
number in the campaign unattributable from its own evidence, so this records
where the time actually goes.

Two properties matter more than the timing itself:

* **It must not change what it measures.** Disabled unless
  ``DJINN_REGISTRATION_PHASE_TRACE`` names a file, and no recorder failure ever
  propagates into registration: an instrument that can fail a registration is
  worse than no instrument.
* **It must not lie about being complete.** A phase that raises is still
  recorded, with its error. Every record carries the enclosing total and a
  ``residual_ns`` -- the part of the window no phase claimed -- so a reader can
  refuse a decomposition that does not tile its own window instead of assuming
  the phases are exhaustive. ``incomplete`` marks a record whose enclosing scope
  never closed, which is the shape a crashed registration leaves behind.

Records are appended as one JSON object per line. Monotonic clock throughout;
wall-clock start is recorded only to correlate with other artifacts.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import os
import threading
import time

TRACE_ENV = "DJINN_REGISTRATION_PHASE_TRACE"

_lock = threading.Lock()


def _sink():
    path = os.environ.get(TRACE_ENV, "")
    return path or None


def enabled() -> bool:
    return _sink() is not None


class _Recorder:
    """One registration's phase record. Never raises into the caller."""

    def __init__(self, label, fields):
        self.record = dict(schema="djinn-registration-phase-trace/1", label=label,
                           started_wall=time.time(), phases=[], incomplete=True, **fields)
        self._start = time.monotonic_ns()
        self._open = []

    @contextlib.contextmanager
    def phase(self, name):
        began = time.monotonic_ns()
        entry = {"phase": name, "began_ns": began - self._start}
        self._open.append(entry)
        try:
            yield entry
        except BaseException as exc:                       # noqa: BLE001 - recorded, re-raised
            entry["error"] = repr(exc)
            raise
        finally:
            entry["ended_ns"] = time.monotonic_ns() - self._start
            entry["elapsed_ns"] = entry["ended_ns"] - entry["began_ns"]
            if entry in self._open:
                self._open.remove(entry)
            self.record["phases"].append(entry)

    def note(self, **fields):
        self.record.update(fields)

    def close(self, **fields):
        self.record.update(fields)
        total = time.monotonic_ns() - self._start
        # A phase entered but never left -- the shape an escaping exception
        # leaves -- would otherwise dissolve into the residual and read as
        # unaccounted time. Name it instead, so a reader can tell "this phase
        # did not finish" from "this time belonged to no phase".
        for entry in list(self._open):
            entry.update(ended_ns=total, elapsed_ns=total - entry["began_ns"], unterminated=True)
            self.record["phases"].append(entry)
        self._open.clear()
        claimed = sum(p.get("elapsed_ns", 0) for p in self.record["phases"])
        self.record.update(total_ns=total, claimed_ns=claimed, residual_ns=total - claimed,
                           unterminated_phases=[p["phase"] for p in self.record["phases"]
                                                if p.get("unterminated")],
                           incomplete=False)


class _Inert:
    """Zero-cost stand-in when tracing is off; identical surface."""

    @contextlib.contextmanager
    def phase(self, name):
        yield {}

    def note(self, **fields):
        pass

    def close(self, **fields):
        pass


_INERT = _Inert()
# The phase boundaries live deep inside the registration body while the scope is
# opened by its short public wrapper. A context variable carries the recorder
# between them without re-indenting the body around a `with`, and it inherits
# correctly across the direct synchronous call.
_current = contextvars.ContextVar("djinn_registration_trace", default=_INERT)


def current():
    """The recorder for the registration running on this context, or an inert one."""
    return _current.get()


@contextlib.contextmanager
def registration_trace(label, **fields):
    """Wrap one registration attempt. Yields a recorder; never raises its own error.

    The record is written even when the body raises, so a failed registration
    still reports which phase it died in.
    """
    path = _sink()
    if path is None:
        yield _INERT
        return
    try:  # noqa: SIM105 - a recorder that cannot be built must not fail registration
        recorder = _Recorder(label, fields)
    except Exception:                                      # noqa: BLE001
        yield _INERT
        return
    token = _current.set(recorder)
    try:
        yield recorder
    finally:
        _current.reset(token)
        try:
            recorder.close()
        except Exception:                                  # noqa: BLE001
            pass
        try:
            line = json.dumps(recorder.record, default=repr)
        except Exception:                                  # noqa: BLE001
            line = json.dumps({"schema": "djinn-registration-phase-trace/1",
                               "label": str(label), "unserializable": True})
        try:
            with _lock, open(path, "a") as stream:
                stream.write(line + "\n")
                stream.flush()
        except Exception:                                  # noqa: BLE001
            pass


def read_records(path):
    """Read a trace file, skipping nothing. Malformed lines are surfaced."""
    records, malformed = [], 0
    with open(path) as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except ValueError:
                malformed += 1
    return records, malformed
