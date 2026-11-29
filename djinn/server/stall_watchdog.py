"""Diagnose a long synchronous stall from inside the process.

perf, ftrace, py-spy and /proc/<pid>/stack all need privileges this host does
not grant (perf_event_paranoid=4, no tracefs, kernel stacks root-only). What is
readable without privilege is enough to separate the candidates:

  * /proc/<tid>/stat  -> R running, S sleeping, D uninterruptible
  * /proc/<tid>/wchan -> the kernel function a blocked task sits in
  * /proc/<pid>/io    -> whether bytes are actually moving
  * /proc/vmstat      -> compaction and reclaim activity, system-wide

A stall in D with a reclaim or compaction wchan and rising vmstat counters is
memory pressure. A stall in D on io_schedule with rising read_bytes is storage.
A stall in R with a Python frame is userspace. A stall in S on a driver symbol
is the GPU. These are different bugs and guessing between them is what made the
earlier attempts fail.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback

VMSTAT_KEYS = ("compact_stall", "compact_fail", "compact_success",
               "pgsteal_kswapd", "pgsteal_direct", "pgscan_direct",
               "nr_free_pages", "pgmajfault", "thp_fault_alloc", "thp_collapse_alloc")


def _read(path, default=""):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return default


def vmstat():
    out = {}
    for line in _read("/proc/vmstat").splitlines():
        key, _, value = line.partition(" ")
        if key in VMSTAT_KEYS:
            out[key] = int(value)
    return out


def proc_io():
    out = {}
    for line in _read(f"/proc/{os.getpid()}/io").splitlines():
        key, _, value = line.partition(": ")
        if key in ("read_bytes", "write_bytes", "rchar", "wchar"):
            out[key] = int(value)
    return out


def proc_status():
    out = {}
    for line in _read(f"/proc/{os.getpid()}/status").splitlines():
        key, _, value = line.partition(":")
        if key in ("VmRSS", "VmSwap", "voluntary_ctxt_switches", "nonvoluntary_ctxt_switches"):
            out[key] = value.strip()
    return out


def thread_states():
    """State and blocking kernel function for every thread in this process."""
    names = {t.ident: t.name for t in threading.enumerate()}
    frames = sys._current_frames()
    rows = []
    for entry in Path(f"/proc/{os.getpid()}/task").iterdir():
        try:
            tid = int(entry.name)
        except ValueError:
            continue
        stat = _read(entry / "stat")
        # comm may contain spaces/parens; state is the field after the last ')'
        state = stat[stat.rfind(")") + 2:].split(" ")[0] if ")" in stat else "?"
        row = dict(tid=tid, state=state, wchan=_read(entry / "wchan") or "-",
                   name=names.get(tid, "-"))
        frame = frames.get(tid)
        if frame is not None:
            row["python"] = [f"{f.filename.split('/')[-1]}:{f.lineno} {f.name}"
                             for f in traceback.extract_stack(frame)[-6:]]
        rows.append(row)
    return rows


class StallWatchdog:
    """Sample this process while a synchronous region runs longer than expected."""

    def __init__(self, label, *, threshold_s=5.0, period_s=3.0, sink=None):
        self.label = label
        self.threshold_s = threshold_s
        self.period_s = period_s
        self.sink = sink or os.environ.get("DJINN_STALL_WATCHDOG")
        self.samples = []
        self._stop = threading.Event()
        self._thread = None
        self._began = None
        self._vmstat0 = None
        self._io0 = None

    def __enter__(self):
        if not self.sink:
            return self
        self._began = time.perf_counter()
        self._rss0 = proc_status().get("VmRSS", "")
        self._vmstat0, self._io0 = vmstat(), proc_io()
        self._thread = threading.Thread(target=self._run, name="stall-watchdog", daemon=True)
        self._thread.start()
        return self

    def _run(self):
        # Only start sampling once the region is already anomalous, so a normal
        # fast path is not perturbed by the observation.
        if self._stop.wait(self.threshold_s):
            return
        while not self._stop.wait(self.period_s):
            self.samples.append(dict(at_s=round(time.perf_counter() - self._began, 3),
                                     threads=thread_states(), status=proc_status(),
                                     vmstat=vmstat(), io=proc_io()))

    def __exit__(self, *exc):
        if not self.sink or self._thread is None:
            return False
        self._stop.set()
        self._thread.join(timeout=5.0)
        elapsed = time.perf_counter() - self._began
        # Record EVERY region, not only slow ones. Without the fast regions there
        # is no control: a counter that moves during a stall proves nothing if
        # nobody checked whether it also moves when the same code is quick.
        if True:
            record = dict(label=self.label, elapsed_s=round(elapsed, 3), samples=self.samples,
                          vmstat_delta={k: vmstat().get(k, 0) - self._vmstat0.get(k, 0)
                                        for k in self._vmstat0},
                          io_delta={k: proc_io().get(k, 0) - self._io0.get(k, 0)
                                    for k in self._io0},
                          rss_before=self._rss0, rss_after=proc_status().get("VmRSS", ""))
            try:
                with open(self.sink, "a") as stream:
                    stream.write(json.dumps(record) + "\n")
                    stream.flush()
            except OSError:
                pass
        return False
