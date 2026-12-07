"""Reusable trace-replay runner skeleton (SPEC step 2).

The skeleton owns the wall clock, the closed loop inside each tenant and the result log. A subclass owns
execution:
  setup()                 load models etc. (before the clock starts)
  on_ready(unit)          a unit became ready (unit.ready is its scheduled ready time)
  poll(deadline)          do work or wait, returning no later than ~deadline; report completions with
                          self.complete(unit, status, end, first=..., tokens_out=..., detail=...)
  teardown(), run_config(), memory_stats()
Readiness: tenant start_s for the first unit; afterwards previous end + pause_before_s / think_before_s,
whatever the previous status was (a refused or failed turn still ends the client's wait).
At the run end every ready but not completed unit is written as 'unfinished' with its partial progress
(unit.first, unit.tokens_out, which the subclass keeps current).
"""
import hashlib
import collections
import heapq
import json
import resource
import time

from pathlib import Path

from workload.trace import load_trace, sha256

HARNESS_ROOT = Path(__file__).resolve().parents[1]
CODE_SUFFIXES = {".py", ".sh", ".c"}


def harness_digest(root=HARNESS_ROOT):
    """sha256 over the harness code (path + bytes of every .py/.sh/.c file), so
    each run names the exact harness that produced it (red team, compbase r3)."""
    root, h = Path(root), hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in CODE_SUFFIXES
                       and "__pycache__" not in p.parts):
        h.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


def source_provenance(source):
    """The exact code a run used: commit, dirty flag and a hash of every uncommitted
    change (tracked diff plus untracked files), or None without a source tree."""
    if not source:
        return None
    import subprocess
    git = lambda *a: subprocess.run(["git", "-C", str(source), *a], capture_output=True, text=True).stdout
    sha = git("rev-parse", "HEAD").strip()
    status = git("status", "--porcelain", "--untracked-files=all")
    h = hashlib.sha256(git("diff", "HEAD", "--binary").encode())
    for line in status.splitlines():
        if line.startswith("?? "):
            path = Path(source) / line[3:]
            h.update(line[3:].encode() + b"\0" + (path.read_bytes() if path.is_file() else b"") + b"\0")
    return {"path": str(source), "sha": sha or None, "dirty": bool(status.strip()),
            "diff_sha256": h.hexdigest()}


class Unit:
    __slots__ = ("line", "tenant", "ready", "first", "tokens_out", "digest", "timing", "visible")

    def __init__(self, line, tenant, ready):
        self.line, self.tenant, self.ready = line, tenant, ready
        self.first, self.tokens_out, self.digest, self.timing = None, 0, None, None

    @property
    def kind(self):
        return self.line["kind"]

    @property
    def tid(self):
        return self.line["tenant"]

    @property
    def index(self):
        return self.line["turn"] if self.kind == "turn" else self.line["step"]


class ReplayRunner:
    system = "base"

    def __init__(self, trace_path, out_path, config=None, clock=time.monotonic):
        self.trace_path, self.out_path = str(trace_path), str(out_path)
        self.config = dict(config or {})
        self.clock = clock
        self.header, self.tenants, self.units = load_trace(trace_path)
        self.duration = float(self.config.get("duration_s", self.header["duration_s"]))
        self.inflight = {}  # (tid, index) -> Unit
        self.errors = []
        self._out = None

    # ---- subclass interface
    def setup(self):
        pass

    def on_ready(self, unit):
        raise NotImplementedError

    def poll(self, deadline):
        raise NotImplementedError

    def teardown(self):
        pass

    def run_config(self):
        return {}

    def gpu_name(self):
        return "none"

    def memory_stats(self):
        return {"host_maxrss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}

    # ---- provided
    def write(self, rec):
        self._out.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self._out.flush()

    def gap_before(self, tid, k):
        line = self.units[tid][k]
        return line.get("pause_before_s", line.get("think_before_s", 0.0))

    def schedule(self, tid, k, ready):
        if k < len(self.units[tid]):
            self._seq += 1
            heapq.heappush(self._heap, (ready, self._seq, tid, k))

    STALL_WINDOW_S = 60.0
    STALL_MIN_OFFERS = 10

    def _watch(self, status, now):
        """Liveness watchdog (nsweep_20261206 n32-s3 served nothing for its last two minutes).

        After the warm-up, a window of STALL_WINDOW_S with at least STALL_MIN_OFFERS completions
        and none ok is recorded as a stall (at most one per window). With config stop_on_stall
        the run ends there; its in-flight units are written as unfinished, as at any run end."""
        t0 = getattr(self, "t0", None)
        header = getattr(self, "header", None) or {}
        if t0 is None or now < t0 + float(header.get("warmup_s", 0.0)):
            return
        recent = self.__dict__.setdefault("_recent", collections.deque())
        stalls = self.__dict__.setdefault("stalls", [])
        recent.append((now, status == "ok"))
        while recent and recent[0][0] < now - self.STALL_WINDOW_S:
            recent.popleft()
        if (len(recent) >= self.STALL_MIN_OFFERS and not any(ok for _, ok in recent)
                and (not stalls or now - stalls[-1]["t"] >= self.STALL_WINDOW_S)):
            stalls.append({"t": now, "since_start_s": now - t0, "offers": len(recent), "kind": "no_success"})
            if self.config.get("stop_on_stall"):
                self.t_end = min(getattr(self, "t_end", now), now)

    def _watch_idle(self, now):
        """The other liveness failure: nothing completes at all (a hung worker). After the
        warm-up, units in flight and no completion for STALL_WINDOW_S is recorded as a stall."""
        t0 = getattr(self, "t0", None)
        header = getattr(self, "header", None) or {}
        if t0 is None or not self.inflight:
            return
        last = max(self.__dict__.get("_last_completion", t0), t0 + float(header.get("warmup_s", 0.0)))
        stalls = self.__dict__.setdefault("stalls", [])
        if now - last >= self.STALL_WINDOW_S and (not stalls or now - stalls[-1]["t"] >= self.STALL_WINDOW_S):
            stalls.append({"t": now, "since_start_s": now - t0, "offers": 0, "in_flight": len(self.inflight),
                           "kind": "no_completion"})
            if self.config.get("stop_on_stall"):
                self.t_end = min(getattr(self, "t_end", now), now)

    def complete(self, unit, status, end, first=None, tokens_out=None, detail=""):
        self._last_completion = self.clock()
        self._watch(status, self._last_completion)
        self.inflight.pop((unit.tid, unit.index), None)
        if first is not None:
            unit.first = first
        if tokens_out is not None:
            unit.tokens_out = tokens_out
        self.write(self.record(unit, status, end, detail))
        nxt = self._pos[unit.tid] = self._pos[unit.tid] + 1
        if nxt < len(self.units[unit.tid]):   # the trace may end before the run does
            self.schedule(unit.tid, nxt, (end if end is not None else self.clock()) + self.gap_before(unit.tid, nxt))

    def record(self, unit, status, end, detail=""):
        rec = {"kind": unit.kind, "system": self.system, "tenant": unit.tid, unit.kind: unit.index,
               "ready": unit.ready, "end": end, "status": status}
        if unit.kind == "turn":
            rec.update(first=unit.first, tokens_out=unit.tokens_out, tokens_target=unit.line["output_tokens"])
        if detail:
            rec["detail"] = detail
        if getattr(unit, "digest", None):
            rec["digest"] = unit.digest       # --logit-digest: bitwise identity of the step's output
        if getattr(unit, "timing", None):
            rec["timing"] = unit.timing       # --step-timing: where a step's time went
        return rec

    def run(self):
        with open(self.out_path, "w") as self._out:
            self.setup()
            self._heap, self._seq, self._pos = [], 0, {}
            t0 = self.clock()
            self.t0, self.t_end = t0, t0 + self.duration
            hdr = {k: v for k, v in self.header.items() if k != "kind"}
            self.write({"kind": "run", "system": self.system, "trace": self.trace_path,
                        "trace_sha256": sha256(self.trace_path), "harness_sha256": harness_digest(),
                        "source_provenance": source_provenance(self.config.get("source")),
                        "gpu": self.gpu_name(),
                        "budget_bytes": self.config.get("budget_bytes"), "start": t0, "stop": None,
                        "duration_s": self.duration, "trace_header": hdr,
                        "tenants": {t: x.get("class", f"{x['type']}:{x['model']}") for t, x in self.tenants.items()},
                        "config": {**self.config, **self.run_config()}})
            for tid, ten in self.tenants.items():
                self._pos[tid] = 0
                self.schedule(tid, 0, t0 + ten["start_s"] + self.gap_before(tid, 0))
            try:
                while True:
                    now = self.clock()
                    if now >= self.t_end:
                        break
                    while self._heap and self._heap[0][0] <= now:
                        ready, _, tid, k = heapq.heappop(self._heap)
                        unit = Unit(self.units[tid][k], self.tenants[tid], ready)
                        self.inflight[(tid, unit.index)] = unit
                        self.on_ready(unit)
                    deadline = min(self._heap[0][0], self.t_end) if self._heap else self.t_end
                    if self.inflight:      # wake at least once a window so a hang is noticed
                        deadline = min(deadline, now + self.STALL_WINDOW_S / 4)
                    self.poll(deadline)
                    self._watch_idle(self.clock())
            except Exception as e:  # recorded, then re-raised after the footer
                self.errors.append(repr(e))
                raise
            finally:
                stop = self.clock()
                while self._heap and self._heap[0][0] <= stop:  # ready while the runner was busy
                    ready, _, tid, k = heapq.heappop(self._heap)
                    unit = Unit(self.units[tid][k], self.tenants[tid], ready)
                    self.inflight[(tid, unit.index)] = unit
                for unit in sorted(self.inflight.values(), key=lambda u: u.ready):
                    self.write(self.record(unit, "unfinished", None, "ready at run end"))
                self.write({"kind": "run_end", "system": self.system, "start": t0, "stop": stop,
                            "errors": self.errors, "stalls": getattr(self, "stalls", []), **self.memory_stats()})
                self.teardown()


def output_digest(result):
    """sha256 over the step's returned tensors (sorted by key), dtype and shape included: equal
    digests mean bitwise-equal outputs. Used to check that execution modes change no result."""
    import hashlib
    import torch
    items = sorted(result.items()) if isinstance(result, dict) else [("", result)]
    h, hashed = hashlib.sha256(), 0
    for key, value in items:
        if torch.is_tensor(value):
            t = value.detach().cpu().contiguous()
            h.update(f"{key}|{t.dtype}|{tuple(t.shape)}|".encode())
            h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
            hashed += 1
    return h.hexdigest()[:32] if hashed else None     # nothing to compare: no digest, never a false match
