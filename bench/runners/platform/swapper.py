"""Semantics-free LRU process swapper on NVIDIA cuda-checkpoint (mode 'ckpt').

The swapper keeps the charged GPU use of all tenant processes <= budget B:
- A process is IDLE between units (it emptied its PyTorch cache, then sent
  'release' and makes no CUDA call until its next 'acquire' returns). Only
  idle processes are suspended (the tool requires an idle process).
- Before a unit, the worker sends 'acquire'; the swapper evicts (suspends)
  least-recently-active idle processes until the requester fits, resumes the
  requester if it is suspended, and only then replies. The wait is inside the
  unit's latency (the worker took 'ready' before asking).
- All toggles run on one actor thread, so there is never more than one
  cuda-checkpoint operation at a time.
- If the requester alone exceeds B, the unit is refused; if it does not fit
  because other tenants are active, it waits (strict FIFO) until they release.
- A failed resume leaves the process in an undefined state (tool docs): the
  tenant is marked dead and its unit is an error; the worker then exits.
Charged bytes: footprint (reported torch reserved bytes + a fixed per-context
overhead) for idle/active processes, plus a per-tenant headroom for active
ones (the largest growth observed in one of its earlier units; a default for
its first). This is all a platform layer could observe; it knows nothing of KV.
"""
import hashlib
import json
import os
import queue
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# NVIDIA's cuda-checkpoint binary: CUDA_CHECKPOINT=<path>, else the one on PATH.
DEFAULT_TOOL = Path(os.environ.get("CUDA_CHECKPOINT") or shutil.which("cuda-checkpoint") or "cuda-checkpoint")
TOOL_SHA256 = "707fa7f54136824d6c1d6dd724b9b1717610f831033c00d06da474de363a06db"
GiB = 1 << 30


class CheckpointTool:
    """The real NVIDIA cuda-checkpoint binary (single-process toggle, driver >= 550)."""

    name = "cuda-checkpoint"

    def __init__(self, path=DEFAULT_TOOL, verify=True, timeout_s=600):
        self.path, self.timeout_s = str(path), timeout_s
        if verify:
            digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            if digest != TOOL_SHA256:
                raise RuntimeError(f"cuda-checkpoint sha256 mismatch: {digest}")

    def toggle(self, pid):
        try:
            r = subprocess.run([self.path, "--toggle", "--pid", str(pid)], capture_output=True, text=True,
                               timeout=self.timeout_s)
            return r.returncode, (r.stdout + r.stderr).strip()[:300]
        except subprocess.TimeoutExpired:
            return -1, f"toggle timed out after {self.timeout_s}s"

    def state(self, pid):
        r = subprocess.run([self.path, "--get-state", "--pid", str(pid)], capture_output=True, text=True,
                           timeout=60)
        return r.stdout.strip()


class SignalTool:
    """CPU test double: suspend = SIGSTOP, resume = SIGCONT, with an optional delay per toggle."""

    name = "signal-fake"

    def __init__(self, delay_s=0.0, fail_resume_pids=()):
        self.delay_s, self.fail_resume_pids = delay_s, set(fail_resume_pids)
        self.suspended, self.busy, self.max_concurrent, self.calls = set(), 0, 0, []
        self.lock = threading.Lock()

    def toggle(self, pid):
        with self.lock:
            self.busy += 1
            self.max_concurrent = max(self.max_concurrent, self.busy)
        try:
            time.sleep(self.delay_s)
            resuming = pid in self.suspended
            self.calls.append(("resume" if resuming else "suspend", pid))
            if resuming and pid in self.fail_resume_pids:
                return 1, "fake resume failure"
            try:
                os.kill(pid, signal.SIGCONT if resuming else signal.SIGSTOP)
            except ProcessLookupError:
                return 1, "no such process"
            (self.suspended.discard if resuming else self.suspended.add)(pid)
            return 0, ""
        finally:
            with self.lock:
                self.busy -= 1

    def state(self, pid):
        return "checkpointed" if pid in self.suspended else "running"


class StateFileTool(SignalTool):
    """CPU test double for whole replays: like the real tool, a 'suspended' process keeps running
    its CPU code (it can still talk to the swapper); only its 'GPU' is gone. The state is a file
    per pid, which the worker checks before computing (computing while suspended = protocol bug)."""

    name = "state-fake"

    def __init__(self, state_dir, delay_s=0.0, fail_resume_pids=()):
        super().__init__(delay_s, fail_resume_pids)
        self.dir = Path(state_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def toggle(self, pid):
        with self.lock:
            self.busy += 1
            self.max_concurrent = max(self.max_concurrent, self.busy)
        try:
            time.sleep(self.delay_s)
            resuming = pid in self.suspended
            self.calls.append(("resume" if resuming else "suspend", pid))
            if resuming and pid in self.fail_resume_pids:
                return 1, "fake resume failure"
            (self.dir / str(pid)).write_text("running" if resuming else "checkpointed")
            (self.suspended.discard if resuming else self.suspended.add)(pid)
            return 0, ""
        finally:
            with self.lock:
                self.busy -= 1


class Tenant:
    def __init__(self, tid):
        self.tid, self.pid, self.state = tid, None, "loading"
        self.footprint, self.headroom, self.last_active = 0, None, 0.0
        self.load_charge = 0


class Swapper:
    def __init__(self, budget_bytes, tool, log_path=None, ctx_overhead=600 << 20, default_headroom=GiB,
                 clock=time.monotonic):
        self.B, self.tool, self.clock = int(budget_bytes), tool, clock
        self.ctx_overhead, self.default_headroom = int(ctx_overhead), int(default_headroom)
        self.tenants, self.waiting, self.events, self.errors = {}, [], [], []
        self.q = queue.Queue()
        self.log = open(log_path, "a") if log_path else None
        self.thread = threading.Thread(target=self._run, name="swapper", daemon=True)
        self.sock_dir = self.sock_path = self.server = None
        self.max_charged = 0
        self.thread.start()

    # ---- accounting -------------------------------------------------------
    def charge(self, t):
        if t.state == "loading":
            return t.load_charge
        if t.state in ("idle", "idle_pinned"):
            return t.footprint
        if t.state == "active":
            return t.footprint + (t.headroom if t.headroom is not None else self.default_headroom)
        return 0  # suspended or dead

    def charged(self, exclude=None):
        return sum(self.charge(t) for t in self.tenants.values() if t.tid != exclude)

    def _event(self, **kw):
        kw["t"] = self.clock()
        self.events.append(kw)
        if self.log:
            self.log.write(json.dumps(kw) + "\n")
            self.log.flush()

    def _toggle(self, t, op):
        t0 = self.clock()
        rc, out = self.tool.toggle(t.pid)
        self._event(op=op, tenant=t.tid, pid=t.pid, dur_s=round(self.clock() - t0, 4), rc=rc, out=out,
                    footprint=t.footprint)
        return rc == 0, out

    def _make_room(self, need, exclude):
        """Suspend LRU idle processes until charged(others) + need <= B. Returns True if it fits."""
        while self.charged(exclude) + need > self.B:
            idle = [t for t in self.tenants.values() if t.state == "idle" and t.tid != exclude]
            if not idle:
                return False
            victim = min(idle, key=lambda t: t.last_active)
            ok, out = self._toggle(victim, "suspend")
            if ok:
                victim.state = "suspended"
            else:  # cannot evict it: it stays resident (pinned) until its next unit
                self.errors.append(f"suspend {victim.tid} failed: {out}")
                victim.state = "idle_pinned"
        return True

    # ---- actor ------------------------------------------------------------
    def _run(self):
        while True:
            msg, reply = self.q.get()
            if msg is None:
                return
            try:
                getattr(self, "_op_" + msg["op"])(msg, reply)
            except Exception as exc:  # never let the actor die
                self.errors.append(f"{msg.get('op')}: {exc!r}")
                if reply is not None:
                    reply.put({"ok": False, "status": "error", "detail": f"swapper: {exc!r}"})
            self.max_charged = max(self.max_charged, self.charged())

    def _op_reserve_load(self, msg, reply):
        t = self.tenants.setdefault(msg["tenant"], Tenant(msg["tenant"]))
        t.state, t.load_charge = "loading", 0
        need = int(msg["estimate"]) + self.ctx_overhead
        if need > self.B:
            t.state = "dead"
            reply.put({"ok": False, "status": "refused", "detail": f"model needs ~{need} B > budget {self.B}"})
            return
        self.waiting.append(("load", msg["tenant"], need, reply, self.clock()))
        self._drain()

    def _op_register(self, msg, reply):
        t = self.tenants.setdefault(msg["tenant"], Tenant(msg["tenant"]))
        t.pid, t.state = int(msg["pid"]), "idle"
        t.footprint = int(msg["footprint"]) + self.ctx_overhead
        t.last_active = self.clock()
        self._event(op="register", tenant=t.tid, pid=t.pid, footprint=t.footprint)
        reply.put({"ok": True})
        self._drain()

    def _op_acquire(self, msg, reply):
        t = self.tenants.get(msg["tenant"])
        if t is None or t.state == "dead":
            reply.put({"ok": False, "status": "error", "detail": "tenant not registered or dead"})
            return
        need = t.footprint + (t.headroom if t.headroom is not None else self.default_headroom)
        if need > self.B:
            reply.put({"ok": False, "status": "refused", "detail": f"tenant needs ~{need} B > budget {self.B}"})
            return
        self.waiting.append(("acquire", t.tid, need, reply, self.clock()))
        self._drain()

    def _op_release(self, msg, reply):
        t = self.tenants.get(msg["tenant"])
        if t is not None and t.state == "active":
            new_fp = int(msg["footprint"]) + self.ctx_overhead
            growth = max(0, int(msg.get("peak", 0)) + self.ctx_overhead - t.footprint)
            t.headroom = max(t.headroom or 0, growth)
            t.footprint, t.state, t.last_active = new_fp, "idle", self.clock()
        if reply is not None:
            reply.put({"ok": True})
        self._drain()

    def _op_forget(self, msg, reply):
        t = self.tenants.get(msg["tenant"])
        if t is not None:
            t.state = "dead"
            self._event(op="forget", tenant=t.tid)
        keep = []
        for w in self.waiting:
            if w[1] == msg["tenant"]:
                w[3].put({"ok": False, "status": "error", "detail": "tenant process exited"})
            else:
                keep.append(w)
        self.waiting = keep
        if reply is not None:
            reply.put({"ok": True})
        self._drain()

    def _drain(self):
        """Serve waiting requests in strict FIFO order (head-of-line blocks the rest)."""
        while self.waiting:
            kind, tid, need, reply, since = self.waiting[0]
            t = self.tenants[tid]
            # For an acquire, the requester's own current charge is replaced by `need`.
            if not self._make_room(need, exclude=tid if kind == "acquire" else None):
                return
            self.waiting.pop(0)
            waited = round(self.clock() - since, 4)
            if kind == "load":
                t.load_charge = need
                reply.put({"ok": True, "wait_s": waited})
                continue
            resumed = False
            if t.state == "suspended":
                ok, out = self._toggle(t, "resume")
                if not ok:
                    t.state = "dead"
                    self.errors.append(f"resume {tid} failed: {out}")
                    reply.put({"ok": False, "status": "error", "detail": f"resume failed: {out}"})
                    continue
                resumed = True
            t.state = "active"
            reply.put({"ok": True, "wait_s": waited, "resumed": resumed})

    # ---- in-process API ---------------------------------------------------
    def call(self, msg, timeout=None):
        reply = queue.Queue()
        self.q.put((msg, reply))
        return reply.get(timeout=timeout)

    def post(self, msg):
        self.q.put((msg, None))

    # ---- socket server for worker processes ------------------------------
    def serve(self):
        self.sock_dir = tempfile.mkdtemp(prefix="djsw-", dir="/tmp")
        self.sock_path = os.path.join(self.sock_dir, "s")
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(self.sock_path)
        os.chmod(self.sock_path, 0o600)
        self.server.listen(256)
        threading.Thread(target=self._accept, daemon=True).start()
        return self.sock_path

    def _accept(self):
        while True:
            try:
                conn, _ = self.server.accept()
            except OSError:
                return
            threading.Thread(target=self._conn, args=(conn,), daemon=True).start()

    def _conn(self, conn):
        f = conn.makefile("rw")
        try:
            for line in f:
                msg = json.loads(line)
                if msg["op"] == "release":
                    self.post(msg)  # no reply: the worker goes on immediately
                    continue
                f.write(json.dumps(self.call(msg)) + "\n")
                f.flush()
        except (OSError, ValueError):
            pass
        finally:
            conn.close()

    def stop(self):
        self.q.put((None, None))
        self.thread.join(timeout=30)
        if self.server is not None:
            self.server.close()
            try:
                os.unlink(self.sock_path)
                os.rmdir(self.sock_dir)
            except OSError:
                pass
        if self.log:
            self.log.close()

    def summary(self):
        ops = [e for e in self.events if e["op"] in ("suspend", "resume")]
        return {"tool": self.tool.name, "budget_bytes": self.B, "ctx_overhead": self.ctx_overhead,
                "default_headroom": self.default_headroom, "max_charged_bytes": self.max_charged,
                "suspends": sum(e["op"] == "suspend" for e in ops),
                "resumes": sum(e["op"] == "resume" for e in ops),
                "toggle_failures": sum(e["rc"] != 0 for e in ops), "errors": list(self.errors)}


class SwapClient:
    """Worker side of the swapper protocol (one Unix socket connection)."""

    def __init__(self, path):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(path)
        self.f = self.sock.makefile("rw")

    def _rpc(self, msg):
        self.f.write(json.dumps(msg) + "\n")
        self.f.flush()
        line = self.f.readline()
        if not line:
            raise ConnectionError("swapper closed the connection")
        return json.loads(line)

    def register(self, tenant, pid, footprint):
        return self._rpc({"op": "register", "tenant": tenant, "pid": pid, "footprint": footprint})

    def acquire(self, tenant):
        return self._rpc({"op": "acquire", "tenant": tenant})

    def release(self, tenant, footprint, peak):
        self.f.write(json.dumps({"op": "release", "tenant": tenant, "footprint": footprint, "peak": peak}) + "\n")
        self.f.flush()
