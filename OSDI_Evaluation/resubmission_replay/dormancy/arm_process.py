"""Arm A: process-per-session, and A' the same thing under CUDA MPS.

This is the baseline the abstract's claim is *about* -- "the parking lot" -- and
the design pre-registers its outcome: one Python process per session, model
loaded, KV held, OOM at N around 3, record the exact failure. It is a strawman
by construction, but an unmeasured strawman is an argument rather than a
result, so it is measured.

Two things this arm must get right to be worth reporting:

  * It must be the BEST version of the baseline, not a convenient one. Each
    worker owns its session outright and keeps its KV resident for the whole
    cell, so its state always survives and its continuation turns feed only new
    tokens. If it loses, it loses on architecture -- N private copies of the
    weights -- and not on an implementation someone can fix.
  * It must fail HONESTLY. The interesting datum is where and how it dies, so
    an out-of-memory during session admission is captured verbatim from the
    worker that suffered it and raised as ArmFailure, never smoothed into a
    smaller N or a retry.

A' adds nothing but CUDA MPS, which removes the per-process context tax and not
the per-process weight copy. The arm does not start the MPS daemon: that is a
machine-wide, privileged change, and silently enabling it would alter every
other job on the host. It verifies the daemon is already running and refuses
otherwise, so an A' result can never be an A result wearing the wrong label.
"""

from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import List, Optional

from .arms import ArmFailure, TurnOutcome, device_bytes_for, with_descendants
from .workload import Workload

WORKER = Path(__file__).resolve().parent / "process_worker.py"
#: A worker loading an 8B checkpoint from a warm page cache takes tens of
#: seconds; from cold storage, minutes. Generous, because a timeout here would
#: be recorded as the baseline's failure when it is the harness's.
READY_TIMEOUT_S = 900.0
TURN_TIMEOUT_S = 600.0


def mps_is_running() -> bool:
    """Is a CUDA MPS control daemon actually up on this machine?"""
    pipe = os.environ.get("CUDA_MPS_PIPE_DIRECTORY", "/tmp/nvidia-mps")
    if Path(pipe, "control").exists():
        return True
    try:
        out = subprocess.run(["pgrep", "-x", "nvidia-cuda-mps-control"],
                             capture_output=True, text=True, timeout=10)
        return out.returncode == 0 and bool(out.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


class _Worker:
    """One session's process: its own interpreter, weights and KV."""

    def __init__(self, session: int, work: Workload):
        self.session = session
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

        def isolate():
            os.setsid()
            try:
                import ctypes
                ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
            except Exception:
                pass

        # stderr to a FILE, not a pipe. transformers writes shard-loading
        # progress and warnings there, and a pipe nobody drains fills its 64 KiB
        # buffer and blocks the worker mid-load -- which would look exactly like
        # a slow model load and be recorded as this arm's failure.
        self._err_path = Path(tempfile.mkdtemp()) / f"session-{session}.err"
        self._err = self._err_path.open("w")
        self.proc = subprocess.Popen(
            [sys.executable, "-B", str(WORKER)], env=env, preexec_fn=isolate,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self._err, text=True, bufsize=1)
        # One reader thread per worker, so stdout is always being drained and a
        # read can be given a real deadline. A bare readline() cannot: it blocks
        # forever, which made the timeouts below decoration rather than bounds.
        self._lines: "queue.Queue[Optional[str]]" = queue.Queue()
        self._reader = threading.Thread(target=self._drain, daemon=True,
                                        name=f"armA-reader-{session}")
        self._reader.start()
        self._send({"model": work.model, "revision": work.revision,
                    "dtype": work.dtype})
        hello = self._recv(READY_TIMEOUT_S)
        if not hello.get("ready"):
            detail = hello.get("error", "worker exited before reporting ready")
            self.kill()
            # Verbatim. This IS the measurement for this arm.
            raise ArmFailure(
                f"process-per-session worker for session {session} could not "
                f"start: {detail}")
        self.device_bytes_at_start = hello.get("device_bytes")

    def __repr__(self):
        return f"<armA session {self.session} pid {self.proc.pid}>"

    def _send(self, payload) -> None:
        if self.proc.stdin is None or self.proc.poll() is not None:
            raise ArmFailure(f"worker for session {self.session} is gone")
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()

    def _drain(self) -> None:
        try:
            for line in self.proc.stdout:
                self._lines.put(line)
        except (OSError, ValueError):
            pass
        finally:
            self._lines.put(None)          # EOF

    def _stderr_tail(self) -> str:
        # Reads the FILE, and tolerates the handle already being closed: the
        # timeout path kills the worker before reporting, and an exception
        # raised while building a diagnostic would replace the diagnostic.
        try:
            if not self._err.closed:
                self._err.flush()
        except (OSError, ValueError):
            pass
        try:
            return self._err_path.read_text().strip()[-1500:]
        except OSError:
            return ""

    def _recv(self, timeout: float) -> dict:
        """One answer, or a bounded failure. Never an unbounded wait."""
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            # Tail first, then kill: killing closes the handle this reads.
            tail = self._stderr_tail()
            self.kill()
            return {"ready": False,
                    "error": f"worker did not answer within {timeout:.0f}s; "
                             f"stderr tail: {tail}"}
        if line is None:                   # the worker's stdout closed
            rc = self.proc.poll()
            err = self._stderr_tail()
            return {"ready": False,
                    "error": f"worker exited rc={rc}: {err}" if err
                             else f"worker exited rc={rc} with no output"}
        return json.loads(line)

    def turn(self, prompt_ids: List[int], max_new_tokens: int) -> dict:
        self._send({"cmd": "turn", "prompt_ids": list(prompt_ids),
                    "max_new_tokens": int(max_new_tokens)})
        answer = self._recv(TURN_TIMEOUT_S)
        if "error" in answer:
            raise ArmFailure(f"session {self.session} turn failed: {answer['error']}")
        return answer

    def kill(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.send_signal(signal.SIGTERM)
                try:
                    self.proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=30)
        except OSError:
            pass
        try:
            self._err.close()
        except OSError:
            pass


class ProcessArm:
    """Arm A when `mps=False`, arm A' when True."""

    def __init__(self, *, mps: bool = False):
        self.name = "process_per_session_mps" if mps else "process_per_session"
        self.mps = mps
        self._work: Optional[Workload] = None
        self._workers = {}
        self._admitted = 0
        self._failed_at: Optional[int] = None
        self._failure: Optional[str] = None

    # -- lifecycle ---------------------------------------------------------
    def setup(self, work: Workload) -> None:
        if self.mps and not mps_is_running():
            raise ArmFailure(
                "arm A' requires a running CUDA MPS control daemon; none found. "
                "Start nvidia-cuda-mps-control deliberately -- this arm will not "
                "enable a machine-wide mode on its own, and an A' result "
                "measured without MPS would be an A result with the wrong label.")
        self._work = work

    def open_session(self, session: int):
        """Admit one session, or record exactly how the parking lot fills up."""
        assert self._work is not None, "setup() first"
        try:
            worker = _Worker(session, self._work)
        except ArmFailure as exc:
            self._failed_at = session
            self._failure = str(exc)
            raise
        self._workers[session] = worker
        self._admitted += 1
        return session

    def turn(self, handle, turn: int, prompt_ids: List[int]) -> TurnOutcome:
        worker = self._workers.get(handle)
        if worker is None:
            raise ArmFailure(f"turn on an unopened session {handle!r}")
        answer = worker.turn(prompt_ids, self._work.generated_tokens)
        return TurnOutcome(
            generated_ids=[int(t) for t in answer.get("generated_ids", [])],
            # A dedicated process never evicts, so on every turn after the
            # first its state is there by construction. Reported as measured
            # rather than assumed: the worker says whether its cache actually
            # matched the prompt it was handed.
            reused_state=answer.get("reused") if turn > 0 else None,
            detail={"device_bytes": answer.get("device_bytes")})

    def go_idle(self, handle, expected_seconds: float) -> None:
        """Nothing happens. That is the whole point of this arm.

        There is no dormancy mechanism to invoke: a private process holds its
        weights and its KV on the device for as long as it lives, whether the
        session is thinking or not. The idle residency this produces is the
        cost the experiment exists to compare against.
        """

    def wake(self, handle) -> None:
        """Also nothing: it never slept."""

    # -- observation -------------------------------------------------------
    def owned_pids(self) -> list:
        return with_descendants([w.proc.pid for w in self._workers.values()
                                 if w.proc.poll() is None])

    def idle_gpu_bytes(self) -> int:
        return device_bytes_for(self.owned_pids())

    def teardown(self) -> dict:
        for worker in self._workers.values():
            worker.kill()
        notes = {"sessions_admitted": self._admitted,
                 "mps": self.mps and mps_is_running()}
        if self._failed_at is not None:
            # The pre-registered datum: where the parking lot ran out.
            notes["admission_failed_at_session"] = self._failed_at
            notes["admission_failure"] = self._failure
        self._workers.clear()
        return notes
