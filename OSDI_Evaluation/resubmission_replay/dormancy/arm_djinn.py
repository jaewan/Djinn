"""Arm C/C': Djinn, with declared or inferred dormancy.

One server, one registered model, N sessions that persist ACROSS turns. That
persistence is the whole point and it is why this cannot reuse the switching
harness, which closes its session after every turn.
"""
from __future__ import annotations

import time
from typing import List, Optional

from .arms import ArmFailure, TurnOutcome, device_bytes_for
from .workload import Workload

# What the COMPUTE handler reports, reduced to the shared definition.
#
# `already_resident_or_empty` is deliberately UNKNOWN rather than True. The
# handler uses one label for two different states -- KV still on the device
# (a genuine reuse) and no KV at all (the state was lost) -- and the experiment
# turns on telling those apart. Recording it as True would let a lost session
# count as evidence for the mechanism under test; recording it as False would
# penalise a real reuse. It is a gap in the server's reporting, and the honest
# response is to surface it, not to pick a side.
_KV_ACTION_REUSE = {
    "restored": True,            # came back from host
    "already_resident": True,    # never left the device
    "no_kv_state": False,        # the session lost its state
    "swapped_not_restored": False,   # parked, and the restore did not happen
    "kv_state_unknown": None,    # the manager could not say
    # Pre-fix servers report one label for resident AND empty. Those are
    # opposite answers, so it stays unknown rather than being guessed either way.
    "already_resident_or_empty": None,
}


def reduce_djinn_resume(compute_response: Optional[dict]) -> Optional[bool]:
    """Did this session resume onto state it did not have to recompute?"""
    if not isinstance(compute_response, dict):
        return None
    if compute_response.get("status") != "ok":
        return False
    action = compute_response.get("action")
    if action == "restored":
        return True
    return _KV_ACTION_REUSE.get(compute_response.get("kv_action"))


class DjinnArm:
    """Arm C when `declare=True`, arm C' when False."""

    def __init__(self, *, declare: bool = True, endpoint=None):
        self.name = "djinn_declared" if declare else "djinn_inferred"
        self.declare = declare
        self._endpoint = endpoint          # injected for tests; real client otherwise
        self._model = None
        self._sessions = {}
        self._pids: List[int] = []
        self._resumes = {}

    # -- lifecycle ---------------------------------------------------------
    def setup(self, work: Workload) -> None:
        if self._endpoint is None:
            self._endpoint = _LiveDjinn(idle_detector=not self.declare)
        self._model, self._pids = self._endpoint.start(work)

    def open_session(self, session: int) -> str:
        handle = f"dormancy-{session:04d}"
        self._sessions[handle] = {"turns": 0, "prior_prefix": 0}
        return handle

    def turn(self, handle: str, turn: int, prompt_ids: List[int]) -> TurnOutcome:
        state = self._sessions.get(handle)
        if state is None:
            raise ArmFailure(f"turn on an unopened session {handle!r}")
        resume = self._resumes.pop(handle, None)
        reused = reduce_djinn_resume(resume) if turn > 0 else None
        began = time.perf_counter()
        generated = self._endpoint.execute(self._model, handle, prompt_ids)
        state["turns"] += 1
        state["prior_prefix"] = len(prompt_ids)
        return TurnOutcome(generated_ids=generated, reused_state=reused,
                           detail={"resume": resume, "seconds": time.perf_counter() - began})

    def go_idle(self, handle: str, expected_seconds: float) -> None:
        """Declare dormancy (C), or say nothing and let the detector fire (C')."""
        if not self.declare:
            return
        self._endpoint.signal(handle, "IO_WAIT", int(expected_seconds * 1000))

    def wake(self, handle: str) -> None:
        """Resume. C signals COMPUTE; C' relies on the next request to fault it back."""
        if self.declare:
            self._resumes[handle] = self._endpoint.signal(handle, "COMPUTE", None)

    def idle_gpu_bytes(self) -> Optional[int]:
        return device_bytes_for(self._pids)

    def teardown(self) -> dict:
        closed = 0
        for handle in list(self._sessions):
            try:
                self._endpoint.close(handle)
                closed += 1
            except Exception:
                pass
        notes = self._endpoint.stop() if self._endpoint else {}
        return dict(sessions_closed=closed, **notes)


class _LiveDjinn:
    """The real client, plus the worker it needs.

    Djinn is a service. The client is GPU-free and talks to a worker that owns
    the device, so the arm has to start one -- `djinn.init()` on its own connects
    to nothing, which is what the first smoke run discovered.
    """

    PORT = 16191

    def __init__(self, idle_detector: bool = False, *, host_swap_pool_gb: float = 96.0,
                 idle_threshold_seconds: float = 1.0):
        self.idle_detector = idle_detector
        self.host_swap_pool_gb = host_swap_pool_gb
        self.idle_threshold_seconds = idle_threshold_seconds
        self._worker = None
        self._loop = None
        self._manager = None
        self._model = None
        self._log = None

    def start(self, work: Workload):
        import os
        import signal
        import subprocess
        import sys
        import tempfile
        import time
        from pathlib import Path

        repo = Path(__file__).resolve().parents[3]
        self._log = Path(tempfile.mkdtemp()) / "worker.log"
        env = dict(os.environ, PYTHONPATH=str(repo), PYTHONDONTWRITEBYTECODE="1",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        # The shipped server entry point, not a private reimplementation. It
        # already exposes the knobs this experiment needs -- the semantic
        # scheduler and its idle threshold are the inferred-dormancy control, and
        # the host swap pool is the budget the design requires be DECLARED,
        # because Djinn's ceiling here is host-bound rather than device-bound.
        command = [sys.executable, "-B", "-m", "djinn.server.server_main",
                   "--host", "127.0.0.1", "--port", str(self.PORT), "--gpu", "0",
                   "--ring-buffer", "--host-swap-pool-gb", str(self.host_swap_pool_gb),
                   "--registration-dtype", work.dtype,
                   "--registration-attention", "eager",
                   "--log-level", "warning"]
        if self.idle_detector:
            command += ["--enable-semantic-scheduler",
                        "--idle-threshold-seconds", str(self.idle_threshold_seconds)]
        def die_with_parent():
            # The worker is a grandchild of the orchestrator. Killing a cell
            # leaves it alive holding the whole device, which then makes the NEXT
            # arm refuse for a foreign process -- an orphan from run N poisoning
            # run N+1. PR_SET_PDEATHSIG makes the kernel reap it when this
            # process dies, however this process dies.
            try:
                import ctypes
                ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
            except Exception:
                pass

        with self._log.open("w") as sink:
            self._worker = subprocess.Popen(command, cwd=str(repo), env=env,
                                            stdout=sink, stderr=subprocess.STDOUT,
                                            preexec_fn=die_with_parent)

        import socket
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            if self._worker.poll() is not None:
                raise ArmFailure(
                    f"worker exited during startup (rc={self._worker.returncode}); "
                    f"log tail: {self._log.read_text()[-600:]}")
            with socket.socket() as probe:
                probe.settimeout(1.0)
                if probe.connect_ex(("127.0.0.1", self.PORT)) == 0:
                    break
            time.sleep(0.5)
        else:
            raise ArmFailure("worker did not accept connections within 600s")

        import asyncio
        import torch
        import djinn

        # The client must hold no device memory, or its footprint would be
        # charged to the arm's idle GPU bytes.
        if torch.cuda.is_initialized():
            raise ArmFailure("dormancy client must be GPU-free")
        self._loop = asyncio.new_event_loop()
        initialized = self._loop.run_until_complete(djinn.init_async(
            server_address=f"127.0.0.1:{self.PORT}", auto_connect=True,
            intercept_huggingface=True))
        if initialized.get("status") != "success":
            raise ArmFailure("client initialization failed: " + repr(initialized))

        import transformers
        from djinn.core.enhanced_model_manager import get_model_manager

        # Under interception this builds a WEIGHTLESS ghost, so it takes only the
        # identity. dtype and attention are the worker's to decide and were
        # passed to it above -- the intercepted client cannot carry them, and
        # passing them here is refused rather than ignored.
        self._model = transformers.AutoModelForCausalLM.from_pretrained(
            work.model, revision=work.revision)
        if getattr(self._model.config, "_commit_hash", None) != work.revision:
            raise ArmFailure("loaded a different checkpoint revision than the plan pinned")
        self._manager = get_model_manager()
        self._loop.run_until_complete(self._manager.register_model(self._model))
        # Device bytes belong to the WORKER, not this GPU-free client.
        return self._model, [self._worker.pid]

    def execute(self, model, handle, prompt_ids):
        import torch

        result, metrics = self._loop.run_until_complete(
            self._manager.execute_model(model, {"input_ids": torch.tensor([prompt_ids])},
                                        hints={"session_id": handle}, return_metrics=True))
        returned = metrics.get("session_id")
        if isinstance(returned, str) and returned and returned != handle:
            raise ArmFailure(f"server answered for session {returned!r}, asked for {handle!r}")
        return result

    def signal(self, handle, phase, estimated_resume_ms):
        import djinn
        return djinn.signal_phase(phase, session_id=handle,
                                  estimated_resume_ms=estimated_resume_ms)

    def close(self, handle):
        import djinn
        return djinn.close_session(handle)

    def stop(self) -> dict:
        notes = {"idle_detector": self.idle_detector,
                 "host_swap_pool_gb": self.host_swap_pool_gb,
                 "idle_threshold_seconds": self.idle_threshold_seconds}
        if self._worker is not None and self._worker.poll() is None:
            self._worker.terminate()
            try:
                self._worker.wait(timeout=60)
            except Exception:
                self._worker.kill()
            notes["worker_rc"] = self._worker.returncode
        if self._loop is not None:
            self._loop.close()
        return notes
