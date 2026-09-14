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
            self._endpoint = _LiveDjinn()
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
    """The real client. Separated so the arm's logic is testable without a GPU."""

    def start(self, work: Workload):
        import os
        import torch
        import transformers
        import djinn

        djinn.init()
        model = transformers.AutoModelForCausalLM.from_pretrained(
            work.model, revision=work.revision, torch_dtype=getattr(torch, work.dtype),
            attn_implementation="eager", local_files_only=True).eval()
        if getattr(model.config, "_commit_hash", None) != work.revision:
            raise ArmFailure("worker loaded a different checkpoint revision")
        return model, [os.getpid()]

    def execute(self, model, handle, prompt_ids):
        import asyncio
        import torch
        from djinn.core.enhanced_model_manager import get_model_manager

        manager = get_model_manager()
        result, metrics = asyncio.get_event_loop().run_until_complete(
            manager.execute_model(model, {"input_ids": torch.tensor([prompt_ids])},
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
        return {}
