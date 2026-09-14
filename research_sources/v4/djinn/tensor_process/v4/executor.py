"""Direct V4 execution skeleton with publish-after-terminal semantics."""
from __future__ import annotations
from typing import Any, Callable, Mapping
import torch
from .contract import CertifiedExecutable, ProgramPlan, PublicationCandidate, TerminalCompletion
from .slots import ExecutionSlotPool

class V4ExecutionError(RuntimeError): pass

class V4TransitionExecutor:
    """Physical executor only; the injected publisher remains the authority."""
    def __init__(self, *, pool: ExecutionSlotPool, publisher: Callable[[PublicationCandidate, Mapping[str, Any]], None]) -> None:
        self._pool, self._publisher = pool, publisher

    def execute(self, *, plan: ProgramPlan, executable: CertifiedExecutable, committed: Mapping[str, Any], inputs: Mapping[str, Any], cancelled: Callable[[], bool] | None = None) -> Mapping[str, Any]:
        if executable.descriptor().plan_digest != plan.plan_digest: raise V4ExecutionError("executable plan mismatch")
        if cancelled and cancelled(): raise V4ExecutionError("cancelled before submission")
        slot = self._pool.lease(plan=plan, committed=committed)
        # Pure regions may have no Data.  Their stream is still slot-owned and
        # must cover compiled CUDA kernels and their terminal event.
        if slot.stream is None:
            for value in inputs.values():
                if isinstance(value, torch.Tensor) and value.device.type == "cuda":
                    slot.stream = torch.cuda.Stream(device=value.device)
                    break
        terminal = TerminalCompletion()
        slot.terminal = terminal
        submitted = False
        physical_publish = None
        try:
            executable.prepare_slot(slot, plan)
            if cancelled and cancelled(): raise V4ExecutionError("cancelled before submission")
            submitted = True
            outputs = executable.submit(slot, inputs, terminal)
            terminal.wait()
            if cancelled and cancelled(): raise V4ExecutionError("cancelled after submission")
            candidate = executable.validate_successor(slot, outputs)
            if candidate.terminal is not terminal:
                raise V4ExecutionError("candidate must carry the submitted terminal token")
            physical_publish = self._pool.publish(slot, terminal=terminal)
            try:
                self._publisher(candidate, outputs)
            except BaseException:
                self._pool.rollback_publish(
                    slot, terminal=terminal, prior=physical_publish,
                )
                physical_publish = None
                raise
            return outputs
        finally:
            if submitted and not terminal.done:
                # A submitted region owns the slot until its real terminal
                # event is safe, including failure/cancellation paths.
                terminal.wait()
            elif not submitted and not terminal.done:
                terminal.fail(V4ExecutionError("submission did not begin"))
            self._pool.release(slot, terminal=terminal)
