"""Certified private-Data inference executable for the V4 FULL_COPY path."""
from __future__ import annotations
import hashlib
from typing import Any, Callable, Mapping
import torch
from .contract import (ExecutionSlot, ProgramPlan, PublicationCandidate,
                       ResourceBounds, TerminalCompletion, V4ContractError,
                       _canonical)

class InferenceEffectExecutable:
    """Unsealed reference executable for mechanism tests only.

    ``ProgramArena`` refuses this object on production paths. Production V4
    execution requires ``CertifiedTorchExecutable`` and its sealed AOTI
    manifest. The implementation receives private inactive Data and never a
    process root, receipt table, capability, or active generation.
    """
    is_sealed_v4_artifact = False
    def __init__(self, *, plan: ProgramPlan,
                 implementation: Callable[[Mapping[str, torch.Tensor], Mapping[str, Any]], Any]) -> None:
        if plan.executable_kind.value != "inference_effect":
            raise V4ContractError("inference executable requires INFERENCE_EFFECT plan")
        if not callable(implementation): raise TypeError("effect implementation must be callable")
        self._plan, self._implementation = plan, implementation
    def descriptor(self) -> ProgramPlan: return self._plan
    def resource_bounds(self) -> ResourceBounds: return self._plan.resource_bounds
    def prepare_slot(self, slot: ExecutionSlot, plan: ProgramPlan) -> None:
        if plan.plan_digest != self._plan.plan_digest: raise V4ContractError("plan drift")
        missing = set(plan.read_before_write_groups + plan.full_overwrite_groups) - set(slot.inactive_data)
        if missing: raise V4ContractError("slot lacks certified Data groups")
    def submit(self, slot: ExecutionSlot, inputs: Mapping[str, Any], terminal_sink: TerminalCompletion) -> Mapping[str, Any]:
        try:
            if slot.stream is not None:
                with torch.cuda.stream(slot.stream):
                    value = self._implementation(slot.inactive_data, inputs)
                terminal_sink.record_on_cuda(stream=slot.stream)
            else:
                value = self._implementation(slot.inactive_data, inputs)
                terminal_sink.succeed()
            return value if isinstance(value, Mapping) else {"output": value}
        except BaseException as exc:
            if slot.stream is not None:
                terminal_sink.fail_after_cuda(stream=slot.stream, error=exc)
            else:
                terminal_sink.fail(exc)
            raise
    def validate_successor(self, slot: ExecutionSlot, outputs: Mapping[str, Any]) -> PublicationCandidate:
        if slot.terminal is None: raise V4ContractError("missing terminal completion")
        # An output must be its own immutable allocation. Returning a state
        # view would let a future A/B reuse silently alter a replay artifact.
        state_ptrs = {
            tensor.data_ptr() for tensor in (*slot.active_data.values(), *slot.inactive_data.values())
            if tensor.numel()
        }
        for output in outputs.values():
            if isinstance(output, torch.Tensor) and output.numel() and output.data_ptr() in state_ptrs:
                raise V4ContractError("output aliases reusable Data backing")
        # Candidate identity contains logical plan/slot generation and names,
        # never a storage address or CUDA event identity.
        digest = hashlib.sha256(_canonical({"plan": self._plan.plan_digest, "generation": slot.generation, "outputs": sorted(outputs)})).hexdigest()
        return PublicationCandidate(digest, digest, slot.terminal)
