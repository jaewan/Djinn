"""Side-by-side direct V4 authority path for admitted plans only."""
from __future__ import annotations
from typing import Any, Mapping
import torch
from .contract import CertifiedExecutable, ProgramPlan
from .executor import V4TransitionExecutor
from .publication import V4Receipt
from .slots import ExecutionSlotPool

class DirectPathError(RuntimeError): pass

class V4DirectPath:
    """Removed prototype; V4 deployment is owned by ProcessAuthority."""
    def __init__(self, *, slots: int = 1) -> None:
        raise DirectPathError(
            "V4DirectPath was retired; install a V4 backend under ProcessAuthority"
        )
        # Unreachable implementation is retained temporarily for source
        # archaeology while downstream users move to the authority seam.
        if slots != 1:
            raise ValueError("V4 direct path requires one process-pinned slot")
        self._slots = slots
        self._pools: dict[str, ExecutionSlotPool] = {}
        self._publisher = None
        self._data: dict[str, dict[str, torch.Tensor]] = {}
    def create_process(self, *, process_id: str, root: str, data: Mapping[str, torch.Tensor]) -> None:
        if process_id in self._data: raise DirectPathError("process already exists")
        if not all(isinstance(value, torch.Tensor) for value in data.values()):
            raise DirectPathError("V4 direct data must be tensors")
        # The direct path owns this dictionary only; callers cannot mutate its
        # logical generation by replacing the mapping.
        self._data[process_id] = dict(data)
        self._pools[process_id] = ExecutionSlotPool(slots=self._slots)
        self._publisher.create(process_id, root)
    def advance(self, *, process_id: str, expected_root: str, request_id: str,
                request_digest: str, plan: ProgramPlan, executable: CertifiedExecutable,
                inputs: Mapping[str, Any]) -> V4Receipt:
        callback, replay = self._publisher.candidate_sink(
            process_id=process_id, expected_root=expected_root, request_id=request_id,
            request_digest=request_digest,
        )
        if replay is not None: return replay
        assert callback is not None
        pool = self._pools.get(process_id)
        if pool is None: raise DirectPathError("unknown direct process")
        executor = V4TransitionExecutor(pool=pool, publisher=callback)
        executor.execute(plan=plan, executable=executable, committed=self._data[process_id], inputs=inputs)
        # The pool swaps A/B only after the completion publisher accepts the
        # successor.  This replaces the process's physical active generation
        # without allocating a per-transition Data backing.
        self._data[process_id] = pool.committed()
        receipt = self._publisher.receipt(process_id, request_id, request_digest)
        assert receipt is not None
        return receipt
    def root(self, process_id: str) -> str: return self._publisher.root(process_id)
