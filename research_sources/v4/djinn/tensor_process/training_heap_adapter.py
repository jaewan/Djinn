"""T2 adapter from state-free training code to unpublished TensorHeap Data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch

from djinn.tensor_process.tensor_heap import (
    PreparedTensorHeapSuccessor, TensorHeap,
)
from djinn.tensor_process.training_executable import TrainingStepExecutable
from djinn.tensor_process.transition_lease import TransitionLease


@dataclass(frozen=True)
class PreparedTrainingStep:
    loss: torch.Tensor
    successor: PreparedTensorHeapSuccessor


def prepare_training_step(
    *, executable: TrainingStepExecutable, heap: TensorHeap,
    read_only_state: Mapping[str, torch.Tensor],
    inputs: Sequence[torch.Tensor], target: torch.Tensor,
    request_commitment: str, transition_lease: TransitionLease | None = None,
) -> PreparedTrainingStep:
    """Execute and seal a complete Data successor without publishing a root."""

    if set(read_only_state) != set(executable.contract.read_only_names):
        raise ValueError("training Text names differ from the executable contract")
    if set(heap.root.logical_names) != set(executable.contract.data_names):
        raise ValueError("TensorHeap Data names differ from the executable contract")
    candidate = None
    delegated_quota = None
    try:
        if transition_lease is not None:
            delegated_quota = transition_lease.delegate_candidate(
                owner=f"{transition_lease.owner}/data-candidate",
            )
        candidate = heap.begin_training_candidate(
            contract_digest=executable.contract.identity_digest,
            causal_commitment=request_commitment,
            quota_lease=delegated_quota,
        )
        # TensorHeap is now the sole owner and cleanup authority.
        delegated_quota = None
        state = dict(read_only_state)
        state.update({name: heap.read(name) for name in executable.contract.data_names})
        result = executable.execute(state, inputs, target)
        heap.adopt_training_candidate(
            candidate, replacements=result.mutable_successor,
            outputs={"loss": result.loss},
        )
        successor = heap.seal_training_candidate(candidate)
    except BaseException:
        if candidate is not None and candidate.state != "ABORTED":
            heap.abort_training_candidate(candidate)
        elif delegated_quota is not None:
            delegated_quota.ledger.release(delegated_quota)
        raise
    return PreparedTrainingStep(loss=result.loss, successor=successor)


__all__ = ["PreparedTrainingStep", "prepare_training_step"]
