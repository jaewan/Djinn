"""Canonical digest and schema limits for declarative state programs."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

import torch

from .dtype_registry import tensor_to_bytes


STATE_PROGRAM_SCHEMA_VERSION = 1
MAX_STATE_PROGRAM_OPERATIONS = 4096
MAX_STATE_PROGRAM_INPUTS = 256
# A batch holds one GPU admission while preserving per-step publication. Keep
# the occupancy bound deliberately small enough that one tenant cannot submit
# an unbounded continuation and monopolize the process-wide execution guard.
MAX_STATE_PROGRAM_BATCH_STEPS = 128
MAX_STATE_PROGRAM_BATCH_OPERATION_INVOCATIONS = 65536
MAX_STATE_PROGRAM_BATCH_INPUT_BYTES = 256 * 1024 * 1024


def _update_tensor_digest(
    digest: Any, *, tensor_id: int, value: torch.Tensor
) -> None:
    if not torch.is_tensor(value):
        raise TypeError(f"state-program input {tensor_id} must be a tensor")
    concrete = value.detach().to("cpu").contiguous()
    tensor_metadata = json.dumps(
        {
            "tensor_id": int(tensor_id),
            "shape": list(concrete.shape),
            "dtype": str(concrete.dtype),
            "stride": list(concrete.stride()),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    payload = tensor_to_bytes(concrete)
    digest.update(len(tensor_metadata).to_bytes(8, "big"))
    digest.update(tensor_metadata)
    digest.update(len(payload).to_bytes(8, "big"))
    digest.update(payload)


def state_program_digest(
    *,
    session_id: str,
    transition_id: str,
    expected_versions: Mapping[str, int],
    operations: Sequence[Mapping[str, Any]],
    state_inputs: Mapping[int | str, str],
    state_outputs: Mapping[str, int | str],
    input_tensors: Mapping[int | str, torch.Tensor],
    result_outputs: Mapping[str, int | str] | None = None,
    chain_step: int | None = None,
    prior_chain_digest: str | None = None,
    chain_input_names: Mapping[int | str, str] | None = None,
    chain_state_names: Mapping[str, str] | None = None,
) -> str:
    """Bind a declarative program, versions, and every ordinary input byte."""
    metadata = {
        "schema_version": STATE_PROGRAM_SCHEMA_VERSION,
        "session_id": session_id,
        "transition_id": transition_id,
        "expected_versions": {
            key: int(expected_versions[key]) for key in sorted(expected_versions)
        },
        "operations": list(operations),
        "state_inputs": {
            str(key): state_inputs[key]
            for key in sorted(state_inputs, key=lambda value: int(value))
        },
        "state_outputs": {
            key: int(state_outputs[key]) for key in sorted(state_outputs)
        },
        "input_tensor_ids": sorted(int(key) for key in input_tensors),
        "result_outputs": {
            key: int((result_outputs or {})[key])
            for key in sorted(result_outputs or {})
        },
        "chain_step": chain_step,
        "prior_chain_digest": prior_chain_digest,
        "chain_input_names": {
            str(key): (chain_input_names or {})[key]
            for key in sorted(chain_input_names or {}, key=lambda value: int(value))
        },
        "chain_state_names": {
            key: (chain_state_names or {})[key]
            for key in sorted(chain_state_names or {})
        },
    }
    encoded = json.dumps(
        metadata, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(b"djinn-state-program-v1\0")
    digest.update(len(encoded).to_bytes(8, "big"))
    digest.update(encoded)
    for tensor_id in sorted(input_tensors, key=lambda value: int(value)):
        _update_tensor_digest(
            digest, tensor_id=int(tensor_id), value=input_tensors[tensor_id]
        )
    return digest.hexdigest()


def state_program_batch_digest(
    *,
    session_id: str,
    operations: Sequence[Mapping[str, Any]],
    state_inputs: Mapping[int | str, str],
    state_outputs: Mapping[str, int | str],
    steps: Sequence[Mapping[str, Any]],
    result_outputs: Mapping[str, int | str] | None = None,
    prior_chain_digest: str | None = None,
    chain_input_names: Mapping[int | str, str] | None = None,
    chain_state_names: Mapping[str, str] | None = None,
) -> str:
    """Bind an ordered continuation batch and every ordinary input byte.

    Individual transition receipts derive their replay digest from this batch
    digest and their ordered index. A changed suffix therefore collides at the
    first replayed invocation instead of being mistaken for the original batch.
    """
    if not steps or len(steps) > MAX_STATE_PROGRAM_BATCH_STEPS:
        raise ValueError("state-program batch has an invalid step count")
    if result_outputs:
        raise ValueError("state-program batches cannot return per-step result tensors")
    if len(operations) * len(steps) > MAX_STATE_PROGRAM_BATCH_OPERATION_INVOCATIONS:
        raise ValueError("state-program batch exceeds operation-invocation limit")
    metadata_steps = []
    total_input_bytes = 0
    for index, step in enumerate(steps):
        input_tensors = step.get("input_tensors")
        if not isinstance(input_tensors, Mapping):
            raise TypeError(f"state-program batch step {index} inputs must be a mapping")
        metadata_steps.append(
            {
                "transition_id": step.get("transition_id"),
                "expected_versions": {
                    key: int(step["expected_versions"][key])
                    for key in sorted(step.get("expected_versions", {}))
                },
                "input_tensor_ids": sorted(int(key) for key in input_tensors),
                "chain_step": step.get("chain_step"),
            }
        )
        for value in input_tensors.values():
            if not torch.is_tensor(value):
                raise TypeError(
                    f"state-program batch step {index} inputs must be tensors"
                )
            total_input_bytes += int(value.numel()) * int(value.element_size())
    if total_input_bytes > MAX_STATE_PROGRAM_BATCH_INPUT_BYTES:
        raise ValueError("state-program batch exceeds ordinary-input byte limit")
    metadata = {
        "schema_version": STATE_PROGRAM_SCHEMA_VERSION,
        "session_id": session_id,
        "operations": list(operations),
        "state_inputs": {
            str(key): state_inputs[key]
            for key in sorted(state_inputs, key=lambda value: int(value))
        },
        "state_outputs": {
            key: int(state_outputs[key]) for key in sorted(state_outputs)
        },
        "result_outputs": {
            key: int((result_outputs or {})[key])
            for key in sorted(result_outputs or {})
        },
        "prior_chain_digest": prior_chain_digest,
        "chain_input_names": {
            str(key): (chain_input_names or {})[key]
            for key in sorted(chain_input_names or {}, key=lambda value: int(value))
        },
        "chain_state_names": {
            key: (chain_state_names or {})[key]
            for key in sorted(chain_state_names or {})
        },
        "steps": metadata_steps,
    }
    encoded = json.dumps(
        metadata, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(b"djinn-state-program-batch-v1\0")
    digest.update(len(encoded).to_bytes(8, "big"))
    digest.update(encoded)
    for index, step in enumerate(steps):
        for tensor_id in sorted(
            step["input_tensors"], key=lambda value: int(value)
        ):
            digest.update(index.to_bytes(8, "big"))
            _update_tensor_digest(
                digest,
                tensor_id=int(tensor_id),
                value=step["input_tensors"][tensor_id],
            )
    return digest.hexdigest()


def state_program_batch_step_digest(
    *, batch_digest: str, step_index: int, transition_id: str
) -> str:
    """Derive a unique replay digest for one batch transition."""
    if len(batch_digest) != 64 or step_index < 0 or not transition_id:
        raise ValueError("invalid state-program batch step identity")
    digest = hashlib.sha256()
    digest.update(b"djinn-state-program-batch-step-v1\0")
    digest.update(bytes.fromhex(batch_digest))
    digest.update(step_index.to_bytes(8, "big"))
    encoded_transition = transition_id.encode("utf-8")
    digest.update(len(encoded_transition).to_bytes(8, "big"))
    digest.update(encoded_transition)
    return digest.hexdigest()
