"""Canonical identity for versioned explicit-state publications."""

from __future__ import annotations

import hashlib
from typing import Mapping

import torch

from djinn.core.dtype_registry import tensor_to_bytes


def state_transition_digest(
    *,
    session_id: str,
    transition_id: str,
    expected_versions: Mapping[str, int],
    tensors: Mapping[str, torch.Tensor],
) -> str:
    """Bind an invocation to every state ID, version, tensor byte, and metadata."""
    if set(expected_versions) != set(tensors) or not tensors:
        raise ValueError("tensor and expected-version state IDs must match and be non-empty")
    digest = hashlib.sha256()
    for root in (session_id, transition_id):
        encoded = root.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    for state_id in sorted(tensors):
        value = tensors[state_id]
        if not torch.is_tensor(value):
            raise TypeError(f"replacement for {state_id} must be a tensor")
        value = value.detach().to("cpu").contiguous()
        for field in (
            state_id,
            str(expected_versions[state_id]),
            str(value.dtype),
            repr(tuple(value.shape)),
        ):
            encoded = field.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
        raw = tensor_to_bytes(value)
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()
