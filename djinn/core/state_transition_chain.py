"""Canonical complete-content digest chain for logical state publications."""

from __future__ import annotations

import hashlib
import json
from typing import Mapping

import torch

from .dtype_registry import tensor_to_bytes


def transition_chain_link(
    *,
    step: int,
    prior_digest: str,
    inputs: Mapping[str, torch.Tensor],
    state: Mapping[str, torch.Tensor],
) -> str:
    """Bind one ordered step, every input byte, and every new state byte."""
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("transition-chain step must be a non-negative integer")
    if not isinstance(prior_digest, str) or len(prior_digest) != 64:
        raise ValueError("prior transition digest must be a SHA-256 hex string")
    try:
        prior_bytes = bytes.fromhex(prior_digest)
    except ValueError as exc:
        raise ValueError("prior transition digest must be hexadecimal") from exc
    if len(prior_bytes) != 32:
        raise ValueError("prior transition digest must encode 32 bytes")
    digest = hashlib.sha256()
    digest.update(b"djinn-real-state-transition-v1\0")
    digest.update(step.to_bytes(8, "big"))
    digest.update(prior_bytes)
    for namespace, tensors in ((b"input", inputs), (b"state", state)):
        if not tensors:
            raise ValueError(f"{namespace.decode()} tensor map cannot be empty")
        for name in sorted(tensors):
            if not isinstance(name, str) or not name:
                raise ValueError("transition-chain tensor names must be non-empty strings")
            value = tensors[name]
            if not torch.is_tensor(value):
                raise TypeError(f"transition-chain value {name!r} must be a tensor")
            concrete = value.detach().to("cpu").contiguous()
            metadata = json.dumps(
                {
                    "namespace": namespace.decode(),
                    "name": name,
                    "shape": list(concrete.shape),
                    "dtype": str(concrete.dtype),
                    "stride": list(concrete.stride()),
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            payload = tensor_to_bytes(concrete)
            digest.update(len(metadata).to_bytes(8, "big"))
            digest.update(metadata)
            digest.update(len(payload).to_bytes(8, "big"))
            digest.update(payload)
    return digest.hexdigest()
