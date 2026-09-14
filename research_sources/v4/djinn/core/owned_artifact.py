"""Closed, value-owned artifacts for request and receipt boundaries.

Tensor values are normalized to independent compact contiguous allocations.
Aliases, strides, offsets, and backing capacity are storage-graph semantics and
must cross the separate continuation boundary, never this value boundary.
"""

from __future__ import annotations

import sys
from types import MappingProxyType
from typing import Any, Mapping

import torch


class UnsupportedArtifactTensor(TypeError):
    """A tensor cannot safely cross the value-artifact boundary."""


def _validate_tensor(tensor: torch.Tensor) -> None:
    if type(tensor) is not torch.Tensor:
        raise UnsupportedArtifactTensor("tensor subclasses are not admitted as artifacts")
    if tensor.layout is not torch.strided or tensor.is_quantized:
        raise UnsupportedArtifactTensor("only dense strided, non-quantized tensors are admitted")
    if tensor.is_conj() or tensor.is_neg():
        raise UnsupportedArtifactTensor("conjugate and negative view bits are not admitted")
    if tensor.device.type not in {"cpu", "cuda"}:
        raise UnsupportedArtifactTensor(
            f"artifact tensor device {tensor.device.type!r} is not supported"
        )


def clone_owned_artifact(value: Any, *, freeze_containers: bool = False) -> Any:
    """Return a storage-disjoint artifact with compact tensor value semantics."""

    memo: dict[int, Any] = {}
    active: set[int] = set()
    cuda_devices: set[torch.device] = set()

    def clone(item: Any) -> Any:
        if torch.is_tensor(item):
            _validate_tensor(item)
            source = item.detach().contiguous()
            owned = source.clone(memory_format=torch.contiguous_format)
            if source.device.type == "cuda":
                cuda_devices.add(source.device)
            # Deliberately do not memoize tensors: two occurrences of the same
            # source object are two independent values at this boundary.
            return owned
        identity = id(item)
        if identity in memo:
            return memo[identity]
        if identity in active:
            raise TypeError("cyclic request/receipt artifacts are not admitted")
        if isinstance(item, bytearray):
            result = bytes(item) if freeze_containers else bytearray(item)
            memo[identity] = result
            return result
        if isinstance(item, memoryview):
            result = bytes(item)
            memo[identity] = result
            return result
        if item is None or type(item) in {bool, int, float, str, bytes}:
            return item
        active.add(identity)
        try:
            if isinstance(item, Mapping):
                mutable = {clone(key): clone(child) for key, child in item.items()}
                result = MappingProxyType(mutable) if freeze_containers else mutable
            elif isinstance(item, list):
                values = tuple(clone(child) for child in item)
                result = values if freeze_containers else list(values)
            elif isinstance(item, tuple):
                result = tuple(clone(child) for child in item)
            elif isinstance(item, (set, frozenset)):
                values = frozenset(clone(child) for child in item)
                result = values if freeze_containers else set(values)
            else:
                raise TypeError(
                    f"artifact value type {type(item)!r} is outside the closed schema"
                )
        finally:
            active.remove(identity)
        memo[identity] = result
        return result

    result = clone(value)
    # Conservative correctness fence for the current canonical GPU path. The
    # future wire artifact replaces this synchronous fence with one readiness
    # event carried by the receiver-owned descriptor.
    for device in cuda_devices:
        torch.cuda.current_stream(device).synchronize()
    return result


def artifact_retained_bytes(value: Any) -> int:
    """Account Python objects and unique tensor backing allocations once."""

    seen: set[int] = set()
    storages: set[tuple[str, int]] = set()

    def visit(item: Any) -> int:
        identity = id(item)
        if identity in seen:
            return 0
        seen.add(identity)
        size = sys.getsizeof(item)
        if torch.is_tensor(item):
            _validate_tensor(item)
            key = (str(item.device), int(item.untyped_storage()._cdata))
            if key not in storages:
                storages.add(key)
                size += int(item.untyped_storage().nbytes())
            return size
        if isinstance(item, Mapping):
            return size + sum(visit(k) + visit(v) for k, v in item.items())
        if isinstance(item, (tuple, list, set, frozenset)):
            return size + sum(visit(child) for child in item)
        return size

    return visit(value)


__all__ = [
    "UnsupportedArtifactTensor",
    "artifact_retained_bytes",
    "clone_owned_artifact",
]
