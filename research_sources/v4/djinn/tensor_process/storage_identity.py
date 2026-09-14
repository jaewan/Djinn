"""Worker-local physical storage checks used only as tamper/alias evidence."""

from __future__ import annotations

from typing import Any, Iterator

import torch


def storage_key(tensor: torch.Tensor) -> tuple[str, int]:
    return str(tensor.device), int(tensor.untyped_storage()._cdata)


def has_backing_storage(tensor: torch.Tensor) -> bool:
    """True even for an empty logical view over a nonempty physical storage."""

    return int(tensor.untyped_storage().nbytes()) > 0


def tensor_leaves(value: Any) -> Iterator[torch.Tensor]:
    """Yield tensors recursively without treating arbitrary objects as containers."""

    if torch.is_tensor(value):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from tensor_leaves(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from tensor_leaves(item)


def backing_storage_keys(value: Any) -> set[tuple[str, int]]:
    return {
        storage_key(tensor) for tensor in tensor_leaves(value)
        if has_backing_storage(tensor)
    }


__all__ = [
    "backing_storage_keys", "has_backing_storage", "storage_key",
    "tensor_leaves",
]
