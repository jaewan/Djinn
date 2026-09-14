"""Certified V4 append-extent and ring Data transformations."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from .contract import RepresentationKind, V4ContractError

@dataclass(frozen=True)
class Extent:
    start: int
    length: int
    def __post_init__(self) -> None:
        if type(self.start) is not int or self.start < 0 or type(self.length) is not int or self.length < 1:
            raise V4ContractError("extent must have non-negative start and positive length")

class AppendExtentRepresentation:
    """Writes only certified appended rows; never stages the full capacity."""
    kind = RepresentationKind.APPEND_EXTENT
    def __init__(self, *, capacity: int) -> None:
        if type(capacity) is not int or capacity < 1: raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.copied_bytes = 0
    def append(self, target: torch.Tensor, *, length: int, value: torch.Tensor) -> Extent:
        if target.ndim < 1 or target.shape[0] != self.capacity: raise V4ContractError("append target capacity mismatch")
        if type(length) is not int or length < 1 or length > self.capacity: raise V4ContractError("append length is invalid")
        if tuple(value.shape) != (length, *target.shape[1:]): raise V4ContractError("append extent topology mismatch")
        # The caller owns logical length; an append at tail must be certified.
        start = self.capacity - length
        target.narrow(0, start, length).copy_(value)
        self.copied_bytes += int(value.nbytes)
        return Extent(start, length)

class RingRepresentation:
    """Fixed backing plus logical head/length. One update touches O(delta)."""
    kind = RepresentationKind.RING
    def __init__(self, *, capacity: int) -> None:
        if type(capacity) is not int or capacity < 1: raise ValueError("capacity must be positive")
        self.capacity, self.head, self.length, self.version, self.copied_bytes = capacity, 0, 0, 0, 0
    def append(self, target: torch.Tensor, value: torch.Tensor) -> tuple[Extent, ...]:
        if target.ndim < 1 or target.shape[0] != self.capacity: raise V4ContractError("ring target capacity mismatch")
        if value.ndim != target.ndim or tuple(value.shape[1:]) != tuple(target.shape[1:]): raise V4ContractError("ring value topology mismatch")
        count = int(value.shape[0])
        if count < 1 or count > self.capacity: raise V4ContractError("ring delta is invalid")
        first = min(count, self.capacity - self.head)
        target.narrow(0, self.head, first).copy_(value.narrow(0, 0, first))
        extents = [Extent(self.head, first)]
        if first != count:
            rest = count - first
            target.narrow(0, 0, rest).copy_(value.narrow(0, first, rest))
            extents.append(Extent(0, rest))
        self.head = (self.head + count) % self.capacity
        self.length = min(self.capacity, self.length + count)
        self.version += 1
        self.copied_bytes += int(value.nbytes)
        return tuple(extents)
