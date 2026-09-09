"""Eager PyTorch state collection at explicit application boundaries."""

from .eager import EagerStateCollector
from .observations import (
    BoundarySnapshot,
    StorageObservation,
    TensorViewObservation,
    TraversalIssue,
)

__all__ = [
    "BoundarySnapshot",
    "EagerStateCollector",
    "StorageObservation",
    "TensorViewObservation",
    "TraversalIssue",
]

