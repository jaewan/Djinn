"""Immutable observations emitted by the eager state collector."""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class TraversalIssue:
    """A root or tensor property the collector could not account for."""

    path: str
    reason: str
    object_type: str


@dataclass(frozen=True)
class TensorViewObservation:
    """Tensor metadata at a boundary, including its rooted provenance."""

    view_id: str
    root_path: str
    root_provenance: str
    storage_id: Optional[str]
    tensor_object_token: int
    shape: Tuple[int, ...]
    stride: Optional[Tuple[int, ...]]
    storage_offset: Optional[int]
    dtype: str
    layout: str
    device: str
    requires_grad: bool
    storage_identity_evidence: str


@dataclass(frozen=True)
class StorageObservation:
    """One unique PyTorch StorageImpl observed at a boundary."""

    storage_id: str
    storage_epoch: int
    implementation_token: int
    identity_evidence: str
    nbytes: int
    device: str
    data_ptr: int
    data_ptr_evidence: str
    root_paths: Tuple[str, ...]
    root_provenance: Tuple[str, ...]
    view_ids: Tuple[str, ...]
    content_digest: Optional[str]
    content_hash_algorithm: Optional[str]
    content_hash_evidence: str


@dataclass(frozen=True)
class BoundarySnapshot:
    """All supported storage and view observations for one explicit boundary."""

    run_id: str
    boundary_id: str
    sequence_index: int
    captured_at_ns: int
    storages: Tuple[StorageObservation, ...]
    views: Tuple[TensorViewObservation, ...]
    issues: Tuple[TraversalIssue, ...]
    limitations: Tuple[str, ...]
