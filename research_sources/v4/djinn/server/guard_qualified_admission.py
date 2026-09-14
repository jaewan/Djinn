"""Conservative guard-qualified admission for bounded StorageGraph programs.

This module deliberately separates three questions that earlier Djinn plans
blurred together: whether an execution is valid for a captured specialization,
how many physical tensor bytes are resident, and whether the resulting envelope
fits a capacity.  It is a small policy seam, not a scheduler.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Mapping

import torch


class AdmissionAction(str, Enum):
    ADMIT = "ADMIT"
    REFUSE_CAPACITY = "REFUSE_CAPACITY"
    REFUSE_UNKNOWN = "REFUSE_UNKNOWN"


@dataclass(frozen=True)
class ResourceEnvelope:
    program_digest: str
    guard_digest: str
    runtime_identity: str
    device_type: str
    stack_upper_bound_bytes: int

    def __post_init__(self) -> None:
        for label, value in (
            ("program_digest", self.program_digest),
            ("guard_digest", self.guard_digest),
            ("runtime_identity", self.runtime_identity),
            ("device_type", self.device_type),
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{label} must be a non-empty string")
        if isinstance(self.stack_upper_bound_bytes, bool) or not isinstance(
            self.stack_upper_bound_bytes, int
        ) or self.stack_upper_bound_bytes < 0:
            raise ValueError("stack_upper_bound_bytes must be a non-negative integer")


@dataclass(frozen=True)
class StorageObservation:
    program_digest: str
    guard_digest: str
    runtime_identity: str
    device_type: str
    continuation_digest: str
    logical_versions_digest: str
    unique_storage_bytes: int
    naive_view_bytes: int
    topology_complete: bool

    def __post_init__(self) -> None:
        for label, value in (
            ("program_digest", self.program_digest),
            ("guard_digest", self.guard_digest),
            ("runtime_identity", self.runtime_identity),
            ("device_type", self.device_type),
            ("continuation_digest", self.continuation_digest),
            ("logical_versions_digest", self.logical_versions_digest),
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{label} must be a non-empty string")
        for label, value in (
            ("unique_storage_bytes", self.unique_storage_bytes),
            ("naive_view_bytes", self.naive_view_bytes),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{label} must be a non-negative integer")
        if type(self.topology_complete) is not bool:
            raise ValueError("topology_complete must be a bool")


@dataclass(frozen=True)
class AdmissionDecision:
    action: AdmissionAction
    required_bytes: int | None
    capacity_bytes: int
    reason: str


def _canonical_digest(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


def logical_versions_digest(versions: Mapping[str, int]) -> str:
    clean: dict[str, int] = {}
    for key, value in versions.items():
        if not isinstance(key, str) or not key:
            raise ValueError("logical version keys must be non-empty strings")
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("logical versions must be non-negative integers")
        clean[key] = value
    return _canonical_digest(clean)


def tensor_storage_bytes(tensors: Mapping[str, torch.Tensor]) -> tuple[int, int]:
    """Return alias-deduplicated physical bytes and naive per-view bytes."""
    if any(not isinstance(name, str) or not torch.is_tensor(value)
           for name, value in tensors.items()):
        raise TypeError("tensors must map string names to tensors")
    storages: dict[tuple[str, int, int], int] = {}
    naive = 0
    for tensor in tensors.values():
        storage = tensor.untyped_storage()
        key = (str(tensor.device), int(storage._cdata), int(storage.nbytes()))
        storages[key] = int(storage.nbytes())
        naive += int(tensor.numel()) * int(tensor.element_size())
    return sum(storages.values()), naive


class GuardQualifiedAdmission:
    def __init__(self, capacity_bytes: int):
        if isinstance(capacity_bytes, bool) or not isinstance(capacity_bytes, int) \
                or capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be a positive integer")
        self.capacity_bytes = capacity_bytes

    def decide(
        self, observation: StorageObservation, envelope: ResourceEnvelope | None,
        *, use_unique_storage: bool,
    ) -> AdmissionDecision:
        if envelope is None or not observation.topology_complete:
            return AdmissionDecision(
                AdmissionAction.REFUSE_UNKNOWN, None, self.capacity_bytes,
                "missing envelope or incomplete topology",
            )
        identity_matches = (
            observation.program_digest == envelope.program_digest
            and observation.guard_digest == envelope.guard_digest
            and observation.runtime_identity == envelope.runtime_identity
            and observation.device_type == envelope.device_type
        )
        if not identity_matches:
            return AdmissionDecision(
                AdmissionAction.REFUSE_UNKNOWN, None, self.capacity_bytes,
                "program/guard/runtime/device identity mismatch",
            )
        resident = (
            observation.unique_storage_bytes
            if use_unique_storage else observation.naive_view_bytes
        )
        required = resident + envelope.stack_upper_bound_bytes
        action = (
            AdmissionAction.ADMIT
            if required <= self.capacity_bytes
            else AdmissionAction.REFUSE_CAPACITY
        )
        return AdmissionDecision(
            action, required, self.capacity_bytes,
            "unique-storage envelope" if use_unique_storage else "per-view profile envelope",
        )


__all__ = [
    "AdmissionAction", "AdmissionDecision", "GuardQualifiedAdmission",
    "ResourceEnvelope", "StorageObservation", "logical_versions_digest",
    "tensor_storage_bytes",
]
