"""Frozen logical transaction contract for the redesigned V4 authority path."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
from typing import Any, Mapping

from ..effect_once import EffectOnceJournal, V4_EFFECT_ONCE_SAFETY_FUSE
from ..persistent_map import PersistentMap
from ..resources import ResourceLease
from .contract import LifecycleTier, RepresentationKind, V4ContractError, _canonical

PUBLICATION_LOCK_ORDER = ("process", "ledger")


class RequestState(Enum):
    PENDING = "pending"
    PUBLISHED = "published"
    ACKNOWLEDGED = "acknowledged"
    CANCELLED = "cancelled"
    FAILED = "failed"


class IntentKind(Enum):
    EXECUTION = "execution"
    MOVE = "move"


_REQUEST_TRANSITIONS = {
    RequestState.PENDING: frozenset({
        RequestState.PUBLISHED, RequestState.CANCELLED, RequestState.FAILED,
    }),
    RequestState.PUBLISHED: frozenset({RequestState.ACKNOWLEDGED}),
    RequestState.ACKNOWLEDGED: frozenset(),
    RequestState.CANCELLED: frozenset(),
    RequestState.FAILED: frozenset(),
}


def _required(value: str, field: str) -> str:
    if type(value) is not str or not value:
        raise V4ContractError(f"{field} is required")
    return value


def _version(value: int, field: str) -> int:
    if type(value) is not int or value < 0:
        raise V4ContractError(f"{field} must be a non-negative exact integer")
    return value


@dataclass(frozen=True)
class PhysicalRootHandle:
    """Worker-local placement capability; never part of logical identity."""
    worker_epoch: str
    arena_class_id: str
    slot_id: str
    slot_epoch: int
    representation: RepresentationKind
    backend_root: str

    def __post_init__(self) -> None:
        for name in ("worker_epoch", "arena_class_id", "slot_id", "backend_root"):
            _required(getattr(self, name), name)
        _version(self.slot_epoch, "slot_epoch")
        if not isinstance(self.representation, RepresentationKind):
            raise V4ContractError("physical root has unsupported representation")


@dataclass(frozen=True)
class ProcessSnapshot:
    causal_root: str
    logical_version: int
    physical_root: PhysicalRootHandle
    lifecycle_tier: LifecycleTier
    plan_digest: str
    resource_leases: tuple[ResourceLease, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "resource_leases", tuple(self.resource_leases))
        _required(self.causal_root, "causal_root")
        _required(self.plan_digest, "plan_digest")
        _version(self.logical_version, "logical_version")
        if not isinstance(self.physical_root, PhysicalRootHandle):
            raise V4ContractError("snapshot requires a physical root handle")
        if not isinstance(self.lifecycle_tier, LifecycleTier):
            raise V4ContractError("snapshot requires a lifecycle tier")
        if any(not isinstance(lease, ResourceLease) for lease in self.resource_leases):
            raise V4ContractError("snapshot resource leases are invalid")


@dataclass(frozen=True)
class AttemptPermit:
    process_id: str
    process_generation: int
    attempt_id: int
    request_id: str
    request_digest: str
    base_root: str
    base_version: int
    plan_digest: str
    permit_nonce: str

    def __post_init__(self) -> None:
        for name in ("process_id", "request_id", "request_digest", "base_root", "plan_digest", "permit_nonce"):
            _required(getattr(self, name), name)
        for name in ("process_generation", "attempt_id", "base_version"):
            _version(getattr(self, name), name)


@dataclass(frozen=True)
class MovePermit:
    process_id: str
    process_generation: int
    move_id: int
    base_root: str
    base_version: int
    source_tier: LifecycleTier
    target_tier: LifecycleTier
    permit_nonce: str

    def __post_init__(self) -> None:
        for name in ("process_id", "base_root", "permit_nonce"):
            _required(getattr(self, name), name)
        for name in ("process_generation", "move_id", "base_version"):
            _version(getattr(self, name), name)
        if not isinstance(self.source_tier, LifecycleTier) or not isinstance(self.target_tier, LifecycleTier):
            raise V4ContractError("move permit has an invalid lifecycle tier")
        if self.source_tier is self.target_tier:
            raise V4ContractError("move permit requires distinct tiers")


@dataclass(frozen=True)
class RequestRecord:
    request_id: str
    request_digest: str
    permit_nonce: str
    state: RequestState = RequestState.PENDING
    receipt_handle: str | None = None

    def __post_init__(self) -> None:
        for name in ("request_id", "request_digest", "permit_nonce"):
            _required(getattr(self, name), name)
        if not isinstance(self.state, RequestState):
            raise V4ContractError("request record has an invalid state")
        retained_states = {RequestState.PUBLISHED, RequestState.ACKNOWLEDGED}
        if self.state in retained_states and not self.receipt_handle:
            raise V4ContractError("applied request requires a receipt handle")
        if self.state not in retained_states and self.receipt_handle is not None:
            raise V4ContractError("unpublished request cannot carry a receipt")

    def transition(self, state: RequestState, *, receipt_handle: str | None = None) -> "RequestRecord":
        if state not in _REQUEST_TRANSITIONS[self.state]:
            raise V4ContractError(f"invalid request transition {self.state.value}->{state.value}")
        return RequestRecord(
            request_id=self.request_id, request_digest=self.request_digest,
            permit_nonce=self.permit_nonce, state=state,
            receipt_handle=receipt_handle,
        )


def causal_successor_root(*, predecessor_root: str, plan_digest: str,
                          request_digest: str, next_logical_version: int,
                          deterministic_effect_metadata: Mapping[str, Any]) -> str:
    """Compute logical identity without hashing or naming physical placement."""
    for value, field in (
        (predecessor_root, "predecessor_root"), (plan_digest, "plan_digest"),
        (request_digest, "request_digest"),
    ):
        _required(value, field)
    _version(next_logical_version, "next_logical_version")
    payload = {
        "domain": "djinn-v4-causal-root-v1",
        "predecessor_root": predecessor_root,
        "plan_digest": plan_digest,
        "request_digest": request_digest,
        "next_logical_version": next_logical_version,
        "effect": deterministic_effect_metadata,
    }
    return hashlib.sha256(_canonical(payload)).hexdigest()
