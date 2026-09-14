"""Representation backend seam subordinate to the canonical ProcessAuthority."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import threading
from typing import Any, Callable, Protocol, runtime_checkable

from .contract import (
    ProgramPlan, RepresentationKind, TerminalCompletion, V4ContractError,
)
from .transaction import AttemptPermit, ProcessSnapshot
from ..resources import ResourceLease


class PhysicalCommitError(V4ContractError):
    pass


_PHYSICAL_COMMIT_AUTHORITY = object()


class LeaseDisposition(Enum):
    """Certified physical-resource behavior across one publication."""

    RETAINED = "retained"
    SWAPPED = "swapped"
    RELEASED = "released"


@dataclass(frozen=True)
class LeasePolicy:
    """Exact source identity and its permitted successor disposition."""

    source: ResourceLease
    disposition: LeaseDisposition
    target_category: str | None = None
    target_owner: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.source, ResourceLease):
            raise TypeError("lease policy source must be a resource lease")
        if not isinstance(self.disposition, LeaseDisposition):
            raise TypeError("lease policy disposition is invalid")
        if self.disposition in {
            LeaseDisposition.RETAINED, LeaseDisposition.RELEASED,
        }:
            if self.target_category is not None or self.target_owner is not None:
                raise PhysicalCommitError(
                    "retained or released leases cannot name a successor target"
                )
        elif (
            type(self.target_category) is not str or not self.target_category
            or type(self.target_owner) is not str or not self.target_owner
        ):
            raise PhysicalCommitError(
                "swapped leases require an explicit target policy"
            )

    @classmethod
    def retained(cls, lease: ResourceLease) -> "LeasePolicy":
        return cls(lease, LeaseDisposition.RETAINED)

    @classmethod
    def swapped(
        cls, lease: ResourceLease, *, target_category: str,
        target_owner: str,
    ) -> "LeasePolicy":
        return cls(
            lease, LeaseDisposition.SWAPPED,
            target_category=target_category, target_owner=target_owner,
        )

    @classmethod
    def released(cls, lease: ResourceLease) -> "LeasePolicy":
        return cls(lease, LeaseDisposition.RELEASED)

    def validate_target(self, target: ResourceLease | None) -> None:
        """Fail closed unless an observed successor exactly follows policy."""
        if self.disposition is LeaseDisposition.RELEASED:
            if target is not None:
                raise PhysicalCommitError("released lease entered the successor")
            return
        if target is None:
            raise PhysicalCommitError("lease policy target is missing")
        if self.disposition is LeaseDisposition.RETAINED:
            if target != self.source:
                raise PhysicalCommitError("retained lease identity changed")
            return
        if (
            target.ledger is not self.source.ledger
            or target.token != self.source.token
            or target.nbytes != self.source.nbytes
            or target.category != self.target_category
            or target.owner != self.target_owner
        ):
            raise PhysicalCommitError("swapped lease target differs from policy")


@runtime_checkable
class PreparedCandidateCustody(Protocol):
    """Representation-neutral candidate owned by the completion path."""

    successor: ProcessSnapshot
    terminal: TerminalCompletion
    physical_commit: "PreparedPhysicalCommit"
    lease_policies: tuple[LeasePolicy, ...]


@dataclass(frozen=True, repr=False)
class PreparedPhysicalCommit:
    """Linear backend activation consumed only by ProcessAuthority.

    Validation may fail and runs before authority locks. ``commit`` must be a
    preallocated pointer/descriptor swap and is required not to fail. If
    ProcessAuthority has not yet installed ``record.v4``, ``rollback`` must
    restore the predecessor physical generation so a thrown publication cannot
    split RING/PAGED state from logical authority.
    """

    backend: object = field(repr=False, compare=False)
    validate_callback: Callable[
        [ProcessSnapshot, ProcessSnapshot, ProgramPlan], None
    ] = field(repr=False, compare=False)
    commit_callback: Callable[[tuple[Any, ...]], Any] = field(
        repr=False, compare=False,
    )
    discard_callback: Callable[[], None] = field(repr=False, compare=False)
    rollback_callback: Callable[[], None] | None = field(
        default=None, repr=False, compare=False,
    )
    _lock: threading.RLock = field(
        default_factory=threading.RLock, init=False, repr=False, compare=False,
    )
    _state: list[str] = field(
        default_factory=lambda: ["prepared"], init=False,
        repr=False, compare=False,
    )
    _result: list[Any] = field(
        default_factory=lambda: [None], init=False, repr=False, compare=False,
    )

    def validate(
        self, *, backend: object, predecessor: ProcessSnapshot,
        successor: ProcessSnapshot, plan: ProgramPlan,
        authority_token: object,
    ) -> None:
        with self._lock:
            if authority_token is not _PHYSICAL_COMMIT_AUTHORITY:
                raise PhysicalCommitError(
                    "physical validation requires ProcessAuthority"
                )
            if backend is not self.backend:
                raise PhysicalCommitError("physical commit belongs to another backend")
            if self._state[0] != "prepared":
                raise PhysicalCommitError("physical commit is not prepared")
            self.validate_callback(predecessor, successor, plan)
            self._state[0] = "validated"

    def commit(
        self, successor_leases: tuple[Any, ...], *, authority_token: object,
    ) -> Any:
        with self._lock:
            if authority_token is not _PHYSICAL_COMMIT_AUTHORITY:
                raise PhysicalCommitError(
                    "physical commit requires ProcessAuthority"
                )
            if self._state[0] != "validated":
                raise PhysicalCommitError("physical commit was not validated")
            try:
                result = self.commit_callback(tuple(successor_leases))
            except BaseException:
                # Any exception after the callback started may have mutated
                # host physical state. Treat it as applied so authority can
                # roll it back instead of leaving a silent successor.
                self._state[0] = "committed"
                raise
            self._result[0] = result
            self._state[0] = "committed"
            return result

    def rollback(self, *, authority_token: object) -> None:
        """Undo a commit that has not yet linearized at ProcessAuthority."""

        with self._lock:
            if authority_token is not _PHYSICAL_COMMIT_AUTHORITY:
                raise PhysicalCommitError(
                    "physical rollback requires ProcessAuthority"
                )
            if self._state[0] != "committed":
                return
            if self.rollback_callback is None:
                raise PhysicalCommitError(
                    "physical commit cannot be rolled back"
                )
            try:
                self.rollback_callback()
            except BaseException:
                self._state[0] = "rollback_failed"
                raise
            self._result[0] = None
            self._state[0] = "validated"

    def fail_closed(self) -> None:
        """Block unpublished lease reclaim after a failed combined rollback."""

        with self._lock:
            if self._state[0] != "discarded":
                self._state[0] = "rollback_failed"

    def allows_unpublished_lease_release(self) -> bool:
        with self._lock:
            return self._state[0] not in {"committed", "rollback_failed"}

    def requires_rollback(self) -> bool:
        with self._lock:
            return self._state[0] == "committed"

    def discard(self) -> None:
        with self._lock:
            if self._state[0] in {"discarded", "committed"}:
                return
            self.discard_callback()
            self._state[0] = "discarded"

    @property
    def committed_result(self) -> Any:
        with self._lock:
            if self._state[0] != "committed":
                raise PhysicalCommitError("physical commit is not committed")
            return self._result[0]


@runtime_checkable
class V4RepresentationBackend(Protocol):
    """Physical-state operations subordinate to ProcessAuthority.

    Validation is read-only. ``discard_candidate`` and ``release_snapshot``
    must be idempotent and must not edit DeviceResourceLedger; authority owns
    quota transfer/release.
    """
    backend_id: str
    representation: RepresentationKind

    def topology_digest(self, snapshot: ProcessSnapshot) -> str: ...
    def validate_snapshot(self, snapshot: ProcessSnapshot, plan: ProgramPlan) -> None: ...
    def validate_successor(
        self, predecessor: ProcessSnapshot, successor: ProcessSnapshot,
        plan: ProgramPlan,
    ) -> None: ...
    def discard_candidate(self, snapshot: ProcessSnapshot) -> None: ...
    def retire_snapshot(
        self, predecessor: ProcessSnapshot, successor: ProcessSnapshot,
    ) -> None: ...
    def release_snapshot(self, snapshot: ProcessSnapshot) -> None: ...


def require_v4_backend(value: object) -> V4RepresentationBackend:
    if not isinstance(value, V4RepresentationBackend):
        raise TypeError("backend does not implement V4RepresentationBackend")
    if type(value.backend_id) is not str or not value.backend_id:
        raise TypeError("V4 backend id is required")
    if not isinstance(value.representation, RepresentationKind):
        raise TypeError("V4 backend representation is invalid")
    return value


@dataclass(frozen=True)
class V4BackendBinding:
    plan: ProgramPlan
    snapshot: ProcessSnapshot
    backend: V4RepresentationBackend

    def __post_init__(self) -> None:
        require_v4_backend(self.backend)
        if self.plan.plan_digest != self.snapshot.plan_digest:
            raise V4ContractError("snapshot is bound to another plan")
        if self.plan.representation is not self.backend.representation:
            raise V4ContractError("plan and backend representations differ")
        if self.snapshot.physical_root.representation is not self.backend.representation:
            raise V4ContractError("physical root and backend representations differ")


@dataclass(frozen=True)
class V4BindingDescriptor:
    """Public metadata view that never exposes the mutable backend authority."""

    plan: ProgramPlan
    snapshot: ProcessSnapshot
    backend_id: str

    @classmethod
    def from_binding(cls, binding: V4BackendBinding) -> "V4BindingDescriptor":
        return cls(binding.plan, binding.snapshot, binding.backend.backend_id)


@dataclass(frozen=True)
class V4AttemptAdmission:
    """Permit plus the predecessor binding observed in the same authority entry."""

    permit: AttemptPermit
    binding: V4BindingDescriptor

    def __post_init__(self) -> None:
        if not isinstance(self.permit, AttemptPermit):
            raise TypeError("admission requires an attempt permit")
        if not isinstance(self.binding, V4BindingDescriptor):
            raise TypeError("admission requires a binding descriptor")
        snapshot = self.binding.snapshot
        if (
            self.permit.base_root != snapshot.causal_root
            or self.permit.base_version != snapshot.logical_version
            or self.permit.plan_digest != snapshot.plan_digest
        ):
            raise V4ContractError("admission predecessor does not match the permit")
