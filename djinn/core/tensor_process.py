"""Executable reference model for the Djinn Tensor Process contract.

This is a specification model, not the production runtime.  It joins identities
that currently live in separate Djinn components and makes the intended lifecycle
and transaction rules executable before R2 selects a resource mechanism.

The model is deliberately conservative:

* every claim-bearing operation carries exact process, worker-generation, program,
  artifact, runtime, configuration, and capability-policy identity;
* unknown semantic evidence refuses authorization;
* mutable resource actions operate only on committed versions at an explicit
  quiescent boundary;
* immutable-artifact residency may be authorized while active, but only for the
  exact artifact named by the execution identity; and
* receipts cover state publication only.  Arbitrary Python and external effects
  are recorded as outside the exactly-once guarantee.

Changing an invariant or transition requires a new ``MODEL_VERSION`` and a new
machine-readable contract digest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Optional, Sequence


MODEL_VERSION = 1
CONTRACT_SCHEMA = "djinn.tensor-process/v0"


class TensorProcessError(RuntimeError):
    """Base class for reference-contract refusals."""


class IdentityMismatch(TensorProcessError):
    """An operation was offered an identity other than the bound identity."""


class InvalidLifecycleTransition(TensorProcessError):
    """The requested lifecycle edge is not legal from the current state."""


class StorageVersionConflict(TensorProcessError):
    """An operation did not start from the current committed storage version."""


class RequestIdentityCollision(TensorProcessError):
    """One request identifier was reused for different request content."""


class UnknownSemanticEvidence(TensorProcessError):
    """A claim-bearing action depends on information the contract does not know."""


class LifecycleState(str, Enum):
    NEW = "new"
    ACTIVE = "active"
    QUIESCENT = "quiescent"
    PARKED = "parked"
    MIGRATING = "migrating"
    CLOSED = "closed"


class StorageResidency(str, Enum):
    DEVICE = "device"
    HOST = "host"
    IN_TRANSFER = "in_transfer"
    RELEASED = "released"


class ResourceActionKind(str, Enum):
    IMMUTABLE_ARTIFACT_RESIDENCY = "immutable_artifact_residency"
    MUTABLE_STORAGE_PLACEMENT = "mutable_storage_placement"


def _require_token(name: str, value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_version(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


@dataclass(frozen=True)
class ProcessIdentity:
    process_id: str
    session_id: str
    worker_id: str
    worker_generation: int
    worker_process_epoch: str

    def __post_init__(self) -> None:
        for name in ("process_id", "session_id", "worker_id", "worker_process_epoch"):
            _require_token(name, getattr(self, name))
        _require_version("worker_generation", self.worker_generation)


@dataclass(frozen=True)
class ExecutionIdentity:
    process: ProcessIdentity
    program_digest: str
    artifact_digest: str
    runtime_digest: str
    configuration_digest: str
    capability_manifest_digest: str

    def __post_init__(self) -> None:
        for name in (
            "program_digest",
            "artifact_digest",
            "runtime_digest",
            "configuration_digest",
            "capability_manifest_digest",
        ):
            _require_token(name, getattr(self, name))


@dataclass(frozen=True)
class TensorView:
    name: str
    storage_id: str
    dtype: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    storage_offset: int

    def __post_init__(self) -> None:
        _require_token("view name", self.name)
        _require_token("storage_id", self.storage_id)
        _require_token("dtype", self.dtype)
        if len(self.shape) != len(self.stride):
            raise ValueError("shape and stride ranks must match")
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in self.shape):
            raise ValueError("shape values must be non-negative integers")
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in self.stride):
            raise ValueError("stride values must be non-negative integers")
        _require_version("storage_offset", self.storage_offset)


@dataclass
class StorageRecord:
    storage_id: str
    owner_session: str
    content_digest: str
    nbytes: int
    version: int = 0
    residency: StorageResidency = StorageResidency.DEVICE
    views: dict[str, TensorView] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_token("storage_id", self.storage_id)
        _require_token("owner_session", self.owner_session)
        _require_token("content_digest", self.content_digest)
        _require_version("nbytes", self.nbytes)
        _require_version("version", self.version)
        for view in self.views.values():
            if view.storage_id != self.storage_id:
                raise ValueError("every view must reference its containing storage")


@dataclass
class Transaction:
    transaction_id: str
    request_id: str
    request_digest: str
    identity: ExecutionIdentity
    expected_versions: dict[str, int]
    staged_digests: dict[str, str] = field(default_factory=dict)
    external_effects: tuple[str, ...] = ()


@dataclass(frozen=True)
class PublicationReceipt:
    request_id: str
    request_digest: str
    transaction_id: str
    versions: Mapping[str, int]
    execution_identity: ExecutionIdentity
    external_effects_covered: bool = False
    replayed: bool = False


@dataclass(frozen=True)
class ResourceAuthorization:
    action: ResourceActionKind
    identity: ExecutionIdentity
    evidence_digest: str
    committed_versions: Mapping[str, int]
    lifecycle_state: LifecycleState


class TensorProcessReferenceModel:
    """Operational reference state machine for contract v0.

    It is intentionally single-process and serial: concurrency belongs to a later
    refinement check.  The state transitions and identity requirements are the
    specification that a concurrent implementation must refine.
    """

    MODEL_VERSION = MODEL_VERSION
    CONTRACT_SCHEMA = CONTRACT_SCHEMA

    def __init__(
        self,
        *,
        process: ProcessIdentity,
        admitted_execution_identities: Sequence[ExecutionIdentity],
    ) -> None:
        self.process = process
        admitted = frozenset(admitted_execution_identities)
        if not admitted:
            raise ValueError("a Tensor Process requires at least one admitted execution identity")
        if any(identity.process != process for identity in admitted):
            raise IdentityMismatch("every admitted execution must bind this process identity")
        self.admitted_execution_identities = admitted
        self.artifacts = frozenset(identity.artifact_digest for identity in admitted)
        self.state = LifecycleState.NEW
        self.storages: dict[str, StorageRecord] = {}
        self.open_transaction: Optional[Transaction] = None
        self.receipts: dict[str, PublicationReceipt] = {}
        self._migration_origin: Optional[LifecycleState] = None

    def activate(self) -> None:
        if self.state not in (LifecycleState.NEW, LifecycleState.QUIESCENT):
            raise InvalidLifecycleTransition(f"cannot activate from {self.state.value}")
        self.state = LifecycleState.ACTIVE

    def add_storage(self, storage: StorageRecord) -> None:
        if self.state not in (LifecycleState.NEW, LifecycleState.ACTIVE, LifecycleState.QUIESCENT):
            raise InvalidLifecycleTransition(
                f"cannot add committed storage while {self.state.value}"
            )
        if storage.owner_session != self.process.session_id:
            raise IdentityMismatch("storage owner is not the Tensor Process session")
        if storage.storage_id in self.storages:
            raise TensorProcessError(f"storage {storage.storage_id!r} already exists")
        self.storages[storage.storage_id] = storage

    def _check_identity(self, identity: ExecutionIdentity) -> None:
        if identity not in self.admitted_execution_identities:
            raise IdentityMismatch(
                "execution identity is not admitted: process/generation, program, "
                "artifact, runtime, configuration, and capability policy are one key"
            )

    @staticmethod
    def _reject_unknown(unknown_fields: Sequence[str]) -> None:
        unknown = tuple(str(v) for v in unknown_fields if str(v))
        if unknown:
            raise UnknownSemanticEvidence(
                "claim-bearing operation depends on Unknown field(s): " + ", ".join(unknown)
            )

    def begin(
        self,
        *,
        transaction_id: str,
        request_id: str,
        request_digest: str,
        identity: ExecutionIdentity,
        expected_versions: Mapping[str, int],
        unknown_fields: Sequence[str] = (),
        external_effects: Sequence[str] = (),
    ) -> Transaction | PublicationReceipt:
        """Begin once or replay one identical completed publication."""
        if self.state is not LifecycleState.ACTIVE:
            raise InvalidLifecycleTransition(f"cannot execute while {self.state.value}")
        self._check_identity(identity)
        self._reject_unknown(unknown_fields)
        _require_token("transaction_id", transaction_id)
        _require_token("request_id", request_id)
        _require_token("request_digest", request_digest)

        prior = self.receipts.get(request_id)
        if prior is not None:
            if prior.request_digest != request_digest:
                raise RequestIdentityCollision(
                    f"request {request_id!r} was reused with different content"
                )
            if prior.execution_identity != identity:
                raise RequestIdentityCollision(
                    f"request {request_id!r} was reused under different execution identity"
                )
            return PublicationReceipt(
                request_id=prior.request_id,
                request_digest=prior.request_digest,
                transaction_id=prior.transaction_id,
                versions=dict(prior.versions),
                execution_identity=prior.execution_identity,
                external_effects_covered=False,
                replayed=True,
            )
        if self.open_transaction is not None:
            raise TensorProcessError("contract v0 permits one open transaction per process")

        expected = {str(k): _require_version(f"version[{k}]", v) for k, v in expected_versions.items()}
        if not expected:
            raise ValueError("a transaction requires at least one committed storage")
        for storage_id, version in expected.items():
            storage = self.storages.get(storage_id)
            if storage is None or storage.residency is StorageResidency.RELEASED:
                raise TensorProcessError(f"storage {storage_id!r} does not exist")
            if storage.version != version:
                raise StorageVersionConflict(
                    f"storage {storage_id} is at {storage.version}, expected {version}"
                )
        transaction = Transaction(
            transaction_id=transaction_id,
            request_id=request_id,
            request_digest=request_digest,
            identity=identity,
            expected_versions=expected,
            external_effects=tuple(str(v) for v in external_effects),
        )
        self.open_transaction = transaction
        return transaction

    def stage(self, *, transaction_id: str, storage_id: str, content_digest: str) -> None:
        transaction = self.open_transaction
        if transaction is None or transaction.transaction_id != transaction_id:
            raise TensorProcessError("no matching open transaction")
        if storage_id not in transaction.expected_versions:
            raise TensorProcessError("cannot stage a storage absent from the read/version set")
        transaction.staged_digests[storage_id] = _require_token(
            "content_digest", content_digest
        )

    def publish(self, *, transaction_id: str) -> PublicationReceipt:
        """Atomically advance all staged storages and retain one replay receipt."""
        transaction = self.open_transaction
        if transaction is None or transaction.transaction_id != transaction_id:
            raise TensorProcessError("no matching open transaction")
        if not transaction.staged_digests:
            raise TensorProcessError("publication requires at least one staged storage")
        self._check_identity(transaction.identity)

        # Validate every version again at the single abstract publication point.
        for storage_id, expected in transaction.expected_versions.items():
            storage = self.storages[storage_id]
            if storage.version != expected:
                raise StorageVersionConflict(
                    f"storage {storage_id} changed before publication"
                )
        versions: dict[str, int] = {}
        for storage_id, digest in transaction.staged_digests.items():
            storage = self.storages[storage_id]
            storage.content_digest = digest
            storage.version += 1
            storage.residency = StorageResidency.DEVICE
            versions[storage_id] = storage.version
        receipt = PublicationReceipt(
            request_id=transaction.request_id,
            request_digest=transaction.request_digest,
            transaction_id=transaction.transaction_id,
            versions=versions,
            execution_identity=transaction.identity,
            # External effects are never covered, even when none were declared.
            external_effects_covered=False,
        )
        self.receipts[transaction.request_id] = receipt
        self.open_transaction = None
        return receipt

    def abort(self, *, transaction_id: str) -> None:
        if self.open_transaction is None or self.open_transaction.transaction_id != transaction_id:
            raise TensorProcessError("no matching open transaction")
        self.open_transaction = None

    def quiesce(self) -> None:
        if self.state is not LifecycleState.ACTIVE:
            raise InvalidLifecycleTransition(f"cannot quiesce from {self.state.value}")
        if self.open_transaction is not None:
            raise InvalidLifecycleTransition("cannot quiesce with an open transaction")
        self.state = LifecycleState.QUIESCENT

    def park(self) -> None:
        if self.state is not LifecycleState.QUIESCENT:
            raise InvalidLifecycleTransition("mutable state parks only from quiescent")
        if self.open_transaction is not None:
            raise InvalidLifecycleTransition("cannot park with an open transaction")
        for storage in self.storages.values():
            if storage.residency is not StorageResidency.RELEASED:
                storage.residency = StorageResidency.HOST
        self.state = LifecycleState.PARKED

    def restore(self) -> None:
        if self.state is not LifecycleState.PARKED:
            raise InvalidLifecycleTransition(f"cannot restore from {self.state.value}")
        for storage in self.storages.values():
            if storage.residency is not StorageResidency.RELEASED:
                storage.residency = StorageResidency.DEVICE
        self.state = LifecycleState.QUIESCENT

    def prepare_migration(self) -> None:
        if self.state not in (LifecycleState.QUIESCENT, LifecycleState.PARKED):
            raise InvalidLifecycleTransition("migration requires a quiescent or parked process")
        if self.open_transaction is not None:
            raise InvalidLifecycleTransition("cannot migrate with an open transaction")
        self._migration_origin = self.state
        for storage in self.storages.values():
            if storage.residency is not StorageResidency.RELEASED:
                storage.residency = StorageResidency.IN_TRANSFER
        self.state = LifecycleState.MIGRATING

    def abort_migration(self) -> None:
        if self.state is not LifecycleState.MIGRATING or self._migration_origin is None:
            raise InvalidLifecycleTransition("no migration is prepared")
        origin, self._migration_origin = self._migration_origin, None
        target_residency = (
            StorageResidency.HOST if origin is LifecycleState.PARKED else StorageResidency.DEVICE
        )
        for storage in self.storages.values():
            if storage.residency is StorageResidency.IN_TRANSFER:
                storage.residency = target_residency
        self.state = origin

    def commit_migration(self, *, target_import_receipt_digest: str) -> None:
        if self.state is not LifecycleState.MIGRATING:
            raise InvalidLifecycleTransition("no migration is prepared")
        _require_token("target_import_receipt_digest", target_import_receipt_digest)
        for storage in self.storages.values():
            storage.residency = StorageResidency.RELEASED
        self._migration_origin = None
        self.state = LifecycleState.CLOSED

    def authorize_resource_action(
        self,
        *,
        action: ResourceActionKind,
        identity: ExecutionIdentity,
        evidence_digest: str,
        expected_versions: Optional[Mapping[str, int]] = None,
        unknown_fields: Sequence[str] = (),
    ) -> ResourceAuthorization:
        """Authorize an action without pretending the current runtime executes it."""
        self._check_identity(identity)
        self._reject_unknown(unknown_fields)
        evidence_digest = _require_token("evidence_digest", evidence_digest)
        expected = {str(k): int(v) for k, v in dict(expected_versions or {}).items()}

        if action is ResourceActionKind.MUTABLE_STORAGE_PLACEMENT:
            if self.state not in (LifecycleState.QUIESCENT, LifecycleState.PARKED):
                raise InvalidLifecycleTransition(
                    "mutable placement requires a quiescent or parked process"
                )
            if self.open_transaction is not None:
                raise InvalidLifecycleTransition(
                    "mutable placement cannot race an open transaction"
                )
            if set(expected) != set(self.storages):
                raise StorageVersionConflict(
                    "mutable placement must bind every committed storage version"
                )
            for storage_id, version in expected.items():
                if self.storages[storage_id].version != version:
                    raise StorageVersionConflict(
                        f"storage {storage_id} changed before resource authorization"
                    )
        elif action is ResourceActionKind.IMMUTABLE_ARTIFACT_RESIDENCY:
            if identity.artifact_digest not in self.artifacts:
                raise IdentityMismatch("residency action names an unbound artifact")
            if expected:
                raise ValueError("immutable artifact residency does not consume mutable versions")
        else:  # pragma: no cover - Enum guards ordinary callers
            raise ValueError(f"unknown resource action {action!r}")

        return ResourceAuthorization(
            action=action,
            identity=identity,
            evidence_digest=evidence_digest,
            committed_versions=expected,
            lifecycle_state=self.state,
        )

    def close(self) -> None:
        if self.state is LifecycleState.MIGRATING:
            raise InvalidLifecycleTransition("commit or abort migration before close")
        if self.open_transaction is not None:
            raise InvalidLifecycleTransition("cannot close with an open transaction")
        for storage in self.storages.values():
            storage.residency = StorageResidency.RELEASED
        self.state = LifecycleState.CLOSED

    def invariant_violations(self) -> tuple[str, ...]:
        """Return snapshot violations, including ones introduced by defect plants."""
        failures: list[str] = []
        if self.state is LifecycleState.CLOSED:
            live = [s.storage_id for s in self.storages.values()
                    if s.residency is not StorageResidency.RELEASED]
            if live:
                failures.append("closed process retains live storage: " + ", ".join(live))
        if self.state is LifecycleState.PARKED:
            device = [s.storage_id for s in self.storages.values()
                      if s.residency is StorageResidency.DEVICE]
            if device:
                failures.append("parked process retains device storage: " + ", ".join(device))
        if self.open_transaction is not None and self.state is not LifecycleState.ACTIVE:
            failures.append("open transaction exists outside active lifecycle state")
        for storage in self.storages.values():
            if storage.owner_session != self.process.session_id:
                failures.append(f"storage {storage.storage_id} has foreign owner")
            for name, view in storage.views.items():
                if view.storage_id != storage.storage_id:
                    failures.append(
                        f"view {name} points to {view.storage_id}, expected {storage.storage_id}"
                    )
        return tuple(failures)
