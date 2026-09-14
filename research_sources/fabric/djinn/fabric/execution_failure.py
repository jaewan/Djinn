"""Bounded execution acceptance/commit model under owner-worker loss.

This is CPU analysis scaffolding.  It models one execution on worker B and one confirmed owner
failure.  It deliberately does not implement runtime execution, durable metadata, or automatic
retries.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

from .operation_history import SessionHealth
from .recovery_model import ExecutionGrant, StateDurability, WorkerId


EXECUTION_FAILURE_SCHEMA = "djinn.execution_failure.v1"
_DIGEST_PREFIX = "sha256:"


class ExecutionFailureError(ValueError):
    """The bounded execution model rejected an invalid state or retry."""


class ExecutionEffectClass(str, Enum):
    """Declared replay semantics for effects after worker acceptance."""

    REPLAY_SAFE = "replay_safe"
    EXTERNAL_EFFECTING = "external_effecting"


class ExecutionBoundary(str, Enum):
    """Physical/observation boundaries at which the owner can fail."""

    INTENT = "intent"
    ACCEPT_ACK_LOST = "accept_ack_lost"
    ACCEPT_RECORDED = "accept_recorded"
    RESULT_ACK_LOST = "result_ack_lost"
    RESULT_STAGED = "result_staged"
    COMMIT_RESPONSE_LOST = "commit_response_lost"
    FINISHED = "finished"


class ExecutionDisposition(str, Enum):
    NOT_ACCEPTED = "not_accepted"
    ACCEPTED_OUTCOME_UNKNOWN = "accepted_outcome_unknown"
    COMMITTED = "committed"


class RetryDirective(str, Enum):
    """What an explicit client action may do after resolution.

    None of these values authorizes an automatic retry.  ``REPLAY_COMMITTED_RESULT`` returns the
    historical record and performs no worker effect.
    """

    RETRY_NOT_ACCEPTED = "retry_not_accepted"
    RETRY_REPLAY_SAFE = "retry_replay_safe"
    FORBID_STATE_LOST = "forbid_state_lost"
    FORBID_UNKNOWN_EXTERNAL_EFFECT = "forbid_unknown_external_effect"
    REPLAY_COMMITTED_RESULT = "replay_committed_result"


class OutputAvailability(str, Enum):
    NOT_PUBLISHED = "not_published"
    LOST = "lost"


def _validate_positive(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ExecutionFailureError("%s must be a positive integer" % name)


def _validate_count(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1):
        raise ExecutionFailureError("%s must be zero or one" % name)


def _validate_digest(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.startswith(_DIGEST_PREFIX):
        raise ExecutionFailureError("%s must be a sha256 digest" % name)
    suffix = value[len(_DIGEST_PREFIX) :]
    if len(suffix) != 64 or any(character not in "0123456789abcdef" for character in suffix):
        raise ExecutionFailureError("%s must be a sha256 digest" % name)


@dataclass(frozen=True)
class ExecutionIdentity:
    """Full retry identity, including the declared effect semantics."""

    execution_id: str
    authority_epoch: int
    base_state_version: int
    program_digest: str
    input_digest: str
    effect_class: ExecutionEffectClass

    def __post_init__(self) -> None:
        if not isinstance(self.execution_id, str) or not self.execution_id:
            raise ExecutionFailureError("execution_id must be a nonempty string")
        _validate_positive("authority_epoch", self.authority_epoch)
        _validate_positive("base_state_version", self.base_state_version)
        _validate_digest("program_digest", self.program_digest)
        _validate_digest("input_digest", self.input_digest)
        if not isinstance(self.effect_class, ExecutionEffectClass):
            raise ExecutionFailureError("effect_class must be ExecutionEffectClass")

    def as_dict(self) -> Dict[str, object]:
        return {
            "execution_id": self.execution_id,
            "authority_epoch": self.authority_epoch,
            "base_state_version": self.base_state_version,
            "program_digest": self.program_digest,
            "input_digest": self.input_digest,
            "effect_class": self.effect_class.value,
        }


@dataclass(frozen=True)
class ExecutionOperationRecord:
    """One immutable terminal record for the execution attempt."""

    identity: ExecutionIdentity
    disposition: ExecutionDisposition
    worker_accept_count: int
    state_commit_count: int
    output_publish_count: int
    committed_state_version: Optional[int] = None
    output_handle: Optional[str] = None
    terminal_record_count: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.disposition, ExecutionDisposition):
            raise ExecutionFailureError("disposition must be ExecutionDisposition")
        for name, value in (
            ("worker_accept_count", self.worker_accept_count),
            ("state_commit_count", self.state_commit_count),
            ("output_publish_count", self.output_publish_count),
            ("terminal_record_count", self.terminal_record_count),
        ):
            _validate_count(name, value)
        if self.terminal_record_count != 1:
            raise ExecutionFailureError("execution has exactly one terminal record")
        if self.state_commit_count != self.output_publish_count:
            raise ExecutionFailureError("state and output must commit atomically")

        if self.disposition == ExecutionDisposition.NOT_ACCEPTED:
            expected = (0, 0, 0)
        elif self.disposition == ExecutionDisposition.ACCEPTED_OUTCOME_UNKNOWN:
            expected = (1, 0, 0)
        else:
            expected = (1, 1, 1)
        observed = (
            self.worker_accept_count,
            self.state_commit_count,
            self.output_publish_count,
        )
        if observed != expected:
            raise ExecutionFailureError("execution counters disagree with disposition")

        if self.disposition == ExecutionDisposition.COMMITTED:
            if self.committed_state_version != self.identity.base_state_version + 1:
                raise ExecutionFailureError("committed execution must advance one state version")
            if not isinstance(self.output_handle, str) or not self.output_handle:
                raise ExecutionFailureError("committed execution requires one output handle")
        elif self.committed_state_version is not None or self.output_handle is not None:
            raise ExecutionFailureError("uncommitted execution cannot publish state or output")

    def as_dict(self) -> Dict[str, object]:
        return {
            "identity": self.identity.as_dict(),
            "disposition": self.disposition.value,
            "worker_accept_count": self.worker_accept_count,
            "state_commit_count": self.state_commit_count,
            "output_publish_count": self.output_publish_count,
            "committed_state_version": self.committed_state_version,
            "output_handle": self.output_handle,
            "terminal_record_count": self.terminal_record_count,
        }


_ACCEPTED_BOUNDARIES = frozenset(ExecutionBoundary) - {ExecutionBoundary.INTENT}
_STAGED_BOUNDARIES = frozenset(
    (
        ExecutionBoundary.RESULT_ACK_LOST,
        ExecutionBoundary.RESULT_STAGED,
        ExecutionBoundary.COMMIT_RESPONSE_LOST,
        ExecutionBoundary.FINISHED,
    )
)
_COMMITTED_BOUNDARIES = frozenset(
    (ExecutionBoundary.COMMIT_RESPONSE_LOST, ExecutionBoundary.FINISHED)
)


@dataclass(frozen=True)
class ExecutionAttemptState:
    """Physical attempt state immediately before the owner-worker crash."""

    identity: ExecutionIdentity
    durability: StateDurability
    boundary: ExecutionBoundary
    worker_accept_count: int
    result_stage_count: int
    state_commit_count: int
    output_publish_count: int
    response_observed_count: int
    committed_record: Optional[ExecutionOperationRecord]

    def __post_init__(self) -> None:
        if not isinstance(self.durability, StateDurability):
            raise ExecutionFailureError("durability must be StateDurability")
        if not isinstance(self.boundary, ExecutionBoundary):
            raise ExecutionFailureError("boundary must be ExecutionBoundary")
        for name, value in (
            ("worker_accept_count", self.worker_accept_count),
            ("result_stage_count", self.result_stage_count),
            ("state_commit_count", self.state_commit_count),
            ("output_publish_count", self.output_publish_count),
            ("response_observed_count", self.response_observed_count),
        ):
            _validate_count(name, value)
        expected = (
            int(self.boundary in _ACCEPTED_BOUNDARIES),
            int(self.boundary in _STAGED_BOUNDARIES),
            int(self.boundary in _COMMITTED_BOUNDARIES),
            int(self.boundary in _COMMITTED_BOUNDARIES),
            int(self.boundary == ExecutionBoundary.FINISHED),
        )
        observed = (
            self.worker_accept_count,
            self.result_stage_count,
            self.state_commit_count,
            self.output_publish_count,
            self.response_observed_count,
        )
        if observed != expected:
            raise ExecutionFailureError("attempt counters disagree with execution boundary")
        if self.committed_record is None:
            if self.state_commit_count:
                raise ExecutionFailureError("committed attempt lacks an operation record")
        else:
            if not self.state_commit_count:
                raise ExecutionFailureError("uncommitted attempt has an operation record")
            if self.committed_record.identity != self.identity:
                raise ExecutionFailureError("operation record has another execution identity")
            if self.committed_record.disposition != ExecutionDisposition.COMMITTED:
                raise ExecutionFailureError("pre-crash record must describe a commit")

    @property
    def coordinator_acceptance_observed(self) -> bool:
        return self.boundary not in (
            ExecutionBoundary.INTENT,
            ExecutionBoundary.ACCEPT_ACK_LOST,
        )

    @property
    def coordinator_result_observed(self) -> bool:
        return self.boundary in (
            ExecutionBoundary.RESULT_STAGED,
            ExecutionBoundary.COMMIT_RESPONSE_LOST,
            ExecutionBoundary.FINISHED,
        )

    @property
    def last_committed_state_version(self) -> int:
        return self.identity.base_state_version + self.state_commit_count

    def as_dict(self) -> Dict[str, object]:
        return {
            "identity": self.identity.as_dict(),
            "durability": self.durability.value,
            "boundary": self.boundary.value,
            "worker_accept_count": self.worker_accept_count,
            "result_stage_count": self.result_stage_count,
            "state_commit_count": self.state_commit_count,
            "output_publish_count": self.output_publish_count,
            "response_observed_count": self.response_observed_count,
            "coordinator_acceptance_observed": self.coordinator_acceptance_observed,
            "coordinator_result_observed": self.coordinator_result_observed,
            "last_committed_state_version": self.last_committed_state_version,
            "committed_record": (
                None if self.committed_record is None else self.committed_record.as_dict()
            ),
        }


@dataclass(frozen=True)
class ExecutionWorkerState:
    worker_id: WorkerId
    alive: bool
    worker_process_epoch: int
    fence_epoch: int
    state_version: int
    active_grant: Optional[ExecutionGrant]

    def __post_init__(self) -> None:
        if not isinstance(self.worker_id, WorkerId):
            raise ExecutionFailureError("worker_id must be WorkerId")
        if not isinstance(self.alive, bool):
            raise ExecutionFailureError("alive must be boolean")
        for name, value in (
            ("worker_process_epoch", self.worker_process_epoch),
            ("fence_epoch", self.fence_epoch),
            ("state_version", self.state_version),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ExecutionFailureError("%s must be a nonnegative integer" % name)
        if not self.alive and (self.state_version != 0 or self.active_grant is not None):
            raise ExecutionFailureError("crashed worker retains no process-local state")
        if self.state_version == 0:
            if self.active_grant is not None:
                raise ExecutionFailureError("stateless worker cannot hold a grant")
        else:
            if self.active_grant is None:
                raise ExecutionFailureError("stateful worker requires a grant")
            grant = self.active_grant
            if (
                grant.worker_id != self.worker_id
                or grant.worker_process_epoch != self.worker_process_epoch
                or grant.authority_epoch != self.fence_epoch
                or grant.state_version != self.state_version
            ):
                raise ExecutionFailureError("worker grant is not bound to current state")

    def accepts_grant(self, grant: ExecutionGrant) -> bool:
        return self.alive and self.active_grant == grant

    @property
    def allocation_units(self) -> int:
        return int(self.state_version > 0)

    def as_dict(self) -> Dict[str, object]:
        return {
            "worker_id": self.worker_id.value,
            "alive": self.alive,
            "worker_process_epoch": self.worker_process_epoch,
            "fence_epoch": self.fence_epoch,
            "state_version": self.state_version,
            "active_grant": (
                None if self.active_grant is None else self.active_grant.as_dict()
            ),
            "allocation_units": self.allocation_units,
        }


@dataclass(frozen=True)
class ExecutionSessionStatus:
    """Current session/materialization status after confirmed owner loss."""

    durability: StateDurability
    status_revision: int
    authority_epoch: int
    last_committed_state_version: int
    owner: Optional[WorkerId]
    health: SessionHealth
    issued_grant: Optional[ExecutionGrant]
    worker_a: ExecutionWorkerState
    worker_b: ExecutionWorkerState
    output_availability: OutputAvailability
    last_failed_worker: WorkerId = WorkerId.B

    def __post_init__(self) -> None:
        if not isinstance(self.durability, StateDurability):
            raise ExecutionFailureError("durability must be StateDurability")
        if not isinstance(self.health, SessionHealth):
            raise ExecutionFailureError("health must be SessionHealth")
        if not isinstance(self.output_availability, OutputAvailability):
            raise ExecutionFailureError("output_availability must be OutputAvailability")
        _validate_positive("status_revision", self.status_revision)
        _validate_positive("authority_epoch", self.authority_epoch)
        _validate_positive("last_committed_state_version", self.last_committed_state_version)
        if self.last_failed_worker != WorkerId.B or self.worker_b.alive:
            raise ExecutionFailureError("bounded execution model requires confirmed owner-B loss")
        if self.worker_a.worker_id != WorkerId.A or self.worker_b.worker_id != WorkerId.B:
            raise ExecutionFailureError("worker records are in the wrong slots")

        executable = self.executable_workers()
        if self.health == SessionHealth.STATE_LOST:
            if self.owner is not None or self.issued_grant is not None or executable:
                raise ExecutionFailureError("lost status cannot retain execution authority")
            if self.allocation_units:
                raise ExecutionFailureError("lost status retains a state allocation")
        else:
            if self.health not in (
                SessionHealth.STATE_RECOMPUTED,
                SessionHealth.CHECKPOINT_RESTORED,
            ):
                raise ExecutionFailureError("owner-loss recovery has invalid health")
            if self.owner != WorkerId.A or self.issued_grant is None:
                raise ExecutionFailureError("recovered status requires authority on worker A")
            if self.worker_a.active_grant != self.issued_grant:
                raise ExecutionFailureError("issued grant differs from recovered worker grant")
            if self.worker_a.state_version != self.last_committed_state_version:
                raise ExecutionFailureError("recovery restored the wrong state version")
            if executable != (WorkerId.A,):
                raise ExecutionFailureError("recovered status requires one executable worker")

    def worker(self, worker_id: WorkerId) -> ExecutionWorkerState:
        if worker_id == WorkerId.A:
            return self.worker_a
        if worker_id == WorkerId.B:
            return self.worker_b
        raise ExecutionFailureError("unknown worker")

    def accepts_grant(self, worker_id: WorkerId, grant: ExecutionGrant) -> bool:
        worker = self.worker(worker_id)
        return (
            worker.accepts_grant(grant)
            and self.owner == worker_id
            and self.issued_grant == grant
            and grant.authority_epoch == self.authority_epoch
            and grant.state_version == self.last_committed_state_version
        )

    def executable_workers(self) -> Tuple[WorkerId, ...]:
        result: List[WorkerId] = []
        for worker_id in WorkerId:
            grant = self.worker(worker_id).active_grant
            if grant is not None and self.accepts_grant(worker_id, grant):
                result.append(worker_id)
        return tuple(result)

    @property
    def allocation_units(self) -> int:
        return self.worker_a.allocation_units + self.worker_b.allocation_units

    def as_dict(self) -> Dict[str, object]:
        return {
            "durability": self.durability.value,
            "status_revision": self.status_revision,
            "authority_epoch": self.authority_epoch,
            "last_committed_state_version": self.last_committed_state_version,
            "owner": None if self.owner is None else self.owner.value,
            "health": self.health.value,
            "issued_grant": (
                None if self.issued_grant is None else self.issued_grant.as_dict()
            ),
            "workers": {
                WorkerId.A.value: self.worker_a.as_dict(),
                WorkerId.B.value: self.worker_b.as_dict(),
            },
            "output_availability": self.output_availability.value,
            "last_failed_worker": self.last_failed_worker.value,
            "allocation_units": self.allocation_units,
            "executable_workers": [item.value for item in self.executable_workers()],
        }


@dataclass(frozen=True)
class ExecutionFailureResolution:
    attempt: ExecutionAttemptState
    operation: ExecutionOperationRecord
    current: ExecutionSessionStatus
    retry_directive: RetryDirective
    automatic_retry_count: int = 0

    def __post_init__(self) -> None:
        if self.operation.identity != self.attempt.identity:
            raise ExecutionFailureError("resolution changed the execution identity")
        if self.operation.state_commit_count != self.attempt.state_commit_count:
            raise ExecutionFailureError("resolution changed the state commit count")
        if self.operation.output_publish_count != self.attempt.output_publish_count:
            raise ExecutionFailureError("resolution changed the output publish count")
        if self.current.last_committed_state_version != self.attempt.last_committed_state_version:
            raise ExecutionFailureError("current status changed committed state version")
        if isinstance(self.automatic_retry_count, bool) or self.automatic_retry_count != 0:
            raise ExecutionFailureError("worker loss must never trigger automatic retry")
        if not isinstance(self.retry_directive, RetryDirective):
            raise ExecutionFailureError("retry_directive must be RetryDirective")
        if self.operation.disposition == ExecutionDisposition.COMMITTED:
            if self.attempt.committed_record is not self.operation:
                raise ExecutionFailureError("resolution rewrote the committed operation record")
            if self.retry_directive != RetryDirective.REPLAY_COMMITTED_RESULT:
                raise ExecutionFailureError("committed retry must replay its historical result")
            if self.current.output_availability != OutputAvailability.LOST:
                raise ExecutionFailureError("owner loss must expose lost output materialization")
        else:
            if self.current.output_availability != OutputAvailability.NOT_PUBLISHED:
                raise ExecutionFailureError("uncommitted execution cannot expose output")

    def replay_operation_record(
        self, identity: ExecutionIdentity
    ) -> ExecutionOperationRecord:
        if identity != self.operation.identity:
            raise ExecutionFailureError("execution retry conflicts with historical record")
        return self.operation

    def as_dict(self) -> Dict[str, object]:
        return {
            "schema": EXECUTION_FAILURE_SCHEMA,
            "attempt_before_crash": self.attempt.as_dict(),
            "operation_result": self.operation.as_dict(),
            "current_status": self.current.as_dict(),
            "retry_directive": self.retry_directive.value,
            "automatic_retry_count": self.automatic_retry_count,
        }


def execution_state_at_boundary(
    durability: StateDurability,
    effect_class: ExecutionEffectClass,
    boundary: ExecutionBoundary,
    execution_id: str = "execution-1",
) -> ExecutionAttemptState:
    """Construct one valid attempt at an explicit physical/ack boundary."""

    if not isinstance(durability, StateDurability):
        raise ExecutionFailureError("durability must be StateDurability")
    if not isinstance(effect_class, ExecutionEffectClass):
        raise ExecutionFailureError("effect_class must be ExecutionEffectClass")
    if not isinstance(boundary, ExecutionBoundary):
        raise ExecutionFailureError("boundary must be ExecutionBoundary")
    identity = ExecutionIdentity(
        execution_id=execution_id,
        authority_epoch=2,
        base_state_version=1,
        program_digest=_DIGEST_PREFIX + "a" * 64,
        input_digest=_DIGEST_PREFIX + "b" * 64,
        effect_class=effect_class,
    )
    accepted = int(boundary in _ACCEPTED_BOUNDARIES)
    staged = int(boundary in _STAGED_BOUNDARIES)
    committed = int(boundary in _COMMITTED_BOUNDARIES)
    record = None
    if committed:
        record = ExecutionOperationRecord(
            identity=identity,
            disposition=ExecutionDisposition.COMMITTED,
            worker_accept_count=1,
            state_commit_count=1,
            output_publish_count=1,
            committed_state_version=2,
            output_handle="output:%s:v2" % execution_id,
        )
    return ExecutionAttemptState(
        identity=identity,
        durability=durability,
        boundary=boundary,
        worker_accept_count=accepted,
        result_stage_count=staged,
        state_commit_count=committed,
        output_publish_count=committed,
        response_observed_count=int(boundary == ExecutionBoundary.FINISHED),
        committed_record=record,
    )


def _retry_directive(
    attempt: ExecutionAttemptState, disposition: ExecutionDisposition
) -> RetryDirective:
    if disposition == ExecutionDisposition.COMMITTED:
        return RetryDirective.REPLAY_COMMITTED_RESULT
    if attempt.durability == StateDurability.VOLATILE:
        return RetryDirective.FORBID_STATE_LOST
    if disposition == ExecutionDisposition.NOT_ACCEPTED:
        return RetryDirective.RETRY_NOT_ACCEPTED
    if attempt.identity.effect_class == ExecutionEffectClass.REPLAY_SAFE:
        return RetryDirective.RETRY_REPLAY_SAFE
    return RetryDirective.FORBID_UNKNOWN_EXTERNAL_EFFECT


def resolve_owner_loss(attempt: ExecutionAttemptState) -> ExecutionFailureResolution:
    """Resolve confirmed loss of owner B without replaying worker effects."""

    if not isinstance(attempt, ExecutionAttemptState):
        raise ExecutionFailureError("attempt must be ExecutionAttemptState")
    if attempt.state_commit_count:
        if attempt.committed_record is None:
            raise ExecutionFailureError("committed attempt lacks historical record")
        operation = attempt.committed_record
    else:
        disposition = (
            ExecutionDisposition.NOT_ACCEPTED
            if attempt.worker_accept_count == 0
            else ExecutionDisposition.ACCEPTED_OUTCOME_UNKNOWN
        )
        operation = ExecutionOperationRecord(
            identity=attempt.identity,
            disposition=disposition,
            worker_accept_count=attempt.worker_accept_count,
            state_commit_count=0,
            output_publish_count=0,
        )

    new_epoch = attempt.identity.authority_epoch + 1
    worker_b = ExecutionWorkerState(WorkerId.B, False, 1, new_epoch, 0, None)
    if attempt.durability == StateDurability.VOLATILE:
        health = SessionHealth.STATE_LOST
        owner = None
        grant = None
        worker_a = ExecutionWorkerState(WorkerId.A, True, 1, new_epoch, 0, None)
    else:
        health = (
            SessionHealth.STATE_RECOMPUTED
            if attempt.durability == StateDurability.RECONSTRUCTIBLE
            else SessionHealth.CHECKPOINT_RESTORED
        )
        owner = WorkerId.A
        grant = ExecutionGrant(
            "recover:%s:e%d:v%d"
            % (attempt.identity.execution_id, new_epoch, attempt.last_committed_state_version),
            WorkerId.A,
            1,
            new_epoch,
            attempt.last_committed_state_version,
        )
        worker_a = ExecutionWorkerState(
            WorkerId.A,
            True,
            1,
            new_epoch,
            attempt.last_committed_state_version,
            grant,
        )
    current = ExecutionSessionStatus(
        durability=attempt.durability,
        status_revision=2,
        authority_epoch=new_epoch,
        last_committed_state_version=attempt.last_committed_state_version,
        owner=owner,
        health=health,
        issued_grant=grant,
        worker_a=worker_a,
        worker_b=worker_b,
        output_availability=(
            OutputAvailability.LOST
            if operation.disposition == ExecutionDisposition.COMMITTED
            else OutputAvailability.NOT_PUBLISHED
        ),
    )
    return ExecutionFailureResolution(
        attempt=attempt,
        operation=operation,
        current=current,
        retry_directive=_retry_directive(attempt, operation.disposition),
    )


def enumerate_execution_owner_loss_scenarios() -> Tuple[ExecutionFailureResolution, ...]:
    """Return the complete 3 durability x 2 effect x 7 boundary matrix."""

    result: List[ExecutionFailureResolution] = []
    for durability in StateDurability:
        for effect_class in ExecutionEffectClass:
            for boundary in ExecutionBoundary:
                attempt = execution_state_at_boundary(
                    durability,
                    effect_class,
                    boundary,
                    execution_id="execution-%s-%s-%s"
                    % (durability.value, effect_class.value, boundary.value),
                )
                result.append(resolve_owner_loss(attempt))
    return tuple(result)
