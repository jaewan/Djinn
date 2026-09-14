"""Bounded executable model for one private-state transfer and one worker crash.

This module is analysis scaffolding.  It does not implement the protocol wire schema or a runtime
adapter, and its unit-sized replicas are not measurements.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Dict, List, Optional, Tuple


RECOVERY_MODEL_SCHEMA = "djinn.recovery_model.v1"


class RecoveryModelError(ValueError):
    """A transition is illegal in the bounded recovery model."""


class WorkerId(str, Enum):
    A = "worker-a"
    B = "worker-b"


class StateDurability(str, Enum):
    VOLATILE = "volatile"
    RECONSTRUCTIBLE = "reconstructible"
    CHECKPOINTED = "checkpointed"


class ReplicaRole(str, Enum):
    ABSENT = "absent"
    ACTIVE = "active"
    RESERVED = "reserved"
    COPIED = "copied"
    STAGING = "staging"
    RETIRED = "retired"


class TransferPhase(str, Enum):
    READY = "ready"
    INTENT = "intent"
    TARGET_RESERVED = "target_reserved"
    TARGET_COPIED = "target_copied"
    TARGET_VERIFIED = "target_verified"
    SOURCE_FENCED = "source_fenced"
    METADATA_COMMITTED = "metadata_committed"
    TARGET_ACTIVATED = "target_activated"
    SOURCE_CLEANED = "source_cleaned"
    LOST = "lost"
    CLOSED = "closed"


class RecoveryOutcome(str, Enum):
    NONE = "none"
    MOVE_COMMITTED = "move_committed"
    MOVE_ABORTED_SOURCE_RETAINED = "move_aborted_source_retained"
    TARGET_COPY_RECOVERED = "target_copy_recovered"
    CHECKPOINT_RESTORED = "checkpoint_restored"
    STATE_RECOMPUTED = "state_recomputed"
    STATE_LOST = "state_lost"
    RECOVERY_BLOCKED = "recovery_blocked"
    CLOSED = "closed"


class TransferCommand(str, Enum):
    RESERVE_TARGET = "reserve_target"
    COPY_TARGET = "copy_target"
    VERIFY_TARGET = "verify_target"
    FENCE_SOURCE = "fence_source"
    COMMIT_METADATA = "commit_metadata"
    ACTIVATE_TARGET = "activate_target"
    CLEAN_SOURCE = "clean_source"
    FINISH = "finish"


@dataclass(frozen=True)
class ExecutionGrant:
    """Worker-verifiable authority; a fence watermark alone is never a grant."""

    grant_id: str
    worker_id: WorkerId
    worker_process_epoch: int
    authority_epoch: int
    state_version: int

    def __post_init__(self) -> None:
        if not isinstance(self.grant_id, str) or not self.grant_id:
            raise RecoveryModelError("grant_id must be a nonempty string")
        if not isinstance(self.worker_id, WorkerId):
            raise RecoveryModelError("grant worker_id must be WorkerId")
        for name, value in (
            ("worker_process_epoch", self.worker_process_epoch),
            ("authority_epoch", self.authority_epoch),
            ("state_version", self.state_version),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise RecoveryModelError("grant %s must be a positive integer" % name)

    def as_dict(self) -> Dict[str, object]:
        return {
            "grant_id": self.grant_id,
            "worker_id": self.worker_id.value,
            "worker_process_epoch": self.worker_process_epoch,
            "authority_epoch": self.authority_epoch,
            "state_version": self.state_version,
        }


@dataclass(frozen=True)
class TransferCommandEnvelope:
    """Immutable retry identity for one command in the bounded transfer."""

    transfer_id: str
    proposed_epoch: int
    source: WorkerId
    target: WorkerId
    state_version: int
    command: TransferCommand

    def __post_init__(self) -> None:
        if not isinstance(self.transfer_id, str) or not self.transfer_id:
            raise RecoveryModelError("transfer_id must be a nonempty string")
        if not isinstance(self.command, TransferCommand):
            raise RecoveryModelError("command must be TransferCommand")
        if self.source == self.target:
            raise RecoveryModelError("command source and target must differ")
        for name, value in (
            ("proposed_epoch", self.proposed_epoch),
            ("state_version", self.state_version),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise RecoveryModelError("command %s must be positive" % name)


_COMMANDS = tuple(TransferCommand)
_EXPECTED_COMMAND = {
    TransferPhase.INTENT: TransferCommand.RESERVE_TARGET,
    TransferPhase.TARGET_RESERVED: TransferCommand.COPY_TARGET,
    TransferPhase.TARGET_COPIED: TransferCommand.VERIFY_TARGET,
    TransferPhase.TARGET_VERIFIED: TransferCommand.FENCE_SOURCE,
    TransferPhase.SOURCE_FENCED: TransferCommand.COMMIT_METADATA,
    TransferPhase.METADATA_COMMITTED: TransferCommand.ACTIVATE_TARGET,
    TransferPhase.TARGET_ACTIVATED: TransferCommand.CLEAN_SOURCE,
    TransferPhase.SOURCE_CLEANED: TransferCommand.FINISH,
}


@dataclass(frozen=True)
class WorkerReplica:
    alive: bool
    worker_process_epoch: int
    fence_epoch: int
    role: ReplicaRole
    state_version: int
    active_grant: Optional[ExecutionGrant] = None

    def __post_init__(self) -> None:
        if not isinstance(self.alive, bool):
            raise RecoveryModelError("alive must be a boolean")
        for name, value in (
            ("worker_process_epoch", self.worker_process_epoch),
            ("fence_epoch", self.fence_epoch),
            ("state_version", self.state_version),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise RecoveryModelError("%s must be a nonnegative integer" % name)
        if not isinstance(self.role, ReplicaRole):
            raise RecoveryModelError("role must be ReplicaRole")
        if self.active_grant is not None and not isinstance(
            self.active_grant, ExecutionGrant
        ):
            raise RecoveryModelError("active_grant must be ExecutionGrant or absent")
        if not self.alive and (
            self.role != ReplicaRole.ABSENT
            or self.state_version != 0
            or self.active_grant is not None
        ):
            raise RecoveryModelError("a crashed worker retains no process-local replica")
        if self.role in (ReplicaRole.ABSENT, ReplicaRole.RESERVED):
            if self.state_version != 0:
                raise RecoveryModelError("absent/reserved replicas cannot name a state version")
        elif self.state_version != 1:
            raise RecoveryModelError("this bounded model permits only state version 1")
        if self.role == ReplicaRole.ACTIVE:
            if self.active_grant is None:
                raise RecoveryModelError("active replica requires a worker-bound grant")
            if self.active_grant.authority_epoch != self.fence_epoch:
                raise RecoveryModelError("active grant must match the worker fence watermark")
            if self.active_grant.worker_process_epoch != self.worker_process_epoch:
                raise RecoveryModelError("active grant is bound to another worker process")
            if self.active_grant.state_version != self.state_version:
                raise RecoveryModelError("active grant is bound to another state version")
        elif self.active_grant is not None:
            raise RecoveryModelError("only active replicas may hold an execution grant")

    @property
    def allocation_units(self) -> int:
        return 0 if self.role == ReplicaRole.ABSENT else 1

    def as_dict(self) -> Dict[str, object]:
        grant = self.active_grant
        return {
            "alive": self.alive,
            "worker_process_epoch": self.worker_process_epoch,
            "fence_epoch": self.fence_epoch,
            "role": self.role.value,
            "state_version": self.state_version,
            "active_grant": None if grant is None else grant.as_dict(),
            "allocation_units": self.allocation_units,
        }


@dataclass(frozen=True)
class RecoveryState:
    durability: StateDurability
    phase: TransferPhase
    authority_epoch: int
    proposed_epoch: Optional[int]
    transfer_epoch: Optional[int]
    transfer_id: Optional[str]
    blocked_on: Optional[WorkerId]
    owner: Optional[WorkerId]
    source: WorkerId
    target: WorkerId
    worker_a: WorkerReplica
    worker_b: WorkerReplica
    metadata_commit_count: int = 0
    terminal_response_count: int = 0
    failure_count: int = 0
    outcome: RecoveryOutcome = RecoveryOutcome.NONE

    def __post_init__(self) -> None:
        validate_recovery_state(self)

    def worker(self, worker_id: WorkerId) -> WorkerReplica:
        if worker_id == WorkerId.A:
            return self.worker_a
        if worker_id == WorkerId.B:
            return self.worker_b
        raise RecoveryModelError("unknown worker")

    def with_worker(
        self, worker_id: WorkerId, replica: WorkerReplica
    ) -> "RecoveryState":
        if worker_id == WorkerId.A:
            return replace(self, worker_a=replica)
        if worker_id == WorkerId.B:
            return replace(self, worker_b=replica)
        raise RecoveryModelError("unknown worker")

    def executable_workers(self) -> Tuple[WorkerId, ...]:
        result = []
        for worker_id in (WorkerId.A, WorkerId.B):
            worker = self.worker(worker_id)
            if (
                worker.alive
                and worker.role == ReplicaRole.ACTIVE
                and worker.active_grant is not None
                and self.worker_accepts_grant(worker_id, worker.active_grant)
                and self.owner == worker_id
            ):
                result.append(worker_id)
        return tuple(result)

    def worker_accepts_grant(
        self, worker_id: WorkerId, grant: ExecutionGrant
    ) -> bool:
        """Model the worker-side check without consulting coordinator ownership."""

        worker = self.worker(worker_id)
        return (
            worker.alive
            and worker.role == ReplicaRole.ACTIVE
            and worker.active_grant == grant
            and grant.worker_id == worker_id
            and grant.worker_process_epoch == worker.worker_process_epoch
            and grant.state_version == worker.state_version
            and grant.authority_epoch == worker.fence_epoch
        )

    def as_dict(self) -> Dict[str, object]:
        return {
            "durability": self.durability.value,
            "phase": self.phase.value,
            "authority_epoch": self.authority_epoch,
            "proposed_epoch": self.proposed_epoch,
            "transfer_epoch": self.transfer_epoch,
            "transfer_id": self.transfer_id,
            "blocked_on": None if self.blocked_on is None else self.blocked_on.value,
            "owner": None if self.owner is None else self.owner.value,
            "source": self.source.value,
            "target": self.target.value,
            "workers": {
                worker_id.value: self.worker(worker_id).as_dict()
                for worker_id in (WorkerId.A, WorkerId.B)
            },
            "metadata_commit_count": self.metadata_commit_count,
            "terminal_response_count": self.terminal_response_count,
            "failure_count": self.failure_count,
            "outcome": self.outcome.value,
        }


@dataclass(frozen=True)
class FailureScenario:
    durability: StateDurability
    crash_phase: TransferPhase
    crashed_worker: WorkerId
    outcome: RecoveryOutcome
    final_state: RecoveryState

    def as_dict(self) -> Dict[str, object]:
        return {
            "durability": self.durability.value,
            "crash_phase": self.crash_phase.value,
            "crashed_worker": self.crashed_worker.value,
            "outcome": self.outcome.value,
            "final_state": self.final_state.as_dict(),
        }


@dataclass(frozen=True)
class UnreachableObservation:
    durability: StateDurability
    observed_phase: TransferPhase
    unreachable_worker: WorkerId
    disposition: RecoveryOutcome
    blocked_state: RecoveryState

    def __post_init__(self) -> None:
        if self.disposition != RecoveryOutcome.RECOVERY_BLOCKED:
            raise RecoveryModelError("unreachability must block rather than grant authority")
        if self.blocked_state.blocked_on != self.unreachable_worker:
            raise RecoveryModelError("blocked state must retain the uncertain worker")

    def as_dict(self) -> Dict[str, object]:
        return {
            "durability": self.durability.value,
            "observed_phase": self.observed_phase.value,
            "unreachable_worker": self.unreachable_worker.value,
            "disposition": self.disposition.value,
            "blocked_state": self.blocked_state.as_dict(),
        }


def initial_recovery_state(durability: StateDurability) -> RecoveryState:
    if not isinstance(durability, StateDurability):
        raise RecoveryModelError("durability must be StateDurability")
    return RecoveryState(
        durability=durability,
        phase=TransferPhase.READY,
        authority_epoch=1,
        proposed_epoch=None,
        transfer_epoch=None,
        transfer_id=None,
        blocked_on=None,
        owner=WorkerId.A,
        source=WorkerId.A,
        target=WorkerId.B,
        worker_a=WorkerReplica(
            True,
            1,
            1,
            ReplicaRole.ACTIVE,
            1,
            ExecutionGrant("initial-grant", WorkerId.A, 1, 1, 1),
        ),
        worker_b=WorkerReplica(True, 1, 0, ReplicaRole.ABSENT, 0),
    )


def begin_move(state: RecoveryState, transfer_id: str = "transfer-1") -> RecoveryState:
    if state.phase != TransferPhase.READY or state.outcome != RecoveryOutcome.NONE:
        raise RecoveryModelError("move may begin only from the initial ready state")
    if state.owner != state.source or state.executable_workers() != (state.source,):
        raise RecoveryModelError("move requires one quiescent source owner")
    if not isinstance(transfer_id, str) or not transfer_id:
        raise RecoveryModelError("transfer_id must be a nonempty string")
    return replace(
        state,
        phase=TransferPhase.INTENT,
        proposed_epoch=state.authority_epoch + 1,
        transfer_epoch=state.authority_epoch + 1,
        transfer_id=transfer_id,
    )


def advance_transfer(state: RecoveryState) -> RecoveryState:
    """Apply the one legal next command on the no-failure transfer path."""

    if state.failure_count:
        raise RecoveryModelError("failed transfer must recover before advancing")
    if state.blocked_on is not None:
        raise RecoveryModelError("transfer is recovery_blocked on an unreachable worker")
    if state.phase == TransferPhase.INTENT:
        target = state.worker(state.target)
        _require_alive(target, "target")
        target = replace(
            target,
            fence_epoch=_required_proposed_epoch(state),
            role=ReplicaRole.RESERVED,
        )
        return replace(
            state,
            worker_b=target,
            phase=TransferPhase.TARGET_RESERVED,
        )
    if state.phase == TransferPhase.TARGET_RESERVED:
        target = state.worker(state.target)
        _require_role(target, ReplicaRole.RESERVED)
        return replace(
            state,
            worker_b=replace(
                target, role=ReplicaRole.COPIED, state_version=1
            ),
            phase=TransferPhase.TARGET_COPIED,
        )
    if state.phase == TransferPhase.TARGET_COPIED:
        target = state.worker(state.target)
        _require_role(target, ReplicaRole.COPIED)
        return replace(
            state,
            worker_b=replace(target, role=ReplicaRole.STAGING),
            phase=TransferPhase.TARGET_VERIFIED,
        )
    if state.phase == TransferPhase.TARGET_VERIFIED:
        source = state.worker(state.source)
        _require_role(source, ReplicaRole.ACTIVE)
        source = replace(
            source,
            fence_epoch=_required_proposed_epoch(state),
            role=ReplicaRole.RETIRED,
            active_grant=None,
        )
        return replace(
            state,
            worker_a=source,
            phase=TransferPhase.SOURCE_FENCED,
        )
    if state.phase == TransferPhase.SOURCE_FENCED:
        target = state.worker(state.target)
        _require_role(target, ReplicaRole.STAGING)
        if state.proposed_epoch is None:
            raise RecoveryModelError("transfer has no proposed epoch")
        return replace(
            state,
            phase=TransferPhase.METADATA_COMMITTED,
            authority_epoch=state.proposed_epoch,
            proposed_epoch=None,
            owner=state.target,
            metadata_commit_count=state.metadata_commit_count + 1,
        )
    if state.phase == TransferPhase.METADATA_COMMITTED:
        target = state.worker(state.target)
        _require_role(target, ReplicaRole.STAGING)
        target = replace(
            target,
            role=ReplicaRole.ACTIVE,
            active_grant=_grant_for(
                state.target,
                target,
                state.authority_epoch,
                "%s-target-grant" % state.transfer_id,
            ),
        )
        return replace(
            state,
            worker_b=target,
            phase=TransferPhase.TARGET_ACTIVATED,
        )
    if state.phase == TransferPhase.TARGET_ACTIVATED:
        source = state.worker(state.source)
        _require_role(source, ReplicaRole.RETIRED)
        source = _clear_replica(source)
        return replace(
            state,
            worker_a=source,
            phase=TransferPhase.SOURCE_CLEANED,
        )
    if state.phase == TransferPhase.SOURCE_CLEANED:
        return replace(
            state,
            phase=TransferPhase.READY,
            proposed_epoch=None,
            terminal_response_count=1,
            outcome=RecoveryOutcome.MOVE_COMMITTED,
        )
    raise RecoveryModelError("transfer phase has no normal successor")


def apply_transfer_command(
    state: RecoveryState, envelope: TransferCommandEnvelope
) -> RecoveryState:
    """Apply one phase command; duplicate completed commands replay without effects."""

    if not isinstance(envelope, TransferCommandEnvelope):
        raise RecoveryModelError("command must be TransferCommandEnvelope")
    if (
        envelope.transfer_id != state.transfer_id
        or envelope.source != state.source
        or envelope.target != state.target
        or envelope.state_version != 1
        or envelope.proposed_epoch != state.transfer_epoch
    ):
        raise RecoveryModelError("transfer command identity conflicts with retained intent")
    if state.outcome != RecoveryOutcome.NONE:
        return state
    expected = _EXPECTED_COMMAND.get(state.phase)
    if expected is None:
        raise RecoveryModelError("state does not accept transfer commands")
    expected_index = _COMMANDS.index(expected)
    command_index = _COMMANDS.index(envelope.command)
    if command_index < expected_index:
        return state
    if command_index > expected_index:
        raise RecoveryModelError("transfer command arrived before its prerequisite")
    return advance_transfer(state)


def command_envelope(
    state: RecoveryState, command: TransferCommand
) -> TransferCommandEnvelope:
    """Construct the exact immutable identity expected for this transfer."""

    if state.transfer_id is None:
        raise RecoveryModelError("state has no retained transfer intent")
    if state.transfer_epoch is None:
        raise RecoveryModelError("state has no retained transfer epoch")
    return TransferCommandEnvelope(
        state.transfer_id,
        state.transfer_epoch,
        state.source,
        state.target,
        1,
        command,
    )


def expected_transfer_command(state: RecoveryState) -> Optional[TransferCommand]:
    """Return the one command admissible at the current transfer phase."""

    return _EXPECTED_COMMAND.get(state.phase)


def inject_worker_crash(state: RecoveryState, worker_id: WorkerId) -> RecoveryState:
    if not isinstance(worker_id, WorkerId):
        raise RecoveryModelError("worker_id must be WorkerId")
    if state.phase in (TransferPhase.READY, TransferPhase.LOST, TransferPhase.CLOSED):
        raise RecoveryModelError("inject crashes only while a transfer is in progress")
    if state.failure_count:
        raise RecoveryModelError("bounded model permits one worker failure")
    if state.blocked_on is not None and state.blocked_on != worker_id:
        raise RecoveryModelError("model cannot combine uncertainty and another crash")
    worker = state.worker(worker_id)
    _require_alive(worker, "crashed worker")
    crashed = WorkerReplica(
        alive=False,
        worker_process_epoch=worker.worker_process_epoch,
        fence_epoch=worker.fence_epoch,
        role=ReplicaRole.ABSENT,
        state_version=0,
    )
    if worker_id == WorkerId.A:
        return replace(
            state,
            worker_a=crashed,
            failure_count=1,
            blocked_on=None,
            owner=None if state.owner == worker_id else state.owner,
        )
    return replace(
        state,
        worker_b=crashed,
        failure_count=1,
        blocked_on=None,
        owner=None if state.owner == worker_id else state.owner,
    )


def recover_worker_failure(state: RecoveryState) -> RecoveryState:
    """Reconcile one confirmed crash into one deterministic typed terminal outcome."""

    if state.failure_count != 1:
        raise RecoveryModelError("recovery requires exactly one confirmed worker crash")
    if state.outcome != RecoveryOutcome.NONE:
        return state

    recovery_epoch = max(
        state.authority_epoch,
        state.proposed_epoch or state.authority_epoch,
    ) + 1
    fenced = state
    for worker_id in (WorkerId.A, WorkerId.B):
        worker = fenced.worker(worker_id)
        if worker.alive:
            fenced_role = (
                ReplicaRole.RETIRED
                if worker.role == ReplicaRole.ACTIVE
                else worker.role
            )
            fenced = fenced.with_worker(
                worker_id,
                replace(
                    worker,
                    fence_epoch=recovery_epoch,
                    role=fenced_role,
                    active_grant=None,
                ),
            )

    source = fenced.worker(fenced.source)
    target = fenced.worker(fenced.target)
    source_exact = source.alive and source.state_version == 1 and source.role in (
        ReplicaRole.ACTIVE,
        ReplicaRole.RETIRED,
    )
    target_verified = target.alive and target.state_version == 1 and target.role in (
        ReplicaRole.STAGING,
        ReplicaRole.RETIRED,
    )

    if not source.alive and target_verified:
        return _finish_recovery(
            fenced,
            fenced.target,
            recovery_epoch,
            RecoveryOutcome.TARGET_COPY_RECOVERED,
        )
    if source_exact:
        return _finish_recovery(
            fenced,
            fenced.source,
            recovery_epoch,
            RecoveryOutcome.MOVE_ABORTED_SOURCE_RETAINED,
        )
    live_worker = _one_live_worker(fenced)
    if fenced.durability == StateDurability.CHECKPOINTED:
        return _finish_recovery(
            fenced,
            live_worker,
            recovery_epoch,
            RecoveryOutcome.CHECKPOINT_RESTORED,
        )
    if fenced.durability == StateDurability.RECONSTRUCTIBLE:
        return _finish_recovery(
            fenced,
            live_worker,
            recovery_epoch,
            RecoveryOutcome.STATE_RECOMPUTED,
        )
    lost = _clear_all_live_replicas(fenced)
    return replace(
        lost,
        phase=TransferPhase.LOST,
        authority_epoch=recovery_epoch,
        proposed_epoch=None,
        blocked_on=None,
        owner=None,
        terminal_response_count=1,
        outcome=RecoveryOutcome.STATE_LOST,
    )


def observe_worker_unreachable(
    state: RecoveryState, worker_id: WorkerId
) -> UnreachableObservation:
    """Classify a timeout without treating it as proof that the worker cannot resume."""

    if not isinstance(worker_id, WorkerId):
        raise RecoveryModelError("worker_id must be WorkerId")
    if state.phase in (TransferPhase.READY, TransferPhase.LOST, TransferPhase.CLOSED):
        raise RecoveryModelError("observe unreachability only during an active transfer")
    if not state.worker(worker_id).alive:
        raise RecoveryModelError("confirmed crashed worker is not merely unreachable")
    if state.blocked_on is not None:
        if state.blocked_on != worker_id:
            raise RecoveryModelError("another participant is already unreachable")
        blocked = state
    else:
        blocked = replace(state, blocked_on=worker_id)
    return UnreachableObservation(
        state.durability,
        state.phase,
        worker_id,
        RecoveryOutcome.RECOVERY_BLOCKED,
        blocked,
    )


def observe_worker_reachable(state: RecoveryState, worker_id: WorkerId) -> RecoveryState:
    """Resolve a timeout without changing any transfer effect or authority."""

    if not isinstance(worker_id, WorkerId):
        raise RecoveryModelError("worker_id must be WorkerId")
    if state.blocked_on != worker_id:
        raise RecoveryModelError("worker does not match the retained uncertainty")
    return replace(state, blocked_on=None)


def close_recovery_state(state: RecoveryState) -> RecoveryState:
    """Model close/expiry cleanup after fencing every surviving participant."""

    if state.phase == TransferPhase.CLOSED:
        return state
    if state.blocked_on is not None:
        raise RecoveryModelError(
            "bounded cleanup requires reachability or confirmed crash reconciliation"
        )
    next_epoch = max(
        state.authority_epoch, state.proposed_epoch or state.authority_epoch
    ) + 1
    worker_a = state.worker_a
    worker_b = state.worker_b
    if worker_a.alive:
        worker_a = WorkerReplica(
            True,
            worker_a.worker_process_epoch,
            next_epoch,
            ReplicaRole.ABSENT,
            0,
        )
    if worker_b.alive:
        worker_b = WorkerReplica(
            True,
            worker_b.worker_process_epoch,
            next_epoch,
            ReplicaRole.ABSENT,
            0,
        )
    return replace(
        state,
        worker_a=worker_a,
        worker_b=worker_b,
        phase=TransferPhase.CLOSED,
        authority_epoch=next_epoch,
        proposed_epoch=None,
        blocked_on=None,
        owner=None,
        terminal_response_count=1,
        outcome=RecoveryOutcome.CLOSED,
    )


def enumerate_single_failure_scenarios() -> Tuple[FailureScenario, ...]:
    """Enumerate every phase, state class, and live single-worker crash."""

    result: List[FailureScenario] = []
    for durability in StateDurability:
        state = begin_move(initial_recovery_state(durability))
        while state.phase != TransferPhase.READY:
            for worker_id in (WorkerId.A, WorkerId.B):
                if not state.worker(worker_id).alive:
                    continue
                crashed = inject_worker_crash(state, worker_id)
                final = recover_worker_failure(crashed)
                result.append(
                    FailureScenario(
                        durability,
                        state.phase,
                        worker_id,
                        final.outcome,
                        final,
                    )
                )
            state = advance_transfer(state)
    return tuple(result)


def enumerate_unreachable_observations() -> Tuple[UnreachableObservation, ...]:
    """Enumerate every timeout observation without changing authority or allocation."""

    result: List[UnreachableObservation] = []
    for durability in StateDurability:
        state = begin_move(initial_recovery_state(durability))
        while state.phase != TransferPhase.READY:
            for worker_id in (WorkerId.A, WorkerId.B):
                result.append(observe_worker_unreachable(state, worker_id))
            state = advance_transfer(state)
    return tuple(result)


def validate_recovery_state(state: RecoveryState) -> None:
    if not isinstance(state.durability, StateDurability):
        raise RecoveryModelError("durability must be StateDurability")
    if not isinstance(state.phase, TransferPhase):
        raise RecoveryModelError("phase must be TransferPhase")
    if not isinstance(state.outcome, RecoveryOutcome):
        raise RecoveryModelError("outcome must be RecoveryOutcome")
    if state.source == state.target:
        raise RecoveryModelError("source and target must differ")
    if state.source != WorkerId.A or state.target != WorkerId.B:
        raise RecoveryModelError("bounded model uses worker-a to worker-b")
    for name, value in (
        ("authority_epoch", state.authority_epoch),
        ("metadata_commit_count", state.metadata_commit_count),
        ("terminal_response_count", state.terminal_response_count),
        ("failure_count", state.failure_count),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise RecoveryModelError("%s must be a nonnegative integer" % name)
    if state.authority_epoch <= 0:
        raise RecoveryModelError("authority_epoch must be positive")
    if state.proposed_epoch is not None and state.proposed_epoch <= state.authority_epoch:
        raise RecoveryModelError("proposed epoch must exceed committed authority")
    proposal_phases = (
        TransferPhase.INTENT,
        TransferPhase.TARGET_RESERVED,
        TransferPhase.TARGET_COPIED,
        TransferPhase.TARGET_VERIFIED,
        TransferPhase.SOURCE_FENCED,
    )
    if state.phase in proposal_phases and state.proposed_epoch is None:
        raise RecoveryModelError("active pre-commit transfer requires proposed_epoch")
    if state.phase in proposal_phases and state.transfer_epoch != state.proposed_epoch:
        raise RecoveryModelError("retained transfer epoch must match proposed_epoch")
    if state.phase in proposal_phases and state.transfer_id is None:
        raise RecoveryModelError("active transfer requires transfer_id")
    if state.transfer_id is None and state.transfer_epoch is not None:
        raise RecoveryModelError("transfer epoch requires transfer_id")
    if state.transfer_id is not None and state.transfer_epoch is None:
        raise RecoveryModelError("transfer_id requires retained transfer epoch")
    if state.transfer_id is not None and (
        not isinstance(state.transfer_id, str) or not state.transfer_id
    ):
        raise RecoveryModelError("transfer_id must be a nonempty string or absent")
    if state.blocked_on is not None:
        if not isinstance(state.blocked_on, WorkerId):
            raise RecoveryModelError("blocked_on must be WorkerId or absent")
        if state.phase not in _EXPECTED_COMMAND or state.failure_count:
            raise RecoveryModelError("recovery blocking requires an active transfer")
    if state.metadata_commit_count > 1:
        raise RecoveryModelError("one transfer may commit metadata at most once")
    if state.terminal_response_count > 1:
        raise RecoveryModelError("one operation may record at most one terminal response")
    if state.failure_count > 1:
        raise RecoveryModelError("bounded model permits one failure")
    if state.outcome == RecoveryOutcome.RECOVERY_BLOCKED:
        raise RecoveryModelError(
            "unreachability is an observation and cannot mutate recovery state"
        )

    active = []
    for worker_id in (WorkerId.A, WorkerId.B):
        worker = state.worker(worker_id)
        if worker.role == ReplicaRole.ACTIVE:
            active.append(worker_id)
    if len(active) > 1:
        raise RecoveryModelError("more than one worker holds an active grant")
    for worker_id in active:
        worker = state.worker(worker_id)
        if worker.active_grant is None:
            raise RecoveryModelError("active worker has no grant")
        if worker.active_grant.worker_id != worker_id:
            raise RecoveryModelError("active grant is bound to another worker")
        if state.owner != worker_id:
            raise RecoveryModelError("non-owner worker holds an active grant")
        if worker.active_grant.authority_epoch != state.authority_epoch:
            raise RecoveryModelError("active grant does not match authority epoch")
    for worker_id in (WorkerId.A, WorkerId.B):
        worker = state.worker(worker_id)
        if worker.role != ReplicaRole.ABSENT and worker.fence_epoch < state.authority_epoch:
            raise RecoveryModelError("live replica fence regresses committed authority")

    if state.phase == TransferPhase.READY:
        if state.owner is None or state.executable_workers() != (state.owner,):
            raise RecoveryModelError("ready state requires exactly one executable owner")
        if state.proposed_epoch is not None:
            raise RecoveryModelError("ready state cannot retain a proposed epoch")
    if state.phase in (TransferPhase.LOST, TransferPhase.CLOSED):
        if state.owner is not None or active:
            raise RecoveryModelError("lost/closed state cannot retain authority")
        if any(
            state.worker(worker_id).allocation_units
            for worker_id in (WorkerId.A, WorkerId.B)
        ):
            raise RecoveryModelError("lost/closed state retains a live allocation")
    if state.phase == TransferPhase.LOST and state.outcome != RecoveryOutcome.STATE_LOST:
        raise RecoveryModelError("lost phase requires state_lost outcome")
    if state.phase == TransferPhase.CLOSED and state.outcome != RecoveryOutcome.CLOSED:
        raise RecoveryModelError("closed phase requires closed outcome")
    if state.outcome == RecoveryOutcome.STATE_LOST:
        if state.durability != StateDurability.VOLATILE:
            raise RecoveryModelError("recoverable state cannot become lost in this model")
    if state.outcome == RecoveryOutcome.NONE and state.terminal_response_count:
        raise RecoveryModelError("unfinished operation cannot have terminal response")
    if state.outcome != RecoveryOutcome.NONE and state.terminal_response_count != 1:
        raise RecoveryModelError("terminal outcome requires exactly one response")

    if state.failure_count == 0 and state.outcome == RecoveryOutcome.NONE:
        expected_roles = {
            TransferPhase.INTENT: (ReplicaRole.ACTIVE, ReplicaRole.ABSENT),
            TransferPhase.TARGET_RESERVED: (
                ReplicaRole.ACTIVE,
                ReplicaRole.RESERVED,
            ),
            TransferPhase.TARGET_COPIED: (ReplicaRole.ACTIVE, ReplicaRole.COPIED),
            TransferPhase.TARGET_VERIFIED: (
                ReplicaRole.ACTIVE,
                ReplicaRole.STAGING,
            ),
            TransferPhase.SOURCE_FENCED: (
                ReplicaRole.RETIRED,
                ReplicaRole.STAGING,
            ),
            TransferPhase.METADATA_COMMITTED: (
                ReplicaRole.RETIRED,
                ReplicaRole.STAGING,
            ),
            TransferPhase.TARGET_ACTIVATED: (
                ReplicaRole.RETIRED,
                ReplicaRole.ACTIVE,
            ),
            TransferPhase.SOURCE_CLEANED: (
                ReplicaRole.ABSENT,
                ReplicaRole.ACTIVE,
            ),
        }
        expected = expected_roles.get(state.phase)
        if expected is not None and (
            state.worker_a.role,
            state.worker_b.role,
        ) != expected:
            raise RecoveryModelError("replica roles contradict the transfer phase")


def _finish_recovery(
    state: RecoveryState,
    owner: WorkerId,
    epoch: int,
    outcome: RecoveryOutcome,
) -> RecoveryState:
    result = _clear_all_live_replicas(state)
    selected = result.worker(owner)
    if not selected.alive:
        raise RecoveryModelError("recovery selected a crashed worker")
    selected = replace(
        selected,
        fence_epoch=epoch,
        role=ReplicaRole.ACTIVE,
        state_version=1,
        active_grant=_grant_for(
            owner,
            selected,
            epoch,
            "recovery-%d-%s" % (epoch, owner.value),
        ),
    )
    if owner == WorkerId.A:
        return replace(
            result,
            worker_a=selected,
            phase=TransferPhase.READY,
            authority_epoch=epoch,
            proposed_epoch=None,
            owner=owner,
            terminal_response_count=1,
            outcome=outcome,
        )
    return replace(
        result,
        worker_b=selected,
        phase=TransferPhase.READY,
        authority_epoch=epoch,
        proposed_epoch=None,
        owner=owner,
        terminal_response_count=1,
        outcome=outcome,
    )


def _clear_all_live_replicas(state: RecoveryState) -> RecoveryState:
    result = state
    for worker_id in (WorkerId.A, WorkerId.B):
        worker = result.worker(worker_id)
        if worker.alive:
            result = result.with_worker(worker_id, _clear_replica(worker))
    return result


def _clear_replica(worker: WorkerReplica) -> WorkerReplica:
    return replace(
        worker,
        role=ReplicaRole.ABSENT,
        state_version=0,
        active_grant=None,
    )


def _required_proposed_epoch(state: RecoveryState) -> int:
    if state.proposed_epoch is None:
        raise RecoveryModelError("transfer has no proposed epoch")
    return state.proposed_epoch


def _grant_for(
    worker_id: WorkerId,
    worker: WorkerReplica,
    authority_epoch: int,
    grant_id: str,
) -> ExecutionGrant:
    return ExecutionGrant(
        grant_id,
        worker_id,
        worker.worker_process_epoch,
        authority_epoch,
        1,
    )


def _one_live_worker(state: RecoveryState) -> WorkerId:
    live = tuple(
        worker_id
        for worker_id in (WorkerId.A, WorkerId.B)
        if state.worker(worker_id).alive
    )
    if len(live) != 1:
        raise RecoveryModelError("single-failure model expected exactly one live worker")
    return live[0]


def _require_alive(worker: WorkerReplica, name: str) -> None:
    if not worker.alive:
        raise RecoveryModelError("%s is not alive" % name)


def _require_role(worker: WorkerReplica, role: ReplicaRole) -> None:
    _require_alive(worker, "worker")
    if worker.role != role:
        raise RecoveryModelError(
            "worker role %s does not match required %s" % (worker.role.value, role.value)
        )
