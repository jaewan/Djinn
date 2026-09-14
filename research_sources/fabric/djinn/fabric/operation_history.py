"""Historical operation results separated from evolving post-move session status."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Dict, Optional, Tuple

from .recovery_model import (
    ExecutionGrant,
    RecoveryOutcome,
    RecoveryState,
    ReplicaRole,
    StateDurability,
    TransferCommand,
    TransferPhase,
    WorkerId,
    WorkerReplica,
    apply_transfer_command,
    command_envelope,
    expected_transfer_command,
)
from .transfer_adapter import (
    CommandDisposition,
    InjectedFault,
    TransferAdapterError,
    TransferReconciliationDriver,
)


OPERATION_HISTORY_SCHEMA = "djinn.operation_history.v1"


class OperationHistoryError(ValueError):
    """Operation history or current status rejected an invalid transition."""


class SessionHealth(str, Enum):
    READY = "ready"
    CHECKPOINT_RESTORED = "checkpoint_restored"
    STATE_RECOMPUTED = "state_recomputed"
    STATE_LOST = "state_lost"


@dataclass(frozen=True)
class MoveOperationIdentity:
    transfer_id: str
    source: WorkerId
    target: WorkerId
    transfer_epoch: int
    state_version: int

    def __post_init__(self) -> None:
        if not isinstance(self.transfer_id, str) or not self.transfer_id:
            raise OperationHistoryError("transfer_id must be a nonempty string")
        if self.source == self.target:
            raise OperationHistoryError("move source and target must differ")
        for name, value in (
            ("transfer_epoch", self.transfer_epoch),
            ("state_version", self.state_version),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise OperationHistoryError("%s must be a positive integer" % name)

    def as_dict(self) -> Dict[str, object]:
        return {
            "transfer_id": self.transfer_id,
            "source": self.source.value,
            "target": self.target.value,
            "transfer_epoch": self.transfer_epoch,
            "state_version": self.state_version,
        }


@dataclass(frozen=True)
class MoveOperationResult:
    identity: MoveOperationIdentity
    outcome: RecoveryOutcome
    committed_authority_epoch: int
    committed_owner: WorkerId
    terminal_record_count: int = 1

    def __post_init__(self) -> None:
        if self.outcome != RecoveryOutcome.MOVE_COMMITTED:
            raise OperationHistoryError("historical move result must be move_committed")
        if self.committed_owner != self.identity.target:
            raise OperationHistoryError("committed owner must match the move target")
        if self.committed_authority_epoch != self.identity.transfer_epoch:
            raise OperationHistoryError("committed epoch must match the transfer identity")
        for name, value in (
            ("committed_authority_epoch", self.committed_authority_epoch),
            ("terminal_record_count", self.terminal_record_count),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise OperationHistoryError("%s must be a positive integer" % name)
        if self.terminal_record_count != 1:
            raise OperationHistoryError("operation has exactly one terminal record")

    @property
    def transfer_id(self) -> str:
        return self.identity.transfer_id

    @property
    def state_version(self) -> int:
        return self.identity.state_version

    def as_dict(self) -> Dict[str, object]:
        return {
            "identity": self.identity.as_dict(),
            "outcome": self.outcome.value,
            "committed_authority_epoch": self.committed_authority_epoch,
            "committed_owner": self.committed_owner.value,
            "terminal_record_count": self.terminal_record_count,
            "authority_scope": "historical_only",
        }


@dataclass(frozen=True)
class CurrentSessionStatus:
    durability: StateDurability
    status_revision: int
    authority_epoch: int
    owner: Optional[WorkerId]
    health: SessionHealth
    issued_grant: Optional[ExecutionGrant]
    worker_a: WorkerReplica
    worker_b: WorkerReplica
    last_failed_worker: Optional[WorkerId] = None
    post_move_failure_count: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.durability, StateDurability):
            raise OperationHistoryError("durability must be StateDurability")
        if not isinstance(self.health, SessionHealth):
            raise OperationHistoryError("health must be SessionHealth")
        for name, value in (
            ("status_revision", self.status_revision),
            ("authority_epoch", self.authority_epoch),
            ("post_move_failure_count", self.post_move_failure_count),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise OperationHistoryError("%s must be a nonnegative integer" % name)
        if self.status_revision <= 0 or self.authority_epoch <= 0:
            raise OperationHistoryError("status revision and authority epoch must be positive")
        if self.post_move_failure_count > 1:
            raise OperationHistoryError("bounded status permits one post-move failure")
        if self.post_move_failure_count == 0 and self.last_failed_worker is not None:
            raise OperationHistoryError("failure-free status cannot name a failed worker")
        if self.post_move_failure_count == 1 and self.last_failed_worker is None:
            raise OperationHistoryError("post-move failure must name its worker")

        active = self.executable_workers()
        role_active = tuple(
            worker_id
            for worker_id in WorkerId
            if self.worker(worker_id).role == ReplicaRole.ACTIVE
        )
        if role_active != active:
            raise OperationHistoryError("active replica has an invalid current grant")
        if len(active) > 1:
            raise OperationHistoryError("current status exposes split authority")
        if self.health == SessionHealth.STATE_LOST:
            if self.owner is not None or self.issued_grant is not None or active:
                raise OperationHistoryError("lost status cannot retain authority")
            if any(self.worker(worker).allocation_units for worker in WorkerId):
                raise OperationHistoryError("lost status retains an allocation")
        else:
            if self.owner is None or self.issued_grant is None:
                raise OperationHistoryError("healthy status requires current authority")
            if self.issued_grant.worker_id != self.owner:
                raise OperationHistoryError("issued grant is bound to a non-owner")
            if self.worker(self.owner).active_grant != self.issued_grant:
                raise OperationHistoryError("worker grant differs from issued authority")
            if active != (self.owner,):
                raise OperationHistoryError("healthy status requires one current owner")

    def worker(self, worker_id: WorkerId) -> WorkerReplica:
        if worker_id == WorkerId.A:
            return self.worker_a
        if worker_id == WorkerId.B:
            return self.worker_b
        raise OperationHistoryError("unknown worker")

    def accepts_grant(self, worker_id: WorkerId, grant: ExecutionGrant) -> bool:
        worker = self.worker(worker_id)
        return (
            worker.alive
            and worker.role == ReplicaRole.ACTIVE
            and worker.active_grant == grant
            and self.issued_grant == grant
            and grant.worker_id == worker_id
            and grant.worker_process_epoch == worker.worker_process_epoch
            and grant.authority_epoch == self.authority_epoch
            and grant.authority_epoch == worker.fence_epoch
            and grant.state_version == worker.state_version
            and self.owner == worker_id
        )

    def executable_workers(self) -> Tuple[WorkerId, ...]:
        result = []
        for worker_id in WorkerId:
            grant = self.worker(worker_id).active_grant
            if grant is not None and self.accepts_grant(worker_id, grant):
                result.append(worker_id)
        return tuple(result)

    @property
    def allocation_units(self) -> int:
        return sum(self.worker(worker).allocation_units for worker in WorkerId)

    def as_dict(self) -> Dict[str, object]:
        return {
            "durability": self.durability.value,
            "status_revision": self.status_revision,
            "authority_epoch": self.authority_epoch,
            "owner": None if self.owner is None else self.owner.value,
            "health": self.health.value,
            "issued_grant": (
                None if self.issued_grant is None else self.issued_grant.as_dict()
            ),
            "workers": {
                worker_id.value: self.worker(worker_id).as_dict()
                for worker_id in WorkerId
            },
            "last_failed_worker": (
                None
                if self.last_failed_worker is None
                else self.last_failed_worker.value
            ),
            "post_move_failure_count": self.post_move_failure_count,
            "allocation_units": self.allocation_units,
            "executable_workers": [item.value for item in self.executable_workers()],
        }


@dataclass(frozen=True)
class OperationSessionLedger:
    operation: MoveOperationResult
    current: CurrentSessionStatus

    def __post_init__(self) -> None:
        if self.current.status_revision < self.operation.terminal_record_count:
            raise OperationHistoryError("current status predates the operation record")
        if self.current.authority_epoch < self.operation.committed_authority_epoch:
            raise OperationHistoryError("current authority predates the operation result")

    def replay_move_result(
        self, identity: MoveOperationIdentity
    ) -> MoveOperationResult:
        if identity != self.operation.identity:
            raise OperationHistoryError("transfer retry conflicts with historical result")
        return self.operation

    def read_current_status(self) -> CurrentSessionStatus:
        return self.current

    def as_dict(self) -> Dict[str, object]:
        return {
            "schema": OPERATION_HISTORY_SCHEMA,
            "operation_result": self.operation.as_dict(),
            "current_status": self.current.as_dict(),
        }


@dataclass(frozen=True)
class PostMoveCrashScenario:
    durability: StateDurability
    crashed_worker: WorkerId
    operation_result: MoveOperationResult
    status_before: CurrentSessionStatus
    status_after: CurrentSessionStatus
    committed_owner_grant_still_current: bool

    def as_dict(self) -> Dict[str, object]:
        return {
            "durability": self.durability.value,
            "crashed_worker": self.crashed_worker.value,
            "operation_result": self.operation_result.as_dict(),
            "status_before": self.status_before.as_dict(),
            "status_after": self.status_after.as_dict(),
            "committed_owner_grant_still_current": (
                self.committed_owner_grant_still_current
            ),
        }


@dataclass(frozen=True)
class TerminalAckCrashResolution:
    durability: StateDurability
    crashed_worker: WorkerId
    ledger: OperationSessionLedger

    def as_dict(self) -> Dict[str, object]:
        return {
            "durability": self.durability.value,
            "crashed_worker": self.crashed_worker.value,
            "ledger": self.ledger.as_dict(),
        }


def ledger_from_committed_move(state: RecoveryState) -> OperationSessionLedger:
    if (
        state.phase != TransferPhase.READY
        or state.outcome != RecoveryOutcome.MOVE_COMMITTED
        or state.transfer_id is None
        or state.owner is None
        or state.terminal_response_count != 1
    ):
        raise OperationHistoryError("ledger requires one committed move result")
    operation = MoveOperationResult(
        MoveOperationIdentity(
            state.transfer_id,
            state.source,
            state.target,
            state.transfer_epoch or state.authority_epoch,
            1,
        ),
        state.outcome,
        state.authority_epoch,
        state.owner,
    )
    current = CurrentSessionStatus(
        state.durability,
        1,
        state.authority_epoch,
        state.owner,
        SessionHealth.READY,
        state.worker(state.owner).active_grant,
        state.worker_a,
        state.worker_b,
    )
    return OperationSessionLedger(operation, current)


def apply_post_move_worker_crash(
    ledger: OperationSessionLedger, worker_id: WorkerId
) -> OperationSessionLedger:
    """Update current session status without rewriting the historical move result."""

    if not isinstance(worker_id, WorkerId):
        raise TypeError("worker_id must be WorkerId")
    current = ledger.current
    worker = current.worker(worker_id)
    if not worker.alive:
        return ledger
    if current.post_move_failure_count:
        raise OperationHistoryError("bounded status permits one post-move failure")

    crashed = WorkerReplica(
        False,
        worker.worker_process_epoch,
        worker.fence_epoch,
        ReplicaRole.ABSENT,
        0,
    )
    worker_a = crashed if worker_id == WorkerId.A else current.worker_a
    worker_b = crashed if worker_id == WorkerId.B else current.worker_b

    if worker_id != current.owner:
        updated = replace(
            current,
            status_revision=current.status_revision + 1,
            worker_a=worker_a,
            worker_b=worker_b,
            last_failed_worker=worker_id,
            post_move_failure_count=1,
        )
        return OperationSessionLedger(ledger.operation, updated)

    recovery_worker = WorkerId.B if worker_id == WorkerId.A else WorkerId.A
    survivor = worker_b if recovery_worker == WorkerId.B else worker_a
    if not survivor.alive:
        raise OperationHistoryError("post-move recovery has no surviving worker")
    next_epoch = current.authority_epoch + 1
    survivor = replace(
        survivor,
        fence_epoch=next_epoch,
        role=ReplicaRole.ABSENT,
        state_version=0,
        active_grant=None,
    )

    if current.durability == StateDurability.VOLATILE:
        health = SessionHealth.STATE_LOST
        owner: Optional[WorkerId] = None
        issued_grant: Optional[ExecutionGrant] = None
    else:
        health = (
            SessionHealth.CHECKPOINT_RESTORED
            if current.durability == StateDurability.CHECKPOINTED
            else SessionHealth.STATE_RECOMPUTED
        )
        owner = recovery_worker
        issued_grant = ExecutionGrant(
            "post-move-%d-%s" % (next_epoch, recovery_worker.value),
            recovery_worker,
            survivor.worker_process_epoch,
            next_epoch,
            1,
        )
        survivor = replace(
            survivor,
            role=ReplicaRole.ACTIVE,
            state_version=1,
            active_grant=issued_grant,
        )

    if recovery_worker == WorkerId.A:
        worker_a = survivor
    else:
        worker_b = survivor
    updated = CurrentSessionStatus(
        current.durability,
        current.status_revision + 1,
        next_epoch,
        owner,
        health,
        issued_grant,
        worker_a,
        worker_b,
        worker_id,
        1,
    )
    return OperationSessionLedger(ledger.operation, updated)


def resolve_terminal_ack_crash_gap(
    driver: TransferReconciliationDriver, worker_id: WorkerId
) -> OperationSessionLedger:
    """Resolve FINISH acknowledgement loss, then apply later worker loss to current status."""

    if driver.uncertain_command != TransferCommand.FINISH:
        raise OperationHistoryError("driver has no uncertain FINISH result")
    envelope = command_envelope(driver.state, TransferCommand.FINISH)
    if not driver.adapter.receipt_available(envelope):
        raise OperationHistoryError("terminal result has no replayable coordinator receipt")
    committed = apply_transfer_command(driver.state, envelope)
    for participant in WorkerId:
        if driver.adapter.workers[participant].replica != committed.worker(participant):
            raise TransferAdapterError(
                "terminal operation record disagrees with physical worker state"
            )
    ledger = ledger_from_committed_move(committed)
    return apply_post_move_worker_crash(ledger, worker_id)


def enumerate_post_move_crash_scenarios() -> Tuple[PostMoveCrashScenario, ...]:
    result = []
    for durability in StateDurability:
        driver = TransferReconciliationDriver.create(durability)
        driver.begin("history-%s" % durability.value)
        driver.run_to_completion()
        ledger = ledger_from_committed_move(driver.state)
        status_before = ledger.current
        old_grant = status_before.worker(WorkerId.B).active_grant
        if old_grant is None:
            raise OperationHistoryError("committed target has no historical grant")
        for worker_id in WorkerId:
            updated = apply_post_move_worker_crash(ledger, worker_id)
            result.append(
                PostMoveCrashScenario(
                    durability,
                    worker_id,
                    updated.replay_move_result(ledger.operation.identity),
                    status_before,
                    updated.current,
                    updated.current.accepts_grant(WorkerId.B, old_grant),
                )
            )
    return tuple(result)


def enumerate_terminal_ack_crash_resolutions(
) -> Tuple[TerminalAckCrashResolution, ...]:
    result = []
    for durability in StateDurability:
        driver = TransferReconciliationDriver.create(durability)
        driver.begin("terminal-gap-%s" % durability.value)
        while expected_transfer_command(driver.state) != TransferCommand.FINISH:
            driver.step()
        driver.adapter.inject_once(
            TransferCommand.FINISH,
            InjectedFault.DROP_ACK_AFTER_EFFECT,
        )
        lost = driver.step()
        if lost.execution.disposition != CommandDisposition.ACK_LOST:
            raise OperationHistoryError("terminal acknowledgement was not lost")
        for worker_id in WorkerId:
            result.append(
                TerminalAckCrashResolution(
                    durability,
                    worker_id,
                    resolve_terminal_ack_crash_gap(driver, worker_id),
                )
            )
    return tuple(result)
