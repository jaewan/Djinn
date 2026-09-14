"""Deterministic fault-injecting adapter for the bounded recovery model.

This is CPU-only analysis scaffolding.  It deliberately separates coordinator belief from
worker-visible effects so acknowledgement loss can be replayed and reconciled without pretending
that an unacknowledged command did not execute.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

from .recovery_model import (
    ExecutionGrant,
    RecoveryOutcome,
    RecoveryState,
    ReplicaRole,
    StateDurability,
    TransferCommand,
    TransferCommandEnvelope,
    TransferPhase,
    WorkerId,
    WorkerReplica,
    apply_transfer_command,
    begin_move,
    command_envelope,
    expected_transfer_command,
    initial_recovery_state,
    inject_worker_crash,
    observe_worker_reachable,
    observe_worker_unreachable,
    recover_worker_failure,
)


TRANSFER_ADAPTER_SCHEMA = "djinn.transfer_adapter.v1"


class TransferAdapterError(RuntimeError):
    """The deterministic adapter or driver rejected an invalid action."""


class InjectedFault(str, Enum):
    FAIL_BEFORE_EFFECT = "fail_before_effect"
    DROP_ACK_AFTER_EFFECT = "drop_ack_after_effect"
    UNREACHABLE_BEFORE_EFFECT = "unreachable_before_effect"


class CommandDisposition(str, Enum):
    APPLIED = "applied"
    REPLAYED = "replayed"
    FAILED_BEFORE_EFFECT = "failed_before_effect"
    ACK_LOST = "ack_lost"
    RECOVERY_BLOCKED = "recovery_blocked"


_COMMAND_WORKER = {
    TransferCommand.RESERVE_TARGET: WorkerId.B,
    TransferCommand.COPY_TARGET: WorkerId.B,
    TransferCommand.VERIFY_TARGET: WorkerId.B,
    TransferCommand.FENCE_SOURCE: WorkerId.A,
    TransferCommand.ACTIVATE_TARGET: WorkerId.B,
    TransferCommand.CLEAN_SOURCE: WorkerId.A,
}


@dataclass(frozen=True)
class CommandReceipt:
    envelope: TransferCommandEnvelope
    participant: str
    effect_index: int
    result_phase: TransferPhase
    result_digest: str

    def as_dict(self) -> Dict[str, object]:
        return {
            "transfer_id": self.envelope.transfer_id,
            "proposed_epoch": self.envelope.proposed_epoch,
            "source": self.envelope.source.value,
            "target": self.envelope.target.value,
            "state_version": self.envelope.state_version,
            "command": self.envelope.command.value,
            "participant": self.participant,
            "effect_index": self.effect_index,
            "result_phase": self.result_phase.value,
            "result_digest": self.result_digest,
        }


@dataclass(frozen=True)
class AdapterExecution:
    disposition: CommandDisposition
    command: TransferCommand
    participant: str
    receipt: Optional[CommandReceipt]
    effect_count: int

    @property
    def acknowledged(self) -> bool:
        return self.disposition in (
            CommandDisposition.APPLIED,
            CommandDisposition.REPLAYED,
        )

    def as_dict(self) -> Dict[str, object]:
        return {
            "disposition": self.disposition.value,
            "command": self.command.value,
            "participant": self.participant,
            "receipt": None if self.receipt is None else self.receipt.as_dict(),
            "effect_count": self.effect_count,
        }


@dataclass(frozen=True)
class TransferStep:
    phase_before: TransferPhase
    phase_after: TransferPhase
    model_advanced: bool
    execution: AdapterExecution
    cleanup_debt_units: int
    uncertain_allocation_units: int
    accounted_allocation_units: int

    def as_dict(self) -> Dict[str, object]:
        result = self.execution.as_dict()
        result.update(
            {
                "phase_before": self.phase_before.value,
                "phase_after": self.phase_after.value,
                "model_advanced": self.model_advanced,
                "cleanup_debt_units": self.cleanup_debt_units,
                "uncertain_allocation_units": self.uncertain_allocation_units,
                "accounted_allocation_units": self.accounted_allocation_units,
            }
        )
        return result


@dataclass(frozen=True)
class AdapterFaultScenario:
    command: TransferCommand
    fault: InjectedFault
    first_step: TransferStep
    retry_step: TransferStep
    final_state: RecoveryState
    final_adapter: Dict[str, object]
    final_belief_allocation_units: int
    final_physical_allocation_units: int
    final_cleanup_debt_units: int
    final_uncertain_allocation_units: int
    final_accounted_allocation_units: int
    final_physical_executable_workers: Tuple[WorkerId, ...]

    def as_dict(self) -> Dict[str, object]:
        return {
            "command": self.command.value,
            "fault": self.fault.value,
            "first_step": self.first_step.as_dict(),
            "retry_step": self.retry_step.as_dict(),
            "final_snapshot": {
                "state": self.final_state.as_dict(),
                "adapter": self.final_adapter,
                "belief_allocation_units": self.final_belief_allocation_units,
                "physical_allocation_units": self.final_physical_allocation_units,
                "cleanup_debt_units": self.final_cleanup_debt_units,
                "uncertain_allocation_units": self.final_uncertain_allocation_units,
                "accounted_allocation_units": self.final_accounted_allocation_units,
                "physical_executable_workers": [
                    worker_id.value
                    for worker_id in self.final_physical_executable_workers
                ],
            },
        }


class FaultInjectingWorker:
    """One trusted crash-stop worker with idempotent transfer command receipts."""

    def __init__(self, worker_id: WorkerId, replica: WorkerReplica):
        if not isinstance(worker_id, WorkerId):
            raise TypeError("worker_id must be WorkerId")
        if not isinstance(replica, WorkerReplica):
            raise TypeError("replica must be WorkerReplica")
        self.worker_id = worker_id
        self.replica = replica
        self.reachable = True
        self.receipts: Dict[TransferCommandEnvelope, CommandReceipt] = {}
        self.effects: Counter[TransferCommand] = Counter()

    def accepts_grant(self, grant: ExecutionGrant) -> bool:
        replica = self.replica
        return (
            self.reachable
            and replica.alive
            and replica.active_grant == grant
            and grant.worker_id == self.worker_id
            and grant.worker_process_epoch == replica.worker_process_epoch
            and grant.authority_epoch == replica.fence_epoch
            and grant.state_version == replica.state_version
        )

    def execute(
        self,
        envelope: TransferCommandEnvelope,
        expected_replica: WorkerReplica,
        expected_phase: TransferPhase,
        fault: Optional[InjectedFault],
    ) -> AdapterExecution:
        command = envelope.command
        if _COMMAND_WORKER.get(command) != self.worker_id:
            raise TransferAdapterError("command is routed to the wrong worker")
        if not self.reachable:
            return self._without_receipt(CommandDisposition.RECOVERY_BLOCKED, command)

        prior = self.receipts.get(envelope)
        if prior is not None:
            return AdapterExecution(
                CommandDisposition.REPLAYED,
                command,
                self.worker_id.value,
                prior,
                self.effects[command],
            )
        if fault == InjectedFault.FAIL_BEFORE_EFFECT:
            return self._without_receipt(CommandDisposition.FAILED_BEFORE_EFFECT, command)
        if fault == InjectedFault.UNREACHABLE_BEFORE_EFFECT:
            self.reachable = False
            return self._without_receipt(CommandDisposition.RECOVERY_BLOCKED, command)

        self._validate_expected_replica(expected_replica)
        self.replica = expected_replica
        self.effects[command] += 1
        receipt = CommandReceipt(
            envelope,
            self.worker_id.value,
            self.effects[command],
            expected_phase,
            _digest(expected_replica.as_dict()),
        )
        self.receipts[envelope] = receipt
        disposition = (
            CommandDisposition.ACK_LOST
            if fault == InjectedFault.DROP_ACK_AFTER_EFFECT
            else CommandDisposition.APPLIED
        )
        return AdapterExecution(
            disposition,
            command,
            self.worker_id.value,
            None if disposition == CommandDisposition.ACK_LOST else receipt,
            self.effects[command],
        )

    def mark_reachable(self) -> None:
        self.reachable = True

    def as_dict(self) -> Dict[str, object]:
        return {
            "worker_id": self.worker_id.value,
            "reachable": self.reachable,
            "replica": self.replica.as_dict(),
            "effect_counts": {
                command.value: self.effects[command]
                for command in sorted(self.effects, key=lambda item: item.value)
            },
            "receipts": [
                receipt.as_dict()
                for _, receipt in sorted(
                    self.receipts.items(), key=lambda item: item[0].command.value
                )
            ],
        }

    def _without_receipt(
        self, disposition: CommandDisposition, command: TransferCommand
    ) -> AdapterExecution:
        return AdapterExecution(
            disposition,
            command,
            self.worker_id.value,
            None,
            self.effects[command],
        )

    def _validate_expected_replica(self, replica: WorkerReplica) -> None:
        if not isinstance(replica, WorkerReplica):
            raise TransferAdapterError("expected replica must be WorkerReplica")
        if replica.worker_process_epoch != self.replica.worker_process_epoch:
            raise TransferAdapterError("command cannot change worker process epoch")
        grant = replica.active_grant
        if grant is not None and grant.worker_id != self.worker_id:
            raise TransferAdapterError("adapter rejects a grant bound to another worker")


class FaultInjectingTransferAdapter:
    """Two-worker command boundary with one-shot deterministic fault injection."""

    def __init__(self, initial_state: RecoveryState):
        if initial_state.phase != TransferPhase.READY:
            raise TransferAdapterError("adapter requires an initial ready state")
        self.workers = {
            worker_id: FaultInjectingWorker(worker_id, initial_state.worker(worker_id))
            for worker_id in WorkerId
        }
        self._faults: Dict[TransferCommand, List[InjectedFault]] = {}
        self._coordinator_receipts: Dict[
            TransferCommandEnvelope, CommandReceipt
        ] = {}
        self._coordinator_effects: Counter[TransferCommand] = Counter()
        self._recovery_effects: Counter[WorkerId] = Counter()

    def inject_once(self, command: TransferCommand, fault: InjectedFault) -> None:
        if not isinstance(command, TransferCommand):
            raise TypeError("command must be TransferCommand")
        if not isinstance(fault, InjectedFault):
            raise TypeError("fault must be InjectedFault")
        if (
            fault == InjectedFault.UNREACHABLE_BEFORE_EFFECT
            and command not in _COMMAND_WORKER
        ):
            raise TransferAdapterError("coordinator-local commands cannot be unreachable")
        self._faults.setdefault(command, []).append(fault)

    def execute(
        self,
        envelope: TransferCommandEnvelope,
        expected_state: RecoveryState,
    ) -> AdapterExecution:
        if not isinstance(envelope, TransferCommandEnvelope):
            raise TypeError("envelope must be TransferCommandEnvelope")
        if not isinstance(expected_state, RecoveryState):
            raise TypeError("expected_state must be RecoveryState")
        if (
            envelope.transfer_id != expected_state.transfer_id
            or envelope.proposed_epoch != expected_state.transfer_epoch
            or envelope.source != expected_state.source
            or envelope.target != expected_state.target
            or envelope.state_version != 1
        ):
            raise TransferAdapterError(
                "command envelope conflicts with expected transfer state"
            )
        fault = self._take_fault(envelope.command)
        worker_id = _COMMAND_WORKER.get(envelope.command)
        if worker_id is not None:
            return self.workers[worker_id].execute(
                envelope,
                expected_state.worker(worker_id),
                expected_state.phase,
                fault,
            )
        return self._execute_coordinator(envelope, expected_state, fault)

    def mark_reachable(self, worker_id: WorkerId) -> None:
        self.workers[worker_id].mark_reachable()

    def crash_worker(self, worker_id: WorkerId) -> None:
        worker = self.workers[worker_id]
        replica = worker.replica
        if not replica.alive:
            raise TransferAdapterError("worker is already crashed")
        worker.replica = WorkerReplica(
            False,
            replica.worker_process_epoch,
            replica.fence_epoch,
            ReplicaRole.ABSENT,
            0,
        )
        worker.reachable = False
        worker.receipts.clear()

    def install_recovered_state(self, state: RecoveryState) -> None:
        """Apply the pure model's deterministic post-crash reconciliation result."""

        if state.failure_count != 1 or state.outcome == RecoveryOutcome.NONE:
            raise TransferAdapterError("recovered state requires one terminal crash outcome")
        for worker_id in WorkerId:
            expected = state.worker(worker_id)
            worker = self.workers[worker_id]
            if not expected.alive and worker.replica.alive:
                raise TransferAdapterError("recovery cannot crash an unconfirmed worker")
            if expected.alive and worker.replica != expected:
                self._recovery_effects[worker_id] += 1
            worker.replica = expected
            worker.reachable = expected.alive

    def participant_for(self, command: TransferCommand) -> Optional[WorkerId]:
        return _COMMAND_WORKER.get(command)

    def receipt_available(self, envelope: TransferCommandEnvelope) -> bool:
        worker_id = self.participant_for(envelope.command)
        if worker_id is None:
            return envelope in self._coordinator_receipts
        return envelope in self.workers[worker_id].receipts

    def physical_executable_workers(self) -> Tuple[WorkerId, ...]:
        result = []
        for worker_id in WorkerId:
            worker = self.workers[worker_id]
            grant = worker.replica.active_grant
            if grant is not None and worker.accepts_grant(grant):
                result.append(worker_id)
        return tuple(result)

    def as_dict(self) -> Dict[str, object]:
        return {
            "schema": TRANSFER_ADAPTER_SCHEMA,
            "workers": {
                worker_id.value: self.workers[worker_id].as_dict()
                for worker_id in WorkerId
            },
            "coordinator_effect_counts": {
                command.value: self._coordinator_effects[command]
                for command in sorted(
                    self._coordinator_effects, key=lambda item: item.value
                )
            },
            "coordinator_receipts": [
                receipt.as_dict()
                for _, receipt in sorted(
                    self._coordinator_receipts.items(),
                    key=lambda item: item[0].command.value,
                )
            ],
            "recovery_effect_counts": {
                worker_id.value: self._recovery_effects[worker_id]
                for worker_id in WorkerId
                if self._recovery_effects[worker_id]
            },
        }

    def _execute_coordinator(
        self,
        envelope: TransferCommandEnvelope,
        expected_state: RecoveryState,
        fault: Optional[InjectedFault],
    ) -> AdapterExecution:
        command = envelope.command
        prior = self._coordinator_receipts.get(envelope)
        if prior is not None:
            return AdapterExecution(
                CommandDisposition.REPLAYED,
                command,
                "coordinator",
                prior,
                self._coordinator_effects[command],
            )
        if fault == InjectedFault.FAIL_BEFORE_EFFECT:
            return AdapterExecution(
                CommandDisposition.FAILED_BEFORE_EFFECT,
                command,
                "coordinator",
                None,
                self._coordinator_effects[command],
            )
        if fault == InjectedFault.UNREACHABLE_BEFORE_EFFECT:
            raise TransferAdapterError("coordinator-local command cannot be unreachable")
        self._coordinator_effects[command] += 1
        receipt = CommandReceipt(
            envelope,
            "coordinator",
            self._coordinator_effects[command],
            expected_state.phase,
            _digest(expected_state.as_dict()),
        )
        self._coordinator_receipts[envelope] = receipt
        if fault == InjectedFault.DROP_ACK_AFTER_EFFECT:
            return AdapterExecution(
                CommandDisposition.ACK_LOST,
                command,
                "coordinator",
                None,
                self._coordinator_effects[command],
            )
        return AdapterExecution(
            CommandDisposition.APPLIED,
            command,
            "coordinator",
            receipt,
            self._coordinator_effects[command],
        )

    def _take_fault(self, command: TransferCommand) -> Optional[InjectedFault]:
        planned = self._faults.get(command)
        if not planned:
            return None
        fault = planned.pop(0)
        if not planned:
            self._faults.pop(command)
        return fault


class TransferReconciliationDriver:
    """Advance coordinator belief only after an adapter receipt is observed."""

    def __init__(self, state: RecoveryState, adapter: FaultInjectingTransferAdapter):
        if not isinstance(state, RecoveryState):
            raise TypeError("state must be RecoveryState")
        if not isinstance(adapter, FaultInjectingTransferAdapter):
            raise TypeError("adapter must be FaultInjectingTransferAdapter")
        self.state = state
        self.adapter = adapter
        self.uncertain_command: Optional[TransferCommand] = None
        self.confirmed_crash_count = 0

    @classmethod
    def create(cls, durability: StateDurability) -> "TransferReconciliationDriver":
        initial = initial_recovery_state(durability)
        return cls(initial, FaultInjectingTransferAdapter(initial))

    def begin(self, transfer_id: str = "transfer-1") -> None:
        self.state = begin_move(self.state, transfer_id)

    def step(self, command: Optional[TransferCommand] = None) -> TransferStep:
        selected = command or expected_transfer_command(self.state)
        if selected is None:
            raise TransferAdapterError("transfer has no admissible next command")
        before = self.state
        envelope = command_envelope(before, selected)
        prospective = apply_transfer_command(before, envelope)
        execution = self.adapter.execute(envelope, prospective)
        if execution.disposition == CommandDisposition.RECOVERY_BLOCKED:
            worker_id = self.adapter.participant_for(selected)
            if worker_id is None:
                raise TransferAdapterError("local command cannot block on worker reachability")
            self.state = observe_worker_unreachable(before, worker_id).blocked_state
        elif execution.acknowledged:
            self.state = prospective
            if self.uncertain_command == selected:
                self.uncertain_command = None
        elif execution.disposition == CommandDisposition.ACK_LOST:
            self.uncertain_command = selected
        return TransferStep(
            before.phase,
            self.state.phase,
            execution.acknowledged and prospective != before,
            execution,
            self.cleanup_debt_units,
            self.uncertain_allocation_units,
            self.accounted_allocation_units,
        )

    def resolve_reachable(self, worker_id: WorkerId) -> None:
        self.adapter.mark_reachable(worker_id)
        self.state = observe_worker_reachable(self.state, worker_id)

    def confirm_crash(self, worker_id: WorkerId) -> RecoveryOutcome:
        """Reconcile one confirmed crash, first consuming any surviving uncertain receipt."""

        if not isinstance(worker_id, WorkerId):
            raise TypeError("worker_id must be WorkerId")
        if self.confirmed_crash_count:
            raise TransferAdapterError("bounded driver permits one confirmed crash")
        reconciled = self.state
        uncertain = self.uncertain_command
        if uncertain is not None:
            participant = self.adapter.participant_for(uncertain)
            if participant is None or participant != worker_id:
                envelope = command_envelope(reconciled, uncertain)
                if not self.adapter.receipt_available(envelope):
                    raise TransferAdapterError(
                        "surviving uncertain effect has no replayable receipt"
                    )
                reconciled = apply_transfer_command(reconciled, envelope)
        failed = inject_worker_crash(reconciled, worker_id)
        final = recover_worker_failure(failed)

        self.adapter.crash_worker(worker_id)
        self.adapter.install_recovered_state(final)
        self.state = final
        self.uncertain_command = None
        self.confirmed_crash_count = 1
        self.assert_safe()
        return final.outcome

    def run_to_completion(self) -> Tuple[TransferStep, ...]:
        result = []
        while not (
            self.state.phase == TransferPhase.READY
            and self.state.transfer_id is not None
        ):
            step = self.step()
            result.append(step)
            if not step.execution.acknowledged:
                raise TransferAdapterError(
                    "run_to_completion encountered unresolved %s"
                    % step.execution.disposition.value
                )
        return tuple(result)

    @property
    def cleanup_debt_units(self) -> int:
        cleanup_uncertain = (
            self.state.phase == TransferPhase.TARGET_ACTIVATED
            and (
                self.uncertain_command == TransferCommand.CLEAN_SOURCE
                or self.state.blocked_on == self.state.source
            )
        )
        return 1 if cleanup_uncertain else 0

    @property
    def uncertain_allocation_units(self) -> int:
        """Conservative capacity held by an unacknowledged allocating command."""

        return (
            1
            if self.uncertain_command == TransferCommand.RESERVE_TARGET
            else 0
        )

    @property
    def accounted_allocation_units(self) -> int:
        return self.belief_allocation_units() + self.uncertain_allocation_units

    def physical_executable_workers(self) -> Tuple[WorkerId, ...]:
        return self.adapter.physical_executable_workers()

    def physical_allocation_units(self) -> int:
        return sum(
            self.adapter.workers[worker_id].replica.allocation_units
            for worker_id in WorkerId
        )

    def belief_allocation_units(self) -> int:
        return sum(self.state.worker(worker_id).allocation_units for worker_id in WorkerId)

    def assert_safe(self) -> None:
        if len(self.physical_executable_workers()) > 1:
            raise TransferAdapterError("physical workers expose split execution authority")
        if len(self.state.executable_workers()) > 1:
            raise TransferAdapterError("coordinator belief exposes split execution authority")
        if self.physical_allocation_units() > self.accounted_allocation_units:
            raise TransferAdapterError(
                "physical allocation exceeds conservative coordinator accounting"
            )
        expected_physical = self.state
        if self.uncertain_command is not None:
            envelope = command_envelope(self.state, self.uncertain_command)
            expected_physical = apply_transfer_command(self.state, envelope)
        for worker_id in WorkerId:
            if (
                self.adapter.workers[worker_id].replica
                != expected_physical.worker(worker_id)
            ):
                raise TransferAdapterError(
                    "physical state is neither acknowledged nor the one uncertain effect"
                )

    def as_dict(self) -> Dict[str, object]:
        return {
            "state": self.state.as_dict(),
            "adapter": self.adapter.as_dict(),
            "uncertain_command": (
                None if self.uncertain_command is None else self.uncertain_command.value
            ),
            "confirmed_crash_count": self.confirmed_crash_count,
            "belief_allocation_units": self.belief_allocation_units(),
            "physical_allocation_units": self.physical_allocation_units(),
            "cleanup_debt_units": self.cleanup_debt_units,
            "uncertain_allocation_units": self.uncertain_allocation_units,
            "accounted_allocation_units": self.accounted_allocation_units,
            "physical_executable_workers": [
                worker_id.value for worker_id in self.physical_executable_workers()
            ],
        }


def _digest(value: Dict[str, object]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def enumerate_adapter_fault_scenarios() -> Tuple[AdapterFaultScenario, ...]:
    """Run every one-shot command/ack fault in the bounded adapter slice."""

    commands = (
        TransferCommand.RESERVE_TARGET,
        TransferCommand.COPY_TARGET,
        TransferCommand.VERIFY_TARGET,
        TransferCommand.FENCE_SOURCE,
        TransferCommand.COMMIT_METADATA,
        TransferCommand.ACTIVATE_TARGET,
        TransferCommand.CLEAN_SOURCE,
    )
    result = []
    for fault in (
        InjectedFault.FAIL_BEFORE_EFFECT,
        InjectedFault.DROP_ACK_AFTER_EFFECT,
        InjectedFault.UNREACHABLE_BEFORE_EFFECT,
    ):
        for command in commands:
            if (
                fault == InjectedFault.UNREACHABLE_BEFORE_EFFECT
                and command not in _COMMAND_WORKER
            ):
                continue
            driver = TransferReconciliationDriver.create(StateDurability.VOLATILE)
            driver.begin()
            while expected_transfer_command(driver.state) != command:
                driver.step()
            driver.adapter.inject_once(command, fault)
            first = driver.step()
            if fault == InjectedFault.UNREACHABLE_BEFORE_EFFECT:
                worker_id = driver.adapter.participant_for(command)
                if worker_id is None:
                    raise TransferAdapterError("unreachable scenario has no worker")
                driver.resolve_reachable(worker_id)
            retry = driver.step()
            driver.run_to_completion()
            driver.assert_safe()
            result.append(
                AdapterFaultScenario(
                    command,
                    fault,
                    first,
                    retry,
                    driver.state,
                    driver.adapter.as_dict(),
                    driver.belief_allocation_units(),
                    driver.physical_allocation_units(),
                    driver.cleanup_debt_units,
                    driver.uncertain_allocation_units,
                    driver.accounted_allocation_units,
                    driver.physical_executable_workers(),
                )
            )
    return tuple(result)
