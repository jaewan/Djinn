"""Operational fault boundary for the bounded execution-failure model.

The adapter separates coordinator belief from physical acceptance, staging, commit, and response
effects.  It is deterministic CPU analysis scaffolding, not a runtime or durable store adapter.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, replace
from enum import Enum
from typing import Dict, List, Optional, Tuple

from .execution_failure import (
    ExecutionAttemptState,
    ExecutionBoundary,
    ExecutionEffectClass,
    ExecutionFailureResolution,
    ExecutionIdentity,
    execution_state_at_boundary,
    resolve_owner_loss,
)
from .recovery_model import StateDurability


EXECUTION_ADAPTER_SCHEMA = "djinn.execution_adapter.v1"


class ExecutionAdapterError(RuntimeError):
    """The execution adapter or reconciliation driver rejected an action."""


class ExecutionCommand(str, Enum):
    ACCEPT = "accept"
    STAGE_RESULT = "stage_result"
    COMMIT = "commit"
    FINISH = "finish"


class ExecutionInjectedFault(str, Enum):
    FAIL_BEFORE_EFFECT = "fail_before_effect"
    DROP_ACK_AFTER_EFFECT = "drop_ack_after_effect"


class ExecutionCommandDisposition(str, Enum):
    APPLIED = "applied"
    REPLAYED = "replayed"
    FAILED_BEFORE_EFFECT = "failed_before_effect"
    ACK_LOST = "ack_lost"


_COMMAND_PARTICIPANT = {
    ExecutionCommand.ACCEPT: "worker-b",
    ExecutionCommand.STAGE_RESULT: "worker-b",
    ExecutionCommand.COMMIT: "coordinator-store",
    ExecutionCommand.FINISH: "coordinator-response",
}

_ACKNOWLEDGED_BOUNDARY = {
    ExecutionCommand.ACCEPT: ExecutionBoundary.ACCEPT_RECORDED,
    ExecutionCommand.STAGE_RESULT: ExecutionBoundary.RESULT_STAGED,
    ExecutionCommand.COMMIT: ExecutionBoundary.COMMIT_RESPONSE_LOST,
    ExecutionCommand.FINISH: ExecutionBoundary.FINISHED,
}

_LOST_ACK_BOUNDARY = {
    ExecutionCommand.ACCEPT: ExecutionBoundary.ACCEPT_ACK_LOST,
    ExecutionCommand.STAGE_RESULT: ExecutionBoundary.RESULT_ACK_LOST,
    ExecutionCommand.COMMIT: ExecutionBoundary.COMMIT_RESPONSE_LOST,
    ExecutionCommand.FINISH: ExecutionBoundary.COMMIT_RESPONSE_LOST,
}

_BELIEF_NEXT_COMMAND = {
    ExecutionBoundary.INTENT: ExecutionCommand.ACCEPT,
    ExecutionBoundary.ACCEPT_RECORDED: ExecutionCommand.STAGE_RESULT,
    ExecutionBoundary.RESULT_STAGED: ExecutionCommand.COMMIT,
    ExecutionBoundary.COMMIT_RESPONSE_LOST: ExecutionCommand.FINISH,
}

_PHYSICAL_NEW_COMMAND = {
    ExecutionBoundary.INTENT: ExecutionCommand.ACCEPT,
    ExecutionBoundary.ACCEPT_RECORDED: ExecutionCommand.STAGE_RESULT,
    ExecutionBoundary.RESULT_STAGED: ExecutionCommand.COMMIT,
    ExecutionBoundary.COMMIT_RESPONSE_LOST: ExecutionCommand.FINISH,
}


@dataclass(frozen=True)
class ExecutionCommandEnvelope:
    identity: ExecutionIdentity
    command: ExecutionCommand

    def __post_init__(self) -> None:
        if not isinstance(self.identity, ExecutionIdentity):
            raise ExecutionAdapterError("identity must be ExecutionIdentity")
        if not isinstance(self.command, ExecutionCommand):
            raise ExecutionAdapterError("command must be ExecutionCommand")

    def as_dict(self) -> Dict[str, object]:
        return {
            "identity": self.identity.as_dict(),
            "command": self.command.value,
        }


@dataclass(frozen=True)
class ExecutionCommandReceipt:
    envelope: ExecutionCommandEnvelope
    participant: str
    effect_index: int
    acknowledged_boundary: ExecutionBoundary
    result_digest: str

    def __post_init__(self) -> None:
        if self.participant != _COMMAND_PARTICIPANT[self.envelope.command]:
            raise ExecutionAdapterError("receipt names the wrong participant")
        if self.effect_index != 1:
            raise ExecutionAdapterError("bounded command receipt must name effect one")
        if self.acknowledged_boundary != _ACKNOWLEDGED_BOUNDARY[
            self.envelope.command
        ]:
            raise ExecutionAdapterError("receipt names the wrong acknowledged boundary")
        if (
            not isinstance(self.result_digest, str)
            or len(self.result_digest) != 64
            or any(item not in "0123456789abcdef" for item in self.result_digest)
        ):
            raise ExecutionAdapterError("receipt result digest must be sha256 hex")

    def as_dict(self) -> Dict[str, object]:
        return {
            "envelope": self.envelope.as_dict(),
            "participant": self.participant,
            "effect_index": self.effect_index,
            "acknowledged_boundary": self.acknowledged_boundary.value,
            "result_digest": self.result_digest,
        }


@dataclass(frozen=True)
class ExecutionAdapterExecution:
    disposition: ExecutionCommandDisposition
    command: ExecutionCommand
    participant: str
    receipt: Optional[ExecutionCommandReceipt]
    effect_count: int

    @property
    def acknowledged(self) -> bool:
        return self.disposition in (
            ExecutionCommandDisposition.APPLIED,
            ExecutionCommandDisposition.REPLAYED,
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
class ExecutionAdapterStep:
    belief_before: ExecutionBoundary
    belief_after: ExecutionBoundary
    physical_before: ExecutionBoundary
    physical_after: ExecutionBoundary
    belief_advanced: bool
    execution: ExecutionAdapterExecution
    uncertain_command: Optional[ExecutionCommand]

    def as_dict(self) -> Dict[str, object]:
        result = self.execution.as_dict()
        result.update(
            {
                "belief_before": self.belief_before.value,
                "belief_after": self.belief_after.value,
                "physical_before": self.physical_before.value,
                "physical_after": self.physical_after.value,
                "belief_advanced": self.belief_advanced,
                "uncertain_command": (
                    None
                    if self.uncertain_command is None
                    else self.uncertain_command.value
                ),
            }
        )
        return result


@dataclass(frozen=True)
class ExecutionAdapterFaultScenario:
    command: ExecutionCommand
    fault: ExecutionInjectedFault
    first_step: ExecutionAdapterStep
    retry_step: ExecutionAdapterStep
    final_boundary: ExecutionBoundary
    final_effect_counts: Dict[str, int]

    def as_dict(self) -> Dict[str, object]:
        return {
            "command": self.command.value,
            "fault": self.fault.value,
            "first_step": self.first_step.as_dict(),
            "retry_step": self.retry_step.as_dict(),
            "final_boundary": self.final_boundary.value,
            "final_effect_counts": self.final_effect_counts,
        }


@dataclass(frozen=True)
class OperationalExecutionCrashScenario:
    durability: StateDurability
    effect_class: ExecutionEffectClass
    crash_boundary: ExecutionBoundary
    trace: Tuple[str, ...]
    resolution: ExecutionFailureResolution
    driver_snapshot: Dict[str, object]

    def as_dict(self) -> Dict[str, object]:
        return {
            "durability": self.durability.value,
            "effect_class": self.effect_class.value,
            "crash_boundary": self.crash_boundary.value,
            "trace": list(self.trace),
            "resolution": self.resolution.as_dict(),
            "driver_snapshot": self.driver_snapshot,
        }


class FaultInjectingExecutionAdapter:
    """Idempotent physical effects and receipts for one execution identity."""

    def __init__(self, initial_state: ExecutionAttemptState):
        if not isinstance(initial_state, ExecutionAttemptState):
            raise TypeError("initial_state must be ExecutionAttemptState")
        if initial_state.boundary != ExecutionBoundary.INTENT:
            raise ExecutionAdapterError("adapter requires an intent state")
        self.identity = initial_state.identity
        self.durability = initial_state.durability
        self.physical_state = initial_state
        self.receipts: Dict[
            ExecutionCommandEnvelope, ExecutionCommandReceipt
        ] = {}
        self._acknowledged_receipts: Dict[ExecutionCommandEnvelope, bool] = {}
        self.effects: Counter[ExecutionCommand] = Counter()
        self._faults: Dict[ExecutionCommand, List[ExecutionInjectedFault]] = {}

    def inject_once(
        self, command: ExecutionCommand, fault: ExecutionInjectedFault
    ) -> None:
        if not isinstance(command, ExecutionCommand):
            raise TypeError("command must be ExecutionCommand")
        if not isinstance(fault, ExecutionInjectedFault):
            raise TypeError("fault must be ExecutionInjectedFault")
        self._faults.setdefault(command, []).append(fault)

    def receipt_available(self, envelope: ExecutionCommandEnvelope) -> bool:
        return envelope in self.receipts

    def execute(
        self, envelope: ExecutionCommandEnvelope
    ) -> ExecutionAdapterExecution:
        if not isinstance(envelope, ExecutionCommandEnvelope):
            raise TypeError("envelope must be ExecutionCommandEnvelope")
        if envelope.identity != self.identity:
            raise ExecutionAdapterError("command envelope conflicts with execution identity")
        command = envelope.command
        participant = _COMMAND_PARTICIPANT[command]
        prior = self.receipts.get(envelope)
        if prior is not None:
            if not self._acknowledged_receipts[envelope]:
                self.physical_state = self._state_at(prior.acknowledged_boundary)
                self._acknowledged_receipts[envelope] = True
            return ExecutionAdapterExecution(
                ExecutionCommandDisposition.REPLAYED,
                command,
                participant,
                prior,
                self.effects[command],
            )

        expected = _PHYSICAL_NEW_COMMAND.get(self.physical_state.boundary)
        if expected != command:
            raise ExecutionAdapterError("command is premature or conflicts with physical state")
        fault = self._take_fault(command)
        if fault == ExecutionInjectedFault.FAIL_BEFORE_EFFECT:
            return ExecutionAdapterExecution(
                ExecutionCommandDisposition.FAILED_BEFORE_EFFECT,
                command,
                participant,
                None,
                self.effects[command],
            )

        self.effects[command] += 1
        if self.effects[command] != 1:
            raise ExecutionAdapterError("command effect executed more than once")
        acknowledged_state = self._state_at(_ACKNOWLEDGED_BOUNDARY[command])
        receipt = ExecutionCommandReceipt(
            envelope,
            participant,
            self.effects[command],
            acknowledged_state.boundary,
            _digest(acknowledged_state.as_dict()),
        )
        self.receipts[envelope] = receipt
        if fault == ExecutionInjectedFault.DROP_ACK_AFTER_EFFECT:
            self._acknowledged_receipts[envelope] = False
            lost_boundary = _LOST_ACK_BOUNDARY[command]
            self.physical_state = (
                acknowledged_state
                if lost_boundary == acknowledged_state.boundary
                else self._state_at(lost_boundary)
            )
            return ExecutionAdapterExecution(
                ExecutionCommandDisposition.ACK_LOST,
                command,
                participant,
                None,
                self.effects[command],
            )
        self._acknowledged_receipts[envelope] = True
        self.physical_state = acknowledged_state
        return ExecutionAdapterExecution(
            ExecutionCommandDisposition.APPLIED,
            command,
            participant,
            receipt,
            self.effects[command],
        )

    def as_dict(self) -> Dict[str, object]:
        return {
            "schema": EXECUTION_ADAPTER_SCHEMA,
            "identity": self.identity.as_dict(),
            "durability": self.durability.value,
            "physical_state": self.physical_state.as_dict(),
            "effect_counts": {
                command.value: self.effects[command]
                for command in ExecutionCommand
                if self.effects[command]
            },
            "receipts": [
                dict(
                    receipt.as_dict(),
                    acknowledgement_observed=self._acknowledged_receipts[envelope],
                )
                for envelope, receipt in sorted(
                    self.receipts.items(), key=lambda item: item[0].command.value
                )
            ],
            "pending_fault_counts": {
                command.value: len(faults)
                for command, faults in sorted(
                    self._faults.items(), key=lambda item: item[0].value
                )
            },
        }

    def _state_at(self, boundary: ExecutionBoundary) -> ExecutionAttemptState:
        state = execution_state_at_boundary(
            self.durability,
            self.identity.effect_class,
            boundary,
            self.identity.execution_id,
        )
        prior_record = self.physical_state.committed_record
        if prior_record is not None and state.committed_record is not None:
            state = replace(state, committed_record=prior_record)
        return state

    def _take_fault(
        self, command: ExecutionCommand
    ) -> Optional[ExecutionInjectedFault]:
        planned = self._faults.get(command)
        if not planned:
            return None
        fault = planned.pop(0)
        if not planned:
            self._faults.pop(command)
        return fault


class ExecutionReconciliationDriver:
    """Advance belief only after a receipt; crash resolution uses physical truth."""

    def __init__(
        self,
        adapter: FaultInjectingExecutionAdapter,
        belief_boundary: ExecutionBoundary = ExecutionBoundary.INTENT,
    ):
        if not isinstance(adapter, FaultInjectingExecutionAdapter):
            raise TypeError("adapter must be FaultInjectingExecutionAdapter")
        if belief_boundary != ExecutionBoundary.INTENT:
            raise ExecutionAdapterError("driver must begin at intent")
        self.adapter = adapter
        self.belief_boundary: ExecutionBoundary = belief_boundary
        self.uncertain_command: Optional[ExecutionCommand] = None
        self.resolution: Optional[ExecutionFailureResolution] = None

    @classmethod
    def create(
        cls,
        durability: StateDurability,
        effect_class: ExecutionEffectClass,
        execution_id: str = "execution-adapter-1",
    ) -> "ExecutionReconciliationDriver":
        initial = execution_state_at_boundary(
            durability, effect_class, ExecutionBoundary.INTENT, execution_id
        )
        return cls(FaultInjectingExecutionAdapter(initial))

    @property
    def expected_command(self) -> Optional[ExecutionCommand]:
        if self.resolution is not None:
            return None
        return _BELIEF_NEXT_COMMAND.get(self.belief_boundary)

    @property
    def identity(self) -> ExecutionIdentity:
        return self.adapter.identity

    def step(
        self, command: Optional[ExecutionCommand] = None
    ) -> ExecutionAdapterStep:
        if self.resolution is not None:
            raise ExecutionAdapterError("resolved execution accepts no more commands")
        selected = command or self.uncertain_command or self.expected_command
        if selected is None:
            raise ExecutionAdapterError("execution has no admissible next command")
        if not isinstance(selected, ExecutionCommand):
            raise TypeError("command must be ExecutionCommand")
        before_belief = self.belief_boundary
        before_physical = self.adapter.physical_state.boundary
        envelope = ExecutionCommandEnvelope(self.identity, selected)
        execution = self.adapter.execute(envelope)

        if execution.disposition == ExecutionCommandDisposition.ACK_LOST:
            if selected != self.expected_command:
                raise ExecutionAdapterError("only the current command may become uncertain")
            self.uncertain_command = selected
        elif execution.acknowledged:
            if execution.receipt is None:
                raise ExecutionAdapterError("acknowledged execution lacks a receipt")
            advances_current = selected == self.expected_command
            reconciles_uncertain = selected == self.uncertain_command
            if advances_current or reconciles_uncertain:
                self.belief_boundary = execution.receipt.acknowledged_boundary
                if reconciles_uncertain:
                    self.uncertain_command = None
        self.assert_safe()
        return ExecutionAdapterStep(
            before_belief,
            self.belief_boundary,
            before_physical,
            self.adapter.physical_state.boundary,
            self.belief_boundary != before_belief,
            execution,
            self.uncertain_command,
        )

    def run_to_completion(self) -> None:
        while self.belief_boundary != ExecutionBoundary.FINISHED:
            self.step()

    def confirm_owner_crash(self) -> ExecutionFailureResolution:
        if self.resolution is not None:
            return self.resolution
        self.resolution = resolve_owner_loss(self.adapter.physical_state)
        self.assert_safe()
        return self.resolution

    def effect_count(self, command: ExecutionCommand) -> int:
        return self.adapter.effects[command]

    def assert_safe(self) -> None:
        physical = self.adapter.physical_state
        if physical.identity != self.identity:
            raise ExecutionAdapterError("adapter changed execution identity")
        if any(self.adapter.effects[command] > 1 for command in ExecutionCommand):
            raise ExecutionAdapterError("execution adapter duplicated a physical effect")
        expected_counts = {
            ExecutionCommand.ACCEPT: physical.worker_accept_count,
            ExecutionCommand.STAGE_RESULT: physical.result_stage_count,
            ExecutionCommand.COMMIT: physical.state_commit_count,
        }
        for command, expected in expected_counts.items():
            if self.adapter.effects[command] != expected:
                raise ExecutionAdapterError("physical boundary disagrees with effect counters")
        finish_effects = self.adapter.effects[ExecutionCommand.FINISH]
        if physical.boundary == ExecutionBoundary.FINISHED:
            if finish_effects != 1:
                raise ExecutionAdapterError("finished boundary lacks its response effect")
        elif physical.boundary == ExecutionBoundary.COMMIT_RESPONSE_LOST:
            if finish_effects not in (0, 1):
                raise ExecutionAdapterError("response-loss boundary has invalid finish count")
        elif finish_effects != 0:
            raise ExecutionAdapterError("finish effect occurred before commit")
        if set(self.adapter.receipts) != set(self.adapter._acknowledged_receipts):
            raise ExecutionAdapterError("receipt acknowledgement inventory is inconsistent")
        for command in ExecutionCommand:
            envelope = ExecutionCommandEnvelope(self.identity, command)
            if (envelope in self.adapter.receipts) != bool(
                self.adapter.effects[command]
            ):
                raise ExecutionAdapterError("effect and receipt inventory disagree")
        if physical.state_commit_count != physical.output_publish_count:
            raise ExecutionAdapterError("state/output commit became non-atomic")

        if self.uncertain_command is None:
            if self.belief_boundary != physical.boundary:
                raise ExecutionAdapterError("settled belief differs from physical boundary")
        else:
            expected_pair = {
                ExecutionCommand.ACCEPT: (
                    ExecutionBoundary.INTENT,
                    ExecutionBoundary.ACCEPT_ACK_LOST,
                ),
                ExecutionCommand.STAGE_RESULT: (
                    ExecutionBoundary.ACCEPT_RECORDED,
                    ExecutionBoundary.RESULT_ACK_LOST,
                ),
                ExecutionCommand.COMMIT: (
                    ExecutionBoundary.RESULT_STAGED,
                    ExecutionBoundary.COMMIT_RESPONSE_LOST,
                ),
                ExecutionCommand.FINISH: (
                    ExecutionBoundary.COMMIT_RESPONSE_LOST,
                    ExecutionBoundary.COMMIT_RESPONSE_LOST,
                ),
            }[self.uncertain_command]
            if (self.belief_boundary, physical.boundary) != expected_pair:
                raise ExecutionAdapterError("uncertain command has inconsistent belief/physical state")

        if self.resolution is not None:
            if self.resolution.attempt != physical:
                raise ExecutionAdapterError("crash resolution changed physical execution truth")
            if self.resolution.automatic_retry_count != 0:
                raise ExecutionAdapterError("crash resolution automatically retried execution")

    def as_dict(self) -> Dict[str, object]:
        return {
            "schema": EXECUTION_ADAPTER_SCHEMA,
            "belief_boundary": self.belief_boundary.value,
            "uncertain_command": (
                None
                if self.uncertain_command is None
                else self.uncertain_command.value
            ),
            "adapter": self.adapter.as_dict(),
            "resolution": (
                None if self.resolution is None else self.resolution.as_dict()
            ),
        }


def enumerate_execution_adapter_fault_scenarios(
) -> Tuple[ExecutionAdapterFaultScenario, ...]:
    result: List[ExecutionAdapterFaultScenario] = []
    for command in ExecutionCommand:
        for fault in ExecutionInjectedFault:
            driver = ExecutionReconciliationDriver.create(
                StateDurability.RECONSTRUCTIBLE,
                ExecutionEffectClass.REPLAY_SAFE,
                "fault-%s-%s" % (command.value, fault.value),
            )
            while driver.expected_command != command:
                driver.step()
            driver.adapter.inject_once(command, fault)
            first = driver.step()
            retry = driver.step()
            driver.run_to_completion()
            driver.assert_safe()
            result.append(
                ExecutionAdapterFaultScenario(
                    command,
                    fault,
                    first,
                    retry,
                    driver.adapter.physical_state.boundary,
                    {
                        item.value: driver.effect_count(item)
                        for item in ExecutionCommand
                    },
                )
            )
    return tuple(result)


def enumerate_operational_execution_crash_scenarios(
) -> Tuple[OperationalExecutionCrashScenario, ...]:
    result: List[OperationalExecutionCrashScenario] = []
    for durability in StateDurability:
        for effect_class in ExecutionEffectClass:
            for boundary in ExecutionBoundary:
                driver = ExecutionReconciliationDriver.create(
                    durability,
                    effect_class,
                    "operational-%s-%s-%s"
                    % (durability.value, effect_class.value, boundary.value),
                )
                trace: List[str] = []
                if boundary == ExecutionBoundary.ACCEPT_ACK_LOST:
                    driver.adapter.inject_once(
                        ExecutionCommand.ACCEPT,
                        ExecutionInjectedFault.DROP_ACK_AFTER_EFFECT,
                    )
                    trace.append(_step_trace(driver.step()))
                elif boundary == ExecutionBoundary.ACCEPT_RECORDED:
                    trace.append(_step_trace(driver.step()))
                elif boundary == ExecutionBoundary.RESULT_ACK_LOST:
                    trace.append(_step_trace(driver.step()))
                    driver.adapter.inject_once(
                        ExecutionCommand.STAGE_RESULT,
                        ExecutionInjectedFault.DROP_ACK_AFTER_EFFECT,
                    )
                    trace.append(_step_trace(driver.step()))
                elif boundary == ExecutionBoundary.RESULT_STAGED:
                    trace.extend((_step_trace(driver.step()), _step_trace(driver.step())))
                elif boundary == ExecutionBoundary.COMMIT_RESPONSE_LOST:
                    trace.extend(
                        (
                            _step_trace(driver.step()),
                            _step_trace(driver.step()),
                            _step_trace(driver.step()),
                        )
                    )
                elif boundary == ExecutionBoundary.FINISHED:
                    while driver.expected_command is not None:
                        trace.append(_step_trace(driver.step()))
                if driver.adapter.physical_state.boundary != boundary:
                    raise ExecutionAdapterError("operational route reached the wrong crash boundary")
                resolution = driver.confirm_owner_crash()
                trace.append("confirm_owner_crash")
                result.append(
                    OperationalExecutionCrashScenario(
                        durability,
                        effect_class,
                        boundary,
                        tuple(trace),
                        resolution,
                        driver.as_dict(),
                    )
                )
    return tuple(result)


def _step_trace(step: ExecutionAdapterStep) -> str:
    return "%s:%s" % (
        step.execution.command.value,
        step.execution.disposition.value,
    )


def _digest(value: Dict[str, object]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
