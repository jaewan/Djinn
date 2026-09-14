"""Bounded deterministic event-state exploration for the transfer adapter."""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter, deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Dict, List, Optional, Tuple

from .recovery_model import (
    RecoveryModelError,
    RecoveryOutcome,
    StateDurability,
    TransferCommand,
    TransferPhase,
    WorkerId,
    expected_transfer_command,
)
from .transfer_adapter import (
    CommandDisposition,
    InjectedFault,
    TransferAdapterError,
    TransferReconciliationDriver,
)


TRANSFER_EXPLORER_SCHEMA = "djinn.transfer_explorer.v1"


class ExplorerEvent(str, Enum):
    DELIVER_NEXT = "deliver_next"
    FAIL_NEXT = "fail_next"
    DROP_ACK_NEXT = "drop_ack_next"
    MAKE_NEXT_WORKER_UNREACHABLE = "make_next_worker_unreachable"
    RETRY_UNCERTAIN = "retry_uncertain"
    RESTORE_REACHABILITY = "restore_reachability"
    DUPLICATE_LAST = "duplicate_last"
    PREMATURE_FUTURE = "premature_future"
    CONFIRM_SOURCE_CRASH = "confirm_source_crash"
    CONFIRM_TARGET_CRASH = "confirm_target_crash"


@dataclass(frozen=True)
class ExplorerConfig:
    max_depth: int = 12
    max_states: int = 4096
    max_edges: int = 32768
    durabilities: Tuple[StateDurability, ...] = tuple(StateDurability)

    def __post_init__(self) -> None:
        for name, value, ceiling in (
            ("max_depth", self.max_depth, 64),
            ("max_states", self.max_states, 100000),
            ("max_edges", self.max_edges, 500000),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
                or value > ceiling
            ):
                raise ValueError("%s must be in [1, %d]" % (name, ceiling))
        if not self.durabilities or len(set(self.durabilities)) != len(
            self.durabilities
        ):
            raise ValueError("durabilities must be nonempty and unique")
        if any(not isinstance(item, StateDurability) for item in self.durabilities):
            raise TypeError("durabilities must contain StateDurability values")

    def as_dict(self) -> Dict[str, object]:
        return {
            "max_depth": self.max_depth,
            "max_states": self.max_states,
            "max_edges": self.max_edges,
            "durabilities": [item.value for item in self.durabilities],
        }


@dataclass(frozen=True)
class ExploredState:
    state_id: str
    depth: int
    trace: Tuple[str, ...]
    last_acknowledged_command: Optional[TransferCommand]
    snapshot: Dict[str, object]
    terminal: bool
    blocked: bool
    physical_allocation_units: int
    accounted_allocation_units: int
    physical_executable_count: int
    belief_executable_count: int

    def as_dict(self) -> Dict[str, object]:
        return {
            "state_id": self.state_id,
            "depth": self.depth,
            "trace": list(self.trace),
            "last_acknowledged_command": (
                None
                if self.last_acknowledged_command is None
                else self.last_acknowledged_command.value
            ),
            "snapshot": self.snapshot,
            "terminal": self.terminal,
            "blocked": self.blocked,
            "physical_allocation_units": self.physical_allocation_units,
            "accounted_allocation_units": self.accounted_allocation_units,
            "physical_executable_count": self.physical_executable_count,
            "belief_executable_count": self.belief_executable_count,
        }


@dataclass(frozen=True)
class ExplorationEdge:
    source_state_id: str
    event: ExplorerEvent
    command: Optional[TransferCommand]
    worker: Optional[WorkerId]
    disposition: str
    target_state_id: str
    rejected: bool
    error: Optional[str]

    def as_dict(self) -> Dict[str, object]:
        return {
            "source_state_id": self.source_state_id,
            "event": self.event.value,
            "command": None if self.command is None else self.command.value,
            "worker": None if self.worker is None else self.worker.value,
            "disposition": self.disposition,
            "target_state_id": self.target_state_id,
            "rejected": self.rejected,
            "error": self.error,
        }


@dataclass(frozen=True)
class CounterexampleTrace:
    trace: Tuple[str, ...]
    error: str
    snapshot: Dict[str, object]

    def as_dict(self) -> Dict[str, object]:
        return {
            "trace": list(self.trace),
            "error": self.error,
            "snapshot": self.snapshot,
        }


@dataclass(frozen=True)
class TerminalTrace:
    outcome: RecoveryOutcome
    state_id: str
    trace: Tuple[str, ...]

    def as_dict(self) -> Dict[str, object]:
        return {
            "outcome": self.outcome.value,
            "state_id": self.state_id,
            "trace": list(self.trace),
        }


@dataclass(frozen=True)
class TerminalAckCrashGap:
    durability: StateDurability
    crashed_worker: WorkerId
    trace: Tuple[str, ...]
    error: str
    snapshot: Dict[str, object]

    def as_dict(self) -> Dict[str, object]:
        return {
            "durability": self.durability.value,
            "crashed_worker": self.crashed_worker.value,
            "trace": list(self.trace),
            "error": self.error,
            "snapshot": self.snapshot,
        }


@dataclass(frozen=True)
class ExplorationResult:
    config: ExplorerConfig
    states: Tuple[ExploredState, ...]
    edges: Tuple[ExplorationEdge, ...]
    terminal_traces: Tuple[TerminalTrace, ...]
    counterexamples: Tuple[CounterexampleTrace, ...]
    terminal_ack_crash_gaps: Tuple[TerminalAckCrashGap, ...]
    truncated: bool

    @property
    def outcome_counts(self) -> Dict[str, int]:
        counts = Counter(item.outcome.value for item in self.terminal_traces)
        return dict(sorted(counts.items()))

    @property
    def rejected_edge_count(self) -> int:
        return sum(item.rejected for item in self.edges)

    @property
    def blocked_state_count(self) -> int:
        return sum(item.blocked for item in self.states)

    def as_dict(self) -> Dict[str, object]:
        return {
            "schema": TRANSFER_EXPLORER_SCHEMA,
            "config": self.config.as_dict(),
            "summary": {
                "state_count": len(self.states),
                "edge_count": len(self.edges),
                "terminal_trace_count": len(self.terminal_traces),
                "blocked_state_count": self.blocked_state_count,
                "rejected_edge_count": self.rejected_edge_count,
                "counterexample_count": len(self.counterexamples),
                "excluded_terminal_ack_crash_gap_count": len(
                    self.terminal_ack_crash_gaps
                ),
                "outcome_counts": self.outcome_counts,
                "truncated": self.truncated,
            },
            "states": [item.as_dict() for item in self.states],
            "edges": [item.as_dict() for item in self.edges],
            "terminal_traces": [item.as_dict() for item in self.terminal_traces],
            "counterexamples": [item.as_dict() for item in self.counterexamples],
            "excluded_terminal_ack_crash_gaps": [
                item.as_dict() for item in self.terminal_ack_crash_gaps
            ],
        }

    def canonical_bytes(self) -> bytes:
        return json.dumps(
            self.as_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")


@dataclass
class _QueueNode:
    driver: TransferReconciliationDriver
    last_acknowledged_command: Optional[TransferCommand]
    depth: int
    trace: Tuple[str, ...]
    state_id: str


def explore_transfer_schedules(
    config: ExplorerConfig = ExplorerConfig(),
) -> ExplorationResult:
    """Explore the bounded event graph with BFS-minimal retained traces."""

    states: List[ExploredState] = []
    edges: List[ExplorationEdge] = []
    terminals: Dict[Tuple[RecoveryOutcome, str], TerminalTrace] = {}
    counterexamples: List[CounterexampleTrace] = []
    queue: Deque[_QueueNode] = deque()
    seen: Dict[str, int] = {}
    truncated = False

    for durability in config.durabilities:
        driver = TransferReconciliationDriver.create(durability)
        driver.begin("explore-%s" % durability.value)
        state_id = _state_id(driver, None)
        node = _QueueNode(
            driver,
            None,
            0,
            ("durability=%s" % durability.value,),
            state_id,
        )
        if state_id not in seen:
            seen[state_id] = len(states)
            states.append(_explored_state(node))
            queue.append(node)

    while queue:
        node = queue.popleft()
        if _is_terminal(node.driver):
            outcome = node.driver.state.outcome
            terminals.setdefault(
                (outcome, node.state_id),
                TerminalTrace(outcome, node.state_id, node.trace),
            )
            continue
        if node.depth >= config.max_depth:
            truncated = True
            continue

        for event in _available_events(node):
            if len(edges) >= config.max_edges:
                truncated = True
                break
            candidate = copy.deepcopy(node.driver)
            trace_item = _trace_item(candidate, event, node.last_acknowledged_command)
            trace = node.trace + (trace_item,)
            command: Optional[TransferCommand] = None
            worker: Optional[WorkerId] = None
            disposition = "none"
            rejected = False
            error: Optional[str] = None
            last_acknowledged = node.last_acknowledged_command
            try:
                command, worker, disposition, acknowledged = _apply_event(
                    candidate, event, node.last_acknowledged_command
                )
                if acknowledged and command is not None:
                    last_acknowledged = command
                candidate.assert_safe()
            except RecoveryModelError as exc:
                if event != ExplorerEvent.PREMATURE_FUTURE:
                    counterexamples.append(
                        CounterexampleTrace(trace, str(exc), candidate.as_dict())
                    )
                    continue
                current = expected_transfer_command(candidate.state)
                command = None if current is None else _future_command(current)
                rejected = True
                error = str(exc)
                disposition = "rejected"
            except (TransferAdapterError, AssertionError) as exc:
                counterexamples.append(
                    CounterexampleTrace(trace, str(exc), candidate.as_dict())
                )
                continue

            target_id = _state_id(candidate, last_acknowledged)
            edges.append(
                ExplorationEdge(
                    node.state_id,
                    event,
                    command,
                    worker,
                    disposition,
                    target_id,
                    rejected,
                    error,
                )
            )
            if rejected or target_id in seen:
                continue
            if len(states) >= config.max_states:
                truncated = True
                continue
            child = _QueueNode(
                candidate,
                last_acknowledged,
                node.depth + 1,
                trace,
                target_id,
            )
            seen[target_id] = len(states)
            states.append(_explored_state(child))
            queue.append(child)
        if len(edges) >= config.max_edges:
            break

    return ExplorationResult(
        config,
        tuple(states),
        tuple(edges),
        tuple(
            sorted(
                terminals.values(),
                key=lambda item: (item.outcome.value, item.state_id),
            )
        ),
        tuple(counterexamples),
        enumerate_terminal_ack_crash_gaps(config.durabilities),
        truncated,
    )


def enumerate_terminal_ack_crash_gaps(
    durabilities: Tuple[StateDurability, ...] = tuple(StateDurability),
) -> Tuple[TerminalAckCrashGap, ...]:
    """Retain the excluded FINISH-ack/later-crash ambiguity as raw negative evidence."""

    result = []
    for durability in durabilities:
        driver = TransferReconciliationDriver.create(durability)
        driver.begin("finish-gap-%s" % durability.value)
        while expected_transfer_command(driver.state) != TransferCommand.FINISH:
            driver.step()
        driver.adapter.inject_once(
            TransferCommand.FINISH, InjectedFault.DROP_ACK_AFTER_EFFECT
        )
        lost = driver.step()
        if lost.execution.disposition != CommandDisposition.ACK_LOST:
            raise TransferAdapterError("terminal gap did not lose its acknowledgement")
        for worker_id in WorkerId:
            candidate = copy.deepcopy(driver)
            trace = (
                "durability=%s" % durability.value,
                "drop_ack_next:finish",
                "confirm_crash:%s" % worker_id.value,
            )
            try:
                candidate.confirm_crash(worker_id)
            except RecoveryModelError as exc:
                result.append(
                    TerminalAckCrashGap(
                        durability,
                        worker_id,
                        trace,
                        str(exc),
                        candidate.as_dict(),
                    )
                )
            else:
                raise TransferAdapterError(
                    "terminal acknowledgement/crash precedence became implicit"
                )
    return tuple(result)


def _available_events(node: _QueueNode) -> Tuple[ExplorerEvent, ...]:
    driver = node.driver
    if driver.state.blocked_on is not None:
        blocked_crash = (
            ExplorerEvent.CONFIRM_SOURCE_CRASH
            if driver.state.blocked_on == driver.state.source
            else ExplorerEvent.CONFIRM_TARGET_CRASH
        )
        return (ExplorerEvent.RESTORE_REACHABILITY, blocked_crash)
    if driver.uncertain_command is not None:
        events = [ExplorerEvent.RETRY_UNCERTAIN]
        if node.last_acknowledged_command is not None:
            events.append(ExplorerEvent.DUPLICATE_LAST)
        events.extend(
            (ExplorerEvent.CONFIRM_SOURCE_CRASH, ExplorerEvent.CONFIRM_TARGET_CRASH)
        )
        return tuple(events)

    command = expected_transfer_command(driver.state)
    if command is None:
        return ()
    events = [
        ExplorerEvent.DELIVER_NEXT,
        ExplorerEvent.FAIL_NEXT,
    ]
    if command != TransferCommand.FINISH:
        events.append(ExplorerEvent.DROP_ACK_NEXT)
    if driver.adapter.participant_for(command) is not None:
        events.append(ExplorerEvent.MAKE_NEXT_WORKER_UNREACHABLE)
    if node.last_acknowledged_command is not None:
        events.append(ExplorerEvent.DUPLICATE_LAST)
    if _future_command(command) is not None:
        events.append(ExplorerEvent.PREMATURE_FUTURE)
    events.extend(
        (ExplorerEvent.CONFIRM_SOURCE_CRASH, ExplorerEvent.CONFIRM_TARGET_CRASH)
    )
    return tuple(events)


def _apply_event(
    driver: TransferReconciliationDriver,
    event: ExplorerEvent,
    last_acknowledged: Optional[TransferCommand],
) -> Tuple[Optional[TransferCommand], Optional[WorkerId], str, bool]:
    command = expected_transfer_command(driver.state)
    if event == ExplorerEvent.DELIVER_NEXT:
        step = driver.step()
        return step.execution.command, None, step.execution.disposition.value, True
    if event == ExplorerEvent.FAIL_NEXT:
        if command is None:
            raise TransferAdapterError("no command to fail")
        driver.adapter.inject_once(command, InjectedFault.FAIL_BEFORE_EFFECT)
        step = driver.step()
        return command, driver.adapter.participant_for(command), step.execution.disposition.value, False
    if event == ExplorerEvent.DROP_ACK_NEXT:
        if command is None:
            raise TransferAdapterError("no command acknowledgement to drop")
        driver.adapter.inject_once(command, InjectedFault.DROP_ACK_AFTER_EFFECT)
        step = driver.step()
        return command, driver.adapter.participant_for(command), step.execution.disposition.value, False
    if event == ExplorerEvent.MAKE_NEXT_WORKER_UNREACHABLE:
        if command is None:
            raise TransferAdapterError("no command participant to make unreachable")
        worker = driver.adapter.participant_for(command)
        if worker is None:
            raise TransferAdapterError("coordinator-local command has no worker")
        driver.adapter.inject_once(command, InjectedFault.UNREACHABLE_BEFORE_EFFECT)
        step = driver.step()
        return command, worker, step.execution.disposition.value, False
    if event == ExplorerEvent.RETRY_UNCERTAIN:
        step = driver.step()
        return step.execution.command, None, step.execution.disposition.value, True
    if event == ExplorerEvent.RESTORE_REACHABILITY:
        worker = driver.state.blocked_on
        if worker is None:
            raise TransferAdapterError("state is not blocked")
        driver.resolve_reachable(worker)
        return None, worker, "reachable", False
    if event == ExplorerEvent.DUPLICATE_LAST:
        if last_acknowledged is None:
            raise TransferAdapterError("no acknowledged command to duplicate")
        step = driver.step(last_acknowledged)
        return last_acknowledged, None, step.execution.disposition.value, False
    if event == ExplorerEvent.PREMATURE_FUTURE:
        if command is None:
            raise TransferAdapterError("no current command")
        future = _future_command(command)
        if future is None:
            raise TransferAdapterError("no premature future command")
        driver.step(future)
        return future, None, "unexpectedly_applied", False
    if event in (
        ExplorerEvent.CONFIRM_SOURCE_CRASH,
        ExplorerEvent.CONFIRM_TARGET_CRASH,
    ):
        worker = (
            driver.state.source
            if event == ExplorerEvent.CONFIRM_SOURCE_CRASH
            else driver.state.target
        )
        outcome = driver.confirm_crash(worker)
        return None, worker, "crash:%s" % outcome.value, False
    raise TransferAdapterError("unknown explorer event")


def _future_command(command: TransferCommand) -> Optional[TransferCommand]:
    commands = tuple(TransferCommand)
    index = commands.index(command)
    return None if index + 1 >= len(commands) else commands[index + 1]


def _trace_item(
    driver: TransferReconciliationDriver,
    event: ExplorerEvent,
    last_acknowledged: Optional[TransferCommand],
) -> str:
    command = expected_transfer_command(driver.state)
    if event == ExplorerEvent.DUPLICATE_LAST:
        command = last_acknowledged
    elif event == ExplorerEvent.PREMATURE_FUTURE and command is not None:
        command = _future_command(command)
    worker: Optional[WorkerId] = None
    if event == ExplorerEvent.CONFIRM_SOURCE_CRASH:
        worker = driver.state.source
    elif event == ExplorerEvent.CONFIRM_TARGET_CRASH:
        worker = driver.state.target
    elif event == ExplorerEvent.RESTORE_REACHABILITY:
        worker = driver.state.blocked_on
    suffix = ""
    if command is not None:
        suffix += ":%s" % command.value
    if worker is not None:
        suffix += ":%s" % worker.value
    return event.value + suffix


def _state_id(
    driver: TransferReconciliationDriver,
    last_acknowledged: Optional[TransferCommand],
) -> str:
    value = {
        "driver": driver.as_dict(),
        "last_acknowledged_command": (
            None if last_acknowledged is None else last_acknowledged.value
        ),
    }
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_terminal(driver: TransferReconciliationDriver) -> bool:
    return driver.state.phase in (
        TransferPhase.READY,
        TransferPhase.LOST,
        TransferPhase.CLOSED,
    ) and driver.state.outcome != RecoveryOutcome.NONE


def _explored_state(node: _QueueNode) -> ExploredState:
    return ExploredState(
        node.state_id,
        node.depth,
        node.trace,
        node.last_acknowledged_command,
        node.driver.as_dict(),
        _is_terminal(node.driver),
        node.driver.state.blocked_on is not None,
        node.driver.physical_allocation_units(),
        node.driver.accounted_allocation_units,
        len(node.driver.physical_executable_workers()),
        len(node.driver.state.executable_workers()),
    )
