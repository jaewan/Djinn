"""Finite event-schedule explorer for execution acceptance and owner loss.

The explorer drives the operational execution adapter through delivery, one-shot failure,
acknowledgement loss, receipt replay, stale duplication, premature commands, and confirmed owner
crash.  It is bounded CPU analysis scaffolding, not exhaustive distributed model checking.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter, deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Dict, List, Optional, Tuple

from .execution_adapter import (
    ExecutionAdapterError,
    ExecutionAdapterStep,
    ExecutionCommand,
    ExecutionInjectedFault,
    ExecutionReconciliationDriver,
)
from .execution_failure import (
    ExecutionBoundary,
    ExecutionDisposition,
    ExecutionEffectClass,
    RetryDirective,
)
from .recovery_model import StateDurability


EXECUTION_EXPLORER_SCHEMA = "djinn.execution_explorer.v1"


class ExecutionExplorerEvent(str, Enum):
    DELIVER_NEXT = "deliver_next"
    FAIL_NEXT = "fail_next"
    DROP_ACK_NEXT = "drop_ack_next"
    RETRY_UNCERTAIN = "retry_uncertain"
    DUPLICATE_LAST = "duplicate_last"
    PREMATURE_FUTURE = "premature_future"
    CONFIRM_OWNER_CRASH = "confirm_owner_crash"


@dataclass(frozen=True)
class ExecutionExplorerConfig:
    max_depth: int = 8
    max_states: int = 4096
    max_edges: int = 32768
    durabilities: Tuple[StateDurability, ...] = tuple(StateDurability)
    effect_classes: Tuple[ExecutionEffectClass, ...] = tuple(ExecutionEffectClass)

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
        if not self.effect_classes or len(set(self.effect_classes)) != len(
            self.effect_classes
        ):
            raise ValueError("effect_classes must be nonempty and unique")
        if any(
            not isinstance(item, ExecutionEffectClass)
            for item in self.effect_classes
        ):
            raise TypeError(
                "effect_classes must contain ExecutionEffectClass values"
            )

    def as_dict(self) -> Dict[str, object]:
        return {
            "max_depth": self.max_depth,
            "max_states": self.max_states,
            "max_edges": self.max_edges,
            "durabilities": [item.value for item in self.durabilities],
            "effect_classes": [item.value for item in self.effect_classes],
        }


@dataclass(frozen=True)
class ExecutionExploredState:
    state_id: str
    depth: int
    trace: Tuple[str, ...]
    last_acknowledged_command: Optional[ExecutionCommand]
    snapshot: Dict[str, object]
    terminal: bool
    uncertain: bool
    physical_effect_count: int
    max_command_effect_count: int
    worker_accept_count: int
    state_commit_count: int
    output_publish_count: int
    terminal_record_count: int
    automatic_retry_count: int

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
            "uncertain": self.uncertain,
            "physical_effect_count": self.physical_effect_count,
            "max_command_effect_count": self.max_command_effect_count,
            "worker_accept_count": self.worker_accept_count,
            "state_commit_count": self.state_commit_count,
            "output_publish_count": self.output_publish_count,
            "terminal_record_count": self.terminal_record_count,
            "automatic_retry_count": self.automatic_retry_count,
        }


@dataclass(frozen=True)
class ExecutionExplorationEdge:
    source_state_id: str
    event: ExecutionExplorerEvent
    command: Optional[ExecutionCommand]
    disposition: str
    target_state_id: str
    rejected: bool
    error: Optional[str]

    def as_dict(self) -> Dict[str, object]:
        return {
            "source_state_id": self.source_state_id,
            "event": self.event.value,
            "command": None if self.command is None else self.command.value,
            "disposition": self.disposition,
            "target_state_id": self.target_state_id,
            "rejected": self.rejected,
            "error": self.error,
        }


@dataclass(frozen=True)
class ExecutionCounterexampleTrace:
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
class ExecutionTerminalTrace:
    state_id: str
    durability: StateDurability
    effect_class: ExecutionEffectClass
    crash_boundary: ExecutionBoundary
    disposition: ExecutionDisposition
    retry_directive: RetryDirective
    trace: Tuple[str, ...]

    @property
    def refinement_key(self) -> Tuple[str, str, str]:
        return (
            self.durability.value,
            self.effect_class.value,
            self.crash_boundary.value,
        )

    def as_dict(self) -> Dict[str, object]:
        return {
            "state_id": self.state_id,
            "durability": self.durability.value,
            "effect_class": self.effect_class.value,
            "crash_boundary": self.crash_boundary.value,
            "disposition": self.disposition.value,
            "retry_directive": self.retry_directive.value,
            "trace": list(self.trace),
        }


@dataclass(frozen=True)
class ExecutionExplorationResult:
    config: ExecutionExplorerConfig
    states: Tuple[ExecutionExploredState, ...]
    edges: Tuple[ExecutionExplorationEdge, ...]
    terminal_traces: Tuple[ExecutionTerminalTrace, ...]
    counterexamples: Tuple[ExecutionCounterexampleTrace, ...]
    truncated: bool

    @property
    def rejected_edge_count(self) -> int:
        return sum(item.rejected for item in self.edges)

    @property
    def uncertain_state_count(self) -> int:
        return sum(item.uncertain for item in self.states)

    @property
    def refinement_counts(self) -> Dict[str, int]:
        counts = Counter("|".join(item.refinement_key) for item in self.terminal_traces)
        return dict(sorted(counts.items()))

    @property
    def disposition_counts(self) -> Dict[str, int]:
        counts = Counter(item.disposition.value for item in self.terminal_traces)
        return dict(sorted(counts.items()))

    def as_dict(self) -> Dict[str, object]:
        return {
            "schema": EXECUTION_EXPLORER_SCHEMA,
            "config": self.config.as_dict(),
            "summary": {
                "state_count": len(self.states),
                "edge_count": len(self.edges),
                "terminal_trace_count": len(self.terminal_traces),
                "refinement_class_count": len(self.refinement_counts),
                "uncertain_state_count": self.uncertain_state_count,
                "rejected_edge_count": self.rejected_edge_count,
                "counterexample_count": len(self.counterexamples),
                "disposition_counts": self.disposition_counts,
                "truncated": self.truncated,
            },
            "refinement_counts": self.refinement_counts,
            "states": [item.as_dict() for item in self.states],
            "edges": [item.as_dict() for item in self.edges],
            "terminal_traces": [item.as_dict() for item in self.terminal_traces],
            "counterexamples": [item.as_dict() for item in self.counterexamples],
        }

    def canonical_bytes(self) -> bytes:
        return json.dumps(
            self.as_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")


@dataclass
class _ExecutionQueueNode:
    driver: ExecutionReconciliationDriver
    last_acknowledged_command: Optional[ExecutionCommand]
    depth: int
    trace: Tuple[str, ...]
    state_id: str


def explore_execution_schedules(
    config: ExecutionExplorerConfig = ExecutionExplorerConfig(),
) -> ExecutionExplorationResult:
    """Explore BFS-minimal traces through the bounded execution event graph."""

    states: List[ExecutionExploredState] = []
    edges: List[ExecutionExplorationEdge] = []
    terminals: Dict[str, ExecutionTerminalTrace] = {}
    counterexamples: List[ExecutionCounterexampleTrace] = []
    queue: Deque[_ExecutionQueueNode] = deque()
    seen: Dict[str, int] = {}
    truncated = False

    for durability in config.durabilities:
        for effect_class in config.effect_classes:
            driver = ExecutionReconciliationDriver.create(
                durability,
                effect_class,
                "explore-%s-%s" % (durability.value, effect_class.value),
            )
            state_id = _state_id(driver, None)
            node = _ExecutionQueueNode(
                driver,
                None,
                0,
                (
                    "durability=%s" % durability.value,
                    "effect_class=%s" % effect_class.value,
                ),
                state_id,
            )
            seen[state_id] = len(states)
            states.append(_explored_state(node))
            queue.append(node)

    while queue:
        node = queue.popleft()
        if node.driver.resolution is not None:
            terminals.setdefault(node.state_id, _terminal_trace(node))
            continue
        if node.depth >= config.max_depth:
            truncated = True
            continue

        for event in _available_events(node):
            if len(edges) >= config.max_edges:
                truncated = True
                break
            candidate = copy.deepcopy(node.driver)
            command = _event_command(candidate, event, node.last_acknowledged_command)
            trace = node.trace + (_trace_item(event, command),)
            disposition = "none"
            rejected = False
            error: Optional[str] = None
            last_acknowledged = node.last_acknowledged_command
            try:
                step = _apply_event(
                    candidate, event, node.last_acknowledged_command
                )
                if step is not None:
                    disposition = step.execution.disposition.value
                    if step.belief_advanced:
                        last_acknowledged = step.execution.command
                else:
                    disposition = "owner_crash_resolved"
                candidate.assert_safe()
            except ExecutionAdapterError as exc:
                if event != ExecutionExplorerEvent.PREMATURE_FUTURE:
                    counterexamples.append(
                        ExecutionCounterexampleTrace(
                            trace, str(exc), candidate.as_dict()
                        )
                    )
                    continue
                rejected = True
                error = str(exc)
                disposition = "rejected"

            target_id = _state_id(candidate, last_acknowledged)
            edges.append(
                ExecutionExplorationEdge(
                    node.state_id,
                    event,
                    command,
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
            child = _ExecutionQueueNode(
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

    return ExecutionExplorationResult(
        config,
        tuple(states),
        tuple(edges),
        tuple(
            sorted(
                terminals.values(),
                key=lambda item: (
                    item.refinement_key,
                    item.state_id,
                ),
            )
        ),
        tuple(counterexamples),
        truncated,
    )


def _available_events(
    node: _ExecutionQueueNode,
) -> Tuple[ExecutionExplorerEvent, ...]:
    driver = node.driver
    if driver.uncertain_command is not None:
        uncertain_events = [ExecutionExplorerEvent.RETRY_UNCERTAIN]
        if node.last_acknowledged_command is not None:
            uncertain_events.append(ExecutionExplorerEvent.DUPLICATE_LAST)
        uncertain_events.append(ExecutionExplorerEvent.CONFIRM_OWNER_CRASH)
        return tuple(uncertain_events)

    events: List[ExecutionExplorerEvent] = []
    if driver.expected_command is not None:
        events.extend(
            (
                ExecutionExplorerEvent.DELIVER_NEXT,
                ExecutionExplorerEvent.FAIL_NEXT,
                ExecutionExplorerEvent.DROP_ACK_NEXT,
            )
        )
        if _future_command(driver.expected_command) is not None:
            events.append(ExecutionExplorerEvent.PREMATURE_FUTURE)
    if node.last_acknowledged_command is not None:
        events.append(ExecutionExplorerEvent.DUPLICATE_LAST)
    events.append(ExecutionExplorerEvent.CONFIRM_OWNER_CRASH)
    return tuple(events)


def _apply_event(
    driver: ExecutionReconciliationDriver,
    event: ExecutionExplorerEvent,
    last_acknowledged: Optional[ExecutionCommand],
) -> Optional[ExecutionAdapterStep]:
    command = driver.expected_command
    if event == ExecutionExplorerEvent.DELIVER_NEXT:
        return driver.step()
    if event == ExecutionExplorerEvent.FAIL_NEXT:
        if command is None:
            raise ExecutionAdapterError("no command to fail")
        driver.adapter.inject_once(
            command, ExecutionInjectedFault.FAIL_BEFORE_EFFECT
        )
        return driver.step()
    if event == ExecutionExplorerEvent.DROP_ACK_NEXT:
        if command is None:
            raise ExecutionAdapterError("no acknowledgement to drop")
        driver.adapter.inject_once(
            command, ExecutionInjectedFault.DROP_ACK_AFTER_EFFECT
        )
        return driver.step()
    if event == ExecutionExplorerEvent.RETRY_UNCERTAIN:
        if driver.uncertain_command is None:
            raise ExecutionAdapterError("no uncertain command to retry")
        return driver.step()
    if event == ExecutionExplorerEvent.DUPLICATE_LAST:
        if last_acknowledged is None:
            raise ExecutionAdapterError("no acknowledged command to duplicate")
        return driver.step(last_acknowledged)
    if event == ExecutionExplorerEvent.PREMATURE_FUTURE:
        if command is None:
            raise ExecutionAdapterError("no current command")
        future = _future_command(command)
        if future is None:
            raise ExecutionAdapterError("no premature future command")
        return driver.step(future)
    if event == ExecutionExplorerEvent.CONFIRM_OWNER_CRASH:
        driver.confirm_owner_crash()
        return None
    raise ExecutionAdapterError("unknown execution explorer event")


def _future_command(command: ExecutionCommand) -> Optional[ExecutionCommand]:
    commands = tuple(ExecutionCommand)
    index = commands.index(command)
    return None if index + 1 >= len(commands) else commands[index + 1]


def _event_command(
    driver: ExecutionReconciliationDriver,
    event: ExecutionExplorerEvent,
    last_acknowledged: Optional[ExecutionCommand],
) -> Optional[ExecutionCommand]:
    if event == ExecutionExplorerEvent.DUPLICATE_LAST:
        return last_acknowledged
    if event == ExecutionExplorerEvent.RETRY_UNCERTAIN:
        return driver.uncertain_command
    if event == ExecutionExplorerEvent.PREMATURE_FUTURE:
        current = driver.expected_command
        return None if current is None else _future_command(current)
    if event == ExecutionExplorerEvent.CONFIRM_OWNER_CRASH:
        return None
    return driver.expected_command


def _trace_item(
    event: ExecutionExplorerEvent, command: Optional[ExecutionCommand]
) -> str:
    return event.value + ("" if command is None else ":%s" % command.value)


def _state_id(
    driver: ExecutionReconciliationDriver,
    last_acknowledged: Optional[ExecutionCommand],
) -> str:
    value = {
        "driver": driver.as_dict(),
        "last_acknowledged_command": (
            None if last_acknowledged is None else last_acknowledged.value
        ),
    }
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _explored_state(node: _ExecutionQueueNode) -> ExecutionExploredState:
    driver = node.driver
    physical = driver.adapter.physical_state
    resolution = driver.resolution
    terminal_record_count = (
        resolution.operation.terminal_record_count
        if resolution is not None
        else (
            0
            if physical.committed_record is None
            else physical.committed_record.terminal_record_count
        )
    )
    return ExecutionExploredState(
        node.state_id,
        node.depth,
        node.trace,
        node.last_acknowledged_command,
        driver.as_dict(),
        resolution is not None,
        driver.uncertain_command is not None,
        sum(driver.effect_count(command) for command in ExecutionCommand),
        max(driver.effect_count(command) for command in ExecutionCommand),
        physical.worker_accept_count,
        physical.state_commit_count,
        physical.output_publish_count,
        terminal_record_count,
        0 if resolution is None else resolution.automatic_retry_count,
    )


def _terminal_trace(node: _ExecutionQueueNode) -> ExecutionTerminalTrace:
    resolution = node.driver.resolution
    if resolution is None:
        raise ExecutionAdapterError("terminal trace lacks a crash resolution")
    return ExecutionTerminalTrace(
        node.state_id,
        resolution.attempt.durability,
        resolution.attempt.identity.effect_class,
        resolution.attempt.boundary,
        resolution.operation.disposition,
        resolution.retry_directive,
        node.trace,
    )
