"""Immutable public contract for the V4 Tensor Process data plane.

Logical objects deliberately carry content identities only.  CUDA streams,
events and storage addresses live in :class:`ExecutionSlot`, which is a
worker-local physical object and is never serialised into a process root.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import threading
from types import MappingProxyType
from typing import Any, Mapping, Protocol, runtime_checkable

import torch


class V4ContractError(ValueError):
    """The certified V4 subset or its immutable description was violated."""


class ExecutableKind(Enum):
    PURE_REGION = "pure_region"
    INFERENCE_EFFECT = "inference_effect"
    TRAINING_STEP = "training_step"


class RepresentationKind(Enum):
    FULL_COPY = "full_copy"
    APPEND_EXTENT = "append_extent"
    RING = "ring"


class LifecycleTier(Enum):
    RESIDENT = "resident"
    WARM_LOCAL = "warm_local"
    DURABLE = "durable"


_FORBIDDEN_IDENTITY_WORDS = ("pointer", "address", "stream", "event")
_SCALAR_IDENTITY_TYPES = frozenset({str, int, float, bool})
_IDENTITY_KEY_VERDICTS: dict[str, bool] = {}


def _identity_key_forbidden(key: str) -> bool:
    """Memoized verdict for one identity key.

    The verdict is a pure function of an immutable ``str``, so caching cannot
    change it.  Bounded so that caller-chosen keys cannot grow the table
    without limit.
    """
    verdict = _IDENTITY_KEY_VERDICTS.get(key)
    if verdict is None:
        lowered = key.lower()
        verdict = any(word in lowered for word in _FORBIDDEN_IDENTITY_WORDS)
        if len(_IDENTITY_KEY_VERDICTS) < 8192:
            _IDENTITY_KEY_VERDICTS[key] = verdict
    return verdict


def _reject_identity_mapping(item: Any) -> dict:
    result = {}
    for key, member in item.items():
        if type(key) is not str:
            raise V4ContractError("identity keys must be strings")
        if _identity_key_forbidden(key):
            raise V4ContractError("physical CUDA identity is not logical identity")
        result[key] = _reject_identity(member)
    return result


def _reject_identity(item: Any) -> Any:
    # Exact-type fast paths only.  Anything whose type is not exactly one of
    # these falls through to the original isinstance ladder, in the original
    # order, so subclasses (an Enum deriving from str, a dict subclass, a
    # non-dict Mapping) are classified exactly as before.  ``Mapping`` here is
    # ``typing.Mapping``, whose isinstance goes through __subclasscheck__ and
    # dominated this function before the fast paths were added.
    item_type = type(item)
    if item is None or item_type in _SCALAR_IDENTITY_TYPES:
        return item
    if item_type is dict:
        return _reject_identity_mapping(item)
    if item_type is list or item_type is tuple:
        return [_reject_identity(member) for member in item]
    if isinstance(item, Enum):
        return item.value
    if isinstance(item, Mapping):
        return _reject_identity_mapping(item)
    if isinstance(item, (list, tuple)):
        return [_reject_identity(member) for member in item]
    raise V4ContractError("identity contains a non-canonical runtime object")


def _canonical(value: Any) -> bytes:
    """Canonical JSON for identities; refuses physical/runtime objects."""
    return json.dumps(
        _reject_identity(value), sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode()


def _deep_freeze(value: Any) -> Any:
    """Own a recursively immutable canonical identity value."""
    if isinstance(value, Mapping):
        frozen = {}
        for key, member in value.items():
            if type(key) is not str:
                raise V4ContractError("identity keys must be strings")
            frozen[key] = _deep_freeze(member)
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(_deep_freeze(member) for member in value)
    if value is None or type(value) in (str, int, float, bool) or isinstance(value, Enum):
        _canonical(value)
        return value
    raise V4ContractError("identity contains a non-canonical runtime object")


@dataclass(frozen=True)
class ResourceBounds:
    active_data_bytes: int = 0
    candidate_data_bytes: int = 0
    ingress_bytes: int = 0
    output_bytes: int = 0
    scratch_bytes: int = 0

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 0 for value in self.__dict__.values()):
            raise V4ContractError("resource bounds must be non-negative exact integers")


@dataclass(frozen=True)
class BatchCompatibility:
    shape_bucket: str
    max_batch_size: int = 1

    def __post_init__(self) -> None:
        if type(self.shape_bucket) is not str or not self.shape_bucket:
            raise V4ContractError("shape bucket is required")
        if type(self.max_batch_size) is not int or self.max_batch_size < 1:
            raise V4ContractError("max batch size must be positive")


@dataclass(frozen=True)
class ProgramPlan:
    program_id: str
    guard_id: str
    executable_kind: ExecutableKind
    text_ids: tuple[str, ...]
    data_topology_digest: str
    effect_digest: str
    read_before_write_groups: tuple[str, ...]
    full_overwrite_groups: tuple[str, ...]
    representation: RepresentationKind
    resource_bounds: ResourceBounds
    batch_compatibility: BatchCompatibility
    runtime_identity: Mapping[str, Any] = field(default_factory=dict)
    max_delta_records: int | None = None
    plan_digest: str = ""

    def __post_init__(self) -> None:
        # Dataclass freezing prevents attribute reassignment, not mutation of a
        # caller-owned list.  Own every sequence before sealing the identity.
        object.__setattr__(self, "text_ids", tuple(self.text_ids))
        object.__setattr__(
            self, "read_before_write_groups", tuple(self.read_before_write_groups),
        )
        object.__setattr__(
            self, "full_overwrite_groups", tuple(self.full_overwrite_groups),
        )
        for name in ("program_id", "guard_id", "data_topology_digest", "effect_digest"):
            if type(getattr(self, name)) is not str or not getattr(self, name):
                raise V4ContractError(f"{name} is required")
        if not isinstance(self.executable_kind, ExecutableKind):
            raise V4ContractError("unsupported executable kind")
        if not isinstance(self.representation, RepresentationKind):
            raise V4ContractError("unsupported representation kind")
        if not isinstance(self.resource_bounds, ResourceBounds) or not isinstance(self.batch_compatibility, BatchCompatibility):
            raise V4ContractError("invalid plan bounds or batch compatibility")
        groups = self.read_before_write_groups + self.full_overwrite_groups
        if any(type(group) is not str or not group for group in groups) or len(groups) != len(set(groups)):
            raise V4ContractError("data groups must be unique non-empty strings")
        if any(type(text) is not str or not text for text in self.text_ids):
            raise V4ContractError("text ids must be non-empty strings")
        if len(self.text_ids) != len(set(self.text_ids)):
            raise V4ContractError("text ids must be unique")
        if self.executable_kind is ExecutableKind.PURE_REGION and groups:
            raise V4ContractError("pure region cannot declare writable Data")
        if self.max_delta_records is not None and (
            type(self.max_delta_records) is not int
            or self.max_delta_records < 1
        ):
            raise V4ContractError("max delta records must be a positive integer")
        if (
            self.max_delta_records is not None
            and self.representation is not RepresentationKind.RING
        ):
            raise V4ContractError(
                "delta-record bounds are only valid for RING representations"
            )
        identity = _deep_freeze(self.runtime_identity)
        object.__setattr__(self, "runtime_identity", identity)
        computed = self.compute_digest()
        if self.plan_digest and self.plan_digest != computed:
            raise V4ContractError("forged plan digest")
        object.__setattr__(self, "plan_digest", computed)

    def _identity(self) -> dict[str, Any]:
        return {
            "program_id": self.program_id, "guard_id": self.guard_id,
            "executable_kind": self.executable_kind.value, "text_ids": self.text_ids,
            "data_topology_digest": self.data_topology_digest, "effect_digest": self.effect_digest,
            "read_before_write_groups": self.read_before_write_groups,
            "full_overwrite_groups": self.full_overwrite_groups,
            "representation": self.representation.value,
            "resource_bounds": self.resource_bounds.__dict__,
            "batch_compatibility": self.batch_compatibility.__dict__,
            "runtime_identity": dict(self.runtime_identity),
            "max_delta_records": self.max_delta_records,
        }

    def compute_digest(self) -> str:
        return hashlib.sha256(_canonical(self._identity())).hexdigest()

    @property
    def scheduler_key(self) -> tuple[str, str, str, str, str]:
        return (self.program_id, self.guard_id, self.executable_kind.value,
                self.representation.value, self.batch_compatibility.shape_bucket)


def _terminal_frontier_kind(event: Any) -> str:
    """Classify a terminal frontier once, so no waiter has to guess later.

    A CPU token and a CUDA event are waited on by different calls, and no
    attribute test performed at wait time distinguishes them by intent: a
    torch.cuda.Event exposes wait() too. An unrecognized frontier refuses
    here rather than silently completing without waiting.
    """
    if isinstance(event, torch.cuda.Event):
        return "cuda"
    if hasattr(event, "query") and hasattr(event, "synchronize"):
        return "cuda"
    if hasattr(event, "wait") and hasattr(event, "set"):
        return "cpu"
    raise V4ContractError("terminal completion frontier kind is unrecognized")


class TerminalCompletion:
    """One terminal completion token; construction never synchronizes a device."""
    def __init__(self, event: Any | None = None) -> None:
        self._event = event if event is not None else threading.Event()
        self._failure: BaseException | None = None
        self._lock = threading.RLock()
        self._assigned = threading.Event()
        self._kind = _terminal_frontier_kind(self._event)
        if event is None:
            self._state = "new"
        elif self._kind == "cpu" and self._event.is_set():
            self._state = "completed"
        else:
            self._state = "recorded"
        if self._state != "new":
            self._assigned.set()

    @classmethod
    def completed(cls) -> "TerminalCompletion":
        value = cls()
        value.succeed()
        return value

    @classmethod
    def record_cuda(cls, *, stream: torch.cuda.Stream) -> "TerminalCompletion":
        """Record the one terminal/readiness event without synchronizing."""
        event = torch.cuda.Event(blocking=False, enable_timing=False)
        event.record(stream)
        return cls(event)

    def succeed(self) -> None:
        with self._lock:
            if self._state != "new" or self._kind != "cpu":
                raise V4ContractError("terminal completion is already recorded")
            self._event.set()
            self._state = "completed"
            self._assigned.set()

    def fail(self, error: BaseException) -> None:
        with self._lock:
            if self._state != "new" or self._kind != "cpu":
                raise V4ContractError("terminal completion is already recorded")
            self._failure = error
            self._event.set()
            self._state = "completed"
            self._assigned.set()

    def fail_after_cuda(self, *, stream: torch.cuda.Stream, error: BaseException) -> None:
        """Retain a real terminal event even when Python observes a failure."""
        with self._lock:
            if self._state != "new" or self._failure is not None:
                raise V4ContractError("terminal completion is already recorded")
            event = torch.cuda.Event(blocking=False, enable_timing=False)
            event.record(stream)
            self._failure = error
            self._event = event
            self._kind = _terminal_frontier_kind(event)
            self._state = "recorded"
            self._assigned.set()

    def record_on_cuda(self, *, stream: torch.cuda.Stream) -> None:
        """Replace an unsignalled CPU token with this stream's terminal event."""
        with self._lock:
            if self._state != "new":
                raise V4ContractError("terminal completion is already recorded")
            event = torch.cuda.Event(blocking=False, enable_timing=False)
            event.record(stream)
            self._event = event
            self._kind = _terminal_frontier_kind(event)
            self._state = "recorded"
            self._assigned.set()

    @property
    def done(self) -> bool:
        if not self._assigned.is_set():
            return False
        with self._lock:
            event = self._event
            state = self._state
            kind = self._kind
        if state == "completed":
            return True
        return bool(event.is_set() if kind == "cpu" else event.query())

    @property
    def assigned(self) -> bool:
        """Whether the terminal has been resolved or bound to an event."""
        return self._assigned.is_set()

    @property
    def failure(self) -> BaseException | None:
        """Return a recorded program failure without waiting for device safety."""
        with self._lock:
            return self._failure

    def wait_on_stream(self, stream: torch.cuda.Stream) -> None:
        """Insert a CUDA dependency without blocking the submitting host thread."""
        if not isinstance(stream, torch.cuda.Stream):
            raise V4ContractError("readiness requires a CUDA stream")
        with self._lock:
            event = self._event
            state = self._state
            kind = self._kind
        if state == "recorded" and kind == "cuda" and hasattr(stream, "wait_event"):
            stream.wait_event(event)
            return
        if not self.done:
            raise V4ContractError(
                "a CPU completion cannot become an asynchronous CUDA dependency"
            )

    def wait_safety(self) -> None:
        """Wait only for terminal safety; do not re-raise a recorded failure."""
        # Assignment and completion are distinct. A CPU producer may signal
        # later; a CUDA producer may replace the placeholder with one recorded
        # event. Waiting for assignment first prevents a lost wakeup on the
        # replaceable placeholder without blocking the issuer.
        self._assigned.wait()
        with self._lock:
            event = self._event
            kind = self._kind
        # torch.cuda.Event.wait() is cudaStreamWaitEvent: it queues a stream
        # dependency and returns at once, so only synchronize() blocks the host.
        if kind == "cuda":
            event.synchronize()
        else:
            event.wait()

    def wait(self) -> None:
        self.wait_safety()
        with self._lock:
            failure = self._failure
        if failure is not None:
            raise failure


@dataclass
class ExecutionSlot:
    """Worker-local A/B backing and execution ownership; never logical state."""
    slot_id: str
    active_data: dict[str, torch.Tensor]
    inactive_data: dict[str, torch.Tensor]
    active_backings: dict[str, torch.Tensor] = field(default_factory=dict)
    inactive_backings: dict[str, torch.Tensor] = field(default_factory=dict)
    data_topology_digest: str | None = None
    input_buffers: dict[str, torch.Tensor] = field(default_factory=dict)
    output_buffers: dict[str, torch.Tensor] = field(default_factory=dict)
    stream: Any | None = None
    allocation_tickets: tuple[Any, ...] = ()
    terminal: TerminalCompletion | None = None
    generation: int = 0
    leased: bool = False
    boxed_frame: Any | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class PublicationCandidate:
    successor_root: str
    output_handle: str
    terminal: TerminalCompletion
    resource_transfer: tuple[Any, ...] = ()


@runtime_checkable
class CertifiedExecutable(Protocol):
    def descriptor(self) -> ProgramPlan: ...
    def resource_bounds(self) -> ResourceBounds: ...
    def prepare_slot(self, slot: ExecutionSlot, plan: ProgramPlan) -> None: ...
    def submit(self, slot: ExecutionSlot, inputs: Mapping[str, Any], terminal_sink: TerminalCompletion) -> Mapping[str, Any]: ...
    def validate_successor(self, slot: ExecutionSlot, outputs: Mapping[str, Any]) -> PublicationCandidate: ...


class V2OracleExecutableAdapter:
    """Explicit oracle adapter.  It cannot publish or become V4 authority."""
    is_v4_authority = False
    def __init__(self, plan: ProgramPlan, implementation: Any) -> None:
        if not callable(implementation):
            raise TypeError("oracle implementation must be callable")
        self._plan, self._implementation = plan, implementation
    def descriptor(self) -> ProgramPlan: return self._plan
    def resource_bounds(self) -> ResourceBounds: return self._plan.resource_bounds
    def prepare_slot(self, slot: ExecutionSlot, plan: ProgramPlan) -> None: del slot, plan
    def submit(self, slot: ExecutionSlot, inputs: Mapping[str, Any], terminal_sink: TerminalCompletion) -> Mapping[str, Any]:
        del slot
        try:
            value = self._implementation(**dict(inputs))
            outputs = value if isinstance(value, Mapping) else {"output": value}
            terminal_sink.succeed()
            return outputs
        except BaseException as exc:
            terminal_sink.fail(exc)
            raise
    def validate_successor(self, slot: ExecutionSlot, outputs: Mapping[str, Any]) -> PublicationCandidate:
        digest = hashlib.sha256(_canonical({"keys": sorted(outputs)})).hexdigest()
        if slot.terminal is None:
            raise V4ContractError("oracle submission has no terminal token")
        return PublicationCandidate(digest, digest, slot.terminal)
