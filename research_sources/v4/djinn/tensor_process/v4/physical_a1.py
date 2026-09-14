"""Canonical measured RING A1 sequence shared by matched comparator arms.

Physical expert, semantic expert, and V4 issuance use this order. They must
not share mutable buffers. Native in-place RING is a separate ceiling.

Readiness is not a physical-driver step. Callers wait the receiver dependency
on the actual lane stream before this function; matched arms share
``MATCHED_INGRESS_READINESS`` through the contract field
``ingress_readiness_policy``. Host pointer commit happens after this function
returns.

The optional witness sink is a preallocated fixed-size record; the disabled
primary path is the same control flow with the sink omitted. Repair and
adoption come from a physical-operation receipt, not driver labels.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Callable

import torch

MATCHED_DRIVER_ID = "djinn-v4-matched-ring-a1-v1"
NATIVE_DRIVER_ID = "djinn-v4-native-ring-a1-v1"
MATCHED_START_EVENT = "after_readiness_before_compiled"
MATCHED_END_EVENT = "after_inactive_adopt_before_host_pointer_commit"
MATCHED_REPAIR = "coalesced_dirty_after_compiled"
MATCHED_ADOPTION = "inactive_double_buffer"
MATCHED_STREAM = "single_lane_stream"
MATCHED_INGRESS_READINESS = "caller_wait_on_lane_before_driver"
MATCHED_BYTE_CATEGORIES = (
    "compiled_delta", "ring_repair_copy", "ring_delta_copy", "metadata_fill",
)
MATCHED_KERNEL_CATEGORIES = (
    "compiled_region", "ring_repair_copy", "ring_delta_copy", "metadata_fill",
)
NATIVE_BYTE_CATEGORIES = (
    "compiled_delta", "in_place_slot_copy", "metadata_fill",
)
NATIVE_KERNEL_CATEGORIES = (
    "compiled_region", "in_place_slot_copy", "metadata_fill",
)
# Measured physical-driver sequence. Ingress readiness is a separate contract.
MATCHED_SEQUENCE = (
    "timing_start",
    "compiled_execution",
    "candidate_repair",
    "ring_adoption",
    "timing_end",
    "semantic_terminal",
)
NATIVE_SEQUENCE = (
    "timing_start",
    "compiled_execution",
    "in_place_slot_copy",
    "timing_end",
    "semantic_terminal",
)
NATIVE_ADOPTION = "in_place_active"
NATIVE_REPAIR = "none"
_MAX_WITNESS_STEPS = 8
_TERMINAL_FRONTIER = "assigned_by_end_of_physical_transition"
TERMINAL_OWNER_RING_PREPARE = "ring_prepare"
TERMINAL_OWNER_DRIVER_CALLBACK = "driver_callback"


class PhysicalA1Error(RuntimeError):
    pass


def _policy_digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


MATCHED_DRIVER_DIGEST = _policy_digest({
    "id": MATCHED_DRIVER_ID,
    "start": MATCHED_START_EVENT,
    "end": MATCHED_END_EVENT,
    "repair": MATCHED_REPAIR,
    "adoption": MATCHED_ADOPTION,
    "stream": MATCHED_STREAM,
    "ingress_readiness": MATCHED_INGRESS_READINESS,
    "sequence": MATCHED_SEQUENCE,
})
NATIVE_DRIVER_DIGEST = _policy_digest({
    "id": NATIVE_DRIVER_ID,
    "repair": NATIVE_REPAIR,
    "adoption": NATIVE_ADOPTION,
    "stream": MATCHED_STREAM,
    "ingress_readiness": MATCHED_INGRESS_READINESS,
    "sequence": NATIVE_SEQUENCE,
})


def stream_identity_class(stream: Any) -> str:
    """Classify the actual lane stream. Dummy objects are not CUDA evidence."""
    if stream is None:
        return "cpu:none"
    cuda_stream_type = getattr(getattr(torch, "cuda", None), "Stream", None)
    if cuda_stream_type is not None and isinstance(stream, cuda_stream_type):
        return "cuda:single-lane"
    raise PhysicalA1Error(
        "CUDA stream evidence requires torch.cuda.Stream; dummy objects are refused"
    )


def timing_flags_agree_with_steps(
    invoked_steps: tuple[str, ...], *, timing_start_recorded: bool,
    timing_end_recorded: bool,
) -> bool:
    has_start = "timing_start" in invoked_steps
    has_end = "timing_end" in invoked_steps
    if has_start != timing_start_recorded or has_end != timing_end_recorded:
        return False
    if timing_start_recorded and (
        not invoked_steps or invoked_steps[0] != "timing_start"
    ):
        return False
    if timing_end_recorded:
        try:
            end_index = invoked_steps.index("timing_end")
        except ValueError:
            return False
        if end_index + 1 >= len(invoked_steps):
            return False
        if invoked_steps[end_index + 1] != "semantic_terminal":
            return False
        if invoked_steps[-1] != "semantic_terminal":
            return False
    return True


@dataclass(frozen=True)
class PhysicalOperationReceipt:
    """Observed repair/adoption from the physical successor writes."""

    repair_policy: str
    adoption_policy: str
    measured_byte_categories: tuple[str, ...]
    measured_kernel_categories: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.repair_policy) is not str or not self.repair_policy:
            raise PhysicalA1Error("physical operation omitted repair policy")
        if type(self.adoption_policy) is not str or not self.adoption_policy:
            raise PhysicalA1Error("physical operation omitted adoption policy")
        if (
            type(self.measured_byte_categories) is not tuple
            or type(self.measured_kernel_categories) is not tuple
        ):
            raise PhysicalA1Error("physical operation categories must be tuples")


_MATCHED_PHYSICAL_OPERATION_RECEIPT = PhysicalOperationReceipt(
    repair_policy=MATCHED_REPAIR,
    adoption_policy=MATCHED_ADOPTION,
    measured_byte_categories=MATCHED_BYTE_CATEGORIES,
    measured_kernel_categories=MATCHED_KERNEL_CATEGORIES,
)


def matched_physical_operation_receipt() -> PhysicalOperationReceipt:
    return _MATCHED_PHYSICAL_OPERATION_RECEIPT


@dataclass(frozen=True)
class PhysicalTransitionWitness:
    """Fixed-size evidence emitted by one bound-driver invocation."""

    driver_digest: str
    package_digest: str
    plan_digest: str
    representation: str
    slot_topology_digest: str
    candidate_repair_policy: str
    stream_policy: str
    stream_identity: str
    start_event_placement: str
    end_event_placement: str
    adoption_policy: str
    input_ownership: str
    output_ownership: str
    measured_byte_categories: tuple[str, ...]
    measured_kernel_categories: tuple[str, ...]
    invoked_steps: tuple[str, ...]
    semantic_terminal_count: int
    timing_start_recorded: bool
    timing_end_recorded: bool
    ingress_readiness_policy: str
    attempt_generation: int
    terminal_assigned_count: int
    terminal_assigned_before_verification: bool
    terminal_owner: str
    terminal_frontier: str
    terminal_object_identity_preserved: bool

    def __post_init__(self) -> None:
        if self.semantic_terminal_count != 1 or self.terminal_assigned_count != 1:
            raise PhysicalA1Error("zero or multiple semantic terminal frontiers")
        if type(self.invoked_steps) is not tuple or not self.invoked_steps:
            raise PhysicalA1Error("invocation steps are required")
        if self.invoked_steps.count("semantic_terminal") != 1:
            raise PhysicalA1Error("zero or multiple semantic terminal frontiers")
        if self.terminal_frontier != _TERMINAL_FRONTIER:
            raise PhysicalA1Error("terminal frontier is not assigned")

    def invariant_key(self) -> tuple[Any, ...]:
        """Fields that must be identical across successful measurement attempts.

        ``attempt_generation`` is excluded because it binds one attempt. Byte and
        kernel categories name completed software operations on the receipt, not
        a hardware profiler. ``terminal_owner`` is stable within one arm; it is
        not compared across physical, semantic, and V4 arms.
        """
        return (
            self.driver_digest,
            self.package_digest,
            self.plan_digest,
            self.representation,
            self.slot_topology_digest,
            self.candidate_repair_policy,
            self.stream_policy,
            self.stream_identity,
            self.start_event_placement,
            self.end_event_placement,
            self.adoption_policy,
            self.input_ownership,
            self.output_ownership,
            self.measured_byte_categories,
            self.measured_kernel_categories,
            self.invoked_steps,
            self.semantic_terminal_count,
            self.timing_start_recorded,
            self.timing_end_recorded,
            self.ingress_readiness_policy,
            self.terminal_assigned_count,
            self.terminal_assigned_before_verification,
            self.terminal_owner,
            self.terminal_frontier,
            self.terminal_object_identity_preserved,
        )


class PhysicalTransitionWitnessSink:
    """Preallocated step record. Reset and reuse; do not hash per transition."""

    __slots__ = (
        "driver_digest", "package_digest", "plan_digest", "representation",
        "slot_topology_digest", "candidate_repair_policy", "stream_policy",
        "stream_identity", "start_event_placement", "end_event_placement",
        "adoption_policy", "input_ownership", "output_ownership",
        "measured_byte_categories", "measured_kernel_categories",
        "ingress_readiness_policy", "attempt_generation",
        "_steps", "_count", "_terminal_count", "_start", "_end",
        "_terminal_assigned_before", "_terminal_owner",
        "_terminal_identity_preserved",
    )

    def __init__(self) -> None:
        self._steps = [""] * _MAX_WITNESS_STEPS
        self.reset()

    def reset(
        self, *, driver_digest: str = MATCHED_DRIVER_DIGEST,
        package_digest: str = "", plan_digest: str = "",
        representation: str = "", slot_topology_digest: str = "",
        candidate_repair_policy: str = MATCHED_REPAIR,
        stream_policy: str = MATCHED_STREAM, stream_identity: str = "",
        start_event_placement: str = MATCHED_START_EVENT,
        end_event_placement: str = MATCHED_END_EVENT,
        adoption_policy: str = MATCHED_ADOPTION,
        input_ownership: str = "receiver_owned_ingress",
        output_ownership: str = "independent_output_lease",
        measured_byte_categories: tuple[str, ...] = MATCHED_BYTE_CATEGORIES,
        measured_kernel_categories: tuple[str, ...] = MATCHED_KERNEL_CATEGORIES,
        ingress_readiness_policy: str = MATCHED_INGRESS_READINESS,
        attempt_generation: int = 0,
    ) -> None:
        self.driver_digest = driver_digest
        self.package_digest = package_digest
        self.plan_digest = plan_digest
        self.representation = representation
        self.slot_topology_digest = slot_topology_digest
        self.candidate_repair_policy = candidate_repair_policy
        self.stream_policy = stream_policy
        self.stream_identity = stream_identity
        self.start_event_placement = start_event_placement
        self.end_event_placement = end_event_placement
        self.adoption_policy = adoption_policy
        self.input_ownership = input_ownership
        self.output_ownership = output_ownership
        self.measured_byte_categories = measured_byte_categories
        self.measured_kernel_categories = measured_kernel_categories
        self.ingress_readiness_policy = ingress_readiness_policy
        self.attempt_generation = attempt_generation
        self._count = 0
        self._terminal_count = 0
        self._start = False
        self._end = False
        self._terminal_assigned_before = False
        self._terminal_owner = TERMINAL_OWNER_DRIVER_CALLBACK
        self._terminal_identity_preserved = False
        for index in range(_MAX_WITNESS_STEPS):
            self._steps[index] = ""

    def note(self, step: str) -> None:
        if self._count >= _MAX_WITNESS_STEPS:
            raise PhysicalA1Error("physical-transition witness overflowed")
        self._steps[self._count] = step
        self._count += 1
        if step == "semantic_terminal":
            self._terminal_count += 1
        elif step == "timing_start":
            self._start = True
        elif step == "timing_end":
            self._end = True

    def record_terminal_frontier(
        self, *, assigned_before: bool, owner: str, identity_preserved: bool,
    ) -> None:
        self._terminal_assigned_before = assigned_before
        self._terminal_owner = owner
        self._terminal_identity_preserved = identity_preserved

    def freeze(self) -> PhysicalTransitionWitness:
        return PhysicalTransitionWitness(
            driver_digest=self.driver_digest,
            package_digest=self.package_digest,
            plan_digest=self.plan_digest,
            representation=self.representation,
            slot_topology_digest=self.slot_topology_digest,
            candidate_repair_policy=self.candidate_repair_policy,
            stream_policy=self.stream_policy,
            stream_identity=self.stream_identity,
            start_event_placement=self.start_event_placement,
            end_event_placement=self.end_event_placement,
            adoption_policy=self.adoption_policy,
            input_ownership=self.input_ownership,
            output_ownership=self.output_ownership,
            measured_byte_categories=self.measured_byte_categories,
            measured_kernel_categories=self.measured_kernel_categories,
            invoked_steps=tuple(self._steps[index] for index in range(self._count)),
            semantic_terminal_count=self._terminal_count,
            timing_start_recorded=self._start,
            timing_end_recorded=self._end,
            ingress_readiness_policy=self.ingress_readiness_policy,
            attempt_generation=self.attempt_generation,
            terminal_assigned_count=self._terminal_count,
            terminal_assigned_before_verification=self._terminal_assigned_before,
            terminal_owner=self._terminal_owner,
            terminal_frontier=_TERMINAL_FRONTIER,
            terminal_object_identity_preserved=self._terminal_identity_preserved,
        )


class PhysicalWitnessAccumulator:
    """Fixed-size per-arm attempt ledger. No unbounded log on the primary path."""

    __slots__ = (
        "expected_measurement_samples", "expected_physical_successes",
        "observed_attempts", "observed_warmup", "observed_measurement",
        "observed_replay", "observed_failed", "observed_physical_successes",
        "observed_measurement_successes", "first_canonical_witness",
        "first_invariant_key",
        "mismatch", "missing_witness", "stale_witness", "generation",
        "bound_request_id", "bound_attempt_kind",
    )

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.expected_measurement_samples = 0
        self.expected_physical_successes = 0
        self.observed_attempts = 0
        self.observed_warmup = 0
        self.observed_measurement = 0
        self.observed_replay = 0
        self.observed_failed = 0
        self.observed_physical_successes = 0
        self.observed_measurement_successes = 0
        self.first_canonical_witness = None
        self.first_invariant_key = None
        self.mismatch = None
        self.missing_witness = False
        self.stale_witness = False
        self.generation = 0
        self.bound_request_id = ""
        self.bound_attempt_kind = ""

    def begin_attempt(
        self, *, kind: str, generation: int, request_id: str = "",
    ) -> None:
        self.observed_attempts += 1
        self.generation = generation
        self.bound_request_id = request_id
        self.bound_attempt_kind = kind

    def record_replay(self) -> None:
        self.observed_replay += 1

    def record_success(self, witness: PhysicalTransitionWitness, *, kind: str) -> None:
        if not isinstance(witness, PhysicalTransitionWitness):
            self.missing_witness = True
            self.mismatch = "missing witness"
            return
        if witness.attempt_generation != self.generation:
            self.stale_witness = True
            self.mismatch = "attempt/request binding"
            return
        if kind == "warmup":
            self.observed_warmup += 1
            self.observed_physical_successes += 1
            return
        if kind != "measurement":
            self.mismatch = "unrecognized attempt kind"
            return
        self.observed_measurement += 1
        self.observed_physical_successes += 1
        self.observed_measurement_successes += 1
        key = witness.invariant_key()
        if self.first_canonical_witness is None:
            self.first_canonical_witness = witness
            self.first_invariant_key = key
            return
        if self.first_invariant_key != key:
            self.mismatch = "canonical witness invariant drifted across attempts"

    def record_failure(self, leftover_witness: PhysicalTransitionWitness | None) -> None:
        self.observed_failed += 1
        if leftover_witness is not None:
            self.stale_witness = True
            self.mismatch = "stale witness after failed attempt"

    def prove_reconciled(
        self, *, expected_measurement_samples: int,
        expected_physical_successes: int | None = None,
        require_canonical: tuple[str, ...] | None = MATCHED_SEQUENCE,
    ) -> PhysicalTransitionWitness:
        if self.mismatch:
            raise PhysicalA1Error(self.mismatch)
        if self.missing_witness:
            raise PhysicalA1Error("physical execution omitted a witness")
        if self.stale_witness:
            raise PhysicalA1Error("stale witness after failed attempt")
        if self.observed_measurement_successes != expected_measurement_samples:
            raise PhysicalA1Error(
                "witness counts do not reconcile with measurement samples"
            )
        if (
            expected_physical_successes is not None
            and self.observed_physical_successes != expected_physical_successes
        ):
            raise PhysicalA1Error(
                "witness counts do not reconcile with physical executions"
            )
        witness = self.first_canonical_witness
        if not isinstance(witness, PhysicalTransitionWitness):
            raise PhysicalA1Error("arm omitted an invocation witness")
        if require_canonical is not None and witness.invoked_steps != require_canonical:
            raise PhysicalA1Error(
                "invoked steps differ from the canonical measured sequence"
            )
        return witness


def _note(sink: PhysicalTransitionWitnessSink | None, step: str) -> None:
    if sink is not None:
        sink.note(step)


def execute_matched_ring_a1(
    *, measure: bool, stream: Any, start: Any, end: Any,
    compiled_execution: Callable[[], None],
    successor_writes: Callable[[], PhysicalOperationReceipt],
    record_terminal: Callable[[], None],
    terminal: Any,
    sink: PhysicalTransitionWitnessSink | None = None,
) -> PhysicalOperationReceipt:
    if sink is not None:
        sink.stream_identity = stream_identity_class(stream)
    if measure and start is not None and stream is not None:
        start.record(stream)
        _note(sink, "timing_start")
    compiled_execution()
    _note(sink, "compiled_execution")
    receipt = successor_writes()
    if not isinstance(receipt, PhysicalOperationReceipt):
        raise PhysicalA1Error("physical operation omitted a receipt")
    if (
        receipt.repair_policy != MATCHED_REPAIR
        or receipt.adoption_policy != MATCHED_ADOPTION
        or receipt.measured_byte_categories != MATCHED_BYTE_CATEGORIES
        or receipt.measured_kernel_categories != MATCHED_KERNEL_CATEGORIES
    ):
        raise PhysicalA1Error("physical operation receipt does not match matched RING A1")
    if sink is not None:
        if receipt.repair_policy != sink.candidate_repair_policy:
            raise PhysicalA1Error("repair receipt differs from bound contract")
        if receipt.adoption_policy != sink.adoption_policy:
            raise PhysicalA1Error("adoption receipt differs from bound contract")
        sink.measured_byte_categories = receipt.measured_byte_categories
        sink.measured_kernel_categories = receipt.measured_kernel_categories
        sink.candidate_repair_policy = receipt.repair_policy
        sink.adoption_policy = receipt.adoption_policy
    _note(sink, "candidate_repair")
    _note(sink, "ring_adoption")
    if measure and end is not None and stream is not None:
        end.record(stream)
        _note(sink, "timing_end")
    assigned_before = bool(getattr(terminal, "assigned", False))
    terminal_identity = terminal
    try:
        record_terminal()
    except Exception as exc:
        if assigned_before and "already recorded" in str(exc):
            raise PhysicalA1Error(
                "multiple semantic terminal frontiers"
            ) from exc
        raise
    if terminal is not terminal_identity:
        raise PhysicalA1Error("terminal object identity was not preserved")
    if not bool(getattr(terminal, "assigned", False)):
        raise PhysicalA1Error("zero semantic terminal frontiers")
    owner = (
        TERMINAL_OWNER_RING_PREPARE if assigned_before
        else TERMINAL_OWNER_DRIVER_CALLBACK
    )
    if sink is not None:
        sink.record_terminal_frontier(
            assigned_before=assigned_before, owner=owner,
            identity_preserved=True,
        )
    _note(sink, "semantic_terminal")
    return receipt


__all__ = [
    "MATCHED_ADOPTION", "MATCHED_BYTE_CATEGORIES", "MATCHED_DRIVER_DIGEST",
    "MATCHED_DRIVER_ID", "MATCHED_END_EVENT", "MATCHED_INGRESS_READINESS",
    "MATCHED_KERNEL_CATEGORIES", "MATCHED_REPAIR", "MATCHED_SEQUENCE",
    "MATCHED_START_EVENT", "MATCHED_STREAM", "NATIVE_ADOPTION",
    "NATIVE_BYTE_CATEGORIES", "NATIVE_DRIVER_DIGEST", "NATIVE_DRIVER_ID",
    "NATIVE_KERNEL_CATEGORIES", "NATIVE_REPAIR", "NATIVE_SEQUENCE",
    "TERMINAL_OWNER_DRIVER_CALLBACK", "TERMINAL_OWNER_RING_PREPARE",
    "PhysicalA1Error", "PhysicalOperationReceipt", "PhysicalTransitionWitness",
    "PhysicalTransitionWitnessSink", "PhysicalWitnessAccumulator",
    "execute_matched_ring_a1", "matched_physical_operation_receipt",
    "stream_identity_class", "timing_flags_agree_with_steps",
]
