"""Authority-subordinate, fixed-slab V4 RING residency.

Each process owns two capacity-sized physical generations allocated at bind.
Only touched token blocks are repaired in the inactive generation before a
delta is written. Publication swaps the active generation descriptor; abort
marks touched blocks dirty for bounded repair on the next attempt. No Data
allocation occurs after bind and the authoritative generation is never
mutated by a candidate.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
import hashlib
import threading
from types import MappingProxyType
from typing import Any, Mapping

import torch

from ...core.continuation_bundle import (
    ContinuationBundle, restore_continuation, validate_continuation,
)
from ..resources import (
    DeviceResourceLedger, PreparedResourceTransfer, ResourceLease,
)
from .backend import LeasePolicy, PreparedPhysicalCommit, V4RepresentationBackend
from .certification import BoundInputView, CertifiedTorchExecutable
from .contract import (
    ExecutableKind, ExecutionSlot, LifecycleTier, ProgramPlan,
    RepresentationKind, TerminalCompletion, V4ContractError,
)
from .representations import Extent
from .profiling import NVTX_ENABLED, causal_range
from .transaction import (
    AttemptPermit, PhysicalRootHandle, ProcessSnapshot, causal_successor_root,
)
from .state_identity import ring_allocation_witness_digest


class RingV4Error(V4ContractError):
    pass


class ContiguousKVAttentionTransition(torch.nn.Module):
    """One-token attention over the predecessor and the private append delta.

    The current token's K/V is part of causal self-attention.  Keep the two
    score populations separate so the compiled graph never reconstructs or
    concatenates a logical cache merely to consume the ring representation.
    """

    def forward(
        self, storage: torch.Tensor, metadata: torch.Tensor,
        query: torch.Tensor, delta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Keep the online softmax state in FP32 even when KV and query are
        # FP16/BF16.  Casting only the final result retains the caller ABI
        # while preventing low-precision max/sum accumulation from becoming a
        # representation-dependent numerical policy.
        accumulation_dtype = (
            torch.float64 if query.dtype is torch.float64 else torch.float32
        )
        query_fp32 = query.to(accumulation_dtype)
        keys = storage[:, 0].to(accumulation_dtype)
        values = storage[:, 1].to(accumulation_dtype)
        scores = (
            (keys * query_fp32.unsqueeze(0)).sum(dim=-1)
            * (query_fp32.shape[-1] ** -0.5)
        )
        # ``metadata[0]`` is the next physical write position.  Once the
        # fixed backing has wrapped, live logical position zero begins at
        # ``head - length`` rather than physical offset zero.  Attention is
        # permutation-invariant here, but the validity mask is not: it must
        # select exactly the private logical cache and never stale backing.
        capacity = storage.shape[0]
        physical_positions = torch.arange(capacity, device=storage.device)
        logical_start = torch.remainder(metadata[0] - metadata[1], capacity)
        logical_positions = torch.remainder(
            physical_positions - logical_start, capacity,
        )
        valid = logical_positions < metadata[1]
        scores = torch.where(valid.unsqueeze(-1), scores, -torch.inf)
        predecessor_max = scores.amax(dim=0)
        predecessor_weights = torch.where(
            valid.unsqueeze(-1),
            torch.exp(scores - predecessor_max.unsqueeze(0)),
            0.0,
        )
        predecessor_sum = predecessor_weights.sum(dim=0)
        predecessor_value = (
            predecessor_weights.unsqueeze(-1) * values
        ).sum(dim=0)

        delta_keys = delta[:, 0].to(accumulation_dtype)
        delta_values = delta[:, 1].to(accumulation_dtype)
        delta_scores = (
            (delta_keys * query_fp32.unsqueeze(0)).sum(dim=-1)
            * (query_fp32.shape[-1] ** -0.5)
        )
        delta_max = delta_scores.amax(dim=0)
        merged_max = torch.maximum(predecessor_max, delta_max)
        predecessor_scale = torch.where(
            torch.isfinite(predecessor_max),
            torch.exp(predecessor_max - merged_max),
            0.0,
        )
        delta_weights = torch.exp(delta_scores - merged_max.unsqueeze(0))
        merged_value = (
            predecessor_value * predecessor_scale.unsqueeze(-1)
            + (delta_weights.unsqueeze(-1) * delta_values).sum(dim=0)
        )
        merged_sum = predecessor_sum * predecessor_scale + delta_weights.sum(dim=0)
        attention = (merged_value / merged_sum.unsqueeze(-1)).to(query.dtype)
        return attention, delta


_SEALED_RING_AUTHORITY = object()
_BOUND_RING_REGION_AUTHORITY = object()


class CertifiedRingDelta:
    """Immutable request-bound output of one sealed ring producer."""

    __slots__ = (
        "plan_digest", "request_digest", "producer_digest", "value", "outputs",
        "terminal", "slot", "_tensor_id", "_tensor_version", "_authority",
    )

    def __init__(
        self, *, plan_digest: str, request_digest: str, producer_digest: str,
        value: torch.Tensor, outputs: Mapping[str, Any],
        terminal: TerminalCompletion, slot: ExecutionSlot, authority: object,
    ) -> None:
        if authority is not _SEALED_RING_AUTHORITY:
            raise RingV4Error("ring deltas can only be minted by a sealed producer")
        object.__setattr__(self, "plan_digest", plan_digest)
        object.__setattr__(self, "request_digest", request_digest)
        object.__setattr__(self, "producer_digest", producer_digest)
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "outputs", MappingProxyType(dict(outputs)))
        object.__setattr__(self, "terminal", terminal)
        object.__setattr__(self, "slot", slot)
        object.__setattr__(self, "_tensor_id", id(value))
        object.__setattr__(self, "_tensor_version", int(value._version))
        object.__setattr__(self, "_authority", authority)

    def __setattr__(self, name: str, value: Any) -> None:
        del name, value
        raise AttributeError("certified ring delta receipts are immutable")

    def validate(self, *, permit: AttemptPermit, plan: ProgramPlan) -> None:
        if self._authority is not _SEALED_RING_AUTHORITY:
            raise RingV4Error("ring delta receipt authority changed")
        if self.plan_digest != plan.plan_digest or permit.plan_digest != self.plan_digest:
            raise RingV4Error("ring delta was produced for another plan")
        if self.request_digest != permit.request_digest:
            raise RingV4Error("ring delta was produced for another request")
        if self.terminal.failure is not None or self.terminal.done:
            raise RingV4Error("ring producer terminal is not deferred and successful")
        if id(self.value) != self._tensor_id or int(self.value._version) != self._tensor_version:
            raise RingV4Error("sealed ring delta changed before private adoption")


class _BoundRingRegion:
    """Opaque, one-shot binding of a sealed region to private live state.

    This is deliberately not a public execution API.  The arena mints it only
    after claiming the process's in-flight execution entry; its sole consumer
    is the lane's specialized issuance strategy.  In particular, a caller
    cannot supply ``storage`` or ``metadata`` and cannot use this object to
    publish a logical successor.
    """

    __slots__ = (
        "permit", "predecessor", "plan", "producer", "slot", "inputs",
        "_execution_key", "_state", "_authority", "_submitted",
    )

    def __init__(
        self, *, permit: AttemptPermit, predecessor: ProcessSnapshot,
        plan: ProgramPlan, producer: "CertifiedRingDeltaProducer",
        slot: ExecutionSlot, inputs: Mapping[str, Any], execution_key: tuple[str, str],
        state: Any, authority: object,
    ) -> None:
        if authority is not _BOUND_RING_REGION_AUTHORITY:
            raise RingV4Error("bound ring regions are arena-private")
        self.permit = permit
        self.predecessor = predecessor
        self.plan = plan
        self.producer = producer
        self.slot = slot
        if isinstance(inputs, BoundInputView):
            inputs.seal()
            self.inputs = inputs
        else:
            self.inputs = MappingProxyType(dict(inputs))
        self._execution_key = execution_key
        self._state = state
        self._authority = authority
        self._submitted = False


class CertifiedRingDeltaProducer:
    """State-free AOT executable with one sealed ring-delta output port."""

    def __init__(
        self, *, executable: CertifiedTorchExecutable, delta_output_name: str,
    ) -> None:
        if not isinstance(executable, CertifiedTorchExecutable):
            raise RingV4Error("ring producer must be a sealed V4 AOT artifact")
        plan = executable.descriptor()
        if (
            plan.representation is not RepresentationKind.RING
            or plan.executable_kind is not ExecutableKind.INFERENCE_EFFECT
        ):
            raise RingV4Error("sealed artifact is not a RING inference effect")
        if type(delta_output_name) is not str or not delta_output_name:
            raise RingV4Error("ring delta output name is required")
        if delta_output_name not in executable.manifest.output_names:
            raise RingV4Error("ring delta is absent from the sealed output ABI")
        delta_port = next(
            (port for port in executable.manifest.output_ports
             if port.name == delta_output_name),
            None,
        )
        if plan.max_delta_records is not None and (
            delta_port is None
            or not delta_port.shape
            or delta_port.shape[0] != plan.max_delta_records
        ):
            raise RingV4Error(
                "sealed ring delta record count differs from the admitted plan"
            )
        self._executable = executable
        self._plan = plan
        self._delta_output_name = delta_output_name
        digest = hashlib.sha256()
        digest.update(b"djinn/v4/sealed-ring-producer/v1\0")
        digest.update(plan.plan_digest.encode("ascii"))
        digest.update(executable.manifest.digest.encode("ascii"))
        digest.update(delta_output_name.encode("utf-8"))
        self.producer_digest = digest.hexdigest()

    @property
    def plan(self) -> ProgramPlan:
        return self._plan

    @property
    def input_names(self) -> tuple[str, ...]:
        return self._executable.input_names

    @property
    def executable(self) -> CertifiedTorchExecutable:
        """The sealed artifact owned by this producer.

        The async runtime uses object identity here to ensure a specialized
        issuance strategy cannot substitute a different artifact that merely
        advertises the same plan digest.
        """
        return self._executable

    def produce(
        self, *, permit: AttemptPermit, plan: ProgramPlan, slot: ExecutionSlot,
        inputs: Mapping[str, Any],
    ) -> CertifiedRingDelta:
        if plan.plan_digest != self._plan.plan_digest or permit.plan_digest != plan.plan_digest:
            raise RingV4Error("ring producer plan or permit drift")
        terminal = slot.terminal
        if terminal is None:
            terminal = TerminalCompletion()
        elif not isinstance(terminal, TerminalCompletion):
            raise RingV4Error("ring producer slot carries an invalid terminal")
        elif terminal.done or terminal.failure is not None:
            raise RingV4Error("ring producer terminal is already resolved")
        slot.terminal = terminal
        try:
            self._executable.prepare_slot(slot, plan)
            if NVTX_ENABLED:
                with causal_range("djinn.v4.compiled.region_submit"):
                    produced = self._executable._submit_deferred_terminal(
                        slot, inputs, terminal,
                    )
            else:
                produced = self._executable._submit_deferred_terminal(
                    slot, inputs, terminal,
                )
            value = produced.get(self._delta_output_name)
            if not torch.is_tensor(value):
                raise RingV4Error("sealed ring delta output must be a tensor")
            outputs = {
                name: member for name, member in produced.items()
                if name != self._delta_output_name
            }
            _validate_owned_public_outputs(
                outputs=outputs, protected_inputs=inputs,
                protected_delta=value,
            )
            return CertifiedRingDelta(
                plan_digest=plan.plan_digest, request_digest=permit.request_digest,
                producer_digest=self.producer_digest, value=value, outputs=outputs,
                terminal=terminal, slot=slot, authority=_SEALED_RING_AUTHORITY,
            )
        except BaseException as exc:
            if terminal.failure is None and not terminal.done:
                if slot.stream is None:
                    terminal.fail(exc)
                else:
                    terminal.fail_after_cuda(stream=slot.stream, error=exc)
            raise


def _validate_owned_public_outputs(
    *, outputs: Mapping[str, Any], protected_inputs: Mapping[str, Any],
    protected_delta: torch.Tensor,
) -> None:
    """Require replayable outputs to own disjoint exact allocations."""
    protected = {
        int(value.untyped_storage()._cdata)
        for value in protected_inputs.values() if isinstance(value, torch.Tensor)
    }
    protected.add(int(protected_delta.untyped_storage()._cdata))
    observed: set[int] = set()
    for name, value in outputs.items():
        if not isinstance(value, torch.Tensor):
            raise RingV4Error(f"ring output {name!r} is not a tensor")
        storage = value.untyped_storage()
        identity = int(storage._cdata)
        if (
            value._base is not None
            or value.storage_offset() != 0
            or not value.is_contiguous()
            or storage.nbytes() != value.nbytes
        ):
            raise RingV4Error(
                f"ring output {name!r} does not own its exact allocation"
            )
        if identity in protected:
            raise RingV4Error(f"ring output {name!r} aliases protected storage")
        if identity in observed:
            raise RingV4Error("ring outputs share mutable storage")
        observed.add(identity)


@dataclass(frozen=True)
class RingCandidate:
    process_id: str
    predecessor: ProcessSnapshot
    successor: ProcessSnapshot
    extents: tuple[Extent, ...]
    appended_bytes: int
    candidate_lease: ResourceLease | None
    terminal: TerminalCompletion
    physical_commit: PreparedPhysicalCommit
    lease_policies: tuple[LeasePolicy, ...]


@dataclass(frozen=True)
class _RingState:
    capacity: int
    block_records: int
    head: int
    length: int
    backings: tuple[torch.Tensor, torch.Tensor]
    active_index: int
    dirty_blocks: tuple[int, ...]
    causal_root: str
    content_root: str
    version: int
    topology_digest: str
    slot_epoch: int
    resource_leases: tuple[ResourceLease, ...]
    lease_policies: tuple[LeasePolicy, ...]
    metadata: torch.Tensor | None
    absolute_position: int | None


@dataclass(frozen=True)
class _PreparedRing:
    process_id: str
    candidate: RingCandidate
    state: _RingState
    predecessor_active: torch.Tensor
    predecessor_active_version: int
    candidate_backing: torch.Tensor
    candidate_backing_version: int
    touched_blocks: tuple[int, ...]


@dataclass(frozen=True)
class _ExecutingRing:
    permit: AttemptPermit
    state: _RingState
    produced: CertifiedRingDelta | None


class RingResidencyArena(V4RepresentationBackend):
    """Stable A/B capacity slabs partitioned into fixed token blocks."""

    representation = RepresentationKind.RING
    requires_physical_commit = True

    def __init__(
        self, *, worker_epoch: str = "worker-0",
        arena_class_id: str = "ring-fixed-ab-v3",
        ledger: DeviceResourceLedger | None = None,
    ) -> None:
        if not worker_epoch or not arena_class_id:
            raise ValueError("worker and arena identities are required")
        self.backend_id = f"{arena_class_id}:{worker_epoch}"
        self._worker_epoch = worker_epoch
        self._arena_class_id = arena_class_id
        self._ledger = ledger
        self._state: dict[str, _RingState] = {}
        self._pending: dict[int, _PreparedRing] = {}
        self._executing: dict[tuple[str, str], _ExecutingRing] = {}
        self._released: set[tuple[str, str, int, int]] = set()
        # slot_epoch restarts at 0 on every bind, so it cannot separate two
        # generations of one slot. This survives the release that pops _state,
        # which is what keeps a repeated release of one snapshot a no-op.
        self._bind_generation = 0
        self._slot_generation: dict[str, int] = {}
        self._lock = threading.RLock()
        self._delta_written_bytes = 0
        self._metadata_written_bytes = 0
        self._repair_copied_bytes = 0
        self._data_allocations = 0
        self._repair_copy_launches = 0
        self._delta_write_launches = 0

    @property
    def delta_allocated_bytes(self) -> int:
        """Steady-state Data allocations; retained for the old census API."""
        return 0

    @property
    def delta_written_bytes(self) -> int:
        with self._lock:
            return self._delta_written_bytes

    def allocation_counters(self) -> Mapping[str, int]:
        with self._lock:
            return {
                "data_allocations": self._data_allocations,
                "delta_allocated_bytes": 0,
                "delta_written_bytes": self._delta_written_bytes,
                "metadata_written_bytes": self._metadata_written_bytes,
                "repair_copied_bytes": self._repair_copied_bytes,
                "repair_copy_launches": self._repair_copy_launches,
                "delta_write_launches": self._delta_write_launches,
            }

    def custody_census(self) -> Mapping[str, int]:
        with self._lock:
            return {
                "pending_candidates": len(self._pending),
                "inflight_executions": len(self._executing),
            }

    def execution_device(self, snapshot: ProcessSnapshot) -> torch.device:
        _process_id, state = self._require_by_snapshot(snapshot)
        return state.backings[state.active_index].device

    def physical_identity(self, snapshot: ProcessSnapshot) -> Mapping[str, Any]:
        """Immutable public configuration evidence, never live state custody."""
        _process_id, state = self._require_by_snapshot(snapshot)
        return {
            "schema": "djinn-v4-ring-physical-identity-v1",
            "capacity": state.capacity,
            "block_records": state.block_records,
            "topology_digest": state.topology_digest,
            "device": str(state.backings[state.active_index].device),
            "state_content_digest": state.content_root,
            "state_allocation_witness_digest": ring_allocation_witness_digest(
                state.backings[state.active_index], head=state.head,
                length=state.length, block_records=state.block_records,
            ),
            **(
                {"absolute_position": state.absolute_position}
                if state.absolute_position is not None else {}
            ),
        }

    def audit_logical_state(self, snapshot: ProcessSnapshot) -> Mapping[str, Any]:
        """Return an owned CPU oracle image outside an execution interval."""
        with self._lock:
            process_id, state = self._require_by_snapshot(snapshot)
            if (
                any(item.process_id == process_id for item in self._pending.values())
                or any(key[0] == process_id for key in self._executing)
            ):
                raise RingV4Error("cannot audit RING state while work is in flight")
            start = (state.head - state.length) % state.capacity
            positions = tuple(
                (start + offset) % state.capacity for offset in range(state.length)
            )
            active = state.backings[state.active_index]
            if positions:
                index = torch.tensor(positions, dtype=torch.int64, device=active.device)
                records = active.index_select(0, index).detach().cpu().clone()
            else:
                records = active[:0].detach().cpu().clone()
            return {
                "records": records, "head": state.head, "length": state.length,
                "logical_version": state.version,
                "topology_digest": state.topology_digest,
                "absolute_position": state.absolute_position,
            }

    @staticmethod
    def topology_digest_for(
        *, capacity: int, dtype: torch.dtype,
        tail_shape: tuple[int, ...] = (), block_records: int = 1,
        stable_device_metadata: bool = False, absolute_position: bool = False,
    ) -> str:
        if type(block_records) is not int or block_records < 1:
            raise RingV4Error("ring block size must be positive")
        identity = (
            f"ring/fixed-ab-v4:{capacity}:{block_records}:"
            f"{int(stable_device_metadata)}:{dtype}:{tuple(tail_shape)}"
        )
        if absolute_position:
            if not stable_device_metadata:
                raise RingV4Error("absolute position requires stable device metadata")
            identity += ":absolute-position-padded-v2"
        return hashlib.sha256(identity.encode()).hexdigest()

    def bind(
        self, *, process_id: str, plan: ProgramPlan,
        bundle: ContinuationBundle, capacity: int,
        tensor_name: str = "cache", device: torch.device | str = "cpu",
        block_records: int = 1,
        stable_device_metadata: bool = False,
        initial_absolute_position: int | None = None,
    ) -> ProcessSnapshot:
        if plan.representation is not self.representation:
            raise RingV4Error("ring arena requires a RING plan")
        if type(capacity) is not int or capacity < 1:
            raise RingV4Error("ring capacity must be positive")
        if type(block_records) is not int or block_records < 1:
            raise RingV4Error("ring block size must be positive")
        validate_continuation(bundle)
        if len(bundle.tensors) != 1 or bundle.tensors[0].get("name") != tensor_name:
            raise RingV4Error("ring seed must contain exactly its cache tensor")
        # Decode durable bytes on CPU. Restoring directly to CUDA would create
        # an un-ticketed temporary allocation before ACTIVE_DATA admission.
        target_device = torch.device(device)
        tensors, _metadata = restore_continuation(
            bundle, device=torch.device("cpu"),
        )
        if tensor_name not in tensors or not torch.is_tensor(tensors[tensor_name]):
            raise RingV4Error("ring seed tensor is missing")
        source = tensors[tensor_name]
        if source.ndim < 1 or source.shape[0] > capacity:
            raise RingV4Error("ring seed exceeds capacity")
        if (
            not source.is_contiguous() or source.storage_offset() != 0
            or source.untyped_storage().nbytes()
            != int(source.numel() * source.element_size())
        ):
            raise RingV4Error("ring seed must own one dense allocation")
        if initial_absolute_position is not None and (
            type(initial_absolute_position) is not int
            or initial_absolute_position < int(source.shape[0])
        ):
            raise RingV4Error("ring absolute position precedes its live cache")
        if initial_absolute_position is not None and not stable_device_metadata:
            raise RingV4Error("ring absolute position requires stable device metadata")
        row_elements = 1
        for extent in source.shape[1:]:
            row_elements *= int(extent)
        slab_bytes = 2 * capacity * row_elements * source.element_size()
        physical_metadata_fields = 4 if initial_absolute_position is not None else 2
        metadata_bytes = 2 * physical_metadata_fields * 8 if stable_device_metadata else 0
        active_bytes = slab_bytes + metadata_bytes
        if active_bytes > plan.resource_bounds.active_data_bytes:
            raise RingV4Error("ring A/B slabs exceed the admitted ACTIVE_DATA bound")
        topology = self.topology_digest_for(
            capacity=capacity, dtype=source.dtype,
            tail_shape=tuple(source.shape[1:]), block_records=block_records,
            stable_device_metadata=stable_device_metadata,
            absolute_position=initial_absolute_position is not None,
        )
        if topology != plan.data_topology_digest:
            raise RingV4Error("ring bind topology differs from plan")
        slab_lease = None
        if self._ledger is not None:
            slab_lease = self._ledger.reserve(
                category="ACTIVE_DATA", owner=process_id, nbytes=active_bytes,
            )
        try:
            shape = (capacity, *tuple(source.shape[1:]))
            first = torch.empty(shape, dtype=source.dtype, device=target_device)
            second = torch.empty_like(first)
            length = int(source.shape[0])
            metadata = (
                torch.empty(
                    (2, physical_metadata_fields), dtype=torch.int64,
                    device=target_device,
                )
                if stable_device_metadata else None
            )
            if metadata is not None:
                with torch.no_grad():
                    first.zero_()
                    second.zero_()
            if length:
                with torch.no_grad():
                    first[:length].copy_(source)
                    second[:length].copy_(source)
            if metadata is not None:
                with torch.no_grad():
                    metadata[:, 0].fill_(length % capacity)
                    metadata[:, 1].fill_(length)
                    if initial_absolute_position is not None:
                        metadata[:, 2].fill_(initial_absolute_position)
        except BaseException:
            if slab_lease is not None:
                self._ledger.release(slab_lease)
            raise
        resource_leases = (slab_lease,) if slab_lease is not None else ()
        state = _RingState(
            capacity, block_records, length % capacity, length,
            (first, second), 0, (), bundle.digest, bundle.digest,
            int(bundle.version), topology, 0,
            resource_leases,
            tuple(LeasePolicy.retained(lease) for lease in resource_leases),
            metadata, initial_absolute_position,
        )
        with self._lock:
            duplicate = process_id in self._state
            if not duplicate:
                self._state[process_id] = state
                self._bind_generation += 1
                self._slot_generation[f"ring:{process_id}"] = self._bind_generation
                self._data_allocations += 3 if metadata is not None else 2
        if duplicate:
            if slab_lease is not None:
                self._ledger.release(slab_lease)
            raise RingV4Error("process is already bound")
        return self.snapshot(process_id=process_id, plan=plan)

    def snapshot(self, *, process_id: str, plan: ProgramPlan) -> ProcessSnapshot:
        with self._lock:
            return self._snapshot(plan, process_id, self._require(process_id))

    def _snapshot(
        self, plan: ProgramPlan, process_id: str, state: _RingState,
    ) -> ProcessSnapshot:
        return ProcessSnapshot(
            causal_root=state.causal_root, logical_version=state.version,
            physical_root=PhysicalRootHandle(
                worker_epoch=self._worker_epoch,
                arena_class_id=self._arena_class_id,
                slot_id=f"ring:{process_id}", slot_epoch=state.slot_epoch,
                representation=self.representation,
                backend_root=state.content_root,
            ), lifecycle_tier=LifecycleTier.RESIDENT,
            plan_digest=plan.plan_digest, resource_leases=state.resource_leases,
        )

    def topology_digest(self, snapshot: ProcessSnapshot) -> str:
        return self._require_by_snapshot(snapshot)[1].topology_digest

    def validate_snapshot(self, snapshot: ProcessSnapshot, plan: ProgramPlan) -> None:
        if snapshot.plan_digest != plan.plan_digest:
            raise RingV4Error("snapshot plan differs from ring plan")
        _pid, state = self._require_by_snapshot(snapshot)
        root = snapshot.physical_root
        if (
            snapshot.logical_version != state.version
            or snapshot.causal_root != state.causal_root
            or root.backend_root != state.content_root
            or root.slot_epoch != state.slot_epoch
        ):
            raise RingV4Error("snapshot root is stale")
        if plan.data_topology_digest != state.topology_digest:
            raise RingV4Error("ring topology differs from plan")

    def bind_transition(
        self, *, permit: AttemptPermit, predecessor: ProcessSnapshot,
        plan: ProgramPlan, producer: CertifiedRingDeltaProducer,
        slot: ExecutionSlot, inputs: Mapping[str, Any],
    ) -> _BoundRingRegion:
        """Bind private live state for exactly one lane-owned sealed region."""
        self.validate_snapshot(predecessor, plan)
        if not isinstance(producer, CertifiedRingDeltaProducer):
            raise RingV4Error("ring transition requires a sealed delta producer")
        if producer.plan.plan_digest != plan.plan_digest:
            raise RingV4Error("ring producer belongs to another plan")
        if (
            permit.base_root != predecessor.causal_root
            or permit.base_version != predecessor.logical_version
            or permit.plan_digest != plan.plan_digest
        ):
            raise RingV4Error("ring execution permit is stale")
        reserved = {"storage", "metadata"}
        if reserved.intersection(inputs):
            raise RingV4Error("live ring tensors cannot be supplied by a caller")
        required = set(producer.input_names)
        if not reserved.issubset(required) or required != reserved | set(inputs):
            raise RingV4Error("ring producer input ABI differs from the live ABI")
        with self._lock:
            state = self._require(permit.process_id)
            if state.metadata is None:
                raise RingV4Error("ring plan has no stable device metadata ABI")
            if any(
                execution.permit.process_id == permit.process_id
                for execution in self._executing.values()
            ) or any(
                item.process_id == permit.process_id
                for item in self._pending.values()
            ):
                raise RingV4Error("one ring operation is already in flight")
            execution_key = (permit.process_id, permit.permit_nonce)
            live = {
                "storage": state.backings[state.active_index],
                "metadata": state.metadata[
                    state.active_index,
                    :3 if state.absolute_position is not None else 2,
                ],
            }
            if isinstance(inputs, BoundInputView):
                inputs.write_dynamic(live)
                inputs.mark_complete()
                ordered = inputs
            else:
                merged = {**dict(inputs), **live}
                ordered = {name: merged[name] for name in producer.input_names}
            # Construct before publishing the execution claim.  A constructor
            # failure must not strand a process-wide in-flight entry.
            bound = _BoundRingRegion(
                permit=permit, predecessor=predecessor, plan=plan,
                producer=producer, slot=slot, inputs=ordered,
                execution_key=execution_key, state=state,
                authority=_BOUND_RING_REGION_AUTHORITY,
            )
            self._executing[execution_key] = _ExecutingRing(permit, state, None)
            return bound

    def submit_bound_transition(
        self, bound: _BoundRingRegion,
    ) -> CertifiedRingDelta:
        """Submit one fresh arena binding; publication remains impossible here."""
        if (
            not isinstance(bound, _BoundRingRegion)
            or bound._authority is not _BOUND_RING_REGION_AUTHORITY
        ):
            raise RingV4Error("ring region is not a fresh arena binding")
        # Freshness, live ownership, and consumption linearize under one lock.
        with self._lock:
            if bound._submitted:
                raise RingV4Error("ring region is not a fresh arena binding")
            execution = self._executing.get(bound._execution_key)
            if (
                execution is None
                or execution.state is not bound._state
                or execution.permit != bound.permit
                or execution.produced is not None
            ):
                raise RingV4Error("ring region is not a fresh arena binding")
            bound._submitted = True
        try:
            produced = bound.producer.produce(
                permit=bound.permit, plan=bound.plan, slot=bound.slot,
                inputs=bound.inputs,
            )
        except BaseException:
            terminal = getattr(bound.slot, "terminal", None)
            if isinstance(terminal, TerminalCompletion):
                terminal.wait_safety()
            with self._lock:
                self._executing.pop(bound._execution_key, None)
            raise
        try:
            with self._lock:
                execution = self._executing.get(bound._execution_key)
                if execution is None or execution.state is not bound._state:
                    raise RingV4Error("ring execution ownership changed")
                self._executing[bound._execution_key] = replace(
                    execution, produced=produced,
                )
        except BaseException as exc:
            self._rollback_failed_prepare(
                permit=bound.permit, predecessor=bound.predecessor,
                produced=produced, error=exc, allow_unbound_execution=True,
            )
            raise
        return produced

    def abandon_bound_transition(self, bound: _BoundRingRegion) -> None:
        """Release a bound-but-unsubmitted region without touching a root."""
        if not self.try_abandon_bound_transition(bound):
            raise RingV4Error("ring region cannot be abandoned")

    def try_abandon_bound_transition(self, bound: _BoundRingRegion) -> bool:
        """Best-effort strategy cleanup; false means submit already consumed it."""
        if (
            not isinstance(bound, _BoundRingRegion)
            or bound._authority is not _BOUND_RING_REGION_AUTHORITY
        ):
            raise RingV4Error("ring region cannot be abandoned")
        with self._lock:
            if bound._submitted:
                return False
            execution = self._executing.get(bound._execution_key)
            if (
                execution is None
                or execution.state is not bound._state
                or execution.permit != bound.permit
                or execution.produced is not None
            ):
                raise RingV4Error("ring execution ownership changed")
            bound._submitted = True
            self._executing.pop(bound._execution_key)
            return True

    def produce_transition(
        self, *, permit: AttemptPermit, predecessor: ProcessSnapshot,
        plan: ProgramPlan, producer: CertifiedRingDeltaProducer,
        slot: ExecutionSlot, inputs: Mapping[str, Any],
    ) -> CertifiedRingDelta:
        """Compatibility path; lane issuance uses the explicit bind/submit seam."""
        return self.submit_bound_transition(self.bind_transition(
            permit=permit, predecessor=predecessor, plan=plan,
            producer=producer, slot=slot, inputs=inputs,
        ))

    def abandon_transition(self, produced: CertifiedRingDelta) -> bool:
        """Strictly release one submitted but unadopted live-state read."""
        if not self.try_abandon_transition(produced):
            raise RingV4Error("ring result is not an in-flight execution")
        return True

    def try_abandon_transition(self, produced: CertifiedRingDelta) -> bool:
        """Wait for terminal safety, then release an unadopted live-state read.

        False means the normal prepare rollback already released the receipt.
        This makes the outer issuance strategy exception-atomic even when a
        representation-specific prepare wrapper fails after submission.
        """
        with self._lock:
            match = next((
                (key, execution) for key, execution in self._executing.items()
                if execution.produced is produced
            ), None)
        if match is None:
            return False
        execution_key, _execution = match
        if not produced.terminal.assigned:
            if produced.slot.stream is None:
                produced.terminal.succeed()
            else:
                produced.terminal.record_on_cuda(stream=produced.slot.stream)
        produced.terminal.wait_safety()
        with self._lock:
            current = self._executing.get(execution_key)
            if current is None or current.produced is not produced:
                return False
            self._executing.pop(execution_key, None)
        return True

    def prepare(
        self, *, permit: AttemptPermit, predecessor: ProcessSnapshot,
        plan: ProgramPlan, produced: CertifiedRingDelta,
        deterministic_effect_metadata: Mapping[str, Any],
    ) -> RingCandidate:
        try:
            return self._prepare_registered_candidate(
                permit=permit, predecessor=predecessor, plan=plan,
                produced=produced,
                deterministic_effect_metadata=deterministic_effect_metadata,
            )
        except BaseException as exc:
            self._rollback_failed_prepare(
                permit=permit, predecessor=predecessor,
                produced=produced, error=exc,
            )
            raise

    def _prepare_registered_candidate(
        self, *, permit: AttemptPermit, predecessor: ProcessSnapshot,
        plan: ProgramPlan, produced: CertifiedRingDelta,
        deterministic_effect_metadata: Mapping[str, Any],
    ) -> RingCandidate:
        self.validate_snapshot(predecessor, plan)
        if (
            permit.base_root != predecessor.causal_root
            or permit.base_version != predecessor.logical_version
            or permit.plan_digest != plan.plan_digest
        ):
            raise RingV4Error("ring permit does not bind the predecessor")
        with self._lock:
            state = self._require(permit.process_id)
            if predecessor.physical_root.slot_id != f"ring:{permit.process_id}":
                raise RingV4Error("ring permit belongs to another process")
            if any(item.process_id == permit.process_id for item in self._pending.values()):
                raise RingV4Error("one ring attempt is already pending")
        if not isinstance(produced, CertifiedRingDelta):
            raise RingV4Error("ring state requires a sealed producer receipt")
        produced.validate(permit=permit, plan=plan)
        execution_key = (permit.process_id, permit.permit_nonce)
        with self._lock:
            execution = self._executing.get(execution_key)
            if state.metadata is not None and (
                execution is None or execution.produced is not produced
                or execution.state is not state
            ):
                raise RingV4Error("ring delta did not consume the live predecessor")
        value = produced.value
        exemplar = state.backings[state.active_index]
        if (
            not torch.is_tensor(value) or value.ndim != exemplar.ndim
            or tuple(value.shape[1:]) != tuple(exemplar.shape[1:])
            or value.dtype != exemplar.dtype or value.device != exemplar.device
        ):
            raise RingV4Error("ring append topology mismatch")
        count = int(value.shape[0])
        if count < 1 or count > state.capacity:
            raise RingV4Error("ring delta is invalid")
        if plan.max_delta_records is not None and count > plan.max_delta_records:
            raise RingV4Error("ring delta exceeds the admitted record bound")
        appended_bytes = int(value.numel() * value.element_size())
        if appended_bytes > plan.resource_bounds.candidate_data_bytes:
            raise RingV4Error("ring delta exceeds the admitted CANDIDATE_DATA bound")

        extents = self._write_extents(state.head, count, state.capacity)
        touched_blocks = self._blocks_for_extents(
            extents, state.block_records, state.capacity,
        )
        active = state.backings[state.active_index]
        inactive_index = 1 - state.active_index
        inactive = state.backings[inactive_index]
        active_version = int(active._version)
        repaired_bytes = 0
        repair_launches = 0
        delta_launches = 0
        head = (state.head + count) % state.capacity
        length = min(state.capacity, state.length + count)
        try:
            stream_context = (
                torch.cuda.stream(produced.slot.stream)
                if produced.slot.stream is not None else nullcontext()
            )
            with stream_context, torch.no_grad():
                for repair_extent in self._coalesced_block_extents(
                    state.dirty_blocks, state.block_records, state.capacity,
                ):
                    target = inactive.narrow(
                        0, repair_extent.start, repair_extent.length,
                    )
                    target.copy_(active.narrow(
                        0, repair_extent.start, repair_extent.length,
                    ))
                    repaired_bytes += int(target.numel() * target.element_size())
                    repair_launches += 1
                cursor = 0
                for extent in extents:
                    inactive.narrow(0, extent.start, extent.length).copy_(
                        value.detach().narrow(0, cursor, extent.length)
                    )
                    cursor += extent.length
                    delta_launches += 1
                if state.metadata is not None:
                    state.metadata[inactive_index, 0].fill_(head)
                    state.metadata[inactive_index, 1].fill_(length)
                    if state.absolute_position is not None:
                        state.metadata[inactive_index, 2].fill_(
                            state.absolute_position + count
                        )
            if produced.slot.stream is None:
                produced.terminal.succeed()
            else:
                produced.terminal.record_on_cuda(stream=produced.slot.stream)
        except BaseException:
            if not produced.terminal.done:
                error = RingV4Error("ring delta adoption failed")
                if produced.slot.stream is None:
                    produced.terminal.fail(error)
                else:
                    produced.terminal.fail_after_cuda(
                        stream=produced.slot.stream, error=error,
                    )
            raise
        inactive_version = int(inactive._version)
        next_version = state.version + 1
        causal_root = causal_successor_root(
            predecessor_root=permit.base_root, plan_digest=permit.plan_digest,
            request_digest=permit.request_digest,
            next_logical_version=next_version,
            deterministic_effect_metadata=deterministic_effect_metadata,
        )
        content_parts = (
            "djinn-v4-ring-fixed-content-v3", state.content_root,
            produced.producer_digest, permit.request_digest,
            str(head), str(length), str(next_version),
        )
        if state.absolute_position is not None:
            content_parts += (str(state.absolute_position + count),)
        content_root = hashlib.sha256("\0".join(content_parts).encode()).hexdigest()
        prepared_state = replace(
            state, head=head, length=length, active_index=inactive_index,
            dirty_blocks=touched_blocks, causal_root=causal_root,
            content_root=content_root, version=next_version,
            slot_epoch=state.slot_epoch + 1,
            absolute_position=(
                state.absolute_position + count
                if state.absolute_position is not None else None
            ),
        )
        successor = self._snapshot(plan, permit.process_id, prepared_state)
        candidate_ref: list[RingCandidate] = []
        validated_successor: list[ProcessSnapshot | None] = [None]
        rolled_prepared: list[object] = [None]
        metadata_delta: list[int] = [0]

        def validate(old: ProcessSnapshot, new: ProcessSnapshot, admitted: ProgramPlan) -> None:
            self.validate_successor(old, new, admitted)
            if int(active._version) != active_version:
                raise RingV4Error("authoritative ring generation changed during preparation")
            if int(inactive._version) != inactive_version:
                raise RingV4Error("private ring generation changed after preparation")
            validated_successor[0] = new

        def commit(_leases: tuple[Any, ...]) -> ProcessSnapshot:
            with self._lock:
                candidate = candidate_ref[0]
                prepared = self._pending.get(id(candidate))
                if prepared is None or prepared.candidate is not candidate:
                    raise RingV4Error("ring candidate is no longer pending")
                authoritative = validated_successor[0]
                if authoritative is None:
                    raise RingV4Error("ring successor was not validated")
                self._state[permit.process_id] = prepared.state
                rolled_prepared[0] = self._pending.pop(id(candidate), None)
                self._delta_written_bytes += appended_bytes
                extra = 0
                if state.metadata is not None:
                    extra = int(
                        state.metadata[
                            state.active_index,
                            :3 if state.absolute_position is not None else 2,
                        ].nbytes
                    )
                    self._metadata_written_bytes += extra
                metadata_delta[0] = extra
                self._repair_copied_bytes += repaired_bytes
                self._repair_copy_launches += repair_launches
                self._delta_write_launches += delta_launches
                return authoritative

        def _union_dirty(current, touched):
            return replace(
                current,
                dirty_blocks=tuple(sorted(set(current.dirty_blocks + touched))),
            )

        def rollback() -> None:
            with self._lock:
                prepared = rolled_prepared[0]
                if prepared is None or not candidate_ref:
                    return
                candidate = candidate_ref[0]
                # Abort-without-discard never runs discard(). Mark the
                # inactive successor bytes dirty here so the next ping-pong
                # cannot publish them without repair.
                self._state[permit.process_id] = _union_dirty(
                    state, prepared.touched_blocks,
                )
                self._pending[id(candidate)] = prepared
                self._delta_written_bytes -= appended_bytes
                self._metadata_written_bytes -= metadata_delta[0]
                self._repair_copied_bytes -= repaired_bytes
                self._repair_copy_launches -= repair_launches
                self._delta_write_launches -= delta_launches
                rolled_prepared[0] = None

        def discard() -> None:
            with self._lock:
                if not candidate_ref:
                    return
                prepared = self._pending.pop(id(candidate_ref[0]), None)
                if prepared is None:
                    return
                current = self._require(prepared.process_id)
                self._state[prepared.process_id] = _union_dirty(
                    current, prepared.touched_blocks,
                )

        physical_commit = PreparedPhysicalCommit(
            backend=self, validate_callback=validate,
            commit_callback=commit, discard_callback=discard,
            rollback_callback=rollback,
        )
        candidate = RingCandidate(
            permit.process_id, predecessor, successor, extents, appended_bytes,
            None, produced.terminal, physical_commit,
            state.lease_policies,
        )
        candidate_ref.append(candidate)
        prepared = _PreparedRing(
            permit.process_id, candidate, prepared_state,
            active, active_version, inactive, inactive_version,
            touched_blocks,
        )
        self._register_pending_candidate(
            candidate=candidate, prepared=prepared,
            execution_key=execution_key,
        )
        return candidate

    def _register_pending_candidate(
        self, *, candidate: RingCandidate, prepared: _PreparedRing,
        execution_key: tuple[str, str],
    ) -> None:
        with self._lock:
            if id(candidate) in self._pending:
                raise RingV4Error("ring candidate is already pending")
            self._pending[id(candidate)] = prepared
            self._executing.pop(execution_key, None)

    def _rollback_failed_prepare(
        self, *, permit: AttemptPermit, predecessor: ProcessSnapshot,
        produced: CertifiedRingDelta, error: BaseException,
        allow_unbound_execution: bool = False,
    ) -> None:
        """Terminal-fenced, idempotent rollback for every prepare exception."""
        execution_key = (permit.process_id, permit.permit_nonce)
        with self._lock:
            state = self._state.get(permit.process_id)
            execution = self._executing.get(execution_key)
            pending_owned = any(
                prepared.process_id == permit.process_id
                and prepared.candidate.predecessor == predecessor
                and prepared.candidate.terminal is getattr(produced, "terminal", None)
                for prepared in self._pending.values()
            )
            execution_owned = (
                execution is not None
                and (
                    execution.produced is produced
                    or allow_unbound_execution and execution.produced is None
                )
            )
            # Direct detached receipts exist only for the CPU oracle seam.
            # Production RING always has stable metadata and must prove exact
            # live-execution or pending-candidate ownership before cleanup.
            legacy_detached = state is not None and state.metadata is None
            if not execution_owned and not pending_owned and not legacy_detached:
                return
        terminal = getattr(produced, "terminal", None)
        slot = getattr(produced, "slot", None)
        if isinstance(terminal, TerminalCompletion) and not terminal.done:
            rollback_error = RingV4Error(
                f"ring candidate preparation failed: {type(error).__name__}"
            )
            stream = getattr(slot, "stream", None)
            if stream is None:
                terminal.fail(rollback_error)
            else:
                terminal.fail_after_cuda(stream=stream, error=rollback_error)
        if isinstance(terminal, TerminalCompletion):
            terminal.wait_safety()

        touched: set[int] = set()
        with self._lock:
            execution = self._executing.pop(execution_key, None)
            state = execution.state if execution is not None else self._state.get(
                permit.process_id
            )
            for key, prepared in tuple(self._pending.items()):
                if (
                    prepared.process_id == permit.process_id
                    and prepared.candidate.predecessor == predecessor
                ):
                    touched.update(prepared.touched_blocks)
                    self._pending.pop(key, None)
            if state is not None and torch.is_tensor(getattr(produced, "value", None)):
                count = int(produced.value.shape[0]) if produced.value.ndim else 0
                if 0 < count <= state.capacity:
                    touched.update(self._blocks_for_extents(
                        self._write_extents(state.head, count, state.capacity),
                        state.block_records, state.capacity,
                    ))
            current = self._state.get(permit.process_id)
            if current is not None and touched:
                self._state[permit.process_id] = replace(
                    current,
                    dirty_blocks=tuple(sorted(set(current.dirty_blocks) | touched)),
                )

    def publication_successor(
        self, candidate: RingCandidate, transfer: PreparedResourceTransfer,
    ) -> ProcessSnapshot:
        """RING slabs are already ACTIVE_DATA; publication transfers no Data."""
        del transfer
        if candidate.candidate_lease is not None:
            raise RingV4Error("fixed ring candidates cannot own allocation tickets")
        if candidate.successor.resource_leases != candidate.predecessor.resource_leases:
            raise RingV4Error("fixed ring candidate changed physical resources")
        return candidate.successor

    def publish(self, candidate: RingCandidate) -> ProcessSnapshot:
        del candidate
        raise RingV4Error("direct ring publication is forbidden; use ProcessAuthority")

    def validate_successor(
        self, predecessor: ProcessSnapshot, successor: ProcessSnapshot,
        plan: ProgramPlan,
    ) -> None:
        if successor.logical_version != predecessor.logical_version + 1:
            raise RingV4Error("ring successor must advance one version")
        if successor.plan_digest != plan.plan_digest:
            raise RingV4Error("ring successor changed plan")
        with self._lock:
            prepared = next((
                item for item in self._pending.values()
                if item.candidate.predecessor == predecessor
                and self._same_snapshot_identity(item.candidate.successor, successor)
            ), None)
            if prepared is None:
                raise RingV4Error("successor is not a prepared ring candidate")
            if successor.resource_leases != predecessor.resource_leases:
                raise RingV4Error("ring successor resource lineage changed")

    def discard_candidate(self, snapshot: ProcessSnapshot) -> None:
        with self._lock:
            matches = tuple(
                item.candidate for item in self._pending.values()
                if item.candidate.successor == snapshot
            )
        for candidate in matches:
            if not candidate.terminal.done:
                raise RingV4Error("cannot recycle ring generation before terminal safety")
            candidate.physical_commit.discard()

    def retire_snapshot(self, predecessor: ProcessSnapshot, successor: ProcessSnapshot) -> None:
        if predecessor.physical_root.slot_id != successor.physical_root.slot_id:
            raise RingV4Error("ring state must retain its slot")

    def release_snapshot(self, snapshot: ProcessSnapshot) -> None:
        with self._lock:
            key = self._release_key(snapshot)
            if key in self._released:
                return
            process_id, state = self._require_by_snapshot(snapshot)
            if state.version != snapshot.logical_version:
                raise RingV4Error("cannot release stale ring snapshot")
            if any(
                execution.permit.process_id == process_id
                for execution in self._executing.values()
            ):
                raise RingV4Error("cannot release ring with live execution")
            if any(
                item.process_id == process_id for item in self._pending.values()
            ):
                raise RingV4Error("cannot release ring with a pending candidate")
            self._state.pop(process_id, None)
            self._released.add(key)

    def metadata_census(self, process_id: str) -> Mapping[str, Any]:
        """Return immutable descriptor facts without exposing device tensors."""
        with self._lock:
            state = self._require(process_id)
            return {
                "stable_device_metadata": state.metadata is not None,
                "active_index": state.active_index,
                "head": state.head,
                "length": state.length,
            }

    def snapshot_tensor(self, process_id: str) -> torch.Tensor:
        """Testing/oracle materialization; excluded from the hot execution ABI."""
        with self._lock:
            state = self._require(process_id)
            active = state.backings[state.active_index]
            if state.length == 0:
                return active[:0].clone()
            if state.length < state.capacity:
                return active[:state.length].clone()
            if state.head == 0:
                return active.clone()
            return torch.cat((active[state.head:], active[:state.head]), dim=0)

    @staticmethod
    def _write_extents(head: int, count: int, capacity: int) -> tuple[Extent, ...]:
        first = min(count, capacity - head)
        extents = (Extent(head, first),)
        if first != count:
            extents += (Extent(0, count - first),)
        return extents

    @staticmethod
    def _blocks_for_extents(
        extents: tuple[Extent, ...], block_records: int, capacity: int,
    ) -> tuple[int, ...]:
        blocks: set[int] = set()
        for extent in extents:
            first = extent.start // block_records
            last = (extent.start + extent.length - 1) // block_records
            blocks.update(range(first, last + 1))
        maximum = (capacity - 1) // block_records
        if any(block < 0 or block > maximum for block in blocks):
            raise RingV4Error("ring extent escaped the fixed slab")
        return tuple(sorted(blocks))

    @staticmethod
    def _coalesced_block_extents(
        blocks: tuple[int, ...], block_records: int, capacity: int,
    ) -> tuple[Extent, ...]:
        if not blocks:
            return ()
        extents: list[Extent] = []
        run_start = blocks[0]
        previous = blocks[0]
        for block in blocks[1:]:
            if block == previous + 1:
                previous = block
                continue
            start = run_start * block_records
            stop = min(capacity, (previous + 1) * block_records)
            extents.append(Extent(start, stop - start))
            run_start = previous = block
        start = run_start * block_records
        stop = min(capacity, (previous + 1) * block_records)
        extents.append(Extent(start, stop - start))
        return tuple(extents)

    def _require(self, process_id: str) -> _RingState:
        try:
            return self._state[process_id]
        except KeyError as exc:
            raise RingV4Error("unknown ring process") from exc

    def _require_by_snapshot(
        self, snapshot: ProcessSnapshot,
    ) -> tuple[str, _RingState]:
        root = snapshot.physical_root
        if (
            root.worker_epoch != self._worker_epoch
            or root.arena_class_id != self._arena_class_id
            or root.representation is not self.representation
        ):
            raise RingV4Error("snapshot belongs to another ring arena")
        with self._lock:
            for process_id, state in self._state.items():
                if root.slot_id == f"ring:{process_id}":
                    return process_id, state
        raise RingV4Error("snapshot is not owned by this arena")

    def _release_key(self, snapshot: ProcessSnapshot) -> tuple[str, str, int, int]:
        root = snapshot.physical_root
        return (
            root.worker_epoch, root.slot_id, root.slot_epoch,
            self._slot_generation.get(root.slot_id, 0),
        )

    @staticmethod
    def _same_snapshot_identity(left: ProcessSnapshot, right: ProcessSnapshot) -> bool:
        return replace(left, resource_leases=()) == replace(right, resource_leases=())


__all__ = [
    "CertifiedRingDelta", "CertifiedRingDeltaProducer",
    "ContiguousKVAttentionTransition", "RingCandidate", "RingResidencyArena",
    "RingV4Error",
]
