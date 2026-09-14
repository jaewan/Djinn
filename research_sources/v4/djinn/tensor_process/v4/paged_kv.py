"""Bounded page-pool copy-on-write backend for certified KV ring effects.

The process allocates one capacity page set plus a bounded replacement reserve
at bind.  A candidate replaces only touched logical blocks and publishes by
swapping a stable A/B descriptor.  No page or descriptor allocation is allowed
after bind.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
import hashlib
import math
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
from .contract import (
    LifecycleTier, ProgramPlan, RepresentationKind, TerminalCompletion,
    V4ContractError,
)
from .representations import Extent
from .certification import BoundInputView
from .ring import CertifiedRingDelta, CertifiedRingDeltaProducer
from .transaction import (
    AttemptPermit, PhysicalRootHandle, ProcessSnapshot, causal_successor_root,
)
from .state_identity import paged_allocation_witness_digest


class PagedKVError(V4ContractError):
    pass


_BOUND_PAGED_REGION_AUTHORITY = object()


class PagedKVAttention(torch.nn.Module):
    """Static block-table attention without full-cache reconstruction.

    ``pages`` has shape ``[P, B, 2, H, D]`` where the third dimension holds
    key/value. ``block_table`` maps each logical block to one physical page,
    ``metadata`` is ``(head, length)``. The static Python loop is unrolled by
    strict export. Each
    iteration selects one block and merges its softmax summary online, so the
    graph contains no capacity-sized ``cat``, ``clone``, or gather.

    Ring order does not affect attention because cached keys already include
    their positional encoding. Head remains in the common ABI and is consumed
    by update/publication; validity is determined by length until the ring is
    full, at which point every logical position is valid.
    """

    def __init__(self, *, logical_blocks: int, block_records: int) -> None:
        super().__init__()
        if type(logical_blocks) is not int or logical_blocks < 1:
            raise ValueError("logical block count must be positive")
        if type(block_records) is not int or block_records < 1:
            raise ValueError("block size must be positive")
        self.logical_blocks = logical_blocks
        self.block_records = block_records

    def forward(
        self, pages: torch.Tensor, block_table: torch.Tensor,
        metadata: torch.Tensor, query: torch.Tensor,
    ) -> torch.Tensor:
        running_value, running_sum, _running_max = self._summary(
            pages, block_table, metadata, query,
        )
        return torch.where(
            (running_sum > 0).unsqueeze(-1),
            running_value / running_sum.unsqueeze(-1),
            torch.zeros_like(running_value),
        ).to(query.dtype)

    def _summary(
        self, pages: torch.Tensor, block_table: torch.Tensor,
        metadata: torch.Tensor, query: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # The cache representation is free to page or ring-buffer K/V, but
        # not to change attention's numerical policy.  FP32 online-softmax
        # state is required for FP16/BF16 as well as FP32 inputs.
        accumulation_dtype = (
            torch.float64 if query.dtype is torch.float64 else torch.float32
        )
        query_fp32 = query.to(accumulation_dtype)
        scale = query_fp32.shape[-1] ** -0.5
        running_max = torch.full_like(
            query_fp32[:, 0], float("-inf"), dtype=accumulation_dtype,
        )
        running_sum = torch.zeros_like(
            query_fp32[:, 0], dtype=accumulation_dtype,
        )
        running_value = torch.zeros_like(query_fp32, dtype=accumulation_dtype)
        length = metadata[1]
        logical_positions = torch.arange(
            self.logical_blocks * self.block_records, device=pages.device,
        ).reshape(self.logical_blocks, self.block_records)
        for block in range(self.logical_blocks):
            page = torch.index_select(
                pages, 0, block_table.narrow(0, block, 1),
            ).squeeze(0)
            keys = page[:, 0].to(accumulation_dtype)
            values = page[:, 1].to(accumulation_dtype)
            scores = (keys * query_fp32.unsqueeze(0)).sum(dim=-1) * scale
            valid = logical_positions[block] < length
            scores = torch.where(valid.unsqueeze(-1), scores, -torch.inf)
            block_max = scores.amax(dim=0)
            next_max = torch.maximum(running_max, block_max)
            old_scale = torch.where(
                torch.isfinite(running_max),
                torch.exp(running_max - next_max),
                0.0,
            )
            weights = torch.where(
                valid.unsqueeze(-1),
                torch.exp(scores - next_max.unsqueeze(0)),
                0.0,
            )
            running_value = (
                running_value * old_scale.unsqueeze(-1)
                + (weights.unsqueeze(-1) * values).sum(dim=0)
            )
            running_sum = running_sum * old_scale + weights.sum(dim=0)
            running_max = next_max
        return running_value, running_sum, running_max


class PagedKVAttentionTransition(PagedKVAttention):
    """Paged predecessor attention merged with the current token's private K/V."""

    def forward(
        self, pages: torch.Tensor, block_table: torch.Tensor,
        metadata: torch.Tensor, query: torch.Tensor, delta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        predecessor_value, predecessor_sum, predecessor_max = self._summary(
            pages, block_table, metadata, query,
        )
        accumulation_dtype = (
            torch.float64 if query.dtype is torch.float64 else torch.float32
        )
        query_fp32 = query.to(accumulation_dtype)
        scale = query_fp32.shape[-1] ** -0.5
        delta_keys = delta[:, 0].to(accumulation_dtype)
        delta_values = delta[:, 1].to(accumulation_dtype)
        delta_scores = (
            delta_keys * query_fp32.unsqueeze(0)
        ).sum(dim=-1) * scale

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
        attention = (merged_value / (
            predecessor_sum * predecessor_scale + delta_weights.sum(dim=0)
        ).unsqueeze(-1)).to(query.dtype)
        return attention, delta


@dataclass(frozen=True)
class PagedKVCandidate:
    process_id: str
    predecessor: ProcessSnapshot
    successor: ProcessSnapshot
    extents: tuple[Extent, ...]
    touched_blocks: tuple[int, ...]
    replacement_pages: tuple[int, ...]
    appended_bytes: int
    # ``copied_bytes`` remains the COW page-copy component for compatibility
    # with the representation API. The complete issued state-movement envelope
    # is explicit below; consumers reporting transition cost must use
    # ``state_movement_bytes`` rather than this legacy field alone.
    copied_bytes: int
    partial_page_copy_launches: int
    payload_write_launches: int
    descriptor_repair_bytes: int
    descriptor_update_bytes: int
    descriptor_repair_launches: int
    descriptor_update_launches: int
    candidate_lease: ResourceLease | None
    terminal: Any
    physical_commit: PreparedPhysicalCommit
    lease_policies: tuple[LeasePolicy, ...]

    @property
    def state_movement_bytes(self) -> int:
        """All candidate D2D state/metadata movement, including page writes."""
        return (
            self.appended_bytes + self.copied_bytes + self.descriptor_repair_bytes
            + self.descriptor_update_bytes
        )

    @property
    def state_movement_launches(self) -> int:
        """Issued Torch copy/fill operations for this candidate's state path."""
        return (
            self.partial_page_copy_launches + self.payload_write_launches
            + self.descriptor_repair_launches + self.descriptor_update_launches
        )


class PagedKVBlockPool:
    """Worker-owned typed page slab with one physical ledger ticket."""

    def __init__(
        self, *, physical_blocks: int, block_records: int,
        tail_shape: tuple[int, ...], dtype: torch.dtype,
        device: torch.device | str, ledger: DeviceResourceLedger | None = None,
        owner: str = "worker:paged-kv-pool",
    ) -> None:
        if type(physical_blocks) is not int or physical_blocks < 1:
            raise ValueError("physical block count must be positive")
        if type(block_records) is not int or block_records < 1:
            raise ValueError("block size must be positive")
        if any(type(extent) is not int or extent < 1 for extent in tail_shape):
            raise ValueError("page tail shape must be statically positive")
        self.physical_blocks = physical_blocks
        self.block_records = block_records
        self.tail_shape = tuple(tail_shape)
        self.dtype = dtype
        self.device = torch.device(device)
        self.ledger = ledger
        row_elements = math.prod(self.tail_shape) if self.tail_shape else 1
        self.nbytes = (
            physical_blocks * block_records * row_elements
            * torch.empty((), dtype=dtype).element_size()
        )
        lease = None
        if ledger is not None:
            lease = ledger.reserve(
                category="ACTIVE_DATA", owner=owner, nbytes=self.nbytes,
            )
        try:
            self.pages = torch.empty(
                (physical_blocks, block_records, *self.tail_shape),
                dtype=dtype, device=self.device,
            )
        except BaseException:
            if lease is not None:
                ledger.release(lease)
            raise
        self._lease = lease
        self._owners: list[str | None] = [None] * physical_blocks
        self._lock = threading.RLock()
        self._closed = False
        self.data_allocations = 1

    def claim(self, *, owner: str, count: int) -> tuple[int, ...]:
        if type(owner) is not str or not owner:
            raise PagedKVError("page-pool owner is required")
        if type(count) is not int or count < 1:
            raise PagedKVError("page-pool claim must be positive")
        with self._lock:
            if self._closed:
                raise PagedKVError("page pool is closed")
            selected = tuple(
                index for index, current in enumerate(self._owners)
                if current is None
            )[:count]
            if len(selected) != count:
                raise PagedKVError("worker page pool is exhausted")
            for index in selected:
                self._owners[index] = owner
            return selected

    def release(self, *, owner: str, pages: tuple[int, ...]) -> None:
        normalized = tuple(pages)
        if len(normalized) != len(set(normalized)):
            raise PagedKVError("page-pool release repeats a page")
        with self._lock:
            if self._closed:
                raise PagedKVError("page pool is closed")
            if any(
                index < 0 or index >= self.physical_blocks
                or self._owners[index] != owner
                for index in normalized
            ):
                raise PagedKVError("page-pool ownership changed before release")
            for index in normalized:
                self._owners[index] = None

    def census(self) -> Mapping[str, Any]:
        with self._lock:
            owners: dict[str, int] = {}
            for owner in self._owners:
                if owner is not None:
                    owners[owner] = owners.get(owner, 0) + 1
            return {
                "physical_blocks": self.physical_blocks,
                "claimed_blocks": sum(owners.values()),
                "free_blocks": self.physical_blocks - sum(owners.values()),
                "owners": dict(sorted(owners.items())),
                "data_allocations": self.data_allocations,
                "nbytes": self.nbytes,
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            if any(owner is not None for owner in self._owners):
                raise PagedKVError("cannot close a page pool with live owners")
            self._closed = True
            pages = self.pages
            self.pages = None
        # Drop the physical allocation before dropping its sole quota ticket.
        del pages
        if self._lease is not None:
            self.ledger.release(self._lease)


@dataclass(frozen=True)
class _PagedState:
    capacity: int
    block_records: int
    logical_blocks: int
    spare_blocks: int
    head: int
    length: int
    pages: torch.Tensor
    descriptors: torch.Tensor
    active_descriptor: int
    # Slots where the inactive descriptor differs from the active descriptor.
    # It is an internal physical repair journal, never logical identity.
    inactive_descriptor_dirty: tuple[int, ...]
    block_table: tuple[int, ...]
    free_pages: tuple[int, ...]
    causal_root: str
    content_root: str
    version: int
    topology_digest: str
    slot_epoch: int
    resource_leases: tuple[ResourceLease, ...]
    lease_policies: tuple[LeasePolicy, ...]
    pool: PagedKVBlockPool | None
    claimed_pages: tuple[int, ...]


@dataclass(frozen=True)
class _PreparedPaged:
    candidate: PagedKVCandidate
    state: _PagedState
    predecessor_state: _PagedState
    candidate_page_versions: tuple[int, ...]


@dataclass(frozen=True)
class _ExecutingPaged:
    permit: AttemptPermit
    state: _PagedState
    produced: CertifiedRingDelta | None


class _BoundPagedRegion:
    """Arena-minted, one-shot binding for a private paged-KV region.

    It carries the live page/table views selected by the backend, never caller
    supplied state.  It has no publication capability and is consumed only by
    the specialized lane strategy.
    """

    __slots__ = (
        "permit", "predecessor", "plan", "producer", "slot", "inputs",
        "_execution_key", "_state", "_authority", "_submitted",
    )

    def __init__(
        self, *, permit: AttemptPermit, predecessor: ProcessSnapshot,
        plan: ProgramPlan, producer: CertifiedRingDeltaProducer, slot: Any,
        inputs: Mapping[str, Any], execution_key: tuple[str, str], state: _PagedState,
        authority: object,
    ) -> None:
        if authority is not _BOUND_PAGED_REGION_AUTHORITY:
            raise PagedKVError("bound paged regions are arena-private")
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


class PagedKVResidencyArena(V4RepresentationBackend):
    """Per-process bounded page pool with copy-on-write block replacement."""

    representation = RepresentationKind.RING
    requires_physical_commit = True

    def __init__(
        self, *, worker_epoch: str = "worker-0",
        arena_class_id: str = "ring-paged-cow-v1",
        ledger: DeviceResourceLedger | None = None,
        pool: PagedKVBlockPool | None = None,
    ) -> None:
        if not worker_epoch or not arena_class_id:
            raise ValueError("worker and arena identities are required")
        self.backend_id = f"{arena_class_id}:{worker_epoch}"
        self._worker_epoch = worker_epoch
        self._arena_class_id = arena_class_id
        if pool is not None and ledger is not pool.ledger:
            raise ValueError("arena and worker page pool must share one ledger")
        self._ledger = ledger
        self._pool = pool
        self._state: dict[str, _PagedState] = {}
        self._pending: dict[int, _PreparedPaged] = {}
        self._executing: dict[tuple[str, str], _ExecutingPaged] = {}
        self._released: set[tuple[str, str, int]] = set()
        self._lock = threading.RLock()
        self._data_allocations = 0
        self._written_bytes = 0
        self._copied_bytes = 0
        self._partial_page_copy_launches = 0
        self._payload_write_launches = 0
        self._descriptor_repair_bytes = 0
        self._descriptor_update_bytes = 0
        self._descriptor_repair_launches = 0
        self._descriptor_update_launches = 0

    @staticmethod
    def topology_digest_for(
        *, capacity: int, block_records: int, dtype: torch.dtype,
        tail_shape: tuple[int, ...] = (), spare_blocks: int = 1,
    ) -> str:
        if type(capacity) is not int or capacity < 1:
            raise PagedKVError("paged KV capacity must be positive")
        if type(block_records) is not int or block_records < 1:
            raise PagedKVError("paged KV block size must be positive")
        if type(spare_blocks) is not int or spare_blocks < 1:
            raise PagedKVError("paged KV requires replacement spare blocks")
        return hashlib.sha256(
            (
                f"ring/paged-cow-v1:{capacity}:{block_records}:{spare_blocks}:"
                f"{dtype}:{tuple(tail_shape)}"
            ).encode()
        ).hexdigest()

    @property
    def delta_allocated_bytes(self) -> int:
        return 0

    @property
    def delta_written_bytes(self) -> int:
        with self._lock:
            return self._written_bytes

    def allocation_counters(self) -> Mapping[str, int]:
        with self._lock:
            return {
                "data_allocations": self._data_allocations,
                "delta_allocated_bytes": 0,
                "delta_written_bytes": self._written_bytes,
                "partial_block_copied_bytes": self._copied_bytes,
                "partial_block_copy_launches": self._partial_page_copy_launches,
                "payload_write_launches": self._payload_write_launches,
                "descriptor_repair_bytes": self._descriptor_repair_bytes,
                "descriptor_update_bytes": self._descriptor_update_bytes,
                "descriptor_repair_launches": self._descriptor_repair_launches,
                "descriptor_update_launches": self._descriptor_update_launches,
                "transition_state_bytes": (
                    self._written_bytes + self._copied_bytes
                    + self._descriptor_repair_bytes
                    + self._descriptor_update_bytes
                ),
                "transition_state_launches": (
                    self._partial_page_copy_launches + self._payload_write_launches
                    + self._descriptor_repair_launches
                    + self._descriptor_update_launches
                ),
                "pending_candidates": len(self._pending),
            }

    def custody_census(self) -> Mapping[str, int]:
        with self._lock:
            return {
                "pending_candidates": len(self._pending),
                "inflight_executions": len(self._executing),
            }

    def execution_device(self, snapshot: ProcessSnapshot) -> torch.device:
        _process_id, state = self._require_by_snapshot(snapshot)
        return state.pages.device

    def physical_identity(self, snapshot: ProcessSnapshot) -> Mapping[str, Any]:
        """Immutable public configuration evidence, never live page custody."""
        _process_id, state = self._require_by_snapshot(snapshot)
        return {
            "schema": "djinn-v4-paged-kv-physical-identity-v1",
            "capacity": state.capacity,
            "block_records": state.block_records,
            "logical_blocks": state.logical_blocks,
            "spare_blocks": state.spare_blocks,
            "topology_digest": state.topology_digest,
            "device": str(state.pages.device),
            "state_content_digest": state.content_root,
            "state_allocation_witness_digest": paged_allocation_witness_digest(
                state.pages, state.block_table, capacity=state.capacity,
                head=state.head, length=state.length,
                block_records=state.block_records,
            ),
        }

    def audit_logical_state(self, snapshot: ProcessSnapshot) -> Mapping[str, Any]:
        """Return an owned CPU oracle image outside an execution interval."""
        with self._lock:
            process_id, state = self._require_by_snapshot(snapshot)
            if (
                any(item.state is state for item in self._pending.values())
                or any(key[0] == process_id for key in self._executing)
            ):
                raise PagedKVError("cannot audit PAGED state while work is in flight")
            page_index = torch.tensor(
                state.block_table[:state.logical_blocks], dtype=torch.int64,
                device=state.pages.device,
            )
            logical_pages = state.pages.index_select(
                0, page_index,
            ).reshape(-1, *state.pages.shape[2:])[:state.capacity]
            start = (state.head - state.length) % state.capacity
            positions = tuple(
                (start + offset) % state.capacity for offset in range(state.length)
            )
            if positions:
                index = torch.tensor(
                    positions, dtype=torch.int64, device=state.pages.device,
                )
                records = logical_pages.index_select(0, index).detach().cpu().clone()
            else:
                records = logical_pages[:0].detach().cpu().clone()
            return {
                "records": records, "head": state.head, "length": state.length,
                "logical_version": state.version,
                "topology_digest": state.topology_digest,
            }

    def bind(
        self, *, process_id: str, plan: ProgramPlan,
        bundle: ContinuationBundle, capacity: int, block_records: int,
        spare_blocks: int, tensor_name: str = "cache",
        device: torch.device | str = "cpu",
    ) -> ProcessSnapshot:
        if plan.representation is not self.representation:
            raise PagedKVError("paged KV arena requires a RING plan")
        validate_continuation(bundle)
        if len(bundle.tensors) != 1 or bundle.tensors[0].get("name") != tensor_name:
            raise PagedKVError("paged KV seed must contain exactly its cache tensor")
        # Decode the durable seed on CPU.  Restoring directly to CUDA would
        # create an un-ticketed temporary allocation before quota admission.
        target_device = torch.device(device)
        tensors, _metadata = restore_continuation(bundle, device=torch.device("cpu"))
        source = tensors.get(tensor_name)
        if not torch.is_tensor(source) or source.ndim < 1:
            raise PagedKVError("paged KV seed tensor is missing")
        if int(source.shape[0]) > capacity:
            raise PagedKVError("paged KV seed exceeds capacity")
        if type(block_records) is not int or block_records < 1:
            raise PagedKVError("paged KV block size must be positive")
        if type(spare_blocks) is not int or spare_blocks < 1:
            raise PagedKVError("paged KV requires replacement spare blocks")
        if (
            not source.is_contiguous() or source.storage_offset() != 0
            or source.untyped_storage().nbytes()
            != int(source.numel() * source.element_size())
        ):
            raise PagedKVError("paged KV seed must own one dense allocation")

        logical_blocks = (capacity + block_records - 1) // block_records
        physical_blocks = logical_blocks + spare_blocks
        row_elements = 1
        for extent in source.shape[1:]:
            row_elements *= int(extent)
        page_bytes = (
            physical_blocks * block_records * row_elements * source.element_size()
        )
        descriptor_bytes = 2 * (logical_blocks + 2) * 8
        active_bytes = page_bytes + descriptor_bytes
        if active_bytes > plan.resource_bounds.active_data_bytes:
            raise PagedKVError("paged KV pool exceeds the admitted ACTIVE_DATA bound")
        topology = self.topology_digest_for(
            capacity=capacity, block_records=block_records,
            spare_blocks=spare_blocks, dtype=source.dtype,
            tail_shape=tuple(source.shape[1:]),
        )
        if topology != plan.data_topology_digest:
            raise PagedKVError("paged KV bind topology differs from plan")

        pool = self._pool
        if pool is not None and (
            pool.block_records != block_records
            or pool.tail_shape != tuple(source.shape[1:])
            or pool.dtype != source.dtype or pool.device != target_device
        ):
            raise PagedKVError("worker page pool differs from admitted topology")
        claimed_pages: tuple[int, ...] = ()
        if pool is not None:
            claimed_pages = pool.claim(owner=process_id, count=physical_blocks)
        lease = None
        reserved_bytes = descriptor_bytes if pool is not None else active_bytes
        if self._ledger is not None:
            try:
                lease = self._ledger.reserve(
                    category="ACTIVE_DATA", owner=process_id,
                    nbytes=reserved_bytes,
                )
            except BaseException:
                if pool is not None:
                    pool.release(owner=process_id, pages=claimed_pages)
                raise
        try:
            pages = pool.pages if pool is not None else torch.empty(
                (physical_blocks, block_records, *tuple(source.shape[1:])),
                dtype=source.dtype, device=target_device,
            )
            descriptors = torch.empty(
                (2, logical_blocks + 2), dtype=torch.int64,
                device=target_device,
            )
            table = (
                claimed_pages[:logical_blocks] if pool is not None
                else tuple(range(logical_blocks))
            )
            free_pages = (
                claimed_pages[logical_blocks:] if pool is not None
                else tuple(range(logical_blocks, physical_blocks))
            )
            with torch.no_grad():
                if pool is None:
                    pages.zero_()
                else:
                    for page in claimed_pages:
                        pages[page].zero_()
                descriptors[:, :logical_blocks].copy_(
                    torch.tensor(table, dtype=torch.int64)
                )
                length = int(source.shape[0])
                descriptors[:, logical_blocks].fill_(length % capacity)
                descriptors[:, logical_blocks + 1].fill_(length)
                self._copy_dense_into_pages(
                    pages=pages, table=table, destination_start=0,
                    value=source, block_records=block_records,
                )
        except BaseException:
            if lease is not None:
                self._ledger.release(lease)
            if pool is not None:
                pool.release(owner=process_id, pages=claimed_pages)
            raise

        resource_leases = (lease,) if lease is not None else ()
        state = _PagedState(
            capacity=capacity, block_records=block_records,
            logical_blocks=logical_blocks, spare_blocks=spare_blocks,
            head=int(source.shape[0]) % capacity, length=int(source.shape[0]),
            pages=pages, descriptors=descriptors, active_descriptor=0,
            inactive_descriptor_dirty=(),
            block_table=table,
            free_pages=free_pages,
            causal_root=bundle.digest, content_root=bundle.digest,
            version=int(bundle.version), topology_digest=topology, slot_epoch=0,
            resource_leases=resource_leases,
            lease_policies=tuple(
                LeasePolicy.retained(member) for member in resource_leases
            ),
            pool=pool,
            claimed_pages=claimed_pages,
        )
        with self._lock:
            duplicate = process_id in self._state
            if not duplicate:
                self._state[process_id] = state
                self._data_allocations += 1 if pool is not None else 2
        if duplicate:
            if lease is not None:
                self._ledger.release(lease)
            if pool is not None:
                pool.release(owner=process_id, pages=claimed_pages)
            raise PagedKVError("process is already bound")
        return self.snapshot(process_id=process_id, plan=plan)

    def snapshot(self, *, process_id: str, plan: ProgramPlan) -> ProcessSnapshot:
        with self._lock:
            return self._snapshot(plan, process_id, self._require(process_id))

    def _snapshot(
        self, plan: ProgramPlan, process_id: str, state: _PagedState,
    ) -> ProcessSnapshot:
        return ProcessSnapshot(
            causal_root=state.causal_root, logical_version=state.version,
            physical_root=PhysicalRootHandle(
                worker_epoch=self._worker_epoch,
                arena_class_id=self._arena_class_id,
                slot_id=f"paged-kv:{process_id}", slot_epoch=state.slot_epoch,
                representation=self.representation,
                backend_root=state.content_root,
            ),
            lifecycle_tier=LifecycleTier.RESIDENT,
            plan_digest=plan.plan_digest, resource_leases=state.resource_leases,
        )

    def topology_digest(self, snapshot: ProcessSnapshot) -> str:
        return self._require_by_snapshot(snapshot)[1].topology_digest

    def validate_snapshot(self, snapshot: ProcessSnapshot, plan: ProgramPlan) -> None:
        if snapshot.plan_digest != plan.plan_digest:
            raise PagedKVError("snapshot plan differs from paged KV plan")
        _process_id, state = self._require_by_snapshot(snapshot)
        root = snapshot.physical_root
        if (
            snapshot.logical_version != state.version
            or snapshot.causal_root != state.causal_root
            or root.backend_root != state.content_root
            or root.slot_epoch != state.slot_epoch
        ):
            raise PagedKVError("paged KV snapshot root is stale")
        if plan.data_topology_digest != state.topology_digest:
            raise PagedKVError("paged KV topology differs from plan")

    def bind_transition(
        self, *, permit: AttemptPermit, predecessor: ProcessSnapshot,
        plan: ProgramPlan, producer: CertifiedRingDeltaProducer,
        slot: Any, inputs: Mapping[str, Any],
    ) -> _BoundPagedRegion:
        """Bind private pages/table views for exactly one lane-owned region."""
        self.validate_snapshot(predecessor, plan)
        if not isinstance(producer, CertifiedRingDeltaProducer):
            raise PagedKVError("paged KV transition requires a sealed delta producer")
        if producer.plan.plan_digest != plan.plan_digest:
            raise PagedKVError("paged KV producer belongs to another plan")
        if (
            permit.base_root != predecessor.causal_root
            or permit.base_version != predecessor.logical_version
            or permit.plan_digest != plan.plan_digest
        ):
            raise PagedKVError("paged KV execution permit is stale")
        reserved = {"pages", "block_table", "metadata"}
        if reserved.intersection(inputs):
            raise PagedKVError("live paged KV tensors cannot be supplied by a caller")
        required = set(producer.input_names)
        if not reserved.issubset(required) or required != reserved | set(inputs):
            raise PagedKVError("paged KV producer input ABI differs from the live ABI")
        with self._lock:
            state = self._require(permit.process_id)
            if self._state.get(permit.process_id) is not state:
                raise PagedKVError("paged KV state changed before execution")
            if any(
                execution.permit.process_id == permit.process_id
                for execution in self._executing.values()
            ) or any(
                item.candidate.process_id == permit.process_id
                for item in self._pending.values()
            ):
                raise PagedKVError("one paged KV operation is already in flight")
            execution_key = (permit.process_id, permit.permit_nonce)
            descriptor = state.descriptors[state.active_descriptor]
            live = {
                "pages": state.pages,
                "block_table": descriptor.narrow(0, 0, state.logical_blocks),
                "metadata": descriptor.narrow(0, state.logical_blocks, 2),
            }
            if isinstance(inputs, BoundInputView):
                inputs.write_dynamic(live)
                inputs.mark_complete()
                ordered = inputs
            else:
                merged = {**dict(inputs), **live}
                ordered = {name: merged[name] for name in producer.input_names}
            bound = _BoundPagedRegion(
                permit=permit, predecessor=predecessor, plan=plan,
                producer=producer, slot=slot, inputs=ordered,
                execution_key=execution_key, state=state,
                authority=_BOUND_PAGED_REGION_AUTHORITY,
            )
            self._executing[execution_key] = _ExecutingPaged(
                permit, state, None,
            )
            return bound

    def submit_bound_transition(
        self, bound: _BoundPagedRegion,
    ) -> CertifiedRingDelta:
        """Consume one fresh paged binding; this cannot publish a successor."""
        if (
            not isinstance(bound, _BoundPagedRegion)
            or bound._authority is not _BOUND_PAGED_REGION_AUTHORITY
        ):
            raise PagedKVError("paged region is not a fresh arena binding")
        with self._lock:
            if bound._submitted:
                raise PagedKVError("paged region is not a fresh arena binding")
            execution = self._executing.get(bound._execution_key)
            if (
                execution is None
                or execution.state is not bound._state
                or execution.permit != bound.permit
                or execution.produced is not None
            ):
                raise PagedKVError("paged region is not a fresh arena binding")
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
                    raise PagedKVError("paged KV execution ownership changed")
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

    def abandon_bound_transition(self, bound: _BoundPagedRegion) -> None:
        """Release a bound-but-unsubmitted paged region without a mutation."""
        if not self.try_abandon_bound_transition(bound):
            raise PagedKVError("paged region cannot be abandoned")

    def try_abandon_bound_transition(self, bound: _BoundPagedRegion) -> bool:
        """Best-effort strategy cleanup; false means submit already consumed it."""
        if (
            not isinstance(bound, _BoundPagedRegion)
            or bound._authority is not _BOUND_PAGED_REGION_AUTHORITY
        ):
            raise PagedKVError("paged region cannot be abandoned")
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
                raise PagedKVError("paged KV execution ownership changed")
            bound._submitted = True
            self._executing.pop(bound._execution_key)
            return True

    def produce_transition(
        self, *, permit: AttemptPermit, predecessor: ProcessSnapshot,
        plan: ProgramPlan, producer: CertifiedRingDeltaProducer,
        slot: Any, inputs: Mapping[str, Any],
    ) -> CertifiedRingDelta:
        """Compatibility path; lane issuance uses the explicit bind/submit seam."""
        return self.submit_bound_transition(self.bind_transition(
            permit=permit, predecessor=predecessor, plan=plan,
            producer=producer, slot=slot, inputs=inputs,
        ))

    def abandon_transition(self, produced: CertifiedRingDelta) -> bool:
        """Strictly release one submitted but unadopted live-state read."""
        if not self.try_abandon_transition(produced):
            raise PagedKVError("paged KV result is not an in-flight execution")
        return True

    def try_abandon_transition(self, produced: CertifiedRingDelta) -> bool:
        """Wait for terminal safety, then release an unadopted live-state read.

        False means the normal prepare rollback already released the receipt.
        """
        with self._lock:
            match = next((
                (nonce, execution) for nonce, execution in self._executing.items()
                if execution.produced is produced
            ), None)
        if match is None:
            return False
        nonce, _execution = match
        if not produced.terminal.assigned:
            if produced.slot.stream is None:
                produced.terminal.succeed()
            else:
                produced.terminal.record_on_cuda(stream=produced.slot.stream)
        produced.terminal.wait_safety()
        with self._lock:
            current = self._executing.get(nonce)
            if current is None or current.produced is not produced:
                return False
            self._executing.pop(nonce, None)
        return True

    def prepare(
        self, *, permit: AttemptPermit, predecessor: ProcessSnapshot,
        plan: ProgramPlan, produced: CertifiedRingDelta,
        deterministic_effect_metadata: Mapping[str, Any],
    ) -> PagedKVCandidate:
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
    ) -> PagedKVCandidate:
        self.validate_snapshot(predecessor, plan)
        if (
            permit.base_root != predecessor.causal_root
            or permit.base_version != predecessor.logical_version
            or permit.plan_digest != plan.plan_digest
        ):
            raise PagedKVError("paged KV permit does not bind the predecessor")
        with self._lock:
            state = self._require(permit.process_id)
            if predecessor.physical_root.slot_id != f"paged-kv:{permit.process_id}":
                raise PagedKVError("paged KV permit belongs to another process")
            if any(
                item.candidate.process_id == permit.process_id
                for item in self._pending.values()
            ):
                raise PagedKVError("one paged KV attempt is already pending")
        if not isinstance(produced, CertifiedRingDelta):
            raise PagedKVError("paged KV state requires a sealed producer receipt")
        produced.validate(permit=permit, plan=plan)
        with self._lock:
            execution_key = (permit.process_id, permit.permit_nonce)
            execution = self._executing.get(execution_key)
            if (
                execution is None or execution.produced is not produced
                or execution.state is not state
            ):
                raise PagedKVError("paged KV delta did not consume the live predecessor")
        value = produced.value
        if (
            value.ndim != state.pages.ndim - 1
            or tuple(value.shape[1:]) != tuple(state.pages.shape[2:])
            or value.dtype != state.pages.dtype or value.device != state.pages.device
        ):
            raise PagedKVError("paged KV append topology mismatch")
        count = int(value.shape[0])
        if count < 1 or count > state.capacity:
            raise PagedKVError("paged KV delta is invalid")
        if plan.max_delta_records is not None and count > plan.max_delta_records:
            raise PagedKVError("paged KV delta exceeds the admitted record bound")
        appended_bytes = int(value.numel() * value.element_size())
        if appended_bytes > plan.resource_bounds.candidate_data_bytes:
            raise PagedKVError("paged KV delta exceeds the admitted CANDIDATE_DATA bound")

        extents = self._write_extents(state.head, count, state.capacity)
        touched = self._blocks_for_extents(
            extents, state.block_records, state.capacity,
        )
        if len(touched) > len(state.free_pages):
            raise PagedKVError("paged KV replacement reserve is exhausted")
        replacements = state.free_pages[:len(touched)]
        replacement_by_block = dict(zip(touched, replacements, strict=True))
        candidate_table = list(state.block_table)
        copied_bytes = 0
        partial_page_copy_launches = 0
        payload_write_launches = 0
        descriptor_repair_slots = state.inactive_descriptor_dirty
        descriptor_update_slots = tuple(sorted({
            *replacement_by_block,
            state.logical_blocks,
            state.logical_blocks + 1,
        }))
        descriptor_repair_bytes = (
            len(descriptor_repair_slots) * state.descriptors.element_size()
        )
        descriptor_update_bytes = (
            len(descriptor_update_slots) * state.descriptors.element_size()
        )
        descriptor_repair_launches = len(descriptor_repair_slots)
        descriptor_update_launches = len(descriptor_update_slots)
        cursor = 0
        try:
            stream_context = (
                torch.cuda.stream(produced.slot.stream)
                if produced.slot.stream is not None else nullcontext()
            )
            with stream_context, torch.no_grad():
                for block, replacement in replacement_by_block.items():
                    if not self._block_fully_overwritten(
                        block=block, extents=extents,
                        block_records=state.block_records, capacity=state.capacity,
                    ):
                        target = state.pages[replacement]
                        target.copy_(state.pages[state.block_table[block]])
                        copied_bytes += int(target.numel() * target.element_size())
                        partial_page_copy_launches += 1
                    candidate_table[block] = replacement
                for extent in extents:
                    remaining = extent.length
                    position = extent.start
                    while remaining:
                        block = position // state.block_records
                        offset = position % state.block_records
                        length = min(remaining, state.block_records - offset)
                        page = replacement_by_block[block]
                        state.pages[page].narrow(0, offset, length).copy_(
                            value.detach().narrow(0, cursor, length)
                        )
                        payload_write_launches += 1
                        position += length
                        cursor += length
                        remaining -= length
                inactive = 1 - state.active_descriptor
                # The inactive descriptor is a stale generation from two
                # transitions ago. Repair only slots changed since it was
                # active; copying the whole table made a one-token update
                # scale with configured cache capacity.
                for slot_index in descriptor_repair_slots:
                    state.descriptors[inactive, slot_index].copy_(
                        state.descriptors[state.active_descriptor, slot_index]
                    )
                for block, page in replacement_by_block.items():
                    state.descriptors[inactive, block].fill_(page)
                next_head = (state.head + count) % state.capacity
                next_length = min(state.capacity, state.length + count)
                state.descriptors[inactive, state.logical_blocks].fill_(next_head)
                state.descriptors[inactive, state.logical_blocks + 1].fill_(
                    next_length
                )
            if produced.slot.stream is None:
                produced.terminal.succeed()
            else:
                produced.terminal.record_on_cuda(stream=produced.slot.stream)
        except BaseException:
            # CUDA/Python adoption can fail after partially repairing the
            # inactive descriptor.  It is not authoritative, but record every
            # possibly touched slot so the next attempt repairs it from the
            # still-authoritative generation.  This preserves failure safety
            # without a capacity-sized descriptor clone.
            self._mark_inactive_descriptor_dirty(
                process_id=permit.process_id, state=state,
                slots=(*descriptor_repair_slots, *descriptor_update_slots),
            )
            if not produced.terminal.done:
                error = PagedKVError("paged KV delta adoption failed")
                if produced.slot.stream is None:
                    produced.terminal.fail(error)
                else:
                    produced.terminal.fail_after_cuda(
                        stream=produced.slot.stream, error=error,
                    )
            raise

        next_version = state.version + 1
        causal_root = causal_successor_root(
            predecessor_root=permit.base_root, plan_digest=permit.plan_digest,
            request_digest=permit.request_digest,
            next_logical_version=next_version,
            deterministic_effect_metadata=deterministic_effect_metadata,
        )
        content_root = hashlib.sha256("\0".join((
            "djinn-v4-ring-paged-content-v1", state.content_root,
            produced.producer_digest, permit.request_digest,
            str(next_head), str(next_length), str(next_version),
        )).encode()).hexdigest()
        old_pages = tuple(state.block_table[block] for block in touched)
        next_free = state.free_pages[len(touched):] + old_pages
        prepared_state = replace(
            state, head=next_head, length=next_length,
            active_descriptor=1 - state.active_descriptor,
            inactive_descriptor_dirty=descriptor_update_slots,
            block_table=tuple(candidate_table), free_pages=next_free,
            causal_root=causal_root, content_root=content_root,
            version=next_version, slot_epoch=state.slot_epoch + 1,
        )
        successor = self._snapshot(plan, permit.process_id, prepared_state)
        candidate_ref: list[PagedKVCandidate] = []
        validated: list[ProcessSnapshot | None] = [None]
        rolled_prepared: list[object] = [None]

        def validate(
            old: ProcessSnapshot, new: ProcessSnapshot, admitted: ProgramPlan,
        ) -> None:
            self.validate_successor(old, new, admitted)
            with self._lock:
                if self._state.get(permit.process_id) is not state:
                    raise PagedKVError("paged KV predecessor changed during preparation")
            for page, version in zip(
                replacements, candidate_page_versions, strict=True,
            ):
                if int(state.pages[page]._version) != version:
                    raise PagedKVError("private paged KV block changed after preparation")
            validated[0] = new

        def commit(_leases: tuple[Any, ...]) -> ProcessSnapshot:
            with self._lock:
                candidate = candidate_ref[0]
                prepared = self._pending.get(id(candidate))
                if prepared is None or prepared.candidate is not candidate:
                    raise PagedKVError("paged KV candidate is no longer pending")
                if validated[0] is None:
                    raise PagedKVError("paged KV successor was not validated")
                self._state[permit.process_id] = prepared.state
                rolled_prepared[0] = self._pending.pop(id(candidate), None)
                self._written_bytes += appended_bytes
                self._copied_bytes += copied_bytes
                self._partial_page_copy_launches += partial_page_copy_launches
                self._payload_write_launches += payload_write_launches
                self._descriptor_repair_bytes += descriptor_repair_bytes
                self._descriptor_update_bytes += descriptor_update_bytes
                self._descriptor_repair_launches += descriptor_repair_launches
                self._descriptor_update_launches += descriptor_update_launches
                return validated[0]

        def rollback() -> None:
            with self._lock:
                prepared = rolled_prepared[0]
                if prepared is None or not candidate_ref:
                    return
                candidate = candidate_ref[0]
                self._state[permit.process_id] = state
                self._pending[id(candidate)] = prepared
                self._written_bytes -= appended_bytes
                self._copied_bytes -= copied_bytes
                self._partial_page_copy_launches -= partial_page_copy_launches
                self._payload_write_launches -= payload_write_launches
                self._descriptor_repair_bytes -= descriptor_repair_bytes
                self._descriptor_update_bytes -= descriptor_update_bytes
                self._descriptor_repair_launches -= descriptor_repair_launches
                self._descriptor_update_launches -= descriptor_update_launches
                rolled_prepared[0] = None
                self._mark_inactive_descriptor_dirty(
                    process_id=permit.process_id, state=state,
                    slots=descriptor_update_slots,
                )

        def discard() -> None:
            with self._lock:
                if candidate_ref:
                    self._pending.pop(id(candidate_ref[0]), None)
            # Candidate table slots may have been written even though logical
            # publication lost.  Mark them for sparse repair before the next
            # use of this inactive descriptor.
            self._mark_inactive_descriptor_dirty(
                process_id=permit.process_id, state=state,
                slots=descriptor_update_slots,
            )

        candidate_page_versions = tuple(
            int(state.pages[page]._version) for page in replacements
        )
        physical_commit = PreparedPhysicalCommit(
            backend=self, validate_callback=validate,
            commit_callback=commit, discard_callback=discard,
            rollback_callback=rollback,
        )
        candidate = PagedKVCandidate(
            process_id=permit.process_id, predecessor=predecessor,
            successor=successor, extents=extents, touched_blocks=touched,
            replacement_pages=replacements, appended_bytes=appended_bytes,
            copied_bytes=copied_bytes,
            partial_page_copy_launches=partial_page_copy_launches,
            payload_write_launches=payload_write_launches,
            descriptor_repair_bytes=descriptor_repair_bytes,
            descriptor_update_bytes=descriptor_update_bytes,
            descriptor_repair_launches=descriptor_repair_launches,
            descriptor_update_launches=descriptor_update_launches,
            candidate_lease=None,
            terminal=produced.terminal, physical_commit=physical_commit,
            lease_policies=state.lease_policies,
        )
        candidate_ref.append(candidate)
        prepared = _PreparedPaged(
            candidate, prepared_state, state, candidate_page_versions,
        )
        self._register_pending_candidate(
            candidate=candidate, prepared=prepared,
            execution_key=execution_key,
        )
        return candidate

    def _register_pending_candidate(
        self, *, candidate: PagedKVCandidate, prepared: _PreparedPaged,
        execution_key: tuple[str, str],
    ) -> None:
        with self._lock:
            if id(candidate) in self._pending:
                raise PagedKVError("paged KV candidate is already pending")
            self._pending[id(candidate)] = prepared
            self._executing.pop(execution_key, None)

    def _mark_inactive_descriptor_dirty(
        self, *, process_id: str, state: _PagedState, slots: tuple[int, ...],
    ) -> None:
        """Record sparse repair needed after an uncommitted descriptor write.

        This changes only internal reusable physical-generation bookkeeping;
        causal root, content root, logical version, and active descriptor stay
        exactly as they were.  A stale process snapshot therefore remains the
        authoritative predecessor while its inactive scratch generation is
        made repairable.
        """
        normalized = tuple(sorted(set(slots)))
        if any(slot < 0 or slot >= state.logical_blocks + 2 for slot in normalized):
            raise PagedKVError("paged KV descriptor repair slot is invalid")
        with self._lock:
            current = self._state.get(process_id)
            if current is state:
                self._state[process_id] = replace(
                    state,
                    inactive_descriptor_dirty=tuple(sorted(set(
                        state.inactive_descriptor_dirty + normalized,
                    ))),
                )

    def _rollback_failed_prepare(
        self, *, permit: AttemptPermit, predecessor: ProcessSnapshot,
        produced: CertifiedRingDelta, error: BaseException,
        allow_unbound_execution: bool = False,
    ) -> None:
        """Terminal-fenced rollback of execution and pending-page custody."""
        execution_key = (permit.process_id, permit.permit_nonce)
        with self._lock:
            execution = self._executing.get(execution_key)
            pending_owned = any(
                prepared.candidate.process_id == permit.process_id
                and prepared.candidate.predecessor == predecessor
                and prepared.candidate.terminal is getattr(produced, "terminal", None)
                for prepared in self._pending.values()
            )
            if not (
                execution is not None and (
                    execution.produced is produced
                    or allow_unbound_execution and execution.produced is None
                )
            ) and not pending_owned:
                return
        terminal = getattr(produced, "terminal", None)
        slot = getattr(produced, "slot", None)
        if isinstance(terminal, TerminalCompletion) and not terminal.done:
            rollback_error = PagedKVError(
                f"paged KV candidate preparation failed: {type(error).__name__}"
            )
            stream = getattr(slot, "stream", None)
            if stream is None:
                terminal.fail(rollback_error)
            else:
                terminal.fail_after_cuda(stream=stream, error=rollback_error)
        if isinstance(terminal, TerminalCompletion):
            terminal.wait_safety()
        with self._lock:
            self._executing.pop(execution_key, None)
            for key, prepared in tuple(self._pending.items()):
                if (
                    prepared.candidate.process_id == permit.process_id
                    and prepared.candidate.predecessor == predecessor
                ):
                    self._pending.pop(key, None)

    def publication_successor(
        self, candidate: PagedKVCandidate, transfer: PreparedResourceTransfer,
    ) -> ProcessSnapshot:
        del transfer
        if candidate.candidate_lease is not None:
            raise PagedKVError("paged KV candidates cannot own allocation tickets")
        if candidate.successor.resource_leases != candidate.predecessor.resource_leases:
            raise PagedKVError("paged KV candidate changed physical resources")
        return candidate.successor

    def publish(self, candidate: PagedKVCandidate) -> ProcessSnapshot:
        del candidate
        raise PagedKVError("direct paged KV publication is forbidden; use ProcessAuthority")

    def validate_successor(
        self, predecessor: ProcessSnapshot, successor: ProcessSnapshot,
        plan: ProgramPlan,
    ) -> None:
        if successor.logical_version != predecessor.logical_version + 1:
            raise PagedKVError("paged KV successor must advance one version")
        if successor.plan_digest != plan.plan_digest:
            raise PagedKVError("paged KV successor changed plan")
        with self._lock:
            prepared = next((
                item for item in self._pending.values()
                if item.candidate.predecessor == predecessor
                and self._same_snapshot_identity(item.candidate.successor, successor)
            ), None)
            if prepared is None:
                raise PagedKVError("successor is not a prepared paged KV candidate")
            if successor.resource_leases != predecessor.resource_leases:
                raise PagedKVError("paged KV successor resource lineage changed")

    def discard_candidate(self, snapshot: ProcessSnapshot) -> None:
        with self._lock:
            matches = tuple(
                item.candidate for item in self._pending.values()
                if item.candidate.successor == snapshot
            )
        for candidate in matches:
            if not candidate.terminal.done:
                raise PagedKVError("cannot recycle paged KV blocks before terminal safety")
            candidate.physical_commit.discard()

    def retire_snapshot(
        self, predecessor: ProcessSnapshot, successor: ProcessSnapshot,
    ) -> None:
        if predecessor.physical_root.slot_id != successor.physical_root.slot_id:
            raise PagedKVError("paged KV state must retain its slot")

    def release_snapshot(self, snapshot: ProcessSnapshot) -> None:
        key = self._release_key(snapshot)
        pool_release: tuple[PagedKVBlockPool, str, tuple[int, ...]] | None = None
        with self._lock:
            if key in self._released:
                return
            process_id, state = self._require_by_snapshot(snapshot)
            if state.version != snapshot.logical_version:
                raise PagedKVError("cannot release stale paged KV snapshot")
            if any(
                item.candidate.process_id == process_id
                for item in self._pending.values()
            ):
                raise PagedKVError("cannot release paged KV with a pending candidate")
            if any(
                execution.permit.process_id == process_id
                for execution in self._executing.values()
            ):
                raise PagedKVError("cannot release paged KV with live execution")
            self._state.pop(process_id, None)
            self._released.add(key)
            if state.pool is not None:
                pool_release = (state.pool, process_id, state.claimed_pages)
        if pool_release is not None:
            pool, owner, pages = pool_release
            pool.release(owner=owner, pages=pages)

    def snapshot_tensor(self, process_id: str) -> torch.Tensor:
        """Materialize a copy for tests/oracles; never part of the hot ABI."""
        with self._lock:
            state = self._require(process_id)
            result = torch.empty(
                (state.length, *tuple(state.pages.shape[2:])),
                dtype=state.pages.dtype, device=state.pages.device,
            )
            start = 0 if state.length < state.capacity else state.head
            for output_index in range(state.length):
                logical_position = (start + output_index) % state.capacity
                block = logical_position // state.block_records
                offset = logical_position % state.block_records
                result[output_index].copy_(
                    state.pages[state.block_table[block], offset]
                )
            return result

    def ownership_census(self, process_id: str) -> Mapping[str, Any]:
        """Return immutable IDs/counters only; never expose writable tensors."""
        with self._lock:
            state = self._require(process_id)
            used = tuple(sorted(state.block_table))
            free = tuple(sorted(state.free_pages))
            return {
                "active_pages": used, "free_pages": free,
                "claimed_pages": tuple(sorted(state.claimed_pages)),
                "physical_blocks": int(state.pages.shape[0]),
                "logical_blocks": state.logical_blocks,
                "spare_blocks": state.spare_blocks,
                "active_descriptor": state.active_descriptor,
                "head": state.head, "length": state.length,
            }

    @staticmethod
    def _copy_dense_into_pages(
        *, pages: torch.Tensor, table: tuple[int, ...],
        destination_start: int, value: torch.Tensor, block_records: int,
    ) -> None:
        cursor = 0
        remaining = int(value.shape[0])
        position = destination_start
        while remaining:
            block = position // block_records
            offset = position % block_records
            length = min(remaining, block_records - offset)
            pages[table[block]].narrow(0, offset, length).copy_(
                value.narrow(0, cursor, length)
            )
            position += length
            cursor += length
            remaining -= length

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
            raise PagedKVError("paged KV extent escaped capacity")
        return tuple(sorted(blocks))

    @staticmethod
    def _block_fully_overwritten(
        *, block: int, extents: tuple[Extent, ...],
        block_records: int, capacity: int,
    ) -> bool:
        start = block * block_records
        stop = min(capacity, start + block_records)
        covered = 0
        for extent in extents:
            overlap_start = max(start, extent.start)
            overlap_stop = min(stop, extent.start + extent.length)
            covered += max(0, overlap_stop - overlap_start)
        return covered == stop - start

    def _require(self, process_id: str) -> _PagedState:
        try:
            return self._state[process_id]
        except KeyError as exc:
            raise PagedKVError("unknown paged KV process") from exc

    def _require_by_snapshot(
        self, snapshot: ProcessSnapshot,
    ) -> tuple[str, _PagedState]:
        root = snapshot.physical_root
        if (
            root.worker_epoch != self._worker_epoch
            or root.arena_class_id != self._arena_class_id
            or root.representation is not self.representation
        ):
            raise PagedKVError("snapshot belongs to another paged KV arena")
        with self._lock:
            for process_id, state in self._state.items():
                if root.slot_id == f"paged-kv:{process_id}":
                    return process_id, state
        raise PagedKVError("snapshot is not owned by this paged KV arena")

    @staticmethod
    def _release_key(snapshot: ProcessSnapshot) -> tuple[str, str, int]:
        root = snapshot.physical_root
        return root.worker_epoch, root.slot_id, root.slot_epoch

    @staticmethod
    def _same_snapshot_identity(
        left: ProcessSnapshot, right: ProcessSnapshot,
    ) -> bool:
        return replace(left, resource_leases=()) == replace(right, resource_leases=())


__all__ = [
    "PagedKVAttention", "PagedKVAttentionTransition", "PagedKVBlockPool",
    "PagedKVCandidate", "PagedKVError", "PagedKVResidencyArena",
]
