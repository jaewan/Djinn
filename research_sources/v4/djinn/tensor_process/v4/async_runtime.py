"""Asynchronous V4 execution substrate with separated residency and lanes.

This module is deliberately smaller than the future scheduler.  It provides
the performance-critical ownership split and one end-to-end enqueue path:

* ``ProgramArena`` owns one admitted executable and its measured resources;
* ``ResidencyArena`` owns process Data generations, never streams or runners;
* ``ExecutionLane`` owns one stream, reusable submission frames and issuance;
* ``CompletionReactor`` alone waits for terminal safety and finalizes work.

There is no batching or lifecycle policy here.  Those layers can be added only
after this substrate passes the single-transition gate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
import queue
import threading
from types import MappingProxyType
from typing import Any, Callable, Mapping, Protocol, runtime_checkable

import torch

from ..resources import (
    DeviceResourceLedger, PreparedResourceTransfer, ResourceLease,
    ResourceTransferRequest,
)
from .backend import (
    LeaseDisposition, LeasePolicy, PreparedCandidateCustody,
    PreparedPhysicalCommit, V4RepresentationBackend, require_v4_backend,
)
from .contract import (
    CertifiedExecutable, ExecutionSlot, LifecycleTier, ProgramPlan,
    PublicationCandidate, RepresentationKind, TerminalCompletion, _deep_freeze,
)
from .physical_a1 import (
    PhysicalTransitionWitnessSink, execute_matched_ring_a1,
    matched_physical_operation_receipt,
)
from .profiling import (
    CausalHostRecorder, NVTX_ENABLED, begin_host_span, begin_stage_span,
    causal_range, end_host_span, end_stage_span,
)
from .topology import DataTopology, describe_tensor_topology
from .transaction import AttemptPermit, PhysicalRootHandle, ProcessSnapshot
from .transfer import ReceiverIngressHandle


class AsyncRuntimeError(RuntimeError):
    pass


class TransitionCancelled(AsyncRuntimeError):
    pass


class LaneQuarantined(AsyncRuntimeError):
    pass


class PublicationCleanupError(AsyncRuntimeError):
    pass


class _PackageBuildFailure(AsyncRuntimeError):
    """Internal marker: authority never accepted cleanup custody."""

    def __init__(self, error: BaseException) -> None:
        super().__init__(str(error))
        self.error = error


class ResidencyFrontierError(AsyncRuntimeError):
    pass


class _FutureState(Enum):
    QUEUED = auto()
    SUBMITTED = auto()
    CANCELLING = auto()
    COMMITTING = auto()
    DONE = auto()


class TransitionFuture:
    """One transition result with linearized cancellation and publication."""

    def __init__(self, host_trace: CausalHostRecorder | None = None) -> None:
        self._done = threading.Event()
        self._submitted = threading.Event()
        self._lock = threading.Lock()
        self._state = _FutureState.QUEUED
        self._result: Any = None
        self._exception: BaseException | None = None
        if host_trace is not None and type(host_trace) is not CausalHostRecorder:
            raise TypeError("transition future host trace is invalid")
        self._host_trace = host_trace

    def cancel(self) -> bool:
        with self._lock:
            if self._state in (_FutureState.COMMITTING, _FutureState.DONE):
                return False
            self._state = _FutureState.CANCELLING
            return True

    @property
    def cancel_requested(self) -> bool:
        with self._lock:
            return self._state is _FutureState.CANCELLING

    @property
    def submitted(self) -> bool:
        return self._submitted.is_set()

    @property
    def done(self) -> bool:
        return self._done.is_set()

    def wait_submitted(self, timeout: float | None = None) -> bool:
        return self._submitted.wait(timeout)

    def result(self, timeout: float | None = None) -> Any:
        if not self._done.wait(timeout):
            raise TimeoutError("V4 transition did not complete before timeout")
        end_host_span(self._host_trace, "future_completion_and_caller_wakeup")
        if self._exception is not None:
            raise self._exception
        return self._result

    def _mark_submitted(self) -> bool:
        """Claim device submission unless cancellation won the same race."""
        with self._lock:
            if self._state is _FutureState.CANCELLING:
                return False
            if self._state is not _FutureState.QUEUED:
                raise AsyncRuntimeError(
                    f"cannot submit transition in state {self._state.name}"
                )
            self._state = _FutureState.SUBMITTED
            self._submitted.set()
            return True

    def _begin_commit(self) -> bool:
        """Linearize publication against cancellation.

        A false result means cancellation already won and publication is
        forbidden. Once this returns true, ``cancel()`` must return false.

        Optional instance probes ``_before_commit_linearization`` /
        ``_after_commit_linearization`` run outside the process lock and are
        reserved for tests that plant this CAS without class-patching.
        """
        before = getattr(self, "_before_commit_linearization", None)
        if callable(before):
            before()
        with self._lock:
            if self._state is _FutureState.CANCELLING:
                return False
            if self._state is not _FutureState.SUBMITTED:
                raise AsyncRuntimeError(
                    f"cannot commit transition in state {self._state.name}"
                )
            self._state = _FutureState.COMMITTING
        after = getattr(self, "_after_commit_linearization", None)
        if callable(after):
            after()
        return True

    def _finish(self, *, result: Any = None,
                exception: BaseException | None = None) -> None:
        with self._lock:
            if self._state is _FutureState.DONE:
                raise AsyncRuntimeError("transition future completed twice")
            self._result = result
            self._exception = exception
            self._state = _FutureState.DONE
            begin_host_span(self._host_trace, "future_completion_and_caller_wakeup")
            self._done.set()


@dataclass(frozen=True)
class ResidencyClassKey:
    device: str
    topology_digest: str
    representation: RepresentationKind
    shape_bucket: str
    executable_abi: str


@dataclass(frozen=True)
class ResidencyBindingDescriptor:
    process_id: str
    arena_id: str
    slot_id: str
    slot_epoch: int
    logical_generation: int
    class_key: ResidencyClassKey


@dataclass
class _ResidencyBinding:
    descriptor: ResidencyBindingDescriptor
    topology: DataTopology
    active_backings: dict[str, torch.Tensor]
    active_views: dict[str, torch.Tensor]
    inactive_backings: dict[str, torch.Tensor]
    inactive_views: dict[str, torch.Tensor]
    active_lease: ResourceLease | None
    candidate_lease: ResourceLease | None
    readiness: TerminalCompletion
    leased_token: object | None = None
    authority_owned: bool = False
    tearing_down: bool = False


class ResidencyLease:
    """Linear candidate permission for one process binding."""

    def __init__(self, *, arena: "ResidencyArena", binding: _ResidencyBinding,
                 token: object, generation: int) -> None:
        self._arena = arena
        self._binding = binding
        self._token = token
        self.generation = generation
        self._closed = False

    @property
    def descriptor(self) -> ResidencyBindingDescriptor:
        return self._binding.descriptor

    @property
    def candidate_descriptor(self) -> ResidencyBindingDescriptor:
        current = self._binding.descriptor
        return ResidencyBindingDescriptor(
            current.process_id, current.arena_id, current.slot_id,
            current.slot_epoch, current.logical_generation + 1,
            current.class_key,
        )

    @property
    def resource_leases(self) -> tuple[ResourceLease, ...]:
        return tuple(
            lease for lease in (
                self._binding.active_lease, self._binding.candidate_lease,
            ) if lease is not None
        )

    @property
    def lease_policies(self) -> tuple[LeasePolicy, ...]:
        """Declare the exact A/B generation swap before publication."""
        process_id = self._binding.descriptor.process_id
        policies = []
        if self._binding.active_lease is not None:
            policies.append(LeasePolicy.swapped(
                self._binding.active_lease,
                target_category="CANDIDATE_DATA", target_owner=process_id,
            ))
        if self._binding.candidate_lease is not None:
            policies.append(LeasePolicy.swapped(
                self._binding.candidate_lease,
                target_category="ACTIVE_DATA", target_owner=process_id,
            ))
        return tuple(policies)

    def execution_slot(
        self, *, stream: torch.cuda.Stream | None, frame_id: str,
    ) -> ExecutionSlot:
        if self._closed:
            raise AsyncRuntimeError("residency lease is closed")
        binding = self._binding
        return ExecutionSlot(
            slot_id=f"{binding.descriptor.slot_id}:{frame_id}",
            active_data=binding.active_views,
            inactive_data=binding.inactive_views,
            active_backings=binding.active_backings,
            inactive_backings=binding.inactive_backings,
            data_topology_digest=binding.topology.digest,
            stream=stream,
            allocation_tickets=tuple(
                lease for lease in (
                    binding.active_lease, binding.candidate_lease,
                ) if lease is not None
            ),
            generation=self.generation,
            leased=True,
        )

    def commit(
        self, terminal: TerminalCompletion,
        successor_leases: tuple[ResourceLease, ...] = (),
    ) -> ResidencyBindingDescriptor:
        if self._closed:
            raise AsyncRuntimeError("residency lease is closed")
        descriptor = self._arena._finish(
            self, terminal=terminal, commit=True,
            successor_leases=successor_leases,
        )
        self._closed = True
        return descriptor

    def discard(self, terminal: TerminalCompletion | None = None) -> None:
        if self._closed:
            return
        self._arena._finish(
            self, terminal=terminal, commit=False, successor_leases=(),
        )
        self._closed = True

    def prepared_physical_commit(
        self, terminal: TerminalCompletion,
    ) -> PreparedPhysicalCommit:
        prepared_descriptor: list[ResidencyBindingDescriptor | None] = [None]
        prepared_leases: list[
            tuple[ResourceLease | None, ResourceLease | None] | None
        ] = [None]
        residency_prior: list[object] = [None]

        def validate(
            predecessor: ProcessSnapshot, successor: ProcessSnapshot,
            plan: ProgramPlan,
        ) -> None:
            self._arena.validate_successor(predecessor, successor, plan)
            prepared_descriptor[0] = self._arena._prepare_activation(
                self, terminal,
            )
            by_token = {lease.token: lease for lease in successor.resource_leases}
            active = self._binding.active_lease
            candidate = self._binding.candidate_lease
            prepared_leases[0] = (
                by_token.get(candidate.token) if candidate is not None else None,
                by_token.get(active.token) if active is not None else None,
            )

        def commit(_leases: tuple[Any, ...]) -> ResidencyBindingDescriptor:
            descriptor = prepared_descriptor[0]
            if descriptor is None:
                # ProcessAuthority cannot reach this branch: its linear commit
                # capability requires successful validation first.
                raise AsyncRuntimeError("residency activation was not prepared")
            leases = prepared_leases[0]
            if leases is None:
                raise AsyncRuntimeError("residency lease transfer was not prepared")
            binding = self._binding
            residency_prior[0] = (
                binding.active_backings, binding.inactive_backings,
                binding.active_views, binding.inactive_views,
                binding.active_lease, binding.candidate_lease,
                binding.descriptor, binding.leased_token,
            )
            result = self._arena._activate_prevalidated(
                self, descriptor, active_lease=leases[0],
                candidate_lease=leases[1],
            )
            self._closed = True
            return result

        def rollback() -> None:
            prior = residency_prior[0]
            if prior is None:
                return
            with self._arena._lock:
                binding = self._binding
                (
                    binding.active_backings, binding.inactive_backings,
                    binding.active_views, binding.inactive_views,
                    binding.active_lease, binding.candidate_lease,
                    binding.descriptor, binding.leased_token,
                ) = prior
            self._closed = False
            residency_prior[0] = None

        return PreparedPhysicalCommit(
            backend=self._arena,
            validate_callback=validate,
            commit_callback=commit,
            discard_callback=lambda: self.discard(terminal),
            rollback_callback=rollback,
        )


class ResidencyArena:
    """Topology-keyed persistent Data independent of execution lanes."""

    requires_physical_commit = True

    def __init__(
        self, *, arena_id: str, plan: ProgramPlan, device: torch.device | str,
        ledger: DeviceResourceLedger | None = None,
        worker_epoch: str = "local-worker",
    ) -> None:
        if type(arena_id) is not str or not arena_id:
            raise ValueError("residency arena id is required")
        if type(worker_epoch) is not str or not worker_epoch:
            raise ValueError("worker epoch is required")
        self.arena_id = arena_id
        self.worker_epoch = worker_epoch
        self.plan = plan
        if plan.representation is not RepresentationKind.FULL_COPY:
            raise AsyncRuntimeError(
                "ResidencyArena implements FULL_COPY only"
            )
        self.backend_id = f"v4-residency:{arena_id}"
        self.representation = RepresentationKind.FULL_COPY
        self.device = _normalize_device(device)
        self.ledger = ledger
        self.class_key = ResidencyClassKey(
            str(self.device), plan.data_topology_digest, plan.representation,
            plan.batch_compatibility.shape_bucket, plan.plan_digest,
        )
        self._lock = threading.RLock()
        self._bindings: dict[str, _ResidencyBinding] = {}
        self._next_slot = 0
        self._backing_allocations = 0
        self._initialization_copied_bytes = 0
        self._transition_copied_bytes = 0
        self._transition_copy_operations = 0
        self._released_physical_roots: set[tuple[str, str, int]] = set()
        self._closed = False

    @property
    def backing_allocations(self) -> int:
        with self._lock:
            return self._backing_allocations

    @property
    def process_count(self) -> int:
        with self._lock:
            return len(self._bindings)

    @property
    def initialization_copied_bytes(self) -> int:
        with self._lock:
            return self._initialization_copied_bytes

    @property
    def transition_copied_bytes(self) -> int:
        with self._lock:
            return self._transition_copied_bytes

    @property
    def transition_copy_operations(self) -> int:
        with self._lock:
            return self._transition_copy_operations

    @staticmethod
    def _allocate_generation(
        topology: DataTopology, device: torch.device,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        backings = {
            storage.storage_id: torch.empty(
                storage.nbytes, dtype=torch.uint8, device=device,
            )
            for storage in topology.storages
        }
        views: dict[str, torch.Tensor] = {}
        for view in topology.views:
            try:
                dtype = getattr(torch, view.dtype.removeprefix("torch."))
            except AttributeError as exc:
                raise AsyncRuntimeError(
                    "certified residency dtype is unavailable"
                ) from exc
            tensor = torch.empty(0, dtype=dtype, device=device).set_(
                backings[view.storage_id].untyped_storage(),
                view.storage_offset, view.shape, view.stride,
            )
            tensor.requires_grad_(view.requires_grad)
            views[view.name] = tensor
        return backings, views

    def bind(
        self, *, process_id: str, committed: Mapping[str, torch.Tensor],
    ) -> ResidencyBindingDescriptor:
        if type(process_id) is not str or not process_id:
            raise AsyncRuntimeError("process id is required")
        expected = set(
            self.plan.read_before_write_groups + self.plan.full_overwrite_groups
        )
        if set(committed) != expected:
            raise AsyncRuntimeError("committed Data groups differ from the plan")
        if any(
            not isinstance(value, torch.Tensor) for value in committed.values()
        ):
            raise AsyncRuntimeError("committed Data must be tensors")
        topology = describe_tensor_topology(committed)
        if topology.digest != self.plan.data_topology_digest:
            raise AsyncRuntimeError("committed Data topology differs from the plan")
        if any(value.device != self.device for value in committed.values()):
            raise AsyncRuntimeError("committed Data is on another device")
        nbytes = sum(storage.nbytes for storage in topology.storages)
        bounds = self.plan.resource_bounds
        if (
            nbytes > bounds.active_data_bytes
            or nbytes > bounds.candidate_data_bytes
        ):
            raise AsyncRuntimeError(
                "FULL_COPY Data exceeds the admitted resource bounds"
            )
        with self._lock:
            if self._closed:
                raise AsyncRuntimeError("residency arena is closed")
            if process_id in self._bindings:
                raise AsyncRuntimeError("process is already resident")
        # Never nest arena->ledger. Publication uses process->ledger->arena.
        active_lease = candidate_lease = None
        if self.ledger is not None:
            active_lease = self.ledger.reserve(
                category="ACTIVE_DATA", owner=process_id, nbytes=nbytes,
            )
            try:
                candidate_lease = self.ledger.reserve(
                    category="CANDIDATE_DATA", owner=process_id,
                    nbytes=nbytes,
                )
            except BaseException:
                self.ledger.release(active_lease)
                raise
        try:
            active_backings, active_views = self._allocate_generation(
                topology, self.device,
            )
            inactive_backings, inactive_views = self._allocate_generation(
                topology, self.device,
            )
            source_by_storage = {
                view.storage_id: committed[view.name].untyped_storage()
                for view in topology.views
            }
            for storage in topology.storages:
                source = torch.empty(
                    0, dtype=torch.uint8, device=self.device,
                ).set_(
                    source_by_storage[storage.storage_id], 0,
                    (storage.nbytes,), (1,),
                )
                active_backings[storage.storage_id].copy_(source)
            readiness = (
                TerminalCompletion.record_cuda(
                    stream=torch.cuda.current_stream(self.device),
                ) if self.device.type == "cuda"
                else TerminalCompletion.completed()
            )
            # Binding is a cold administrative operation. Do not make a root
            # installable until its initial bytes are terminally safe.
            readiness.wait_safety()
            with self._lock:
                if self._closed:
                    raise AsyncRuntimeError("residency arena is closed")
                if process_id in self._bindings:
                    raise AsyncRuntimeError("process is already resident")
                slot_id = f"residency-{self._next_slot}"
                self._next_slot += 1
                descriptor = ResidencyBindingDescriptor(
                    process_id, self.arena_id, slot_id, 0, 0,
                    self.class_key,
                )
                self._bindings[process_id] = _ResidencyBinding(
                    descriptor, topology, active_backings, active_views,
                    inactive_backings, inactive_views, active_lease,
                    candidate_lease, readiness,
                )
                self._backing_allocations += 2 * len(topology.storages)
                self._initialization_copied_bytes += nbytes
                return descriptor
        except BaseException:
            if active_lease is not None:
                self.ledger.release(active_lease)
            if candidate_lease is not None:
                self.ledger.release(candidate_lease)
            raise

    def lease(
        self, *, process_id: str, stream: torch.cuda.Stream | None,
    ) -> ResidencyLease:
        with self._lock:
            binding = self._bindings.get(process_id)
            if binding is None:
                raise AsyncRuntimeError("process is not resident")
            if binding.tearing_down:
                raise AsyncRuntimeError("residency teardown is active")
            if binding.leased_token is not None:
                raise AsyncRuntimeError("process already has a residency candidate")
            if self.device.type == "cuda":
                if stream is None:
                    raise AsyncRuntimeError("CUDA residency requires a lane stream")
                binding.readiness.wait_on_stream(stream)
            elif stream is not None:
                raise AsyncRuntimeError("CPU residency cannot use a CUDA stream")
            token = object()
            binding.leased_token = token
            rbw_storage_ids = {
                view.storage_id for view in binding.topology.views
                if view.name in self.plan.read_before_write_groups
            }
            context = (
                torch.cuda.stream(stream) if stream is not None
                else __import__("contextlib").nullcontext()
            )
            try:
                with context:
                    for storage_id in rbw_storage_ids:
                        binding.inactive_backings[storage_id].copy_(
                            binding.active_backings[storage_id]
                        )
                self._transition_copied_bytes += sum(
                    storage.nbytes for storage in binding.topology.storages
                    if storage.storage_id in rbw_storage_ids
                )
                self._transition_copy_operations += len(rbw_storage_ids)
            except BaseException:
                if stream is not None:
                    try:
                        TerminalCompletion.record_cuda(
                            stream=stream,
                        ).wait_safety()
                    except BaseException as frontier_error:
                        # Keep the token permanently leased: reuse safety is
                        # unknown and the owning lane will be quarantined.
                        raise ResidencyFrontierError(
                            "FULL_COPY preparation frontier failed"
                        ) from frontier_error
                binding.leased_token = None
                raise
            return ResidencyLease(
                arena=self, binding=binding, token=token,
                generation=binding.descriptor.logical_generation + 1,
            )

    def _finish(
        self, lease: ResidencyLease, *, terminal: TerminalCompletion | None,
        commit: bool, successor_leases: tuple[ResourceLease, ...],
    ) -> ResidencyBindingDescriptor:
        if terminal is not None and not terminal.done:
            raise AsyncRuntimeError("residency cannot be reused before terminal safety")
        with self._lock:
            binding = self._bindings.get(lease.descriptor.process_id)
            if binding is not lease._binding or binding.leased_token is not lease._token:
                raise AsyncRuntimeError("stale residency lease")
            if commit:
                if binding.active_lease is not None:
                    prior = (binding.active_lease, binding.candidate_lease)
                    if binding.candidate_lease is None:
                        raise AsyncRuntimeError("residency lease set is incomplete")
                    by_token = {item.token: item for item in successor_leases}
                    if set(by_token) != {item.token for item in prior}:
                        raise AsyncRuntimeError(
                            "publication returned another residency lease set"
                        )
                    next_active = by_token[binding.candidate_lease.token]
                    next_candidate = by_token[binding.active_lease.token]
                    if (
                        next_active != binding.candidate_lease
                        or next_candidate != binding.active_lease
                    ):
                        raise AsyncRuntimeError(
                            "publication changed a retained residency ticket"
                        )
                elif successor_leases:
                    raise AsyncRuntimeError(
                        "unmetered residency received authority leases"
                    )
                binding.active_backings, binding.inactive_backings = (
                    binding.inactive_backings, binding.active_backings,
                )
                binding.active_views, binding.inactive_views = (
                    binding.inactive_views, binding.active_views,
                )
                if binding.active_lease is not None:
                    binding.active_lease = next_active
                    binding.candidate_lease = next_candidate
                previous = binding.descriptor
                binding.descriptor = ResidencyBindingDescriptor(
                    previous.process_id, previous.arena_id, previous.slot_id,
                    previous.slot_epoch, previous.logical_generation + 1,
                    previous.class_key,
                )
            binding.leased_token = None
            return binding.descriptor

    def _prepare_activation(
        self, lease: ResidencyLease, terminal: TerminalCompletion,
    ) -> ResidencyBindingDescriptor:
        """Perform every fallible activation check outside authority locks."""
        if not terminal.done:
            raise AsyncRuntimeError(
                "residency cannot be reused before terminal safety"
            )
        with self._lock:
            binding = self._bindings.get(lease.descriptor.process_id)
            if (
                binding is not lease._binding
                or binding.leased_token is not lease._token
            ):
                raise AsyncRuntimeError("stale residency lease")
            previous = binding.descriptor
            return ResidencyBindingDescriptor(
                previous.process_id, previous.arena_id, previous.slot_id,
                previous.slot_epoch, previous.logical_generation + 1,
                previous.class_key,
            )

    def _activate_prevalidated(
        self, lease: ResidencyLease,
        descriptor: ResidencyBindingDescriptor,
        *, active_lease: ResourceLease | None,
        candidate_lease: ResourceLease | None,
    ) -> ResidencyBindingDescriptor:
        """No-fail physical pointer swap consumed inside publication."""
        with self._lock:
            binding = lease._binding
            binding.active_backings, binding.inactive_backings = (
                binding.inactive_backings, binding.active_backings,
            )
            binding.active_views, binding.inactive_views = (
                binding.inactive_views, binding.active_views,
            )
            binding.active_lease = active_lease
            binding.candidate_lease = candidate_lease
            binding.descriptor = descriptor
            binding.leased_token = None
            return descriptor

    def snapshot(self, process_id: str) -> Mapping[str, torch.Tensor]:
        """Owned testing/oracle copy; never exposes authoritative storage."""
        with self._lock:
            binding = self._bindings.get(process_id)
            if binding is None:
                raise AsyncRuntimeError("process is not resident")
            if binding.tearing_down:
                raise AsyncRuntimeError("residency teardown is active")
            if binding.leased_token is not None:
                raise AsyncRuntimeError("cannot snapshot in-flight residency")
            _, views = _clone_private_tensors(binding.active_views)
            if self.device.type == "cuda":
                TerminalCompletion.record_cuda(
                    stream=torch.cuda.current_stream(self.device),
                ).wait_safety()
            return MappingProxyType(views)

    def authority_resource_leases(
        self, process_id: str,
    ) -> tuple[ResourceLease, ...]:
        """Linearly hand physical cleanup custody to ProcessAuthority."""
        with self._lock:
            binding = self._bindings.get(process_id)
            if binding is None:
                raise AsyncRuntimeError("process is not resident")
            if binding.tearing_down:
                raise AsyncRuntimeError("residency teardown is active")
            if binding.leased_token is not None:
                raise AsyncRuntimeError("cannot bind in-flight residency")
            binding.authority_owned = True
            return tuple(
                lease for lease in (
                    binding.active_lease, binding.candidate_lease,
                ) if lease is not None
            )

    def abandon_authority_custody(self, process_id: str) -> None:
        """Recover a binding only when administrative installation failed."""
        with self._lock:
            binding = self._bindings.get(process_id)
            if binding is None:
                raise AsyncRuntimeError("process is not resident")
            if binding.tearing_down:
                raise AsyncRuntimeError("residency teardown is active")
            if binding.leased_token is not None:
                raise AsyncRuntimeError("cannot recover in-flight residency")
            binding.authority_owned = False

    def physical_root(
        self, process_id: str, *, candidate: bool = False,
    ) -> PhysicalRootHandle:
        """Materialize a pointer-free handle; ProcessAuthority owns its use."""
        with self._lock:
            binding = self._bindings.get(process_id)
            if binding is None:
                raise AsyncRuntimeError("process is not resident")
            if binding.tearing_down:
                raise AsyncRuntimeError("residency teardown is active")
            descriptor = binding.descriptor
            generation = descriptor.logical_generation + int(candidate)
            return PhysicalRootHandle(
                self.worker_epoch, self.arena_id, descriptor.slot_id,
                descriptor.slot_epoch, self.representation,
                f"{process_id}:{generation}",
            )

    def topology_digest(self, snapshot: ProcessSnapshot) -> str:
        del snapshot
        return self.plan.data_topology_digest

    def validate_snapshot(
        self, snapshot: ProcessSnapshot, plan: ProgramPlan,
    ) -> None:
        if plan.plan_digest != self.plan.plan_digest:
            raise AsyncRuntimeError("snapshot uses another residency plan")
        process_id, generation = self._root_identity(snapshot)
        with self._lock:
            binding = self._bindings.get(process_id)
            if binding is None:
                raise AsyncRuntimeError("snapshot residency is absent")
            if binding.tearing_down:
                raise AsyncRuntimeError("residency teardown is active")
            if generation != binding.descriptor.logical_generation:
                raise AsyncRuntimeError("snapshot residency generation is stale")
            root = snapshot.physical_root
            if (
                root.slot_id != binding.descriptor.slot_id
                or root.slot_epoch != binding.descriptor.slot_epoch
            ):
                raise AsyncRuntimeError("snapshot names another physical slot")
            if snapshot.lifecycle_tier is not LifecycleTier.RESIDENT:
                raise AsyncRuntimeError("ResidencyArena snapshot is not resident")
            observed = {lease.token: lease for lease in snapshot.resource_leases}
            expected = {
                lease.token: lease
                for lease in (
                    binding.active_lease, binding.candidate_lease,
                ) if lease is not None
            }
            if observed != expected:
                raise AsyncRuntimeError("snapshot changed retained residency tickets")

    def validate_successor(
        self, predecessor: ProcessSnapshot, successor: ProcessSnapshot,
        plan: ProgramPlan,
    ) -> None:
        self.validate_snapshot(predecessor, plan)
        process_id, generation = self._root_identity(successor)
        old_process_id, old_generation = self._root_identity(predecessor)
        if process_id != old_process_id or generation != old_generation + 1:
            raise AsyncRuntimeError("successor names another residency generation")
        if successor.physical_root.slot_id != predecessor.physical_root.slot_id:
            raise AsyncRuntimeError("successor moved to another residency slot")
        old_resources = {lease.token: lease for lease in predecessor.resource_leases}
        new_resources = {lease.token: lease for lease in successor.resource_leases}
        if set(new_resources) != set(old_resources):
            raise AsyncRuntimeError("FULL_COPY successor changed retained tickets")
        for token, old in old_resources.items():
            new = new_resources[token]
            expected_category = (
                "ACTIVE_DATA" if old.category == "CANDIDATE_DATA"
                else "CANDIDATE_DATA" if old.category == "ACTIVE_DATA"
                else ""
            )
            if (
                not expected_category or new.ledger is not old.ledger
                or new.nbytes != old.nbytes or new.category != expected_category
            ):
                raise AsyncRuntimeError(
                    "FULL_COPY successor did not swap generation tickets"
                )

    def discard_candidate(self, snapshot: ProcessSnapshot) -> None:
        # The completion reactor owns the linear ResidencyLease and performs
        # the actual discard after ProcessAuthority aborts attempt resources.
        self._root_identity(snapshot)

    def retire_snapshot(
        self, predecessor: ProcessSnapshot, successor: ProcessSnapshot,
    ) -> None:
        del predecessor, successor

    def release_snapshot(self, snapshot: ProcessSnapshot) -> None:
        key = self._release_key(snapshot)
        with self._lock:
            if key in self._released_physical_roots:
                return
        self.validate_snapshot(snapshot, self.plan)
        process_id, _ = self._root_identity(snapshot)
        with self._lock:
            binding = self._bindings.get(process_id)
            if binding is None or not binding.authority_owned:
                raise AsyncRuntimeError(
                    "ProcessAuthority does not own this residency binding"
                )
        self._unbind(process_id, release_leases=False)
        with self._lock:
            self._released_physical_roots.add(key)

    @staticmethod
    def _release_key(snapshot: ProcessSnapshot) -> tuple[str, str, int]:
        root = snapshot.physical_root
        return (root.worker_epoch, root.slot_id, root.slot_epoch)

    def _root_identity(self, snapshot: ProcessSnapshot) -> tuple[str, int]:
        root = snapshot.physical_root
        if (
            root.worker_epoch != self.worker_epoch
            or
            root.arena_class_id != self.arena_id
            or root.representation is not self.representation
        ):
            raise AsyncRuntimeError("physical root belongs to another arena")
        try:
            process_id, generation_text = root.backend_root.rsplit(":", 1)
            generation = int(generation_text)
        except (TypeError, ValueError) as exc:
            raise AsyncRuntimeError("physical root identity is invalid") from exc
        if not process_id or generation < 0:
            raise AsyncRuntimeError("physical root identity is invalid")
        return process_id, generation

    def unbind(self, process_id: str) -> None:
        self._unbind(process_id, release_leases=True)

    def _unbind(self, process_id: str, *, release_leases: bool) -> None:
        with self._lock:
            binding = self._bindings.get(process_id)
            if binding is None:
                return
            if binding.tearing_down:
                raise AsyncRuntimeError("residency teardown is already active")
            if binding.leased_token is not None:
                raise AsyncRuntimeError("cannot unbind in-flight residency")
            if release_leases and binding.authority_owned:
                raise AsyncRuntimeError(
                    "authority-owned residency must be released by ProcessAuthority"
                )
            if not binding.readiness.done:
                binding.readiness.wait_safety()
            leases = tuple(
                lease for lease in (
                    binding.active_lease, binding.candidate_lease,
                ) if lease is not None
            ) if release_leases else ()
            binding.tearing_down = True
        try:
            if leases:
                leases[0].ledger.release_many(leases)
        except BaseException:
            with self._lock:
                if self._bindings.get(process_id) is binding:
                    binding.tearing_down = False
            raise
        with self._lock:
            if self._bindings.get(process_id) is binding:
                del self._bindings[process_id]

    def close(self) -> None:
        with self._lock:
            if any(
                binding.leased_token is not None
                for binding in self._bindings.values()
            ):
                raise AsyncRuntimeError("residency arena has in-flight work")
            process_ids = tuple(self._bindings)
        for process_id in process_ids:
            self.unbind(process_id)
        with self._lock:
            self._closed = True


class ProgramArena:
    """One admitted executable plus measured program/lane resource bounds."""

    def __init__(
        self, *, arena_id: str, executable: CertifiedExecutable,
        ledger: DeviceResourceLedger | None = None, program_nbytes: int = 0,
        runner_count: int = 1,
        text_inputs: Mapping[str, torch.Tensor] | None = None,
        text_arena: Any | None = None,
        resource_qualification: Any | None = None,
        require_resource_qualification: bool | None = None,
        allow_unsealed_for_tests: bool = False,
        qualification_permit: Any | None = None,
    ) -> None:
        if type(arena_id) is not str or not arena_id:
            raise ValueError("program arena id is required")
        if type(program_nbytes) is not int or program_nbytes < 0:
            raise ValueError("program bytes must be a non-negative integer")
        if type(runner_count) is not int or runner_count < 1:
            raise ValueError("program runner count must be positive")
        if allow_unsealed_for_tests and qualification_permit is not None:
            raise AsyncRuntimeError(
                "qualification bootstrap cannot enable test publishers"
            )
        self.arena_id = arena_id
        self.allows_test_publishers = allow_unsealed_for_tests
        from .certification import CertifiedTorchExecutable
        if (
            (
                not isinstance(executable, CertifiedTorchExecutable)
                or executable.is_test_artifact
            )
            and not allow_unsealed_for_tests
        ):
            raise AsyncRuntimeError(
                "ProgramArena production path requires a sealed V4 artifact"
            )
        self.executable = executable
        self.plan = executable.descriptor()
        from .qualification import (
            ArtifactQualificationPermit, ArtifactResourceQualification,
            QualificationError,
        )
        sealed_cuda = (
            isinstance(executable, CertifiedTorchExecutable)
            and executable.execution_device.type == "cuda"
        )
        required = sealed_cuda if require_resource_qualification is None else require_resource_qualification
        if type(required) is not bool:
            raise TypeError("resource qualification requirement must be boolean")
        if (
            require_resource_qualification is False
            and sealed_cuda
            and not allow_unsealed_for_tests
        ):
            raise AsyncRuntimeError(
                "disabling CUDA resource qualification is test-only"
            )
        if resource_qualification is not None:
            if not isinstance(resource_qualification, ArtifactResourceQualification):
                raise TypeError("ProgramArena resource qualification is invalid")
            try:
                resource_qualification.validate_for(executable, lane_count=runner_count)
            except QualificationError as exc:
                raise AsyncRuntimeError(str(exc)) from exc
        qualification_bootstrap = qualification_permit is not None
        if qualification_bootstrap:
            if not isinstance(qualification_permit, ArtifactQualificationPermit):
                raise AsyncRuntimeError("ProgramArena qualification permit is invalid")
            if resource_qualification is not None or not required:
                raise AsyncRuntimeError(
                    "qualification bootstrap requires an unqualified required arena"
                )
            try:
                qualification_permit.claim_for(
                    executable, lane_count=runner_count,
                )
            except QualificationError as exc:
                raise AsyncRuntimeError(str(exc)) from exc
        if (
            required and resource_qualification is None
            and not allow_unsealed_for_tests and not qualification_bootstrap
        ):
            raise AsyncRuntimeError(
                "CUDA ProgramArena requires an artifact resource qualification"
            )
        self.is_qualification_arena = qualification_bootstrap
        self.resource_qualification = resource_qualification
        if text_arena is not None and text_inputs is not None:
            raise AsyncRuntimeError("ProgramArena accepts owned or shared Text, not both")
        from .text_arena import SharedTextArena
        if text_arena is not None and not isinstance(text_arena, SharedTextArena):
            raise AsyncRuntimeError("ProgramArena shared Text arena is invalid")
        if text_arena is not None and ledger is not text_arena.ledger:
            raise AsyncRuntimeError("ProgramArena and shared Text require one ledger")
        sealed_text_identity = self.plan.runtime_identity.get("shared_text_identity")
        if text_arena is not None and (
            sealed_text_identity is not None
            and sealed_text_identity != text_arena.identity.digest
        ):
            raise AsyncRuntimeError("ProgramArena shared Text identity differs from plan")
        if (
            text_arena is not None and self.plan.text_ids
            and sealed_text_identity is None and not allow_unsealed_for_tests
        ):
            raise AsyncRuntimeError("production shared Text identity is not sealed")
        offered_text = dict(text_inputs or {})
        if text_arena is None:
            if set(offered_text) != set(self.plan.text_ids):
                raise AsyncRuntimeError("ProgramArena Text differs from the plan")
            if any(not isinstance(value, torch.Tensor) for value in offered_text.values()):
                raise AsyncRuntimeError("ProgramArena Text must be tensors")
            text_nbytes = sum(
                storage.nbytes
                for storage in describe_tensor_topology(offered_text).storages
            )
        else:
            text_nbytes = 0
        self._program_lease = self._text_lease = self._text_arena_lease = None
        if ledger is not None:
            self._program_lease = ledger.reserve(
                category="PROGRAM_EXECUTABLE", owner=arena_id,
                nbytes=program_nbytes,
            )
            try:
                if text_arena is None:
                    self._text_lease = ledger.reserve(
                        category="TEXT", owner=arena_id, nbytes=text_nbytes,
                    )
            except BaseException:
                ledger.release(self._program_lease)
                self._program_lease = None
                raise
        try:
            if text_arena is None:
                text_backings, private_text = _clone_private_tensors(offered_text)
                self._text_backings = text_backings
                self._text_inputs = MappingProxyType(private_text)
            else:
                self._text_arena_lease = text_arena.acquire(self.plan.text_ids)
                self._text_backings = {}
                # The shared lease revalidates identity and readiness at every
                # bind; retaining this first mapping does not transfer custody.
                self._text_inputs = None
            cuda_devices = {
                value.device for value in private_text.values()
                if value.device.type == "cuda"
            } if text_arena is None else set()
            if len(cuda_devices) > 1:
                raise AsyncRuntimeError("ProgramArena Text spans CUDA devices")
            self._text_readiness = (
                TerminalCompletion.record_cuda(
                    stream=torch.cuda.current_stream(next(iter(cuda_devices))),
                ) if cuda_devices else TerminalCompletion.completed()
            )
        except BaseException:
            if self._text_arena_lease is not None:
                self._text_arena_lease.close()
                self._text_arena_lease = None
            for lease in (self._program_lease, self._text_lease):
                if lease is not None:
                    lease.ledger.release(lease)
            self._program_lease = self._text_lease = None
            raise
        available_runners = int(getattr(executable, "runner_count", 1))
        if runner_count > available_runners:
            raise AsyncRuntimeError(
                "ProgramArena runner count exceeds the loaded artifact"
            )
        self.runner_count = runner_count
        self._lock = threading.RLock()
        self._active = 0
        self._closed = False
        self._static_binding = None
        from .certification import (
            CertifiedTorchExecutable, seal_static_executable_binding,
        )
        if (
            isinstance(executable, CertifiedTorchExecutable)
            and executable.input_names
        ):
            if self._text_arena_lease is not None:
                text = self._text_arena_lease.cached_views()
                generation = self._text_arena_lease._generation
                text_authority = id(self._text_arena_lease._arena)
            else:
                text = self._text_inputs or {}
                generation = 0
                text_authority = id(self)
            try:
                self._static_binding = seal_static_executable_binding(
                    executable=executable, text_tensors=text,
                    text_generation=generation, text_authority=text_authority,
                )
            except Exception as exc:
                from .certification import CertificationError
                if not isinstance(exc, CertificationError):
                    raise
                try:
                    self.close()
                except Exception:
                    pass
                raise AsyncRuntimeError(str(exc)) from exc

    def acquire(self) -> None:
        with self._lock:
            if self._closed:
                raise AsyncRuntimeError("program arena is closed")
            self._active += 1

    def release(self) -> None:
        with self._lock:
            if self._active <= 0:
                raise AsyncRuntimeError("program arena accounting underflow")
            self._active -= 1

    def bind_inputs(
        self, slot: ExecutionSlot, inputs: Mapping[str, Any],
        boxed: Any | None = None,
    ) -> Mapping[str, Any]:
        """Assemble the sealed ABI without exposing Text or candidate Data."""
        if boxed is not None and self._static_binding is not None:
            return self._bind_boxed(
                slot, inputs, boxed, specialized=False,
            )
        text_inputs = self._bound_text(slot)
        protected = set(text_inputs) | set(slot.inactive_data)
        collision = protected.intersection(inputs)
        if collision:
            raise AsyncRuntimeError(
                f"caller attempted to override protected ports: {sorted(collision)}"
            )
        combined = dict(inputs)
        combined.update(text_inputs)
        combined.update(slot.inactive_data)
        names = getattr(self.executable, "input_names", None)
        if names is not None:
            if set(combined) != set(names):
                raise AsyncRuntimeError("submission differs from the sealed input ABI")
            combined = {name: combined[name] for name in names}
        return MappingProxyType(combined)

    def bind_specialized_inputs(
        self, slot: ExecutionSlot, inputs: Mapping[str, Any],
        boxed: Any | None = None,
    ) -> Mapping[str, Any]:
        """Bind immutable Text while a backend binds protected specialized Data."""
        if boxed is not None and self._static_binding is not None:
            return self._bind_boxed(
                slot, inputs, boxed, specialized=True,
            )
        text_inputs = self._bound_text(slot)
        collision = set(text_inputs).intersection(inputs)
        if collision:
            raise AsyncRuntimeError(
                f"caller attempted to override protected Text: {sorted(collision)}"
            )
        combined = dict(inputs)
        combined.update(text_inputs)
        return MappingProxyType(combined)

    def _bind_boxed(
        self, slot: ExecutionSlot, inputs: Mapping[str, Any], boxed: Any, *,
        specialized: bool,
    ) -> Mapping[str, Any]:
        from .certification import BoxedInputFrame, CertificationError
        if not isinstance(boxed, BoxedInputFrame) or self._static_binding is None:
            raise AsyncRuntimeError("program arena boxed binding is invalid")
        text_inputs = self._bound_text(slot)
        protected = (
            set(text_inputs) if specialized
            else set(text_inputs) | set(slot.inactive_data)
        )
        collision = protected.intersection(inputs)
        if collision:
            label = "Text" if specialized else "ports"
            raise AsyncRuntimeError(
                f"caller attempted to override protected {label}: "
                f"{sorted(collision)}"
            )
        try:
            view = boxed.arm(self._static_binding)
            if self._text_arena_lease is not None:
                generation = self._text_arena_lease._generation
                text_authority = id(self._text_arena_lease._arena)
            else:
                generation = 0
                text_authority = id(self)
            boxed.install_static(
                text_inputs, generation=generation,
                text_authority=text_authority,
            )
            boxed.write_dynamic(inputs)
            if not specialized:
                boxed.write_dynamic(slot.inactive_data)
                view.mark_complete()
                names = getattr(self.executable, "input_names", None)
                if names is not None and tuple(view) != tuple(names):
                    raise AsyncRuntimeError(
                        "submission differs from the sealed input ABI"
                    )
            slot.boxed_frame = boxed
            return view
        except CertificationError as exc:
            raise AsyncRuntimeError(str(exc)) from exc

    def _bound_text(self, slot: ExecutionSlot) -> Mapping[str, torch.Tensor]:
        if self._text_arena_lease is not None:
            return self._text_arena_lease.bind(slot)
        self._wait_for_text(slot)
        return self._text_inputs

    def _wait_for_text(self, slot: ExecutionSlot) -> None:
        if self._text_inputs is None:
            raise AsyncRuntimeError("shared Text must bind through its arena lease")
        if any(value.device.type == "cuda" for value in self._text_inputs.values()):
            if slot.stream is None:
                raise AsyncRuntimeError("CUDA Text requires a CUDA execution lane")
            self._text_readiness.wait_on_stream(slot.stream)

    def close(self) -> None:
        with self._lock:
            if self._active:
                raise AsyncRuntimeError("program arena has active submissions")
            if self._closed:
                return
            if not self._text_readiness.done:
                self._text_readiness.wait_safety()
            for lease_name in ("_program_lease", "_text_lease"):
                lease = getattr(self, lease_name)
                if lease is not None:
                    lease.ledger.release(lease)
                    setattr(self, lease_name, None)
            if self._text_arena_lease is not None:
                self._text_arena_lease.close()
                self._text_arena_lease = None
            self._text_inputs = MappingProxyType({})
            self._text_backings = {}
            self._closed = True


@dataclass
class SubmissionFrame:
    frame_id: str
    generation: int = 0
    leased: bool = False
    measurement_start: Any | None = None
    measurement_end: Any | None = None
    boxed: Any = field(default_factory=lambda: _new_boxed_frame())


@dataclass(frozen=True)
class AuthorityAttemptContext:
    """Immutable authority facts consumed by specialized physical issuance."""

    permit: AttemptPermit
    predecessor: ProcessSnapshot
    deterministic_effect_metadata: Mapping[str, Any]
    host_trace: CausalHostRecorder | None = field(
        default=None, repr=False, compare=False,
    )
    witness_sink: PhysicalTransitionWitnessSink | None = field(
        default=None, repr=False, compare=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.permit, AttemptPermit):
            raise TypeError("authority attempt context requires an attempt permit")
        if not isinstance(self.predecessor, ProcessSnapshot):
            raise TypeError("authority attempt context requires a predecessor")
        if (
            self.permit.base_root != self.predecessor.causal_root
            or self.permit.base_version != self.predecessor.logical_version
            or self.permit.plan_digest != self.predecessor.plan_digest
        ):
            raise AsyncRuntimeError("authority attempt context is internally stale")
        # Effect metadata is copied before enqueue so a caller cannot mutate
        # the mapping while the issuer thread is consuming it.
        object.__setattr__(
            self, "deterministic_effect_metadata",
            _deep_freeze(self.deterministic_effect_metadata),
        )
        if self.host_trace is not None and type(self.host_trace) is not CausalHostRecorder:
            raise TypeError("authority attempt host trace is invalid")
        if (
            self.witness_sink is not None
            and type(self.witness_sink) is not PhysicalTransitionWitnessSink
        ):
            raise TypeError("authority attempt witness sink is invalid")


class AttemptResourceCustody:
    """Linear pre-reserved output quota for one authority attempt."""

    def __init__(self, lease: ResourceLease) -> None:
        if not isinstance(lease, ResourceLease) or lease.category != "OUTPUT":
            raise TypeError("attempt custody requires an OUTPUT lease")
        self._lease = lease
        self._transfer: PreparedResourceTransfer | None = None
        self._state = "reserved"
        self._lock = threading.RLock()

    @property
    def nbytes(self) -> int:
        return self._lease.nbytes

    def prepare_output(
        self, *, process_id: str,
    ) -> tuple[PreparedResourceTransfer, ResourceLease]:
        with self._lock:
            if self._state != "reserved":
                raise AsyncRuntimeError("attempt output custody is already consumed")
            transfer = self._lease.ledger.prepare_transfer((
                ResourceTransferRequest(self._lease, "OUTPUT", process_id),
            ))
            self._transfer = transfer
            self._state = "prepared"
            return transfer, transfer.targets[0]

    def accept(self, package: Any) -> None:
        with self._lock:
            if self._state != "prepared" or package.transfer is not self._transfer:
                raise AsyncRuntimeError(
                    "publication did not consume pre-reserved output custody"
                )
            if (
                tuple(package.transfer.sources) != (self._lease,)
                or package.output.lease != package.transfer.targets[0]
                or package.output.lease.nbytes != self._lease.nbytes
            ):
                raise AsyncRuntimeError("publication changed output resource custody")
            self._state = "authority"

    def discard(self) -> None:
        with self._lock:
            if self._state in {"released", "authority"}:
                return
            if self._state == "prepared":
                assert self._transfer is not None
                self._lease.ledger.abort_transfer_and_release(self._transfer)
            elif self._state == "reserved":
                self._lease.ledger.release(self._lease)
            self._state = "released"


@dataclass(frozen=True)
class IssuedTransition:
    """Representation-neutral result transferred from issuer to reactor."""

    outputs: Mapping[str, Any]
    terminal: TerminalCompletion
    candidate: PreparedCandidateCustody
    slot: ExecutionSlot

    def __post_init__(self) -> None:
        if not isinstance(self.terminal, TerminalCompletion):
            raise TypeError("issued transition requires a terminal completion")
        if not isinstance(self.candidate, PreparedCandidateCustody):
            raise TypeError("issued transition requires prepared candidate custody")
        if self.candidate.terminal is not self.terminal:
            raise AsyncRuntimeError("issued candidate carries another terminal")
        if self.slot.terminal is not self.terminal:
            raise AsyncRuntimeError("issued slot carries another terminal")
        object.__setattr__(self, "outputs", MappingProxyType(dict(self.outputs)))


@runtime_checkable
class IssuanceStrategy(Protocol):
    """Physical issuance seam subordinate to one existing execution lane."""

    plan_digest: str

    def issue(
        self, *, frame: SubmissionFrame, program: ProgramArena,
        inputs: Mapping[str, Any], attempt: AuthorityAttemptContext,
        slot: ExecutionSlot,
    ) -> IssuedTransition: ...


class SpecializedIssuanceStrategy:
    """Issue a RING/PAGED_COW transition on the canonical lane stream."""

    def __init__(
        self, *, backend: V4RepresentationBackend, producer: Any,
    ) -> None:
        self.backend = require_v4_backend(backend)
        if any(not callable(getattr(backend, operation, None)) for operation in (
            "bind_transition", "submit_bound_transition", "prepare",
            "try_abandon_bound_transition", "try_abandon_transition",
            "execution_device",
        )):
            raise TypeError(
                "specialized backend lacks the certified issuance operations"
            )
        from .ring import CertifiedRingDeltaProducer
        if not isinstance(producer, CertifiedRingDeltaProducer):
            raise TypeError("specialized issuance requires a sealed delta producer")
        self.producer = producer
        self.plan_digest = producer.plan.plan_digest
        if producer.plan.representation is not backend.representation:
            raise AsyncRuntimeError(
                "specialized producer and backend representations differ"
            )

    def issue(
        self, *, frame: SubmissionFrame, program: ProgramArena,
        inputs: Mapping[str, Any], attempt: AuthorityAttemptContext,
        slot: ExecutionSlot,
    ) -> IssuedTransition:
        if program.plan.plan_digest != self.plan_digest:
            raise AsyncRuntimeError("specialized strategy belongs to another program")
        if program.executable is not self.producer.executable:
            raise AsyncRuntimeError("specialized strategy substituted another artifact")
        if attempt.permit.plan_digest != self.plan_digest:
            raise AsyncRuntimeError("specialized attempt belongs to another program")
        terminal = slot.terminal
        if not isinstance(terminal, TerminalCompletion):
            raise AsyncRuntimeError("specialized slot lacks its lane terminal")
        candidate: PreparedCandidateCustody | None = None
        bound_region: Any | None = None
        produced: Any | None = None
        trace = attempt.host_trace
        try:
            if trace is not None:
                trace.begin("residency_lease")
            try:
                self.backend.validate_snapshot(attempt.predecessor, program.plan)
                boxed = getattr(frame, "boxed", None)
                bound_inputs = program.bind_specialized_inputs(
                    slot, inputs, boxed=boxed,
                )
                bound_region = self.backend.bind_transition(
                    permit=attempt.permit, predecessor=attempt.predecessor,
                    plan=program.plan, producer=self.producer, slot=slot,
                    inputs=bound_inputs,
                )
            finally:
                if trace is not None:
                    trace.end("residency_lease")

            def compiled_execution() -> None:
                nonlocal produced
                if trace is not None:
                    trace.begin("compiled_region_submit")
                # v2 comparable stage: enqueuing the compiled region. This is
                # the same device enqueue the expert and native arms perform,
                # which is what makes the name comparable; the caller-side
                # runtime queueing has no expert counterpart and keeps only
                # its v1 queue_submission/queue_residence spans. On V4 this
                # runs on the issuer thread, which is the thread that starts
                # consuming the time.
                begin_stage_span(trace, "compiled_submission")
                try:
                    if NVTX_ENABLED:
                        with causal_range("djinn.v4.compiled.region_submit"):
                            produced = self.backend.submit_bound_transition(bound_region)
                    else:
                        produced = self.backend.submit_bound_transition(bound_region)
                finally:
                    end_stage_span(trace, "compiled_submission")
                    if trace is not None:
                        trace.end("compiled_region_submit")

            def successor_writes():
                nonlocal candidate
                # v2 comparable stage: preparing and adopting a successor
                # state. On V4 this is the backend preparing the candidate
                # successor on the issuer thread. The native arm omits this
                # stage because it mutates one backing in place and prepares
                # no successor at all.
                begin_stage_span(trace, "successor_state_work")
                if trace is not None:
                    trace.begin("candidate_repair")
                try:
                    candidate = self.backend.prepare(
                        permit=attempt.permit, predecessor=attempt.predecessor,
                        plan=program.plan, produced=produced,
                        deterministic_effect_metadata=attempt.deterministic_effect_metadata,
                    )
                finally:
                    if trace is not None:
                        trace.end("candidate_repair")
                try:
                    if produced.terminal is not terminal or not terminal.assigned:
                        raise AsyncRuntimeError(
                            "specialized RING omitted its semantic terminal"
                        )
                    return matched_physical_operation_receipt()
                finally:
                    end_stage_span(trace, "successor_state_work")

            def record_terminal() -> None:
                if produced is None or produced.terminal is not terminal:
                    raise AsyncRuntimeError(
                        "specialized RING omitted its semantic terminal"
                    )
                if not terminal.assigned:
                    raise AsyncRuntimeError(
                        "specialized RING omitted its semantic terminal"
                    )

            measure = (
                frame.measurement_start is not None
                and frame.measurement_end is not None
            )
            sink = attempt.witness_sink
            if NVTX_ENABLED:
                with causal_range("djinn.v4.specialized.candidate_prepare"):
                    execute_matched_ring_a1(
                        measure=measure,
                        stream=slot.stream,
                        start=frame.measurement_start,
                        end=frame.measurement_end,
                        compiled_execution=compiled_execution,
                        successor_writes=successor_writes,
                        record_terminal=record_terminal,
                        terminal=terminal,
                        sink=sink,
                    )
            else:
                execute_matched_ring_a1(
                    measure=measure,
                    stream=slot.stream,
                    start=frame.measurement_start,
                    end=frame.measurement_end,
                    compiled_execution=compiled_execution,
                    successor_writes=successor_writes,
                    record_terminal=record_terminal,
                    terminal=terminal,
                    sink=sink,
                )
            return IssuedTransition(
                produced.outputs, candidate.terminal, candidate, slot,
            )
        except BaseException:
            # The backend owns rollback until prepare returns. Once a complete
            # candidate exists, this strategy owns it until IssuedTransition
            # construction atomically transfers custody to the reactor.
            if candidate is not None:
                candidate.terminal.wait_safety()
                candidate.physical_commit.discard()
            elif produced is not None:
                # Submission transferred the backend's read/execution claim
                # from the bound region to the produced receipt.  A failure in
                # an outer adoption wrapper must therefore unwind that receipt;
                # the bound-region cleanup is intentionally no longer eligible.
                self.backend.try_abandon_transition(produced)
            elif bound_region is not None:
                self.backend.try_abandon_bound_transition(bound_region)
            raise


@dataclass(frozen=True)
class CompletionEnvelope:
    """Prevalidated physical result passed only to the completion publisher."""

    plan: ProgramPlan
    candidate: PublicationCandidate
    outputs: Mapping[str, Any]
    residency_candidate: ResidencyBindingDescriptor | None
    resource_leases: tuple[ResourceLease, ...]
    terminal: TerminalCompletion
    physical_commit: PreparedPhysicalCommit | None = None
    successor_snapshot: ProcessSnapshot | None = None
    lease_policies: tuple[LeasePolicy, ...] = ()
    attempt_resources: AttemptResourceCustody | None = None


@dataclass(frozen=True)
class CompletedTransition:
    """Public completion containing authority-owned artifacts only.

    Raw executable outputs deliberately do not escape the completion reactor.
    A production publisher must turn them into an immutable authority receipt
    and output handle before this object is made visible to the caller.
    """

    publication: Any
    residency: ResidencyBindingDescriptor | None
    device_elapsed_ns: int = 0

    def __post_init__(self) -> None:
        if type(self.device_elapsed_ns) is not int or self.device_elapsed_ns < 0:
            raise AsyncRuntimeError("completed device time is invalid")


@dataclass(frozen=True)
class PublisherCommit:
    """Trusted publisher result plus authority-committed residency leases."""

    publication: Any
    residency_leases: tuple[ResourceLease, ...] = ()


class AuthorityCompletionPublisher:
    """Completion-reactor-only adapter into canonical ProcessAuthority."""

    def __init__(
        self, *, authority: Any, capability: Any, publication_token: object,
        attempt_permit: Any,
        build_package: Callable[[CompletionEnvelope], Any],
        host_trace: CausalHostRecorder | None = None,
    ) -> None:
        if not callable(build_package):
            raise TypeError("authority package builder must be callable")
        self._authority = authority
        self._capability = capability
        self._publication_token = publication_token
        if attempt_permit is None:
            raise TypeError("authority publisher requires an attempt permit")
        self._attempt_permit = attempt_permit
        self._build_package = build_package
        if host_trace is not None and type(host_trace) is not CausalHostRecorder:
            raise TypeError("authority publisher host trace is invalid")
        self._host_trace = host_trace

    def binds_attempt(self, attempt: AuthorityAttemptContext) -> bool:
        return self._attempt_permit == attempt.permit

    def __call__(self, envelope: CompletionEnvelope) -> Any:
        trace = self._host_trace
        begin_host_span(trace, "publication_preparation")
        begin_host_span(trace, "resource_prepare")
        try:
            package = self._build_package(envelope)
        except BaseException as exc:
            end_host_span(trace, "resource_prepare")
            end_host_span(trace, "publication_preparation")
            # The reactor still owns the physical candidate. It must discard
            # that custody before the logical intent can be aborted.
            raise _PackageBuildFailure(exc) from exc
        end_host_span(trace, "resource_prepare")
        begin_host_span(trace, "successor_validation")
        # V4-only stage of the same name as the v1 span, recorded on the
        # separate v2 channel. The two channels exist because this name and
        # ``authority_publication`` occur in both vocabularies; a single index
        # would give them one slot and each would mark the other invalid.
        begin_stage_span(trace, "successor_validation")
        try:
            from .publication import PreparedPublication
            strict_package = isinstance(self._attempt_permit, AttemptPermit)
            if strict_package:
                if not isinstance(package, PreparedPublication):
                    raise AsyncRuntimeError(
                        "authority package is not a prepared V4 publication"
                    )
                if package.permit != self._attempt_permit:
                    raise AsyncRuntimeError("authority package carries another permit")
                terminal = package.terminal
                physical_commit = package.physical_commit
                successor = package.successor
            else:
                # Explicit unit-test seam for legacy fake authorities. The
                # production executor always carries a real AttemptPermit.
                terminal = getattr(package, "terminal", None)
                physical_commit = getattr(package, "physical_commit", None)
                successor = getattr(package, "successor", None)
            if terminal is not envelope.terminal:
                raise AsyncRuntimeError(
                    "authority package carries another terminal completion"
                )
            if physical_commit is not envelope.physical_commit:
                raise AsyncRuntimeError(
                    "authority package carries another physical commit"
                )
            if (
                envelope.successor_snapshot is not None
                and successor != envelope.successor_snapshot
            ):
                raise AsyncRuntimeError(
                    "authority package substituted another specialized successor"
                )
            leases = tuple(getattr(successor, "resource_leases", ()))
            observed = {lease.token: lease for lease in leases}
            if len(observed) != len(leases):
                raise AsyncRuntimeError("authority package repeats a residency lease")
            if envelope.lease_policies:
                expected_tokens = {
                    policy.source.token for policy in envelope.lease_policies
                    if policy.disposition is not LeaseDisposition.RELEASED
                }
                if set(observed) != expected_tokens:
                    raise AsyncRuntimeError(
                        "authority package carries another specialized lease set"
                    )
                for policy in envelope.lease_policies:
                    policy.validate_target(observed.get(policy.source.token))
            else:
                if envelope.resource_leases or observed:
                    raise AsyncRuntimeError(
                        "physical publication omitted explicit lease policies"
                    )
            if envelope.attempt_resources is not None:
                envelope.attempt_resources.accept(package)
        except BaseException as exc:
            # A returned object does not own cleanup until every identity has
            # been accepted. The reactor must discard its original candidate;
            # asking authority to discard an untrusted package could discard a
            # substituted candidate or strand the real one.
            raise _PackageBuildFailure(exc) from exc
        finally:
            end_stage_span(trace, "successor_validation")
            end_host_span(trace, "successor_validation")
            end_host_span(trace, "publication_preparation")
        begin_host_span(trace, "publication_commit")
        begin_host_span(trace, "authority_publication")
        # V4-only stage: publishing logical authority. ``physical_commit`` is
        # NOT recorded around this call even though the physical residency
        # activation happens inside it, because that would widen one name to
        # cover another stage's operation, which §1 of the protocol forbids.
        # See the module note in a1_attribution_v2_ladder.py.
        begin_stage_span(trace, "authority_publication")
        try:
            publication = self._authority.publish_v4_attempt(
                self._capability, package=package,
                publication_token=self._publication_token,
            )
            return PublisherCommit(publication, leases)
        except BaseException:
            # Publication refusal leaves the old root authoritative. Reclaim
            # all attempt resources through the same canonical authority.
            self._discard(package)
            raise
        finally:
            end_stage_span(trace, "authority_publication")
            end_host_span(trace, "authority_publication")
            end_host_span(trace, "publication_commit")

    def _discard(self, package: Any) -> None:
        try:
            self._authority.discard_v4_publication(
                self._capability, package=package,
                publication_token=self._publication_token,
            )
        except BaseException as exc:
            raise PublicationCleanupError(
                "authority could not discard a prepared publication"
            ) from exc

    def abort(self, *, cancelled: bool) -> None:
        try:
            self._authority.abort_v4_attempt(
                self._capability, permit=self._attempt_permit,
                cancelled=cancelled,
            )
        except BaseException as exc:
            raise PublicationCleanupError(
                "authority could not abort an unpublished attempt"
            ) from exc


@dataclass
class _Submission:
    program: ProgramArena
    inputs: Mapping[str, Any]
    publisher: Callable[[CompletionEnvelope], Any]
    future: TransitionFuture
    residency: ResidencyArena | None = None
    process_id: str | None = None
    readiness: TerminalCompletion | None = None
    release_inputs: Callable[[TerminalCompletion | None], None] | None = None
    issuance_strategy: IssuanceStrategy | None = None
    attempt_context: AuthorityAttemptContext | None = None
    protected_input_storages: tuple[int, ...] = ()
    attempt_resources: AttemptResourceCustody | None = None


@dataclass
class _CompletionRecord:
    submission: _Submission
    frame: SubmissionFrame
    slot: ExecutionSlot
    terminal: TerminalCompletion
    outputs: Mapping[str, Any] | None
    residency_lease: ResidencyLease | None
    physical_commit: PreparedPhysicalCommit | None = None
    submission_error: BaseException | None = None
    issued: IssuedTransition | None = None


_STOP = object()


class CompletionReactor:
    """Ordered terminal waiter and sole physical finalizer for one lane."""

    def __init__(
        self, lane: "ExecutionLane", *, diagnostic_inline: bool = False,
    ) -> None:
        if type(diagnostic_inline) is not bool:
            raise TypeError("diagnostic_inline must be a bool")
        self._lane = lane
        self._diagnostic_inline = diagnostic_inline
        self._queue: queue.Queue[_CompletionRecord | object] = queue.Queue()
        self._thread: threading.Thread | None = None
        if not diagnostic_inline:
            self._thread = threading.Thread(
                target=self._run, name=f"{lane.lane_id}-completion", daemon=True,
            )
            self._thread.start()

    def enqueue(self, record: _CompletionRecord) -> None:
        trace = (
            record.submission.attempt_context.host_trace
            if record.submission.attempt_context is not None else None
        )
        begin_host_span(trace, "reactor_wakeup")
        if self._diagnostic_inline:
            end_host_span(trace, "reactor_wakeup")
            self._complete(record)
            return
        self._queue.put(record)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                self._queue.task_done()
                return
            assert isinstance(item, _CompletionRecord)
            try:
                trace = (
                    item.submission.attempt_context.host_trace
                    if item.submission.attempt_context is not None else None
                )
                end_host_span(trace, "reactor_wakeup")
                self._complete(item)
            finally:
                self._queue.task_done()

    def _complete(self, record: _CompletionRecord) -> None:
        submission = record.submission
        terminal = record.terminal
        failure: BaseException | None = record.submission_error
        publication_succeeded = False
        publisher_started = False
        completion_result: CompletedTransition | None = None
        completion_error: BaseException | None = None
        try:
            try:
                trace = (
                    submission.attempt_context.host_trace
                    if submission.attempt_context is not None else None
                )
                if trace is not None:
                    trace.begin("terminal_observation")
                    trace.begin("terminal_event_polling")
                # v2 comparable stage: blocking the host on the terminal
                # frontier. Every arm does this; on V4 the blocking thread is
                # the completion reactor rather than the caller, while the
                # caller is blocked in ``future.result``. See
                # a1_attribution_v2_protocol.md §8: whether the differing
                # POSITION of this stage across arms undermines reading its
                # duration across arms is unsettled, which is one more reason
                # the causal claim rests on outer intervals and not stages.
                begin_stage_span(trace, "terminal_host_wait")
                try:
                    if NVTX_ENABLED:
                        with causal_range("djinn.v4.terminal.observation"):
                            terminal.wait_safety()
                    else:
                        terminal.wait_safety()
                finally:
                    end_stage_span(trace, "terminal_host_wait")
                    end_host_span(trace, "terminal_event_polling")
                    if trace is not None:
                        trace.end("terminal_observation")
            except BaseException as exc:
                self._lane._quarantine(
                    f"terminal frontier failed: {type(exc).__name__}: {exc}"
                )
                failure = LaneQuarantined(self._lane.quarantine_reason)
            if failure is None and terminal.failure is not None:
                failure = terminal.failure
                # A failure reported only after a CUDA terminal frontier is
                # not a normal admission refusal: device work may have
                # partially executed and the stream is no longer safe for a
                # subsequent tenant.  Preserve the original error for this
                # request, but quarantine the lane before it can issue again.
                if not isinstance(failure, TransitionCancelled):
                    self._lane._quarantine(
                        "terminal execution failed after device issue: "
                        f"{type(failure).__name__}: {failure}"
                    )
            if failure is None and not submission.future._begin_commit():
                failure = TransitionCancelled("cancelled after submission")
            if failure is None:
                assert record.outputs is not None
                prepared_candidate = (
                    record.issued.candidate if record.issued is not None else None
                )
                if prepared_candidate is not None:
                    _validate_owned_outputs(
                        record.outputs, submission.protected_input_storages,
                        expected_nbytes=(
                            submission.program.plan.resource_bounds.output_bytes
                        ),
                    )
                candidate = (
                    PublicationCandidate(
                        prepared_candidate.successor.causal_root,
                        next(iter(record.outputs), "authority-output"),
                        terminal,
                    )
                    if prepared_candidate is not None
                    else submission.program.executable.validate_successor(
                        record.slot, record.outputs,
                    )
                )
                if candidate.terminal is not terminal:
                    raise AsyncRuntimeError(
                        "candidate carries another terminal completion"
                    )
                lease_policies = (
                    prepared_candidate.lease_policies
                    if prepared_candidate is not None else (
                        record.residency_lease.lease_policies
                        if record.residency_lease is not None else ()
                    )
                )
                envelope = CompletionEnvelope(
                    submission.program.plan, candidate,
                    MappingProxyType(dict(record.outputs)),
                    (
                        record.residency_lease.candidate_descriptor
                        if record.residency_lease is not None else None
                    ),
                    (
                        record.residency_lease.resource_leases
                        if record.residency_lease is not None else ()
                    ),
                    terminal,
                    record.physical_commit,
                    (
                        prepared_candidate.successor
                        if prepared_candidate is not None else None
                    ),
                    lease_policies,
                    submission.attempt_resources,
                )
                publisher_started = True
                if NVTX_ENABLED:
                    with causal_range("djinn.v4.authority.publication"):
                        published = submission.publisher(envelope)
                else:
                    published = submission.publisher(envelope)
                publication_succeeded = True
                if isinstance(published, PublisherCommit):
                    publication = published.publication
                    successor_leases = published.residency_leases
                else:
                    publication = published
                    successor_leases = ()
                residency = None
                if prepared_candidate is not None:
                    if not isinstance(
                        submission.publisher, AuthorityCompletionPublisher,
                    ):
                        raise AsyncRuntimeError(
                            "specialized transition requires authority publication"
                        )
                    if record.physical_commit is None:
                        raise AsyncRuntimeError(
                            "specialized authority publication omitted physical commit"
                        )
                    residency = record.physical_commit.committed_result
                elif record.residency_lease is not None:
                    if isinstance(
                        submission.publisher, AuthorityCompletionPublisher,
                    ):
                        if record.physical_commit is None:
                            raise AsyncRuntimeError(
                                "authority publication omitted physical commit"
                            )
                        residency = record.physical_commit.committed_result
                    else:
                        residency = record.residency_lease.commit(
                            terminal, successor_leases,
                        )
                device_elapsed_ns = 0
                if record.frame.measurement_start is not None:
                    # Measurement-only, event-scoped wait after the semantic
                    # terminal. It never introduces a device-wide synchronize;
                    # primary timing enables it only in the frozen harness.
                    record.frame.measurement_end.synchronize()
                    device_elapsed_ns = int(
                        record.frame.measurement_start.elapsed_time(
                            record.frame.measurement_end,
                        ) * 1_000_000
                    )
                completion_result = CompletedTransition(
                    publication, residency, device_elapsed_ns,
                )
            else:
                try:
                    self._discard_candidate(record)
                    if isinstance(
                        submission.publisher, AuthorityCompletionPublisher,
                    ):
                        submission.publisher.abort(
                            cancelled=isinstance(failure, TransitionCancelled),
                        )
                    completion_error = failure
                except BaseException as cleanup_exc:
                    self._lane._quarantine(
                        "candidate or authority cleanup failed before "
                        "logical intent release: "
                        f"{type(cleanup_exc).__name__}: {cleanup_exc}"
                    )
                    completion_error = PublicationCleanupError(
                        self._lane.quarantine_reason
                    )
        except BaseException as exc:
            package_build_failed = isinstance(exc, _PackageBuildFailure)
            if package_build_failed:
                exc = exc.error
            if isinstance(exc, PublicationCleanupError):
                # Discard/abort refuse after rollback_failed: quarantine the
                # lane. Do not abort or reclaim unpublished leases.
                self._lane._quarantine(str(exc))
            elif publication_succeeded:
                # Authority is already committed. Reclassifying this physical
                # candidate as discardable could corrupt the published root.
                self._lane._quarantine(
                    "physical residency commit failed after publication"
                )
            elif (
                publisher_started
                and isinstance(
                    submission.publisher, AuthorityCompletionPublisher,
                )
                and not package_build_failed
            ):
                # Once a package exists, AuthorityCompletionPublisher owns its
                # atomic discard. A cleanup failure is surfaced above as
                # PublicationCleanupError; success requires no second discard.
                pass
            else:
                try:
                    self._discard_candidate(record)
                    if isinstance(
                        submission.publisher, AuthorityCompletionPublisher,
                    ):
                        submission.publisher.abort(cancelled=False)
                except BaseException as cleanup_exc:
                    self._lane._quarantine(
                        "candidate or authority cleanup failed before "
                        "logical intent release: "
                        f"{type(cleanup_exc).__name__}: {cleanup_exc}"
                    )
                    exc = PublicationCleanupError(
                        self._lane.quarantine_reason
                    )
            completion_error = exc
        finally:
            if submission.release_inputs is not None:
                try:
                    submission.release_inputs(terminal)
                except BaseException as exc:
                    self._lane._quarantine(
                        f"input release failed: {type(exc).__name__}: {exc}"
                    )
            try:
                submission.program.release()
            except BaseException as exc:
                self._lane._quarantine(
                    f"program release failed: {type(exc).__name__}: {exc}"
                )
            self._lane._release_frame(record.frame)
            if not submission.future.done:
                if completion_error is not None:
                    submission.future._finish(exception=completion_error)
                else:
                    submission.future._finish(result=completion_result)

    @staticmethod
    def _discard_candidate(record: _CompletionRecord) -> None:
        if record.issued is not None:
            record.issued.candidate.physical_commit.discard()
        elif record.physical_commit is not None:
            record.physical_commit.discard()
        elif record.residency_lease is not None:
            record.residency_lease.discard(record.terminal)
        if record.submission.attempt_resources is not None:
            record.submission.attempt_resources.discard()

    def close(self) -> None:
        if self._diagnostic_inline:
            return
        self._queue.put(_STOP)
        assert self._thread is not None
        self._thread.join()


_DIAGNOSTIC_HANDOFFS = frozenset({"queued", "inline", "issuer"})


class ExecutionLane:
    """One stream, one issuer thread, reusable frames and one reactor."""

    def __init__(
        self, *, lane_id: str, device: torch.device | str,
        frame_depth: int = 2, ledger: DeviceResourceLedger | None = None,
        scratch_nbytes: int = 0, measure_device_time: bool = False,
        diagnostic_handoff: str = "queued",
    ) -> None:
        if type(lane_id) is not str or not lane_id:
            raise ValueError("lane id is required")
        if type(frame_depth) is not int or frame_depth < 1:
            raise ValueError("frame depth must be positive")
        if type(scratch_nbytes) is not int or scratch_nbytes < 0:
            raise ValueError("scratch bytes must be non-negative")
        if diagnostic_handoff not in _DIAGNOSTIC_HANDOFFS:
            raise ValueError("diagnostic handoff is invalid")
        self.lane_id = lane_id
        self.device = _normalize_device(device)
        self.stream = (
            torch.cuda.Stream(device=self.device)
            if self.device.type == "cuda" else None
        )
        if type(measure_device_time) is not bool:
            raise TypeError("device timing switch must be boolean")
        self._measure_device_time = measure_device_time
        self._diagnostic_handoff = diagnostic_handoff
        self.frame_depth = frame_depth
        self._frames: queue.Queue[SubmissionFrame] = queue.Queue()
        all_frames = []
        for ordinal in range(frame_depth):
            frame = SubmissionFrame(
                f"frame-{ordinal}",
                measurement_start=(
                    torch.cuda.Event(enable_timing=True)
                    if measure_device_time and self.device.type == "cuda" else None
                ),
                measurement_end=(
                    torch.cuda.Event(enable_timing=True)
                    if measure_device_time and self.device.type == "cuda" else None
                ),
            )
            all_frames.append(frame)
            self._frames.put(frame)
        self._all_frames = tuple(all_frames)
        self._submissions: queue.Queue[_Submission | object] = queue.Queue()
        self._lock = threading.RLock()
        self._accepting = True
        self._closed = False
        self._quarantine_reason: str | None = None
        self._scratch_lease = (
            ledger.reserve(
                category="DEVICE_SCRATCH", owner=lane_id,
                nbytes=scratch_nbytes,
            ) if ledger is not None else None
        )
        self._reactor = CompletionReactor(
            self, diagnostic_inline=diagnostic_handoff != "queued",
        )
        self._issuer: threading.Thread | None = None
        if diagnostic_handoff != "inline":
            self._issuer = threading.Thread(
                target=self._issue, name=f"{lane_id}-issuer", daemon=True,
            )
            self._issuer.start()

    @property
    def quarantine_reason(self) -> str:
        with self._lock:
            return self._quarantine_reason or "execution lane is quarantined"

    @property
    def quarantined(self) -> bool:
        with self._lock:
            return self._quarantine_reason is not None

    def _quarantine(self, reason: str) -> None:
        with self._lock:
            if self._quarantine_reason is None:
                self._quarantine_reason = reason
            self._accepting = False

    def enqueue(self, submission: _Submission) -> TransitionFuture:
        with self._lock:
            if self._quarantine_reason is not None:
                cleanup_error = self._cleanup_before_submission(
                    submission, cancelled=False,
                )
                submission.future._finish(
                    exception=cleanup_error or LaneQuarantined(
                        self._quarantine_reason
                    )
                )
                return submission.future
            if not self._accepting:
                cleanup_error = self._cleanup_before_submission(
                    submission, cancelled=False,
                )
                submission.future._finish(
                    exception=cleanup_error or AsyncRuntimeError(
                        "execution lane is closed"
                    )
                )
                return submission.future
            trace = (
                submission.attempt_context.host_trace
                if submission.attempt_context is not None else None
            )
            begin_host_span(trace, "queue_submission")
            if self._diagnostic_handoff == "inline":
                end_host_span(trace, "queue_submission")
                begin_host_span(trace, "queue_residence")
                end_host_span(trace, "queue_residence")
                self._issue_one(submission)
                return submission.future
            self._submissions.put(submission)
            end_host_span(trace, "queue_submission")
            begin_host_span(trace, "queue_residence")
            return submission.future

    def _issue(self) -> None:
        while True:
            item = self._submissions.get()
            if item is _STOP:
                self._submissions.task_done()
                return
            assert isinstance(item, _Submission)
            try:
                trace = (
                    item.attempt_context.host_trace
                    if item.attempt_context is not None else None
                )
                end_host_span(trace, "queue_residence")
                self._issue_one(item)
            finally:
                self._submissions.task_done()

    def _issue_one(self, submission: _Submission) -> None:
        if submission.future.cancel_requested:
            cleanup_error = self._cleanup_before_submission(
                submission, cancelled=True,
            )
            submission.future._finish(
                exception=cleanup_error or TransitionCancelled(
                    "cancelled before submission"
                )
            )
            return
        if self.quarantined:
            cleanup_error = self._cleanup_before_submission(
                submission, cancelled=False,
            )
            submission.future._finish(
                exception=cleanup_error or LaneQuarantined(
                    self.quarantine_reason
                )
            )
            return
        frame = self._frames.get()
        frame.leased = True
        frame.generation += 1
        program_acquired = False
        residency_lease: ResidencyLease | None = None
        terminal = TerminalCompletion()
        outputs: Mapping[str, Any] | None = None
        error: BaseException | None = None
        submitted = False
        try:
            submission.program.acquire()
            program_acquired = True
            if submission.readiness is not None:
                if self.stream is not None:
                    submission.readiness.wait_on_stream(self.stream)
                elif not submission.readiness.done:
                    raise AsyncRuntimeError("CPU input readiness is incomplete")
            if submission.issuance_strategy is not None:
                if submission.attempt_context is None:
                    raise AsyncRuntimeError(
                        "specialized submission lacks authority attempt context"
                    )
                slot = ExecutionSlot(
                    f"{self.lane_id}:{frame.frame_id}", {}, {},
                    stream=self.stream, generation=frame.generation,
                    leased=True, terminal=terminal,
                )
                if not submission.future._mark_submitted():
                    raise TransitionCancelled("cancelled before submission")
                submitted = True
                trace = submission.attempt_context.host_trace
                begin_host_span(trace, "dequeue_to_device_issuance")
                try:
                    issued = submission.issuance_strategy.issue(
                        frame=frame, program=submission.program,
                        inputs=submission.inputs,
                        attempt=submission.attempt_context,
                        slot=slot,
                    )
                finally:
                    end_host_span(trace, "dequeue_to_device_issuance")
                self._reactor.enqueue(_CompletionRecord(
                    submission, frame, issued.slot, issued.terminal,
                    issued.outputs, None, issued.candidate.physical_commit,
                    None, issued,
                ))
                return
            if submission.residency is not None:
                if submission.process_id is None:
                    raise AsyncRuntimeError("resident submission needs a process id")
                residency_lease = submission.residency.lease(
                    process_id=submission.process_id, stream=self.stream,
                )
                slot = residency_lease.execution_slot(
                    stream=self.stream, frame_id=frame.frame_id,
                )
            else:
                slot = ExecutionSlot(
                    f"{self.lane_id}:{frame.frame_id}", {}, {},
                    stream=self.stream, generation=frame.generation, leased=True,
                )
            slot.terminal = terminal
            submission.program.executable.prepare_slot(
                slot, submission.program.plan,
            )
            if not submission.future._mark_submitted():
                raise TransitionCancelled("cancelled before submission")
            submitted = True
            bound_inputs = submission.program.bind_inputs(
                slot, submission.inputs, boxed=frame.boxed,
            )
            if frame.measurement_start is not None:
                frame.measurement_start.record(self.stream)
            if NVTX_ENABLED:
                with causal_range("djinn.v4.compiled.region_submit"):
                    outputs = submission.program.executable.submit(
                        slot, bound_inputs, terminal,
                    )
            else:
                outputs = submission.program.executable.submit(
                    slot, bound_inputs, terminal,
                )
            if frame.measurement_end is not None:
                frame.measurement_end.record(self.stream)
        except BaseException as exc:
            error = exc
            if isinstance(exc, ResidencyFrontierError):
                self._quarantine(str(exc))
            if not submitted:
                if residency_lease is not None and self.stream is not None:
                    # RBW preparation has already enqueued candidate copies.
                    # Preserve pre-submit semantics, but reclaim only beyond
                    # an event recorded after those copies.
                    try:
                        terminal.record_on_cuda(stream=self.stream)
                    except BaseException as frontier_error:
                        self._quarantine(
                            "pre-submit residency frontier failed: "
                            f"{type(frontier_error).__name__}: {frontier_error}"
                        )
                        cleanup_error = self._cleanup_before_submission(
                            submission,
                            cancelled=isinstance(exc, TransitionCancelled),
                        )
                        submission.program.release()
                        self._release_frame(frame)
                        submission.future._finish(
                            exception=cleanup_error or LaneQuarantined(
                                self.quarantine_reason
                            )
                        )
                        return
                    self._reactor.enqueue(_CompletionRecord(
                        submission, frame, slot, terminal, outputs,
                        residency_lease,
                        residency_lease.prepared_physical_commit(terminal),
                        exc,
                    ))
                    return
                if residency_lease is not None:
                    residency_lease.discard()
                if program_acquired:
                    submission.program.release()
                self._release_frame(frame)
                cleanup_error = self._cleanup_before_submission(
                    submission,
                    cancelled=isinstance(exc, TransitionCancelled),
                )
                submission.future._finish(exception=cleanup_error or exc)
                return
            if not terminal.done and terminal.failure is None:
                if self.stream is not None:
                    terminal.fail_after_cuda(stream=self.stream, error=exc)
                else:
                    terminal.fail(exc)
        physical_commit = (
            residency_lease.prepared_physical_commit(terminal)
            if residency_lease is not None else None
        )
        self._reactor.enqueue(_CompletionRecord(
            submission, frame, slot, terminal, outputs, residency_lease,
            physical_commit, error,
        ))

    def _cleanup_before_submission(
        self, submission: _Submission, *, cancelled: bool,
    ) -> BaseException | None:
        first_error: BaseException | None = None
        if isinstance(submission.publisher, AuthorityCompletionPublisher):
            try:
                submission.publisher.abort(cancelled=cancelled)
            except PublicationCleanupError as exc:
                self._quarantine(str(exc))
                first_error = LaneQuarantined(self.quarantine_reason)
        if submission.attempt_resources is not None:
            try:
                submission.attempt_resources.discard()
            except BaseException as exc:
                self._quarantine(
                    f"attempt resource release failed before submission: "
                    f"{type(exc).__name__}: {exc}"
                )
                first_error = first_error or LaneQuarantined(
                    self.quarantine_reason
                )
        if submission.release_inputs is None:
            return first_error
        try:
            submission.release_inputs(None)
            return first_error
        except BaseException as exc:
            self._quarantine(
                f"input release failed before submission: "
                f"{type(exc).__name__}: {exc}"
            )
            return first_error or LaneQuarantined(self.quarantine_reason)

    def _release_frame(self, frame: SubmissionFrame) -> None:
        if not frame.leased:
            self._quarantine("submission frame released twice")
            return
        boxed = getattr(frame, "boxed", None)
        if boxed is not None:
            boxed.release()
        frame.leased = False
        self._frames.put(frame)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._accepting = False
        if self._issuer is not None:
            self._submissions.put(_STOP)
            self._issuer.join()
        self._reactor.close()
        if self._scratch_lease is not None:
            self._scratch_lease.ledger.release(self._scratch_lease)
            self._scratch_lease = None


class AsyncTransitionExecutor:
    """Minimal lane selector; batching and DRR intentionally live elsewhere."""

    def __init__(
        self, *, program: ProgramArena, device: torch.device | str,
        residency: ResidencyArena | None = None, lanes: int = 1,
        frame_depth: int = 2, ledger: DeviceResourceLedger | None = None,
        allow_test_publishers: bool = False,
        issuance_strategy: IssuanceStrategy | None = None,
        measure_device_time: bool = False,
        diagnostic_handoff: str = "queued",
    ) -> None:
        if type(lanes) is not int or lanes < 1:
            raise ValueError("lane count must be positive")
        if lanes > program.runner_count:
            raise AsyncRuntimeError(
                "lane count exceeds the ProgramArena runner contexts"
            )
        if residency is not None and residency.plan.plan_digest != program.plan.plan_digest:
            raise AsyncRuntimeError("program and residency plans differ")
        if issuance_strategy is not None:
            if not isinstance(issuance_strategy, IssuanceStrategy):
                raise TypeError("issuance strategy does not implement the V4 seam")
            if residency is not None:
                raise AsyncRuntimeError(
                    "specialized issuance cannot masquerade as FULL_COPY residency"
                )
            if issuance_strategy.plan_digest != program.plan.plan_digest:
                raise AsyncRuntimeError("issuance strategy belongs to another program")
        if diagnostic_handoff not in _DIAGNOSTIC_HANDOFFS:
            raise ValueError("diagnostic handoff is invalid")
        self.diagnostic_handoff = diagnostic_handoff
        self.program = program
        self.residency = residency
        self.issuance_strategy = issuance_strategy
        self._ledger = ledger
        if issuance_strategy is not None and ledger is None:
            raise AsyncRuntimeError(
                "specialized execution requires the unified resource ledger"
            )
        self._allow_test_publishers = (
            allow_test_publishers or program.allows_test_publishers
        )
        self._lanes = tuple(
            ExecutionLane(
                lane_id=f"lane-{ordinal}", device=device,
                frame_depth=frame_depth, ledger=ledger,
                scratch_nbytes=program.plan.resource_bounds.scratch_bytes,
                measure_device_time=measure_device_time,
                diagnostic_handoff=diagnostic_handoff,
            ) for ordinal in range(lanes)
        )
        self._lock = threading.Lock()
        self._next_lane = 0
        self._closed = False

    @property
    def ledger(self) -> DeviceResourceLedger | None:
        """The sole resource authority used by ingress and execution."""
        return self._ledger

    @property
    def device(self) -> torch.device:
        """The normalized device shared by every lane in this executor."""
        return self._lanes[0].device

    @property
    def lane_count(self) -> int:
        return len(self._lanes)

    @property
    def frame_depth(self) -> int:
        return self._lanes[0].frame_depth

    @property
    def measures_device_time(self) -> bool:
        return self._lanes[0]._measure_device_time

    def resource_census(self) -> Mapping[str, int]:
        """Return metadata-only live runtime ownership for evidence capture."""
        owned_streams = 0
        owned_events = 0
        inflight = 0
        pending = 0
        for lane in self._lanes:
            with lane._lock:
                owned_streams += int(lane.stream is not None)
                inflight += sum(int(frame.leased) for frame in lane._all_frames)
                owned_events += sum(
                    int(frame.measurement_start is not None)
                    + int(frame.measurement_end is not None)
                    for frame in lane._all_frames
                )
                pending += lane._reactor._queue.qsize()
        return MappingProxyType({
            "owned_streams": owned_streams,
            "owned_events": owned_events,
            "inflight_attempts": inflight,
            "pending_candidates": pending,
        })

    def submit(
        self, *, inputs: Mapping[str, Any] | None = None,
        publisher: Callable[[CompletionEnvelope], Any],
        process_id: str | None = None,
        readiness: TerminalCompletion | None = None,
        release_inputs: Callable[[TerminalCompletion | None], None] | None = None,
        attempt_context: AuthorityAttemptContext | None = None,
        ingress: ReceiverIngressHandle | None = None,
    ) -> TransitionFuture:
        if not callable(publisher):
            raise TypeError("publisher must be callable")
        if (
            not self._allow_test_publishers
            and not isinstance(publisher, AuthorityCompletionPublisher)
        ):
            raise AsyncRuntimeError(
                "production execution requires AuthorityCompletionPublisher"
            )
        if self.issuance_strategy is not None:
            if not isinstance(attempt_context, AuthorityAttemptContext):
                raise AsyncRuntimeError(
                    "specialized execution requires authority attempt context"
                )
            if process_id is not None and process_id != attempt_context.permit.process_id:
                raise AsyncRuntimeError("submission process differs from attempt context")
            if not isinstance(publisher, AuthorityCompletionPublisher):
                raise AsyncRuntimeError(
                    "specialized execution requires authority completion publisher"
                )
            if not publisher.binds_attempt(attempt_context):
                raise AsyncRuntimeError("publisher carries another attempt permit")
            resolved, attempt_resources = self._prepare_specialized_submission(
                ingress=ingress, attempt=attempt_context, publisher=publisher,
                raw_inputs=inputs, readiness=readiness,
                release_inputs=release_inputs,
            )
            inputs = resolved.inputs
            readiness = resolved.readiness
            release_inputs = resolved.release
            protected_input_storages = resolved.storage_identities
        elif attempt_context is not None:
            raise AsyncRuntimeError(
                "FULL_COPY submission cannot carry specialized attempt context"
            )
        else:
            if inputs is None:
                raise AsyncRuntimeError("submission inputs are required")
            if ingress is not None:
                raise AsyncRuntimeError(
                    "receiver ingress handle requires specialized execution"
                )
            protected_input_storages = ()
            attempt_resources = None
        try:
            with self._lock:
                if self._closed:
                    raise AsyncRuntimeError("async executor is closed")
                lane = self._lanes[self._next_lane % len(self._lanes)]
                self._next_lane += 1
            future = TransitionFuture(
                host_trace=(
                    attempt_context.host_trace
                    if attempt_context is not None else None
                ),
            )
            submission = _Submission(
                self.program, MappingProxyType(dict(inputs)), publisher, future,
                self.residency, process_id, readiness, release_inputs,
                self.issuance_strategy, attempt_context,
                protected_input_storages,
                attempt_resources,
            )
        except BaseException:
            if self.issuance_strategy is not None:
                self._cleanup_specialized_before_enqueue(
                    publisher=publisher,
                    attempt_resources=attempt_resources,
                    release_inputs=release_inputs,
                )
            raise
        return lane.enqueue(submission)

    def _prepare_specialized_submission(
        self, *, ingress: ReceiverIngressHandle | None,
        attempt: AuthorityAttemptContext,
        publisher: AuthorityCompletionPublisher,
        raw_inputs: Mapping[str, Any] | None,
        readiness: TerminalCompletion | None,
        release_inputs: Callable[[TerminalCompletion | None], None] | None,
    ) -> tuple[Any, AttemptResourceCustody]:
        custody: AttemptResourceCustody | None = None
        resolved: Any | None = None
        try:
            if not isinstance(ingress, ReceiverIngressHandle):
                raise AsyncRuntimeError(
                    "specialized execution requires receiver-owned ingress"
                )
            assert self._ledger is not None
            if ingress._engine.ledger is not self._ledger:
                raise AsyncRuntimeError(
                    "receiver ingress belongs to another resource ledger"
                )
            lane_device = self._lanes[0].device
            if ingress._engine.device != lane_device:
                raise AsyncRuntimeError(
                    "receiver ingress and execution lane devices differ"
                )
            backend_device = self.issuance_strategy.backend.execution_device(
                attempt.predecessor,
            )
            if backend_device != lane_device:
                raise AsyncRuntimeError(
                    "specialized residency and execution lane devices differ"
                )
            artifact_device = getattr(
                self.program.executable, "execution_device", None,
            )
            if artifact_device is None or artifact_device != lane_device:
                raise AsyncRuntimeError(
                    "sealed artifact and execution lane devices differ"
                )
            if any(
                lease.ledger is not self._ledger
                for lease in attempt.predecessor.resource_leases
            ):
                raise AsyncRuntimeError(
                    "specialized predecessor belongs to another resource ledger"
                )
            if (
                raw_inputs is not None or readiness is not None
                or release_inputs is not None
            ):
                raise AsyncRuntimeError(
                    "specialized ingress cannot be split into raw submission fields"
                )
            # Resolution exchanges caller custody for a private runtime claim.
            # Only that claim is eligible for cleanup below; a rejected foreign
            # or duplicate handle must remain untouched.
            if NVTX_ENABLED:
                with causal_range("djinn.v4.ingress.resolve"):
                    resolved = ingress.resolve(attempt.permit)
            else:
                resolved = ingress.resolve(attempt.permit)
            output_lease = self._ledger.reserve(
                category="OUTPUT",
                owner=(
                    f"{attempt.permit.process_id}:"
                    f"attempt-{attempt.permit.attempt_id}"
                ),
                nbytes=self.program.plan.resource_bounds.output_bytes,
            )
            custody = AttemptResourceCustody(output_lease)
            end_host_span(attempt.host_trace, "admission_and_ledger_reservation")
            return resolved, custody
        except BaseException:
            cleanup_error: BaseException | None = None
            if custody is not None:
                try:
                    custody.discard()
                except BaseException as exc:
                    cleanup_error = exc
            if resolved is not None:
                try:
                    resolved.release(None)
                except BaseException as exc:
                    cleanup_error = cleanup_error or exc
            try:
                publisher.abort(cancelled=False)
            except BaseException as exc:
                cleanup_error = cleanup_error or exc
            if cleanup_error is not None:
                raise PublicationCleanupError(
                    "specialized preflight cleanup failed"
                ) from cleanup_error
            end_host_span(attempt.host_trace, "admission_and_ledger_reservation")
            raise

    @staticmethod
    def _cleanup_specialized_before_enqueue(
        *, publisher: AuthorityCompletionPublisher,
        attempt_resources: AttemptResourceCustody | None,
        release_inputs: Callable[[TerminalCompletion | None], None] | None,
    ) -> None:
        cleanup_error: BaseException | None = None
        if attempt_resources is not None:
            try:
                attempt_resources.discard()
            except BaseException as exc:
                cleanup_error = exc
        if release_inputs is not None:
            try:
                release_inputs(None)
            except BaseException as exc:
                cleanup_error = cleanup_error or exc
        try:
            publisher.abort(cancelled=False)
        except BaseException as exc:
            cleanup_error = cleanup_error or exc
        if cleanup_error is not None:
            raise PublicationCleanupError(
                "specialized pre-enqueue cleanup failed"
            ) from cleanup_error

    def execute(self, **kwargs: Any) -> Any:
        """Explicit synchronous compatibility boundary, never the worker path."""
        return self.submit(**kwargs).result()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        for lane in self._lanes:
            lane.close()


def _normalize_device(device: torch.device | str) -> torch.device:
    normalized = torch.device(device)
    if normalized.type == "cuda":
        if not torch.cuda.is_available():
            raise AsyncRuntimeError("CUDA runtime requires CUDA")
        index = (
            torch.cuda.current_device()
            if normalized.index is None else normalized.index
        )
        return torch.device("cuda", index)
    if normalized.type != "cpu":
        raise AsyncRuntimeError("V4 runtime supports CPU and CUDA only")
    return normalized


def _clone_private_tensors(
    tensors: Mapping[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Clone unique storage once and reconstruct every certified view."""
    topology = describe_tensor_topology(tensors)
    backings: dict[str, torch.Tensor] = {}
    for storage in topology.storages:
        device = torch.device(storage.device_type, storage.device_index)
        backings[storage.storage_id] = torch.empty(
            storage.nbytes, dtype=torch.uint8, device=device,
        )
    views: dict[str, torch.Tensor] = {}
    for view in topology.views:
        dtype = getattr(torch, view.dtype.removeprefix("torch."))
        backing = backings[view.storage_id]
        views[view.name] = torch.empty(
            0, dtype=dtype, device=backing.device,
        ).set_(
            backing.untyped_storage(), view.storage_offset,
            view.shape, view.stride,
        )
        views[view.name].requires_grad_(view.requires_grad)
    source_by_storage = {
        view.storage_id: tensors[view.name].untyped_storage()
        for view in topology.views
    }
    with torch.no_grad():
        for storage in topology.storages:
            backing = backings[storage.storage_id]
            source = torch.empty(
                0, dtype=torch.uint8, device=backing.device,
            ).set_(source_by_storage[storage.storage_id], 0, (storage.nbytes,), (1,))
            backing.copy_(source, non_blocking=backing.device.type == "cuda")
    return backings, views


def _validate_owned_outputs(
    outputs: Mapping[str, Any], protected_storages: tuple[int, ...],
    *, expected_nbytes: int,
) -> None:
    """Refuse replay artifacts that alias receiver-owned request storage."""
    protected = set(protected_storages)
    observed: set[int] = set()
    total_nbytes = 0
    for name, value in outputs.items():
        if not isinstance(value, torch.Tensor):
            raise AsyncRuntimeError(
                f"specialized output {name!r} is not an owned tensor"
            )
        storage = value.untyped_storage()
        identity = int(storage._cdata)
        if (
            value._base is not None
            or value.storage_offset() != 0
            or not value.is_contiguous()
            or storage.nbytes() != value.nbytes
        ):
            raise AsyncRuntimeError(
                f"specialized output {name!r} does not own its exact allocation"
            )
        if identity in protected:
            raise AsyncRuntimeError(
                f"specialized output {name!r} aliases receiver ingress"
            )
        if identity in observed:
            raise AsyncRuntimeError("specialized outputs share mutable storage")
        observed.add(identity)
        total_nbytes += value.nbytes
    if total_nbytes != expected_nbytes:
        raise AsyncRuntimeError(
            "specialized output allocation differs from the admitted byte bound"
        )


def _new_boxed_frame() -> Any:
    from .certification import BoxedInputFrame
    return BoxedInputFrame()


__all__ = [
    "AsyncRuntimeError", "AsyncTransitionExecutor", "AttemptResourceCustody",
    "AuthorityAttemptContext",
    "AuthorityCompletionPublisher",
    "CompletedTransition", "CompletionReactor", "CompletionEnvelope",
    "ExecutionLane", "IssuanceStrategy", "IssuedTransition",
    "LaneQuarantined", "ProgramArena", "ResidencyArena",
    "PublisherCommit",
    "PublicationCleanupError",
    "ResidencyFrontierError",
    "ResidencyBindingDescriptor", "ResidencyClassKey", "ResidencyLease",
    "SpecializedIssuanceStrategy",
    "SubmissionFrame", "TransitionCancelled", "TransitionFuture",
]
