"""V4 APPEND_EXTENT adapter over the certified append engine.

This module deliberately contains no append algorithm.  ``AppendExtentEngine``
remains the sole owner of pages, validation, and commit.  The adapter only
binds that physical state to V4's immutable ``ProcessSnapshot`` seam.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import threading
from types import MappingProxyType
from typing import Any, Mapping

import torch

from ..append_extent import AppendExtentAttempt, AppendExtentEngine
from ..resources import (
    DeviceResourceLedger, PreparedResourceTransfer, ResourceLease,
)
from ..state_engine import CompletionFence
from ...core.continuation_bundle import ContinuationBundle, restore_continuation
from .backend import LeasePolicy, PreparedPhysicalCommit, V4RepresentationBackend
from .certification import CertifiedTorchExecutable
from .contract import (
    ExecutableKind, ExecutionSlot, LifecycleTier, ProgramPlan,
    RepresentationKind, TerminalCompletion, V4ContractError,
)
from .transaction import (
    AttemptPermit, PhysicalRootHandle, ProcessSnapshot, causal_successor_root,
)


class AppendExtentV4Error(V4ContractError):
    """An append adapter operation violated the V4 binding contract."""


_SEALED_EXTENT_AUTHORITY = object()


class _TerminalCompletionFence(CompletionFence):
    """Resident-engine view of the V4 region's sole terminal token."""

    def __init__(self, terminal: TerminalCompletion) -> None:
        super().__init__()
        self._terminal = terminal

    def _wait_impl(self) -> None:
        self._terminal.wait()


class CertifiedAppendExtent:
    """Unforgeable-in-process receipt for one sealed AOT producer submission."""

    __slots__ = (
        "plan_digest", "request_digest", "producer_digest", "extent", "outputs",
        "terminal", "slot", "_tensor_ids", "_tensor_versions", "_authority",
        "_sealed",
    )

    def __init__(
        self, *, plan_digest: str, request_digest: str, producer_digest: str,
        extent: Mapping[str, torch.Tensor], outputs: Mapping[str, Any],
        terminal: TerminalCompletion, slot: ExecutionSlot, authority: object,
    ) -> None:
        if authority is not _SEALED_EXTENT_AUTHORITY:
            raise AppendExtentV4Error(
                "certified append extents can only be minted by a sealed producer"
            )
        object.__setattr__(self, "plan_digest", plan_digest)
        object.__setattr__(self, "request_digest", request_digest)
        object.__setattr__(self, "producer_digest", producer_digest)
        object.__setattr__(self, "extent", MappingProxyType(dict(extent)))
        object.__setattr__(self, "outputs", MappingProxyType(dict(outputs)))
        object.__setattr__(self, "terminal", terminal)
        object.__setattr__(self, "slot", slot)
        object.__setattr__(
            self, "_tensor_ids", {name: id(value) for name, value in extent.items()},
        )
        object.__setattr__(self, "_tensor_versions", {
            name: int(value._version) for name, value in extent.items()
        })
        object.__setattr__(self, "_authority", authority)
        object.__setattr__(self, "_sealed", True)

    def __setattr__(self, name: str, value: Any) -> None:
        del name, value
        raise AttributeError("certified append extent receipts are immutable")

    @property
    def nbytes(self) -> int:
        return sum(
            int(tensor.numel() * tensor.element_size())
            for tensor in self.extent.values()
        )

    def validate(self, *, permit: AttemptPermit, plan: ProgramPlan) -> None:
        if self._authority is not _SEALED_EXTENT_AUTHORITY:
            raise AppendExtentV4Error("append extent receipt authority changed")
        if self.plan_digest != plan.plan_digest or permit.plan_digest != self.plan_digest:
            raise AppendExtentV4Error("append extent was produced for another plan")
        if self.request_digest != permit.request_digest:
            raise AppendExtentV4Error("append extent was produced for another request")
        if self.terminal.failure is not None:
            raise AppendExtentV4Error("sealed append producer failed")
        if self.terminal.done:
            raise AppendExtentV4Error("append producer terminal was completed early")
        if any(
            not torch.is_tensor(tensor)
            or id(tensor) != self._tensor_ids.get(name)
            or int(tensor._version) != self._tensor_versions.get(name)
            for name, tensor in self.extent.items()
        ):
            raise AppendExtentV4Error(
                "sealed append output changed before private adoption"
            )


class CertifiedAppendExtentProducer:
    """State-free AOT executable plus its immutable append-output ABI."""

    def __init__(
        self, *, executable: CertifiedTorchExecutable,
        extent_fields: tuple[str, ...],
    ) -> None:
        if not isinstance(executable, CertifiedTorchExecutable):
            raise AppendExtentV4Error("append producer must be a sealed V4 AOT artifact")
        plan = executable.descriptor()
        if (
            plan.representation is not RepresentationKind.APPEND_EXTENT
            or plan.executable_kind is not ExecutableKind.INFERENCE_EFFECT
        ):
            raise AppendExtentV4Error("sealed artifact is not an APPEND_EXTENT effect")
        fields = tuple(extent_fields)
        if not fields or any(type(name) is not str or not name for name in fields):
            raise AppendExtentV4Error("append producer fields are invalid")
        if len(fields) != len(set(fields)):
            raise AppendExtentV4Error("append producer fields are not unique")
        self._executable = executable
        self._plan = plan
        self._extent_fields = fields
        digest = hashlib.sha256()
        digest.update(b"djinn/v4/sealed-append-producer/v1\0")
        digest.update(plan.plan_digest.encode("ascii"))
        digest.update(executable.manifest.digest.encode("ascii"))
        for name in fields:
            digest.update(name.encode("utf-8"))
            digest.update(b"\0")
        self.producer_digest = digest.hexdigest()

    def produce(
        self, *, permit: AttemptPermit, plan: ProgramPlan, slot: ExecutionSlot,
        inputs: Mapping[str, Any],
    ) -> CertifiedAppendExtent:
        if plan.plan_digest != self._plan.plan_digest:
            raise AppendExtentV4Error("append producer plan drift")
        if permit.plan_digest != plan.plan_digest:
            raise AppendExtentV4Error("append producer permit drift")
        self._executable.prepare_slot(slot, plan)
        terminal = TerminalCompletion()
        slot.terminal = terminal
        try:
            produced = self._executable._submit_deferred_terminal(slot, inputs, terminal)
            if not isinstance(produced, Mapping) or not set(self._extent_fields).issubset(produced):
                raise AppendExtentV4Error("sealed artifact violated the append output ABI")
            extent = {name: produced[name] for name in self._extent_fields}
            if any(not torch.is_tensor(value) for value in extent.values()):
                raise AppendExtentV4Error("sealed append extent outputs must be tensors")
            outputs = {
                name: value for name, value in produced.items()
                if name not in self._extent_fields
            }
            return CertifiedAppendExtent(
                plan_digest=plan.plan_digest,
                request_digest=permit.request_digest,
                producer_digest=self.producer_digest,
                extent=extent,
                outputs=outputs,
                terminal=terminal,
                slot=slot,
                authority=_SEALED_EXTENT_AUTHORITY,
            )
        except BaseException as exc:
            if not terminal.done:
                if slot.stream is None:
                    terminal.fail(exc)
                else:
                    terminal.fail_after_cuda(stream=slot.stream, error=exc)
            raise


@dataclass(frozen=True)
class AppendExtentCandidate:
    """Private engine attempt plus its not-yet-authoritative successor."""

    process_id: str
    predecessor: ProcessSnapshot
    successor: ProcessSnapshot
    attempt: AppendExtentAttempt
    candidate_lease: ResourceLease | None
    terminal: TerminalCompletion
    physical_commit: PreparedPhysicalCommit
    lease_policies: tuple[LeasePolicy, ...]


@dataclass
class _Binding:
    process_id: str
    engine: AppendExtentEngine
    worker_epoch: str
    arena_class_id: str
    slot_id: str
    slot_epoch: int = 0
    causal_root: str = ""
    resource_leases: tuple[ResourceLease, ...] = ()


class AppendExtentResidencyArena(V4RepresentationBackend):
    """Worker-local V4 binding for certified append-only state."""

    representation = RepresentationKind.APPEND_EXTENT
    requires_physical_commit = True

    def execution_device(self, snapshot: ProcessSnapshot) -> torch.device:
        return self._by_snapshot(snapshot).engine._device

    def __init__(
        self, *, worker_epoch: str = "worker-0",
        arena_class_id: str = "append-v1",
        ledger: DeviceResourceLedger | None = None,
    ) -> None:
        if not worker_epoch or not arena_class_id:
            raise ValueError("worker and arena identities are required")
        self.backend_id = f"{arena_class_id}:{worker_epoch}"
        self._worker_epoch = worker_epoch
        self._arena_class_id = arena_class_id
        self._ledger = ledger
        self._bindings: dict[str, _Binding] = {}
        self._candidates: dict[int, AppendExtentCandidate] = {}
        self._released: set[tuple[str, str, int]] = set()
        self._lock = threading.RLock()

    @staticmethod
    def topology_digest_for(*, fields: Mapping[str, Any], capacity_records: int, page_records: int = 256) -> str:
        """Return the admission-time topology identity for a binding."""
        probe = AppendExtentEngine(fields=fields, capacity_records=capacity_records, page_records=page_records)
        return hashlib.sha256(probe.creation_identity.encode()).hexdigest()

    def bind(
        self,
        *,
        process_id: str,
        plan: ProgramPlan,
        bundle: ContinuationBundle,
        fields: Mapping[str, Any],
        capacity_records: int,
        page_records: int = 256,
        device: torch.device | str = "cpu",
    ) -> ProcessSnapshot:
        if plan.representation is not self.representation:
            raise AppendExtentV4Error("append arena requires an APPEND_EXTENT plan")
        with self._lock:
            if process_id in self._bindings:
                raise AppendExtentV4Error("process is already bound")
        seed_bytes = bundle.charged_bytes
        if seed_bytes > plan.resource_bounds.active_data_bytes:
            raise AppendExtentV4Error(
                "append seed exceeds the admitted ACTIVE_DATA bound"
            )
        seed_lease = None
        if self._ledger is not None:
            seed_lease = self._ledger.reserve(
                category="ACTIVE_DATA", owner=process_id, nbytes=seed_bytes,
            )
        engine = AppendExtentEngine(
            fields=fields, capacity_records=capacity_records, page_records=page_records,
        )
        try:
            engine.seed(bundle, device=torch.device(device))
        except BaseException:
            if seed_lease is not None:
                self._ledger.release(seed_lease)
            raise
        slot = f"append:{process_id}"
        binding = _Binding(
            process_id, engine, self._worker_epoch, self._arena_class_id,
            slot, causal_root=bundle.digest,
            resource_leases=(seed_lease,) if seed_lease is not None else (),
        )
        with self._lock:
            duplicate = process_id in self._bindings
            if not duplicate:
                self._bindings[process_id] = binding
        if duplicate:
            engine.destroy()
            if seed_lease is not None:
                self._ledger.release(seed_lease)
            raise AppendExtentV4Error("process is already bound")
        return self.snapshot(process_id=process_id, plan=plan)

    def snapshot(self, *, process_id: str, plan: ProgramPlan) -> ProcessSnapshot:
        binding = self._require(process_id)
        return ProcessSnapshot(
            causal_root=binding.causal_root, logical_version=binding.engine.version,
            physical_root=PhysicalRootHandle(
                worker_epoch=binding.worker_epoch, arena_class_id=binding.arena_class_id,
                slot_id=binding.slot_id, slot_epoch=binding.slot_epoch,
                representation=self.representation, backend_root=binding.engine.content_root,
            ), lifecycle_tier=LifecycleTier.RESIDENT,
            plan_digest=plan.plan_digest,
            resource_leases=binding.resource_leases,
        )

    def topology_digest(self, snapshot: ProcessSnapshot) -> str:
        binding = self._by_snapshot(snapshot)
        return self.topology_digest_for(
            fields=binding.engine.fields, capacity_records=binding.engine.capacity_records,
            page_records=binding.engine.page_records,
        )

    def validate_snapshot(self, snapshot: ProcessSnapshot, plan: ProgramPlan) -> None:
        if snapshot.plan_digest != plan.plan_digest:
            raise AppendExtentV4Error("snapshot plan differs from adapter plan")
        binding = self._by_snapshot(snapshot)
        if snapshot.logical_version != binding.engine.version:
            raise AppendExtentV4Error("snapshot version is stale")
        if (
            snapshot.causal_root != binding.causal_root
            or snapshot.physical_root.backend_root != binding.engine.content_root
        ):
            raise AppendExtentV4Error("snapshot root is stale")
        if plan.data_topology_digest != self.topology_digest(snapshot):
            raise AppendExtentV4Error("append topology digest differs from plan")

    def prepare(
        self, *, permit: AttemptPermit, predecessor: ProcessSnapshot,
        plan: ProgramPlan, produced: CertifiedAppendExtent,
        deterministic_effect_metadata: Mapping[str, Any],
    ) -> AppendExtentCandidate:
        self.validate_snapshot(predecessor, plan)
        if (
            permit.process_id == ""
            or permit.base_root != predecessor.causal_root
            or permit.base_version != predecessor.logical_version
            or permit.plan_digest != plan.plan_digest
        ):
            raise AppendExtentV4Error("append permit does not bind the predecessor")
        binding = self._require(permit.process_id)
        if predecessor.physical_root.slot_id != binding.slot_id:
            raise AppendExtentV4Error("append permit belongs to another process")
        if not isinstance(produced, CertifiedAppendExtent):
            raise AppendExtentV4Error("append state requires a sealed producer receipt")
        produced.validate(permit=permit, plan=plan)
        candidate_nbytes = produced.nbytes
        if candidate_nbytes < 1:
            raise AppendExtentV4Error("append candidate bytes must be positive")
        if candidate_nbytes > plan.resource_bounds.candidate_data_bytes:
            raise AppendExtentV4Error(
                "append delta exceeds the admitted CANDIDATE_DATA bound"
            )
        candidate_lease = None
        if self._ledger is not None:
            candidate_lease = self._ledger.reserve(
                category="CANDIDATE_DATA", owner=permit.request_id,
                nbytes=candidate_nbytes,
            )
        try:
            with self._lock:
                fence = _TerminalCompletionFence(produced.terminal)
                if produced.slot.stream is None:
                    attempt = binding.engine.prepare_certified_extent(
                        extent=produced.extent, outputs=produced.outputs,
                        producer_digest=produced.producer_digest,
                        request_digest=produced.request_digest,
                        completion_fence=fence,
                    )
                    produced.terminal.succeed()
                else:
                    with torch.cuda.stream(produced.slot.stream):
                        attempt = binding.engine.prepare_certified_extent(
                            extent=produced.extent, outputs=produced.outputs,
                            producer_digest=produced.producer_digest,
                            request_digest=produced.request_digest,
                            completion_fence=fence,
                        )
                    produced.terminal.record_on_cuda(stream=produced.slot.stream)
        except BaseException:
            if not produced.terminal.done:
                if produced.slot.stream is None:
                    produced.terminal.fail(
                        AppendExtentV4Error("append extent adoption failed")
                    )
                else:
                    produced.terminal.fail_after_cuda(
                        stream=produced.slot.stream,
                        error=AppendExtentV4Error("append extent adoption failed"),
                    )
            if candidate_lease is not None:
                self._ledger.release(candidate_lease)
            raise
        if attempt.appended_bytes != candidate_nbytes:
            with self._lock:
                binding.engine.abort(attempt)
            if candidate_lease is not None:
                self._ledger.release(candidate_lease)
            raise AppendExtentV4Error(
                "append extent differs from its certified byte reservation"
            )
        next_slot_epoch = binding.slot_epoch + 1
        causal_root = causal_successor_root(
            predecessor_root=permit.base_root,
            plan_digest=permit.plan_digest,
            request_digest=permit.request_digest,
            next_logical_version=permit.base_version + 1,
            deterministic_effect_metadata=deterministic_effect_metadata,
        )
        successor = ProcessSnapshot(
            causal_root=causal_root, logical_version=attempt.next_version,
            physical_root=PhysicalRootHandle(
                worker_epoch=binding.worker_epoch, arena_class_id=binding.arena_class_id,
                slot_id=binding.slot_id, slot_epoch=next_slot_epoch,
                representation=self.representation,
                backend_root=attempt.content_root,
            ), lifecycle_tier=predecessor.lifecycle_tier, plan_digest=plan.plan_digest,
            resource_leases=predecessor.resource_leases + (
                (candidate_lease,) if candidate_lease is not None else ()
            ),
        )
        candidate_ref: list[AppendExtentCandidate] = []
        validated_successor: list[ProcessSnapshot | None] = [None]
        engine_prior: list[object] = [None]
        binding_prior: list[object] = [None]

        def validate(old: ProcessSnapshot, new: ProcessSnapshot, admitted: ProgramPlan) -> None:
            self.validate_successor(old, new, admitted)
            with self._lock:
                binding.engine.validate(attempt)
            validated_successor[0] = new

        def commit(_leases: tuple[Any, ...]) -> ProcessSnapshot:
            with self._lock:
                candidate = candidate_ref[0]
                if self._candidates.get(id(attempt)) is not candidate:
                    raise AppendExtentV4Error("append candidate is no longer pending")
                authoritative = validated_successor[0]
                if authoritative is None:
                    raise AppendExtentV4Error(
                        "append successor was not validated"
                    )
                engine = binding.engine
                engine_prior[0] = (
                    engine._pages, engine._logical_length, engine._version,
                    engine._content_root, engine._commits, dict(engine._counters),
                    engine._committed_page_versions, engine._pending_attempt,
                    engine._validated_attempt,
                )
                binding_prior[0] = (
                    binding.slot_epoch, binding.causal_root,
                    binding.resource_leases,
                )
                # AppendExtentEngine.commit is a prevalidated descriptor swap.
                binding.engine.commit(attempt)
                binding.slot_epoch = successor.physical_root.slot_epoch
                binding.causal_root = successor.causal_root
                binding.resource_leases = authoritative.resource_leases
                self._candidates.pop(id(attempt), None)
                return authoritative

        def rollback() -> None:
            with self._lock:
                prior = engine_prior[0]
                if prior is None or not candidate_ref:
                    return
                engine = binding.engine
                taken = engine._pages
                (
                    engine._pages, engine._logical_length, engine._version,
                    engine._content_root, engine._commits, counters,
                    engine._committed_page_versions, engine._pending_attempt,
                    engine._validated_attempt,
                ) = prior
                engine._counters.clear()
                engine._counters.update(counters)
                (
                    binding.slot_epoch, binding.causal_root,
                    binding.resource_leases,
                ) = binding_prior[0]
                attempt._restore_pages(taken)
                self._candidates[id(attempt)] = candidate_ref[0]
                engine_prior[0] = None

        def discard() -> None:
            with self._lock:
                candidate = self._candidates.pop(id(attempt), None)
                if candidate is not None:
                    binding.engine.abort(attempt)

        physical_commit = PreparedPhysicalCommit(
            backend=self, validate_callback=validate,
            commit_callback=commit, discard_callback=discard,
            rollback_callback=rollback,
        )
        lease_policies = [
            LeasePolicy.retained(lease)
            for lease in predecessor.resource_leases
        ]
        if candidate_lease is not None:
            lease_policies.append(LeasePolicy.swapped(
                candidate_lease, target_category="ACTIVE_DATA",
                target_owner=permit.process_id,
            ))
        candidate = AppendExtentCandidate(
            permit.process_id, predecessor, successor, attempt,
            candidate_lease, produced.terminal, physical_commit,
            tuple(lease_policies),
        )
        candidate_ref.append(candidate)
        with self._lock:
            self._candidates[id(attempt)] = candidate
        return candidate

    def publication_successor(
        self, candidate: AppendExtentCandidate,
        transfer: PreparedResourceTransfer,
    ) -> ProcessSnapshot:
        """Bind private append pages to their prebuilt ACTIVE_DATA target."""
        if candidate.candidate_lease is None:
            if candidate.successor.resource_leases:
                raise AppendExtentV4Error(
                    "unmetered append candidate changed resources"
                )
            return candidate.successor
        targets = {lease.token: lease for lease in transfer.targets}
        target = targets.get(candidate.candidate_lease.token)
        if (
            target is None or target.category != "ACTIVE_DATA"
            or target.owner != candidate.process_id
            or target.nbytes != candidate.attempt.appended_bytes
            or target.ledger is not candidate.candidate_lease.ledger
        ):
            raise AppendExtentV4Error("append candidate transfer is invalid")
        return replace(
            candidate.successor,
            resource_leases=candidate.predecessor.resource_leases + (target,),
        )

    def publish(self, candidate: AppendExtentCandidate) -> ProcessSnapshot:
        del candidate
        raise AppendExtentV4Error(
            "direct append publication is forbidden; use ProcessAuthority"
        )

    def validate_successor(self, predecessor: ProcessSnapshot, successor: ProcessSnapshot, plan: ProgramPlan) -> None:
        if successor.logical_version != predecessor.logical_version + 1:
            raise AppendExtentV4Error("append successor must advance exactly one version")
        if successor.physical_root.representation is not self.representation:
            raise AppendExtentV4Error("append successor has the wrong representation")
        with self._lock:
            candidate = next((
                c for c in self._candidates.values()
                if c.predecessor == predecessor
                and self._same_snapshot_identity(c.successor, successor)
            ), None)
            if candidate is None:
                raise AppendExtentV4Error(
                    "successor is not a prepared append candidate"
                )
            source = candidate.candidate_lease
            expected_tokens = {
                lease.token for lease in predecessor.resource_leases
            }
            if source is not None:
                expected_tokens.add(source.token)
            if {lease.token for lease in successor.resource_leases} != expected_tokens:
                raise AppendExtentV4Error(
                    "append successor resource lineage changed"
                )
            if source is not None:
                target = next(
                    lease for lease in successor.resource_leases
                    if lease.token == source.token
                )
                if (
                    target.category != "ACTIVE_DATA"
                    or target.owner != candidate.process_id
                    or target.nbytes != source.nbytes
                    or target.ledger is not source.ledger
                ):
                    raise AppendExtentV4Error(
                        "append candidate ticket was not activated"
                    )

    def discard_candidate(self, snapshot: ProcessSnapshot) -> None:
        with self._lock:
            matches = tuple(
                candidate for candidate in self._candidates.values()
                if candidate.successor == snapshot
            )
        for candidate in matches:
            candidate.physical_commit.discard()

    def retire_snapshot(self, predecessor: ProcessSnapshot, successor: ProcessSnapshot) -> None:
        if predecessor.physical_root.slot_id != successor.physical_root.slot_id:
            raise AppendExtentV4Error("append state must retain its physical slot")

    def release_snapshot(self, snapshot: ProcessSnapshot) -> None:
        key = self._release_key(snapshot)
        with self._lock:
            if key in self._released:
                return
            binding = self._by_snapshot(snapshot)
            if binding.engine.version != snapshot.logical_version:
                raise AppendExtentV4Error("cannot release a stale append snapshot")
            binding.engine.destroy()
            self._bindings.pop(binding.process_id, None)
            self._released.add(key)

    def snapshot_tensors_for_oracle(self, process_id: str) -> Mapping[str, torch.Tensor]:
        """Materialize canonical logical state for tests, never hot execution."""
        binding = self._require(process_id)
        with self._lock:
            bundle = binding.engine.snapshot()
        tensors, _metadata = restore_continuation(bundle, device="cpu")
        return MappingProxyType(tensors)

    def _require(self, process_id: str) -> _Binding:
        with self._lock:
            try:
                return self._bindings[process_id]
            except KeyError as exc:
                raise AppendExtentV4Error("unknown append process") from exc

    def _by_snapshot(self, snapshot: ProcessSnapshot) -> _Binding:
        root = snapshot.physical_root
        if (
            root.worker_epoch != self._worker_epoch
            or root.arena_class_id != self._arena_class_id
            or root.representation is not self.representation
        ):
            raise AppendExtentV4Error("snapshot belongs to another append arena")
        with self._lock:
            for binding in self._bindings.values():
                if binding.slot_id == root.slot_id:
                    return binding
        raise AppendExtentV4Error("snapshot is not owned by this arena")

    @staticmethod
    def _release_key(snapshot: ProcessSnapshot) -> tuple[str, str, int]:
        root = snapshot.physical_root
        return root.worker_epoch, root.slot_id, root.slot_epoch

    @staticmethod
    def _same_snapshot_identity(
        left: ProcessSnapshot, right: ProcessSnapshot,
    ) -> bool:
        return replace(left, resource_leases=()) == replace(
            right, resource_leases=(),
        )


__all__ = ["AppendExtentCandidate", "AppendExtentResidencyArena", "AppendExtentV4Error"]
