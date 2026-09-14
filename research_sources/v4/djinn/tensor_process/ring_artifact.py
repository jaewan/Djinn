"""Explicit-weight adapter from the recovered ring to immutable Text leases.

Unlike ``RingBufferHookManager``, this adapter never mutates ``Parameter.data``.
The ring is a worker-local placement policy: block weights are lifted inputs to
an admitted block program and slot/event identities remain private.
"""

from __future__ import annotations

import hashlib
import threading
from typing import Mapping

import torch

from djinn.backend.runtime.ring_buffer import WeightRingBuffer
from djinn.backend.runtime.weight_streamer import WeightStreamer
from djinn.core.dtype_registry import resolve_torch_dtype
from djinn.tensor_process.artifact import ArtifactError, ArtifactManifest
from djinn.tensor_process.placement_plan import ArtifactPlacementPlan


def _block_key(name: str) -> str:
    parts = name.split(".")
    if "layers" in parts:
        index = parts.index("layers")
        if index + 1 < len(parts) and parts[index + 1].isdigit():
            return ".".join(parts[:index + 2])
    return ".".join(parts[:-1]) if len(parts) > 1 else name


def _storage_bytes(tensor: torch.Tensor) -> torch.Tensor:
    storage = tensor.untyped_storage()
    nbytes = int(storage.nbytes())
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        storage, 0, (nbytes,), (1,),
    )


def _byte_sha256(tensor: torch.Tensor) -> str:
    concrete = tensor.detach().to("cpu").contiguous().view(torch.uint8)
    return hashlib.sha256(memoryview(concrete.numpy()).tobytes()).hexdigest()


class TextBorrowToken:
    """Linear capability for one region's ordered immutable Text views."""

    def __init__(
        self, lease: "RingArtifactExecutionLease", region_ordinal: int,
        views: tuple[torch.Tensor, ...],
    ) -> None:
        self._lease = lease
        self.region_ordinal = region_ordinal
        self._views = views
        self._active = True

    @property
    def views(self) -> tuple[torch.Tensor, ...]:
        if not self._active:
            raise ArtifactError("Text borrow token is no longer active")
        return self._views

    def complete(self, *, outputs=()) -> None:
        if not self._active:
            raise ArtifactError("Text borrow token was already completed")
        self._lease.complete_weights(outputs=outputs)
        self._active = False
        self._views = ()

    def close(self) -> None:
        if not self._active:
            return
        self._lease._abandon_active_borrow()
        self._active = False
        self._views = ()


class PipelineTextBorrowToken:
    """One linear borrow for stationary Text across an admitted pipeline."""

    def __init__(
        self, lease: "RingArtifactExecutionLease",
        region_views: tuple[tuple[torch.Tensor, ...], ...],
    ) -> None:
        self._lease = lease
        self._region_views = region_views
        self._active = True

    def views_for(self, region_ordinal: int) -> tuple[torch.Tensor, ...]:
        if not self._active:
            raise ArtifactError("pipeline Text borrow token is no longer active")
        if type(region_ordinal) is not int or not 0 <= region_ordinal < len(
            self._region_views
        ):
            raise ArtifactError("placement region index is out of range")
        return self._region_views[region_ordinal]

    def validate_outputs(self, outputs) -> None:
        if not self._active:
            raise ArtifactError("pipeline Text borrow token is no longer active")
        self._lease._validate_outputs(outputs)

    def complete(self) -> None:
        if not self._active:
            raise ArtifactError("pipeline Text borrow token was already completed")
        self._lease.complete_weights()
        self._active = False
        self._region_views = ()

    def close(self) -> None:
        if not self._active:
            return
        self._lease._abandon_active_borrow()
        self._active = False
        self._region_views = ()


class RingArtifactExecutionLease:
    def __init__(self, placement: "RingArtifactPlacement") -> None:
        self._placement = placement
        self._registration = placement.registration
        self._active_block: int | None = None
        self._active_physical_blocks: tuple[int, ...] = ()
        self._active_byte_ranges: tuple[tuple[int, int], ...] = ()
        self._active = False
        self._active_token: TextBorrowToken | PipelineTextBorrowToken | None = None
        self._closed = False
        placement._execution_lock.acquire()
        try:
            placement._validate_integrity_locked()
            placement.streamer.begin_pass(placement.manifest.digest)
            self._ring_storage_id = int(
                placement.ring.buffer.untyped_storage()._cdata
            )
        except BaseException:
            placement._execution_lock.release()
            raise

    @property
    def manifest_digest(self) -> str:
        return self._placement.manifest.digest

    @property
    def pipeline_digest(self) -> str | None:
        plan = self._placement.plan
        return None if plan is None else plan.pipeline_digest

    @property
    def placement_plan_digest(self) -> str | None:
        plan = self._placement.plan
        return None if plan is None else plan.digest

    def block_weights(self, block_idx: int) -> dict[str, torch.Tensor]:
        if type(block_idx) is not int or not 0 <= block_idx < len(
            self._placement._logical_blocks
        ):
            raise ArtifactError("ring block index is out of range")
        weights = self.borrow_weights(self._placement._logical_blocks[block_idx])
        self._active_block = block_idx
        return weights

    def borrow_weights(self, names) -> dict[str, torch.Tensor]:
        if self._closed:
            raise ArtifactError("ring artifact lease is closed")
        if self._active:
            raise ArtifactError("complete the active ring block before borrowing another")
        requested = tuple(names)
        views = self._borrow_ordered(requested)
        return dict(zip(requested, views))

    def borrow_region(self, region_ordinal: int) -> TextBorrowToken:
        plan = self._placement.plan
        if plan is None:
            raise ArtifactError("ring placement has no explicit region plan")
        if type(region_ordinal) is not int or not 0 <= region_ordinal < len(plan.regions):
            raise ArtifactError("placement region index is out of range")
        if self._active_token is not None:
            raise ArtifactError("complete the active Text token before borrowing another")
        views = self._borrow_ordered(plan.regions[region_ordinal].logical_names)
        token = TextBorrowToken(self, region_ordinal, views)
        self._active_token = token
        return token

    def borrow_pipeline_text(self) -> PipelineTextBorrowToken | None:
        """Borrow all Text once when every physical storage is stationary."""

        plan = self._placement.plan
        if plan is None:
            raise ArtifactError("ring placement has no explicit region plan")
        if self._active or self._active_token is not None:
            raise ArtifactError("complete the active Text token before borrowing another")
        if any(not block.is_resident for block in self._registration.blocks):
            return None
        region_views = tuple(
            self._placement._resident_views_by_names[region.logical_names]
            if region.logical_names else ()
            for region in plan.regions
        )
        physical_blocks = tuple(range(len(self._registration.blocks)))
        raw_views = tuple(self._placement._resident_storage_views.values())
        self._active_physical_blocks = physical_blocks
        self._active_byte_ranges = tuple(
            (int(raw.storage_offset()), int(raw.storage_offset() + raw.numel()))
            for raw in raw_views
        )
        self._active = True
        token = PipelineTextBorrowToken(self, region_views)
        self._active_token = token
        return token

    def _borrow_ordered(self, requested: tuple[str, ...]) -> tuple[torch.Tensor, ...]:
        if self._closed:
            raise ArtifactError("ring artifact lease is closed")
        if self._active:
            raise ArtifactError("complete the active ring block before borrowing another")
        if not requested or any(name not in self._placement._tensor_specs for name in requested):
            raise ArtifactError("ring borrow names unknown Text")
        physical_blocks = tuple(dict.fromkeys(
            self._placement._storage_block[
                self._placement._tensor_specs[name].storage_id
            ] for name in requested
        ))
        streamed = [
            idx for idx in physical_blocks
            if not self._registration.blocks[idx].is_resident
        ]
        if len(streamed) > 1:
            raise ArtifactError("one executable stage spans multiple streamed Text blocks")
        for physical_idx in streamed:
            self._placement._validate_before_stream_write_locked(physical_idx)
            wrote = self._placement.streamer.prefetch_block(
                self._placement.manifest.digest, physical_idx,
            )
            if wrote:
                self._placement._accept_streamer_write_locked()
            slot_id = self._registration.block_to_slot.get(physical_idx)
            if slot_id is None:
                raise ArtifactError("ring block prefetch did not publish a slot")
            slot = self._registration.streaming_slots[slot_id]
            if slot.ready_event is not None:
                torch.cuda.current_stream(self._placement.device).wait_event(slot.ready_event)
        cached = self._placement._resident_views_by_names.get(requested)
        if cached is not None:
            views = cached
            raw_by_storage = {
                self._placement._tensor_specs[name].storage_id:
                    self._placement._resident_storage_views[
                        self._placement._tensor_specs[name].storage_id
                    ]
                for name in requested
            }
        else:
            built: list[torch.Tensor] = []
            raw_by_storage = {}
            for name in requested:
                spec = self._placement._tensor_specs[name]
                raw = raw_by_storage.get(spec.storage_id)
                if raw is None:
                    raw = self._placement._physical_storage_view(
                        spec.storage_id, self._registration,
                    )
                    raw_by_storage[spec.storage_id] = raw
                dtype = self._placement._resolved_dtypes[name]
                typed = raw.view(dtype)
                built.append(torch.as_strided(
                    typed, spec.shape, spec.stride,
                    int(typed.storage_offset()) + int(spec.storage_offset),
                ))
            views = tuple(built)
        self._active_physical_blocks = physical_blocks
        self._active_byte_ranges = tuple(
            (int(raw.storage_offset()), int(raw.storage_offset() + raw.numel()))
            for raw in raw_by_storage.values()
        )
        self._active = True
        return views

    def complete_block(self, block_idx: int) -> None:
        if self._closed or not self._active or self._active_block != block_idx:
            raise ArtifactError("ring block completion does not match the active borrow")
        self.complete_weights()
        self._active_block = None

    def complete_weights(self, *, outputs=()) -> None:
        if self._closed or not self._active:
            raise ArtifactError("ring weight completion lacks an active borrow")
        self._validate_outputs(outputs)

        for physical_idx in self._active_physical_blocks:
            self._placement.streamer.record_block_done(
                self._placement.manifest.digest, physical_idx,
            )
        self._active_physical_blocks = ()
        self._active_byte_ranges = ()
        self._active = False
        if self._active_token is not None:
            self._active_token._active = False
            if hasattr(self._active_token, "_views"):
                self._active_token._views = ()
            if hasattr(self._active_token, "_region_views"):
                self._active_token._region_views = ()
            self._active_token = None

    def _validate_outputs(self, outputs) -> None:
        for output in outputs:
            if not torch.is_tensor(output) or output.numel() == 0:
                continue
            # The receiver-owned ring is exclusively immutable Text and staging
            # space. No Data output may retain any view of that storage, even a
            # currently inactive block or alignment padding. This stronger
            # invariant is both cheaper and less error-prone than recomputing
            # exact strided byte intersections at every region boundary.
            if int(output.untyped_storage()._cdata) == self._ring_storage_id:
                raise ArtifactError("artifact executable output aliases borrowed Text")

    def _abandon_active_borrow(self) -> None:
        if self._closed or not self._active:
            raise ArtifactError("Text borrow abandonment lacks an active borrow")
        for physical_idx in self._active_physical_blocks:
            self._placement.streamer.record_block_done(
                self._placement.manifest.digest, physical_idx,
            )
        self._active_physical_blocks = ()
        self._active_byte_ranges = ()
        self._active = False
        self._active_block = None
        self._active_token = None

    def validate_integrity(self) -> None:
        if self._closed:
            raise ArtifactError("ring artifact lease is closed")
        self._placement._validate_integrity_locked()

    def close(self) -> None:
        if self._closed:
            return
        if self._active:
            # An exception may leave a block logically active after its kernels
            # were enqueued. Record the completion dependency on the current
            # compute stream before permitting slot reuse.
            for physical_idx in self._active_physical_blocks:
                self._placement.streamer.record_block_done(
                    self._placement.manifest.digest, physical_idx,
                )
            self._active_physical_blocks = ()
            self._active_byte_ranges = ()
            self._active = False
            self._active_block = None
            if self._active_token is not None:
                self._active_token._active = False
                if hasattr(self._active_token, "_views"):
                    self._active_token._views = ()
                if hasattr(self._active_token, "_region_views"):
                    self._active_token._region_views = ()
                self._active_token = None
        self._closed = True
        self._placement._execution_lock.release()

    def __enter__(self) -> "RingArtifactExecutionLease":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        del exc_type, exc, traceback
        # A failed block may still have enqueued CUDA reads. Conservatively
        # record its completion point before releasing the process-local lease.
        self.close()


class RingArtifactPlacement:
    """One content-bound fractional ring placement for immutable weights."""

    def __init__(
        self, *, manifest: ArtifactManifest,
        tensors: Mapping[str, torch.Tensor], capacity_bytes: int,
        device: torch.device | str, resource_ledger=None,
        plan: ArtifactPlacementPlan | None = None,
    ) -> None:
        # Recompute exact logical identity before allocating any ring storage.
        offered = ArtifactManifest.build(tensors, metadata=manifest.metadata)
        if offered.digest != manifest.digest:
            raise ArtifactError("ring placement tensors do not match the manifest")
        self.manifest = manifest
        if plan is not None and plan.manifest_digest != manifest.digest:
            raise ArtifactError("ring placement plan manifest differs")
        self.plan = plan
        self.device = torch.device(device)
        self._resource_ledger = resource_ledger
        self._resource_lease = None
        self._closed = False
        self._integrity_checks = 0
        if resource_ledger is not None:
            self._resource_lease = resource_ledger.reserve(
                category="text", owner=manifest.digest,
                nbytes=int(capacity_bytes),
            )
        try:
            self.ring = WeightRingBuffer(
                capacity_bytes=int(capacity_bytes), device=self.device,
            )
        except BaseException:
            if self._resource_lease is not None:
                resource_ledger.release(self._resource_lease)
                self._resource_lease = None
            raise
        try:
            self._tensor_specs = {item.name: item for item in manifest.tensors}
            self._resolved_dtypes = {}
            for item in manifest.tensors:
                dtype = resolve_torch_dtype(item.dtype)
                if dtype is None:
                    raise ArtifactError(f"unsupported artifact dtype {item.dtype!r}")
                self._resolved_dtypes[item.name] = dtype
            storage_names: dict[str, list[str]] = {
                storage.storage_id: [] for storage in manifest.storages
            }
            for item in manifest.tensors:
                storage_names[item.storage_id].append(item.name)
            if plan is None:
                logical_order: list[str] = []
                logical_members: dict[str, list[str]] = {}
                for name in tensors:
                    key = _block_key(name)
                    if key not in logical_members:
                        logical_order.append(key)
                        logical_members[key] = []
                    logical_members[key].append(name)
                self._logical_blocks = tuple(
                    tuple(logical_members[key]) for key in logical_order
                )
            else:
                self._logical_blocks = tuple(
                    region.logical_names for region in plan.regions
                    if region.logical_names
                )

            physical: dict[str, torch.Tensor] = {}
            physical_name: dict[str, str] = {}
            shared = []
            planned_names = None if plan is None else {
                item.storage_id: item.physical_name for item in plan.storages
            }
            for storage in manifest.storages:
                names = storage_names[storage.storage_id]
                keys = {_block_key(name) for name in names}
                source = tensors[names[0]]
                if planned_names is not None:
                    pname = planned_names[storage.storage_id]
                    physical[pname] = _storage_bytes(source)
                    physical_name[storage.storage_id] = pname
                elif len(keys) > 1:
                    shared.append((storage.storage_id, source))
                else:
                    key = next(iter(keys))
                    pname = f"{key}.__djinn_storage_{storage.storage_id}"
                    physical[pname] = _storage_bytes(source)
                    physical_name[storage.storage_id] = pname
            for storage_id, source in shared:
                pname = f"__djinn_shared_storage__.{storage_id}"
                physical[pname] = _storage_bytes(source)
                physical_name[storage_id] = pname
            self._physical_name = physical_name
            self.registration = self.ring.register_model(
                model_id=manifest.digest, state_dict=physical,
                layer_order=list(physical),
                explicit_blocks=None if plan is None else [
                    (name, list(names), streamable)
                    for name, names, streamable in plan.physical_blocks()
                ],
            )
            if set(self.registration.layer_names) != set(physical):
                raise ArtifactError("ring placement did not bind every artifact storage")
            block_for_physical = {
                name: block.block_idx for block in self.registration.blocks
                for name in block.param_names
            }
            self._storage_block = {
                storage_id: block_for_physical[name]
                for storage_id, name in physical_name.items()
            }
            self._resident_storage_views: dict[str, torch.Tensor] = {}
            for storage_id, block_idx in self._storage_block.items():
                if self.registration.blocks[block_idx].is_resident:
                    self._resident_storage_views[storage_id] = self._physical_storage_view(
                        storage_id, self.registration,
                    )
            self._resident_views_by_names: dict[
                tuple[str, ...], tuple[torch.Tensor, ...]
            ] = {}
            if plan is not None:
                for region in plan.regions:
                    if region.logical_names and all(
                        storage_id in self._resident_storage_views
                        for storage_id in region.storage_ids
                    ):
                        built = []
                        for name in region.logical_names:
                            spec = self._tensor_specs[name]
                            raw = self._resident_storage_views[spec.storage_id]
                            typed = raw.view(self._resolved_dtypes[name])
                            built.append(torch.as_strided(
                                typed, spec.shape, spec.stride,
                                int(typed.storage_offset()) + int(spec.storage_offset),
                            ))
                        self._resident_views_by_names[region.logical_names] = tuple(built)
            self.streamer = WeightStreamer(
                ring_buffer=self.ring, device=self.device,
            )
            self._execution_lock = threading.Lock()
            self._state_lock = threading.RLock()
            self._expected_ring_binding = None
            self._expected_host_bindings = {}
            # Construction is the receiver-owned materialization boundary:
            # attest every byte once, then protect it with storage bindings and
            # PyTorch mutation versions during ordinary execution.
            self._validate_integrity_locked(full_hash=True)
        except BaseException:
            self.ring.buffer = None
            if self._resource_lease is not None:
                resource_ledger.release(self._resource_lease)
                self._resource_lease = None
            raise


    def _physical_storage_view(self, storage_id: str, registration) -> torch.Tensor:
        name = self._physical_name[storage_id]
        allocation = registration.layer_allocations[name]
        block_idx = self._storage_block[storage_id]
        block = registration.blocks[block_idx]
        if block.is_resident:
            start, end = int(allocation.offset), int(allocation.end_offset())
        else:
            slot_id = registration.block_to_slot.get(block_idx)
            if slot_id is None:
                raise ArtifactError("streamed artifact storage is not ready")
            extent = block.param_offsets[name]
            base = int(registration.streaming_slots[slot_id].offset)
            start, end = base + int(extent[0]), base + int(extent[1])
        return self.ring.buffer[start:end]

    @staticmethod
    def _binding(tensor: torch.Tensor) -> tuple[str, int, int]:
        return (
            str(tensor.device), int(tensor.untyped_storage()._cdata),
            int(tensor._version),
        )

    def _accept_streamer_write_locked(self) -> None:
        """Advance the physical epoch after one authorized slot population."""

        current = self._binding(self.ring.buffer)
        expected = self._expected_ring_binding
        if (
            expected is None
            or current[:2] != expected[:2]
            or current[2] != expected[2] + 1
        ):
            raise ArtifactError("ring placement storage identity changed")
        self._expected_ring_binding = current

    def _validate_before_stream_write_locked(self, physical_idx: int) -> None:
        current = self._binding(self.ring.buffer)
        if self._expected_ring_binding is None or current != self._expected_ring_binding:
            raise ArtifactError("ring placement storage changed before streamer write")
        block = self.registration.blocks[physical_idx]
        if block.host_buffer is None:
            raise ArtifactError("streamed artifact block lost its staged source")
        expected_host = self._expected_host_bindings.get(id(block.host_buffer))
        if expected_host is None or self._binding(block.host_buffer) != expected_host:
            raise ArtifactError("streamed artifact staged source changed before transfer")

    def _validate_integrity_locked(self, *, full_hash: bool = False) -> None:
        """Validate the receiver-owned physical placement epoch."""

        if self._closed:
            raise ArtifactError("ring artifact placement is closed")
        ring_binding = self._binding(self.ring.buffer)
        if self._expected_ring_binding is not None and ring_binding != self._expected_ring_binding:
            raise ArtifactError("ring placement storage changed outside the streamer")
        host_bindings: dict[int, tuple[str, int, int]] = {}
        for block in self.registration.blocks:
            if block.host_buffer is not None:
                host_bindings[id(block.host_buffer)] = self._binding(block.host_buffer)
        if self._expected_host_bindings and host_bindings != self._expected_host_bindings:
            raise ArtifactError("ring placement staged source changed")

        if not full_hash:
            self._integrity_checks += 1
            return
        for storage in self.manifest.storages:
            name = self._physical_name[storage.storage_id]
            allocation = self.registration.layer_allocations.get(name)
            block = self.registration.blocks[self._storage_block[storage.storage_id]]
            if allocation is None:
                raise ArtifactError(f"ring placement lost storage {storage.storage_id!r}")
            if block.is_resident:
                raw = self.ring.buffer[
                    int(allocation.offset):int(allocation.end_offset())
                ]
            else:
                extent = block.param_offsets.get(name)
                if extent is None or block.host_buffer is None:
                    raise ArtifactError(f"ring placement lost streamed tensor {name!r}")
                raw = block.host_buffer[int(extent[0]):int(extent[1])]
            if _byte_sha256(raw) != storage.payload_sha256:
                raise ArtifactError(
                    f"ring placement payload integrity failed for {storage.storage_id!r}"
                )
        self._integrity_checks += 1
        self._expected_ring_binding = ring_binding
        self._expected_host_bindings = host_bindings

    def validate_integrity(self) -> None:
        """Public cold-path integrity check, serialized against execution."""

        with self._state_lock:
            if self._closed:
                raise ArtifactError("ring artifact placement is closed")
        with self._execution_lock:
            self._validate_integrity_locked()

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            if self._execution_lock.locked():
                raise ArtifactError("cannot close ring placement with an active execution")
            self.streamer.stop()
            # Execution close records per-block completion events. Placement
            # retirement is rare and may conservatively drain the device before
            # releasing the underlying allocation and its logical quota.
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            with self.ring.lock:
                self.ring.registrations.clear()
                self.ring.active_model_id = None
            self.registration = None
            self.ring.buffer = None
            if self._resource_lease is not None:
                self._resource_ledger.release(self._resource_lease)
                self._resource_lease = None
            self._closed = True

    def acquire(self) -> RingArtifactExecutionLease:
        with self._state_lock:
            if self._closed:
                raise ArtifactError("ring artifact placement is closed")
            return RingArtifactExecutionLease(self)

    def inventory(self) -> dict[str, int]:
        with self._state_lock:
            if self._closed:
                return {
                    "capacity_bytes": 0, "resident_bytes": 0,
                    "streamed_bytes": 0, "blocks": 0, "streaming_slots": 0,
                    "logical_tensors": len(self._tensor_specs),
                    "physical_storages": 0, "shared_storages": 0,
                    "integrity_checks": self._integrity_checks,
                }
            return {
                "capacity_bytes": int(self.ring.capacity_bytes),
                "resident_bytes": int(self.registration.resident_bytes),
                "streamed_bytes": int(self.registration.streamed_bytes),
                "blocks": len(self.registration.blocks),
                "streaming_slots": len(self.registration.streaming_slots),
                "logical_tensors": len(self._tensor_specs),
                "physical_storages": len(self._physical_name),
                "shared_storages": sum(
                    1 for name in self._physical_name.values()
                    if name.startswith("__djinn_shared_storage__.")
                ),
                "integrity_checks": self._integrity_checks,
            }


__all__ = [
    "PipelineTextBorrowToken", "RingArtifactExecutionLease",
    "RingArtifactPlacement", "TextBorrowToken",
]
