"""Receiver-owned resident immutable Text without model hooks or name parsing."""

from __future__ import annotations

import hashlib
import threading
from types import MappingProxyType
from typing import Mapping, Sequence

import torch

from djinn.core.dtype_registry import resolve_torch_dtype
from djinn.tensor_process.artifact import ArtifactError, ArtifactManifest
from djinn.tensor_process.placement_plan import ArtifactPlacementPlan
from djinn.tensor_process.resources import DeviceResourceLedger
from djinn.tensor_process.text_placement import (
    TextPlacementCapability, TextPlacementIdentity,
)
from djinn.tensor_process.storage_identity import backing_storage_keys
from djinn.tensor_process.state_engine import CompletionFence


def _align(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _storage_bytes(tensor: torch.Tensor) -> torch.Tensor:
    storage = tensor.untyped_storage()
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        storage, 0, (int(storage.nbytes()),), (1,),
    )


def _sha256(tensor: torch.Tensor) -> str:
    concrete = tensor.detach().to("cpu").contiguous()
    return hashlib.sha256(memoryview(concrete.numpy()).tobytes()).hexdigest()


class TextArenaBorrowToken:
    def __init__(
        self, lease: "TextArenaExecutionLease",
        region_views: tuple[tuple[torch.Tensor, ...], ...],
        views_by_name: Mapping[str, torch.Tensor],
    ) -> None:
        self._lease = lease
        self._region_views = region_views
        self._views_by_name = MappingProxyType(dict(views_by_name))
        self._active = True

    def views_for(self, ordinal: int) -> tuple[torch.Tensor, ...]:
        if not self._active:
            raise ArtifactError("TextArena borrow is no longer active")
        if type(ordinal) is not int or not 0 <= ordinal < len(self._region_views):
            raise ArtifactError("TextArena region index is out of range")
        return self._region_views[ordinal]

    def validate_outputs(self, outputs: Sequence[torch.Tensor]) -> None:
        if not self._active:
            raise ArtifactError("TextArena borrow is no longer active")
        self._lease._validate_outputs(outputs)

    def named_views(self, names: Sequence[str]) -> Mapping[str, torch.Tensor]:
        if not self._active:
            raise ArtifactError("TextArena borrow is no longer active")
        normalized = tuple(names)
        if (
            any(type(name) is not str for name in normalized)
            or len(normalized) != len(set(normalized))
        ):
            raise ArtifactError("TextArena named borrow is invalid")
        try:
            selected = {
                name: self._views_by_name[name] for name in normalized
            }
        except KeyError as exc:
            raise ArtifactError(
                f"TextArena lacks named Text {exc.args[0]!r}"
            ) from exc
        return MappingProxyType(selected)

    def complete(self) -> None:
        if not self._active:
            raise ArtifactError("TextArena borrow was already completed")
        self._lease._complete_borrow(self)
        self._active = False
        self._region_views = ()
        self._views_by_name = MappingProxyType({})

    def close(self) -> None:
        if not self._active:
            return
        self._lease._complete_borrow(self)
        self._active = False
        self._region_views = ()
        self._views_by_name = MappingProxyType({})


class TextArenaExecutionLease:
    def __init__(self, placement: "TextArenaPlacement") -> None:
        self._placement = placement
        self._closed = False
        self._token: TextArenaBorrowToken | None = None
        placement._acquire_execution()

    @property
    def manifest_digest(self) -> str:
        return self._placement.manifest.digest

    @property
    def pipeline_digest(self) -> str:
        return self._placement.plan.pipeline_digest

    def borrow_pipeline_text(self) -> TextArenaBorrowToken:
        if self._closed:
            raise ArtifactError("TextArena execution lease is closed")
        if self._token is not None:
            raise ArtifactError("TextArena lease already has a borrow")
        token = TextArenaBorrowToken(
            self, self._placement._region_views,
            self._placement._views_by_name,
        )
        self._token = token
        return token

    def _validate_outputs(self, outputs: Sequence[torch.Tensor]) -> None:
        arena_storage = backing_storage_keys(self._placement._buffer)
        if arena_storage & backing_storage_keys(outputs):
            raise ArtifactError("transaction output aliases TextArena storage")

    def _complete_borrow(self, token: TextArenaBorrowToken) -> None:
        if self._token is not token:
            raise ArtifactError("TextArena borrow authority changed")
        self._token = None

    def validate_integrity(self) -> None:
        if self._closed:
            raise ArtifactError("TextArena execution lease is closed")
        self._placement._validate_integrity_locked()

    def close(self, *, completion_fence: CompletionFence | None = None) -> None:
        if self._closed:
            return
        if self._token is not None:
            self._token._active = False
            self._token._region_views = ()
            self._token._views_by_name = MappingProxyType({})
            self._token = None
        self._placement._release_execution(completion_fence=completion_fence)
        self._closed = True

    def __enter__(self) -> "TextArenaExecutionLease":
        if self._closed:
            raise ArtifactError("TextArena execution lease is closed")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        del exc_type, exc, traceback
        self.close()


class TextArenaPlacement:
    """Complete resident placement derived only from manifest and plan."""

    def __init__(
        self, *, manifest: ArtifactManifest, tensors: Mapping[str, torch.Tensor],
        plan: ArtifactPlacementPlan, device: torch.device | str,
        resource_ledger=None, alignment: int = 256,
    ) -> None:
        if type(alignment) is not int or alignment <= 0:
            raise ValueError("TextArena alignment must be positive")
        offered = ArtifactManifest.build(tensors, metadata=manifest.metadata)
        if offered.digest != manifest.digest:
            raise ArtifactError("TextArena tensors do not match the manifest")
        if plan.manifest_digest != manifest.digest:
            raise ArtifactError("TextArena plan belongs to different Text")
        self.manifest = manifest
        self.plan = plan
        self.device = torch.device(device)
        self._state_lock = threading.RLock()
        self._active_executions = 0
        # The newest event on a stream subsumes all earlier reads on that
        # stream.  Retaining a frontier keeps retirement safe without growing
        # one Python/Event object per transaction.
        self._completion_events: dict[tuple[int, int], torch.cuda.Event] = {}
        self._closed = False
        self._quarantined = False
        self._quarantine_reason: str | None = None
        self._generation = 0
        self._integrity_epoch = 0
        self._resource_lease = None
        offsets = {}
        cursor = 0
        for storage in manifest.storages:
            cursor = _align(cursor, alignment)
            offsets[storage.storage_id] = (cursor, cursor + storage.nbytes)
            cursor += storage.nbytes
        capacity = _align(cursor, alignment)
        if resource_ledger is not None:
            self._resource_lease = resource_ledger.reserve(
                category="text", owner=manifest.digest, nbytes=capacity,
            )
        try:
            source_device_bytes = 0
            source_seen: set[tuple[str, int]] = set()
            for tensor in tensors.values():
                key = (str(tensor.device), int(tensor.untyped_storage()._cdata))
                if tensor.device == self.device and key not in source_seen:
                    source_seen.add(key)
                    source_device_bytes += int(tensor.untyped_storage().nbytes())
            self._buffer = torch.empty(capacity, dtype=torch.uint8, device=self.device)
            names_by_storage: dict[str, list[str]] = {
                storage.storage_id: [] for storage in manifest.storages
            }
            specs = {spec.name: spec for spec in manifest.tensors}
            for spec in manifest.tensors:
                names_by_storage[spec.storage_id].append(spec.name)
            for storage in manifest.storages:
                source = tensors[names_by_storage[storage.storage_id][0]]
                start, end = offsets[storage.storage_id]
                self._buffer[start:end].copy_(_storage_bytes(source), non_blocking=False)
                if _sha256(self._buffer[start:end]) != storage.payload_sha256:
                    raise ArtifactError("TextArena construction attestation failed")
            views = {}
            for name, spec in specs.items():
                start, end = offsets[spec.storage_id]
                raw = self._buffer[start:end]
                dtype = resolve_torch_dtype(spec.dtype)
                if dtype is None:
                    raise ArtifactError(f"TextArena unsupported dtype {spec.dtype!r}")
                typed = raw.view(dtype)
                views[name] = torch.as_strided(
                    typed, spec.shape, spec.stride,
                    int(typed.storage_offset()) + int(spec.storage_offset),
                )
            self._region_views = tuple(
                tuple(views[name] for name in region.logical_names)
                for region in plan.regions
            )
            self._views_by_name = MappingProxyType(dict(views))
            self._binding = self._current_binding()
            self._offsets = offsets
            self._capacity = capacity
            self._construction_source_device_bytes = source_device_bytes
        except BaseException:
            if self._resource_lease is not None:
                resource_ledger.release(self._resource_lease)
                self._resource_lease = None
            raise

    def _current_binding(self) -> tuple[str, int, int]:
        return (
            str(self._buffer.device), int(self._buffer.untyped_storage()._cdata),
            int(self._buffer._version),
        )

    @property
    def identity(self) -> TextPlacementIdentity:
        return TextPlacementIdentity(
            manifest_digest=self.manifest.digest,
            plan_digest=self.plan.digest,
            generation=self._generation,
            integrity_epoch=self._integrity_epoch,
            device=str(self.device),
            capabilities=frozenset({
                TextPlacementCapability.FULL_RESIDENT,
                TextPlacementCapability.STABLE_STORAGE,
            }),
        )

    def _quarantine_locked(self, reason: str) -> None:
        if not self._quarantined:
            self._quarantined = True
            self._quarantine_reason = reason
            self._integrity_epoch += 1
            self._generation += 1

    def _validate_integrity_locked(self) -> None:
        if self._closed:
            raise ArtifactError("TextArena placement is closed")
        if self._quarantined:
            raise ArtifactError(
                f"TextArena placement is quarantined: {self._quarantine_reason}"
            )
        if self._current_binding() != self._binding:
            reason = "storage identity or version changed"
            self._quarantine_locked(reason)
            raise ArtifactError(f"TextArena placement is quarantined: {reason}")

    def _acquire_execution(self) -> None:
        with self._state_lock:
            self._validate_integrity_locked()
            self._active_executions += 1

    def _release_execution(
        self, *, completion_fence: CompletionFence | None = None,
    ) -> None:
        with self._state_lock:
            if self._active_executions <= 0:
                raise ArtifactError("TextArena execution accounting underflow")
            if completion_fence is not None:
                if (
                    not isinstance(completion_fence, CompletionFence)
                    or not completion_fence.complete
                ):
                    raise ArtifactError(
                        "TextArena exact completion fence is incomplete"
                    )
            elif self.device.type == "cuda":
                # Retain the dependency rather than synchronizing the hot path.
                # Immutable readers may overlap; physical retirement drains all
                # events before releasing the arena storage.
                stream = torch.cuda.current_stream(self.device)
                event = torch.cuda.Event(blocking=False, enable_timing=False)
                event.record(stream)
                key = (int(self.device.index or 0), int(stream.cuda_stream))
                self._completion_events[key] = event
            self._active_executions -= 1

    def acquire(self) -> TextArenaExecutionLease:
        if self._closed:
            raise ArtifactError("TextArena placement is closed")
        return TextArenaExecutionLease(self)

    def validate_resource_authority(
        self, ledger: DeviceResourceLedger,
    ) -> None:
        """Prove that this arena has one live charge in ``ledger``.

        The arena's aligned allocation, rather than only its semantic payload,
        is the capacity that must be owned.  Callers receive no lease token and
        therefore cannot transfer or release Text behind the placement.
        """

        if not isinstance(ledger, DeviceResourceLedger):
            raise ArtifactError("TextArena resource authority is invalid")
        with self._state_lock:
            if self._closed:
                raise ArtifactError("TextArena placement is closed")
            lease = self._resource_lease
            if (
                lease is None or lease.ledger is not ledger
                or lease.category != "text" or lease.nbytes != self._capacity
            ):
                raise ArtifactError(
                    "TextArena is not charged to the required device ledger"
                )
            try:
                ledger.validate_active(lease)
            except BaseException as exc:
                raise ArtifactError("TextArena resource lease is not active") from exc

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            if self._active_executions:
                raise ArtifactError("TextArena has an active execution lease")
            for event in self._completion_events.values():
                event.synchronize()
            self._completion_events = {}
            self._buffer = torch.empty(0, dtype=torch.uint8, device=self.device)
            self._region_views = ()
            self._views_by_name = MappingProxyType({})
            self._closed = True
            if self._resource_lease is not None:
                self._resource_lease.ledger.release(self._resource_lease)
                self._resource_lease = None

    def inventory(self) -> dict[str, object]:
        return {
            "schema": "djinn.text-arena/v1",
            "manifest_digest": self.manifest.digest,
            "plan_digest": self.plan.digest,
            "resident_bytes": sum(storage.nbytes for storage in self.manifest.storages),
            "arena_bytes": self._capacity,
            "alignment_bytes": self._capacity - sum(
                storage.nbytes for storage in self.manifest.storages
            ),
            "construction_peak_device_bytes": (
                self._capacity + self._construction_source_device_bytes
            ),
            "regions": len(self.plan.regions),
            "active_executions": self._active_executions,
            "retained_completion_events": len(self._completion_events),
            "placement_generation": self._generation,
            "integrity_epoch": self._integrity_epoch,
            "quarantined": self._quarantined,
            "quarantine_reason": self._quarantine_reason,
            "capabilities": sorted(value.value for value in self.identity.capabilities),
            "device": str(self.device),
            "completion_streams": tuple(sorted(self._completion_events)),
            "owns_source_tensors": False,
            "closed": self._closed,
        }


__all__ = [
    "ResidentTextArenaPlacement", "TextArenaBorrowToken",
    "TextArenaExecutionLease", "TextArenaPlacement",
]


# Descriptive name for new code; the old public spelling remains compatible.
ResidentTextArenaPlacement = TextArenaPlacement
