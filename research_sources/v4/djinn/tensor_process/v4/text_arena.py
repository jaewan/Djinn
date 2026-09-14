"""Worker-owned immutable Text shared by admitted V4 program arenas."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import threading
from types import MappingProxyType
from typing import Any, Mapping

import torch

from ..resources import DeviceResourceLedger, ResourceLease
from .contract import ExecutionSlot, TerminalCompletion, V4ContractError, _canonical


class TextArenaError(V4ContractError):
    pass


def _storage_bytes(tensor: torch.Tensor) -> torch.Tensor:
    storage = tensor.untyped_storage()
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        storage, 0, (int(storage.nbytes()),), (1,),
    )


def _sha256_storage(tensor: torch.Tensor) -> str:
    owned = _storage_bytes(tensor).detach().to("cpu").contiguous()
    return hashlib.sha256(owned.numpy().tobytes()).hexdigest()


@dataclass(frozen=True)
class SharedTextIdentity:
    content_digest: str
    topology_digest: str
    device: str
    nbytes: int
    tensor_names: tuple[str, ...]

    @property
    def digest(self) -> str:
        return hashlib.sha256(_canonical({
            "schema": "djinn-v4-shared-text-identity-v1",
            **asdict(self),
        })).hexdigest()


class SharedTextLease:
    """Long-lived program lease; it never exposes release authority."""

    def __init__(self, arena: "SharedTextArena", names: tuple[str, ...]) -> None:
        self._arena = arena
        self._names = names
        self._generation = arena.generation
        self._closed = False
        self._bound_views = MappingProxyType(
            {name: arena._views[name] for name in names}
        )

    def cached_views(self) -> Mapping[str, torch.Tensor]:
        if self._closed:
            raise TextArenaError("shared Text lease is closed")
        return self._bound_views

    @property
    def identity(self) -> SharedTextIdentity:
        return self._arena.identity

    def bind(self, slot: ExecutionSlot) -> Mapping[str, torch.Tensor]:
        if self._closed:
            raise TextArenaError("shared Text lease is closed")
        return self._arena._bind(self, self._names, slot)

    def close(self) -> None:
        if self._closed:
            return
        self._arena._release(self)
        self._closed = True


class SharedTextArena:
    """One content-addressed physical Text image with shared program leases.

    Construction is administrative: content attestation may synchronize while
    hashing source tensors. Normal execution performs only an event wait and
    never hashes, clones, or exposes mutable ownership of Text.
    """

    def __init__(
        self, *, tensors: Mapping[str, torch.Tensor], device: torch.device | str,
        ledger: DeviceResourceLedger, owner: str,
    ) -> None:
        if not isinstance(ledger, DeviceResourceLedger):
            raise TextArenaError("shared Text requires the worker device ledger")
        if type(owner) is not str or not owner:
            raise TextArenaError("shared Text owner is required")
        if not isinstance(tensors, Mapping) or not tensors or any(
            type(name) is not str or not name or not isinstance(value, torch.Tensor)
            for name, value in tensors.items()
        ):
            raise TextArenaError("shared Text requires named tensors")
        target = torch.device(device)
        if target.type == "cuda":
            if not torch.cuda.is_available():
                raise TextArenaError("shared CUDA Text requires CUDA")
            target = torch.device(
                "cuda", torch.cuda.current_device() if target.index is None else target.index,
            )
        elif target.type != "cpu":
            raise TextArenaError("shared Text supports CPU and CUDA only")

        offered = dict(tensors)
        names = tuple(sorted(offered))
        storage_ordinals: dict[int, int] = {}
        source_by_ordinal: dict[int, torch.Tensor] = {}
        views = []
        for name in names:
            value = offered[name]
            if value.layout is not torch.strided or value.is_sparse:
                raise TextArenaError("shared Text supports strided dense tensors only")
            storage_key = int(value.untyped_storage()._cdata)
            ordinal = storage_ordinals.setdefault(storage_key, len(storage_ordinals))
            source_by_ordinal.setdefault(ordinal, value)
            views.append({
                "name": name, "storage": ordinal, "dtype": str(value.dtype),
                "shape": tuple(value.shape), "stride": tuple(value.stride()),
                "storage_offset": int(value.storage_offset()),
                "requires_grad": bool(value.requires_grad),
            })
        storages = []
        for ordinal in range(len(source_by_ordinal)):
            source = source_by_ordinal[ordinal]
            storages.append({
                "storage": ordinal, "nbytes": int(source.untyped_storage().nbytes()),
                "sha256": _sha256_storage(source),
            })
        nbytes = sum(item["nbytes"] for item in storages)
        topology_payload = {
            "schema": "djinn-v4-shared-text-topology-v1",
            "device": str(target),
            "storages": [
                {"storage": item["storage"], "nbytes": item["nbytes"]}
                for item in storages
            ],
            "views": views,
        }
        content_payload = {
            "schema": "djinn-v4-shared-text-content-v1",
            "topology": topology_payload, "storages": storages,
        }
        self.identity = SharedTextIdentity(
            hashlib.sha256(_canonical(content_payload)).hexdigest(),
            hashlib.sha256(_canonical(topology_payload)).hexdigest(),
            str(target), nbytes, names,
        )
        self.device = target
        self.ledger = ledger
        self._lock = threading.RLock()
        self._leases: set[SharedTextLease] = set()
        self._closed = False
        self._quarantined = False
        self._generation = 0
        self._ready_streams: set[tuple[int, int]] = set()
        self._lease: ResourceLease | None = ledger.reserve(
            category="TEXT", owner=f"{owner}:{self.identity.digest}", nbytes=nbytes,
        )
        self._backings: dict[int, torch.Tensor] = {}
        try:
            with torch.no_grad():
                for item in storages:
                    ordinal = item["storage"]
                    source = _storage_bytes(source_by_ordinal[ordinal])
                    backing = torch.empty(
                        item["nbytes"], dtype=torch.uint8, device=target,
                    )
                    backing.copy_(source, non_blocking=target.type == "cuda")
                    self._backings[ordinal] = backing
            materialized = {}
            for descriptor in views:
                dtype = getattr(torch, descriptor["dtype"].removeprefix("torch."))
                backing = self._backings[descriptor["storage"]]
                view = torch.empty(0, dtype=dtype, device=target).set_(
                    backing.untyped_storage(), descriptor["storage_offset"],
                    descriptor["shape"], descriptor["stride"],
                )
                view.requires_grad_(descriptor["requires_grad"])
                materialized[descriptor["name"]] = view
            self._views = MappingProxyType(materialized)
            self._bindings = tuple(
                (int(backing.untyped_storage()._cdata), int(backing._version))
                for _, backing in sorted(self._backings.items())
            )
            self._view_bindings = tuple(
                (
                    name, int(value.untyped_storage()._cdata),
                    int(value._version), tuple(value.shape), tuple(value.stride()),
                    int(value.storage_offset()),
                )
                for name, value in sorted(self._views.items())
            )
            self._readiness = (
                TerminalCompletion.record_cuda(stream=torch.cuda.current_stream(target))
                if target.type == "cuda" else TerminalCompletion.completed()
            )
        except BaseException:
            self._backings = {}
            if self._lease is not None:
                ledger.release(self._lease)
                self._lease = None
            raise

    def acquire(self, names: tuple[str, ...]) -> SharedTextLease:
        selected = tuple(names)
        if len(selected) != len(set(selected)) or any(name not in self._views for name in selected):
            raise TextArenaError("shared Text lease names are invalid")
        with self._lock:
            self._validate_locked()
            lease = SharedTextLease(self, selected)
            self._leases.add(lease)
            return lease

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def _validate_state_locked(self) -> None:
        if self._closed:
            raise TextArenaError("shared Text arena is closed")
        if self._quarantined:
            raise TextArenaError("shared Text arena is quarantined")

    def _validate_locked(self) -> None:
        """Administrative full integrity scan; never used in the hot path."""
        self._validate_state_locked()
        observed = tuple(
            (int(backing.untyped_storage()._cdata), int(backing._version))
            for _, backing in sorted(self._backings.items())
        )
        observed_views = tuple(
            (
                name, int(value.untyped_storage()._cdata),
                int(value._version), tuple(value.shape), tuple(value.stride()),
                int(value.storage_offset()),
            )
            for name, value in sorted(self._views.items())
        )
        if observed != self._bindings or observed_views != self._view_bindings:
            self._quarantined = True
            self._generation += 1
            raise TextArenaError("shared Text storage identity or version changed")

    def validate_integrity(self) -> None:
        with self._lock:
            self._validate_locked()

    def _bind(
        self, lease: SharedTextLease, names: tuple[str, ...], slot: ExecutionSlot,
    ) -> Mapping[str, torch.Tensor]:
        with self._lock:
            self._validate_state_locked()
            if lease._arena is not self:
                raise TextArenaError("foreign Text arena")
            if lease not in self._leases or lease._generation != self._generation:
                raise TextArenaError("shared Text lease generation is stale")
            if names != lease._names:
                raise TextArenaError("shared Text lease names are invalid")
            readiness = self._readiness
            selected = lease._bound_views
            if slot.stream is None:
                if self.device.type == "cuda":
                    raise TextArenaError("shared CUDA Text requires a CUDA execution lane")
            elif self.device.type == "cuda":
                key = (int(self.device.index or 0), int(slot.stream.cuda_stream))
                if key not in self._ready_streams:
                    # Enqueue before publishing the cached frontier. This is a
                    # nonblocking host operation and closes the first-use race
                    # between programs sharing one physical stream.
                    readiness.wait_on_stream(slot.stream)
                    self._ready_streams.add(key)
        return selected

    def _release(self, lease: SharedTextLease) -> None:
        with self._lock:
            if lease not in self._leases:
                raise TextArenaError("shared Text lease authority changed")
            self._leases.remove(lease)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._leases:
                raise TextArenaError("shared Text arena has active program leases")
            if not self._readiness.done:
                self._readiness.wait_safety()
            self._views = MappingProxyType({})
            self._backings = {}
            self._ready_streams = set()
            lease, self._lease = self._lease, None
            self._closed = True
        if lease is not None:
            lease.ledger.release(lease)

    def inventory(self) -> Mapping[str, Any]:
        with self._lock:
            return MappingProxyType({
                "schema": "djinn-v4-shared-text-arena-v1",
                "identity": self.identity.digest, "nbytes": self.identity.nbytes,
                "program_leases": len(self._leases), "closed": self._closed,
                "quarantined": self._quarantined, "device": str(self.device),
                "generation": self._generation,
                "ready_streams": len(self._ready_streams),
                "physical_allocations": len(self._backings),
            })


__all__ = [
    "SharedTextArena", "SharedTextIdentity", "SharedTextLease", "TextArenaError",
]
