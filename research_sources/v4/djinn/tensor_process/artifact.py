"""Content-bound immutable Text and transaction-scoped execution leases.

This module owns logical artifact identity and borrowing, not process lifetime or
physical placement policy.  CUDA pointers and Python object ids are retained
only as worker-local tamper evidence and never enter a manifest digest.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import secrets
import threading
from types import MappingProxyType
from typing import Any, Mapping, Optional

import torch


class ArtifactError(RuntimeError):
    """An immutable artifact identity or execution lease was violated."""


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    return value


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        _plain(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _storage_bytes(tensor: torch.Tensor) -> bytes:
    storage = tensor.untyped_storage()
    nbytes = int(storage.nbytes())
    if nbytes == 0:
        return b""
    view = torch.empty(0, dtype=torch.uint8, device=tensor.device)
    view = view.set_(storage, 0, (nbytes,), (1,))
    cpu = view.detach().to("cpu").contiguous()
    return memoryview(cpu.numpy()).tobytes()


def _local_storage_key(tensor: torch.Tensor) -> tuple[str, int]:
    return str(tensor.device), int(tensor.untyped_storage()._cdata)


@dataclass(frozen=True)
class ArtifactStorage:
    storage_id: str
    nbytes: int
    payload_sha256: str


@dataclass(frozen=True)
class ArtifactTensor:
    name: str
    storage_id: str
    dtype: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    storage_offset: int
    requires_grad: bool


@dataclass(frozen=True)
class ArtifactManifest:
    schema: str
    storages: tuple[ArtifactStorage, ...]
    tensors: tuple[ArtifactTensor, ...]
    metadata: Mapping[str, Any]
    digest: str

    @classmethod
    def build(
        cls, tensors: Mapping[str, torch.Tensor], *,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> "ArtifactManifest":
        if not isinstance(tensors, Mapping) or not tensors:
            raise ArtifactError("artifact requires a non-empty tensor mapping")
        names = sorted(tensors)
        if any(type(name) is not str or not name for name in names):
            raise ArtifactError("artifact tensor names must be non-empty strings")
        if any(not torch.is_tensor(tensors[name]) for name in names):
            raise ArtifactError("artifact mapping contains a non-tensor")

        storage_ids: dict[tuple[str, int], str] = {}
        storages: list[ArtifactStorage] = []
        views: list[ArtifactTensor] = []
        for name in names:
            tensor = tensors[name]
            key = _local_storage_key(tensor)
            storage_id = storage_ids.get(key)
            if storage_id is None:
                storage_id = f"s{len(storage_ids)}"
                storage_ids[key] = storage_id
                raw = _storage_bytes(tensor)
                storages.append(ArtifactStorage(
                    storage_id=storage_id,
                    nbytes=len(raw),
                    payload_sha256=hashlib.sha256(raw).hexdigest(),
                ))
            views.append(ArtifactTensor(
                name=name,
                storage_id=storage_id,
                dtype=str(tensor.dtype),
                shape=tuple(int(v) for v in tensor.shape),
                stride=tuple(int(v) for v in tensor.stride()),
                storage_offset=int(tensor.storage_offset()),
                requires_grad=bool(tensor.requires_grad),
            ))
        meta = dict(metadata or {})
        body = {
            "schema": "djinn.artifact-manifest/v1",
            "storages": [storage.__dict__ for storage in storages],
            "tensors": [view.__dict__ for view in views],
            "metadata": meta,
        }
        digest = hashlib.sha256(_canonical_bytes(body)).hexdigest()
        return cls(
            schema=body["schema"], storages=tuple(storages),
            tensors=tuple(views), metadata=_freeze(meta), digest=digest,
        )


@dataclass
class _ArtifactRecord:
    administrative_name: str
    manifest: ArtifactManifest
    tensors: dict[str, torch.Tensor]
    payload: Any
    placement: Any
    bindings: dict[str, tuple[tuple[str, int], int]]
    generation: int = 0
    active_leases: int = 0
    references: dict[str, tuple[str, str]] | None = None
    retiring: bool = False
    retired: bool = False

    def __post_init__(self) -> None:
        if self.references is None:
            self.references = {}


class ArtifactReference:
    """Long-lived image/process/workspace pin on canonical physical Text."""

    def __init__(
        self, store: "ArtifactStore", record: _ArtifactRecord, token: str,
        kind: str, owner: str,
    ) -> None:
        self._store = store
        self._record = record
        self._token = token
        self.kind = kind
        self.owner = owner
        self.manifest_digest = record.manifest.digest
        self.generation = record.generation
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        if self._closed:
            return
        self._store._release_reference(self._record, self._token)
        self._closed = True

    def __enter__(self) -> "ArtifactReference":
        if self._closed:
            raise ArtifactError("artifact reference is closed")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        del exc_type, exc, traceback
        self.close()


class ArtifactLease:
    """One idempotently closeable borrow of immutable worker Text."""

    def __init__(
        self, store: "ArtifactStore", record: _ArtifactRecord,
        placement_lease: Any = None,
    ) -> None:
        self._store = store
        self._record = record
        self.manifest = record.manifest
        self.payload = record.payload
        self.placement = placement_lease
        self.tensors = dict(record.tensors)
        self.generation = int(record.generation)
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        if self._closed:
            return
        if self.placement is not None:
            # Do not release logical lease accounting if the placement cannot
            # prove its CUDA reads have drained.
            self.placement.close()
        self._store._release(self._record)
        self._closed = True

    def validate_integrity(self) -> None:
        """Validate physical Text before authority publication."""

        if self._closed:
            raise ArtifactError("artifact lease is closed")
        if self.placement is not None:
            validate = getattr(self.placement, "validate_integrity", None)
            if not callable(validate):
                raise ArtifactError("artifact placement lease lacks integrity validation")
            validate()

    def __enter__(self) -> "ArtifactLease":
        if self._closed:
            raise ArtifactError("artifact lease is closed")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        del exc_type, exc, traceback
        self.close()


class ArtifactStore:
    """Worker-local immutable Text registry.

    Registration performs a complete content hash. Unplaced acquisition
    revalidates source storage bindings and mutation counters, catching
    ``Parameter.data`` rebinding even when PyTorch leaves ``_version``
    unchanged. A placed artifact retains no source-tensor duplicate; its
    receiver-owned placement supplies construction attestation and execution
    epoch checks. The trusted administrative boundary remains responsible for
    excluding unversioned raw memory writes.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._by_digest: dict[str, _ArtifactRecord] = {}
        self._by_name: dict[str, str] = {}
        self._acquisitions = 0

    def register(
        self, *, administrative_name: str, tensors: Mapping[str, torch.Tensor],
        payload: Any = None, placement: Any = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> ArtifactManifest:
        if type(administrative_name) is not str or not administrative_name:
            raise ArtifactError("artifact administrative name is required")
        manifest = ArtifactManifest.build(tensors, metadata=metadata)
        placement_manifest = getattr(placement, "manifest", None)
        if placement is not None and getattr(placement_manifest, "digest", None) != manifest.digest:
            raise ArtifactError("artifact placement does not match the registered manifest")
        with self._lock:
            prior_digest = self._by_name.get(administrative_name)
            if prior_digest is not None and prior_digest != manifest.digest:
                raise ArtifactError(
                    "artifact administrative name is already bound to different content"
                )
            prior = self._by_digest.get(manifest.digest)
            if prior is not None:
                if placement is not None and prior.placement is not placement:
                    raise ArtifactError(
                        "artifact content is already bound to a different placement"
                    )
                self._by_name[administrative_name] = manifest.digest
                return prior.manifest
            # A physical placement has independently materialized and attested
            # the manifest. Do not retain the offered source tensors as a
            # hidden second GPU copy. Unplaced artifacts keep their bindings.
            copied = {} if placement is not None else dict(tensors)
            bindings = {
                name: (_local_storage_key(tensor), int(tensor._version))
                for name, tensor in copied.items()
            }
            self._by_digest[manifest.digest] = _ArtifactRecord(
                administrative_name=administrative_name,
                manifest=manifest,
                tensors=copied,
                payload=payload,
                placement=placement,
                bindings=bindings,
            )
            self._by_name[administrative_name] = manifest.digest
        return manifest

    def acquire(self, digest: str) -> ArtifactLease:
        placement = None
        with self._lock:
            record = self._by_digest.get(digest)
            if record is None or record.retired or record.retiring:
                raise ArtifactError("artifact is unknown or retired")
            self._validate_bindings(record)
            # Pin the logical record before a potentially blocking placement
            # acquisition, but never hold the registry lock across CUDA work or
            # another subsystem's lock.
            record.active_leases += 1
            placement = record.placement
        try:
            placement_lease = placement.acquire() if placement is not None else None
        except BaseException:
            self._release(record)
            raise
        with self._lock:
            self._acquisitions += 1
        return ArtifactLease(self, record, placement_lease)

    def retain_reference(
        self, digest: str, *, kind: str, owner: str,
    ) -> ArtifactReference:
        """Pin a placement while an image, process, or workspace names it."""

        if kind not in {"image", "process", "workspace"}:
            raise ArtifactError("artifact reference kind is invalid")
        if type(owner) is not str or not owner:
            raise ArtifactError("artifact reference owner is required")
        with self._lock:
            record = self._by_digest.get(digest)
            if record is None or record.retired or record.retiring:
                raise ArtifactError("artifact is unknown or retired")
            assert record.references is not None
            token = secrets.token_hex(16)
            record.references[token] = (kind, owner)
            return ArtifactReference(self, record, token, kind, owner)

    def _release_reference(self, record: _ArtifactRecord, token: str) -> None:
        with self._lock:
            assert record.references is not None
            if token not in record.references:
                raise ArtifactError("artifact reference accounting underflow")
            del record.references[token]

    def _validate_bindings(self, record: _ArtifactRecord) -> None:
        for name, expected in record.bindings.items():
            tensor = record.tensors[name]
            current = (_local_storage_key(tensor), int(tensor._version))
            if current != expected:
                raise ArtifactError(
                    f"immutable artifact tensor {name!r} changed or rebound"
                )

    def _release(self, record: _ArtifactRecord) -> None:
        with self._lock:
            if record.active_leases <= 0:
                raise ArtifactError("artifact lease accounting underflow")
            record.active_leases -= 1

    def retire(self, digest: str) -> None:
        placement = None
        with self._lock:
            record = self._by_digest.get(digest)
            if record is None:
                raise ArtifactError("artifact is unknown")
            if record.retired or record.retiring:
                raise ArtifactError("artifact is unknown or retired")
            if record.active_leases:
                raise ArtifactError("artifact has active execution leases")
            assert record.references is not None
            if record.references:
                raise ArtifactError("artifact has active image/process/workspace references")
            # Fence new acquisitions while physical Text and its quota are
            # retired. If close fails, restore the live logical record.
            record.retiring = True
            placement = record.placement
        try:
            if placement is not None:
                close = getattr(placement, "close", None)
                if not callable(close):
                    raise ArtifactError("artifact placement cannot be retired")
                close()
        except BaseException:
            with self._lock:
                record.retiring = False
            raise
        with self._lock:
            if record.active_leases:  # pragma: no cover - acquisitions are fenced
                record.retiring = False
                raise ArtifactError("artifact acquired during retirement")
            record.retiring = False
            record.retired = True
            record.generation += 1

    def inventory(self) -> dict[str, Any]:
        with self._lock:
            records = list(self._by_digest.values())
            return {
                "artifacts": len(records),
                "active_leases": sum(record.active_leases for record in records),
                "active_references": sum(
                    len(record.references or {}) for record in records
                ),
                "reference_kinds": {
                    kind: sum(
                        1 for record in records
                        for live_kind, _ in (record.references or {}).values()
                        if live_kind == kind
                    )
                    for kind in ("image", "process", "workspace")
                },
                "retired": sum(record.retired for record in records),
                "retiring": sum(record.retiring for record in records),
                "acquisitions": self._acquisitions,
            }


class ExplicitWeightProgram:
    """Execute a module using lifted immutable state without rebinding it."""

    def __init__(self, module: torch.nn.Module) -> None:
        self.module = module

    def __call__(
        self, weights: Mapping[str, torch.Tensor], *args: Any, **kwargs: Any,
    ) -> Any:
        before = {
            name: (_local_storage_key(tensor), int(tensor._version))
            for name, tensor in self.module.state_dict(keep_vars=True).items()
        }
        with torch.inference_mode():
            result = torch.func.functional_call(
                self.module, dict(weights), args, kwargs,
                tie_weights=True, strict=True,
            )
        after = {
            name: (_local_storage_key(tensor), int(tensor._version))
            for name, tensor in self.module.state_dict(keep_vars=True).items()
        }
        if after != before:
            raise ArtifactError("explicit-weight execution rebound module state")
        return result


__all__ = [
    "ArtifactError", "ArtifactLease", "ArtifactManifest", "ArtifactReference",
    "ArtifactStore", "ArtifactStorage", "ArtifactTensor", "ExplicitWeightProgram",
]
