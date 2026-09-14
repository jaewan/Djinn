"""CPU/CUDA correctness backend for immutable, versioned live storage graphs.

This is deliberately a representation backend, not a process/session authority.
It implements the V2 :class:`ProcessStateBackend` seam with one immutable root
slot per opaque handle.  Transitions run against copy-on-write staging tensors
and root publication and receipt insertion happen under the same lock.

The current ``ProcessAuthority`` prepares transitions with an empty effect set.
Until admitted effects are populated, this V1 reference implementation
conservatively treats every private storage group as writable.  Aliases are
still closed correctly: each physical storage is cloned exactly once.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, ContextManager, Mapping

import torch

from djinn.core.continuation_bundle import (
    build_continuation,
    ContinuationBundle,
    InvalidContinuationBundle,
    TensorRef,
    _canonical_header,
    _decode_metadata,
    _digest,
    _encode_metadata,
    materialize_continuation,
    resolve_torch_dtype,
    validate_continuation,
)
from djinn.core.owned_artifact import artifact_retained_bytes, clone_owned_artifact
from djinn.core.transition_registry import validate_values
from djinn.tensor_process.process_state import (
    AdmittedRequest,
    CommittedStateToken,
    IncompleteProcessState,
    PreparedTransition,
    ProcessStateBackendError,
    ProcessStateDescription,
    ProcessStatePlacementError,
    ReleaseReceipt,
    SeedResult,
    StateVersionToken,
    validate_state_token,
)


class LiveStorageGraphError(ProcessStateBackendError):
    """The live graph rejected an operation without changing its root."""


class TransitionCollision(LiveStorageGraphError):
    """One transition id was reused for a non-identical request."""


class FixedTopologyViolation(LiveStorageGraphError):
    """A V1 transition attempted to change the seeded storage/view topology."""


class ResourceCapacityExceeded(LiveStorageGraphError):
    """The backend cannot reserve the complete peak allocation up front."""

    def __init__(
        self,
        message: str,
        *,
        requested_bytes: int | None = None,
        accounted_bytes: int | None = None,
        capacity_bytes: int | None = None,
        components: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__(message)
        # Keep diagnostics structured so a failed admission is auditable without
        # parsing the human-readable exception text.  These fields are optional
        # for legacy callers which only need the error class/message.
        self.requested_bytes = requested_bytes
        self.accounted_bytes = accounted_bytes
        self.capacity_bytes = capacity_bytes
        self.components = dict(components or {})


@dataclass(frozen=True)
class LiveStorageGraphHandle:
    """Opaque lookup capability; lifecycle authority remains above this layer."""

    backend_id: str
    process_id: str
    session_id: str


@dataclass(frozen=True)
class _Root:
    version: int
    continuation_id: str
    storage_entries: tuple[Mapping[str, Any], ...]
    tensor_entries: tuple[Mapping[str, Any], ...]
    tensors: Mapping[str, torch.Tensor] | None
    metadata: Any
    encoded_metadata: Any
    produced_by: str | None
    token: StateVersionToken
    residency: str
    parked_bundle: ContinuationBundle | None = None
    # Backend-owned logical write epochs, one per physical storage group.
    # This is deliberately separate from PyTorch's _version counters: only a
    # successful certified publication may advance these epochs.
    storage_epochs: Mapping[str, int] = field(default_factory=dict)


@dataclass
class _Slot:
    handle: LiveStorageGraphHandle
    publication: "_Publication"
    private_state_bytes: int
    text_digest: str | None = None
    text_names: tuple[str, ...] = ()
    text_certificate_digest: str | None = None
    parked_text_copy_bytes: int = 0
    staged_generation_bytes: int = 0
    captured_execution_bytes: int = 0
    certified_pool: "_CertifiedGenerationPool | None" = None
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    inflight: int = 0


@dataclass(frozen=True)
class _Publication:
    root: _Root
    receipts: Mapping[str, tuple[str, Mapping[str, Any], int]]
    receipt_bytes: int = 0
    deployment_digest: str | None = None
    execution_policy_digest: str | None = None


@dataclass
class _CertifiedGenerationPool:
    deployment_digest: str
    execution_policy_digest: str
    inactive_d: dict[str, torch.Tensor]
    inactive_tensors: dict[str, torch.Tensor]
    inactive_metadata: Any
    writable_storage_representatives: Mapping[str, str]
    inactive_tokens: Mapping[str, tuple[Any, ...]]
    cuda_graphs: dict[frozenset[tuple[str, int]], Any]
    nbytes: int
    retained_graph_charge_bytes: int
    retained_graph_accounting: Mapping[str, Any]


@dataclass(frozen=True)
class _TextSeedManifest:
    digest: str
    names: tuple[str, ...]
    storage_ids: frozenset[str]
    nbytes: int
    certificate_digest: str


@dataclass
class _TextEntry:
    digest: str
    tensors: Mapping[str, torch.Tensor]
    nbytes: int
    # PyTorch's per-storage version counters detect ordinary in-place writes
    # without re-hashing the full model for every new lease.
    versions: Mapping[str, int]
    leases: set[str] = field(default_factory=set)


def _freeze_dict(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({str(key): item for key, item in value.items()})


def _storage_key(tensor: torch.Tensor, ordinal: int = 0) -> tuple[Any, ...]:
    storage = tensor.untyped_storage()
    if storage.nbytes() == 0:
        return ("empty", ordinal, id(storage))
    return (tensor.device.type, storage.data_ptr(), storage.nbytes())


def _storage_view(tensor: torch.Tensor) -> torch.Tensor:
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        tensor.untyped_storage(), 0, (tensor.untyped_storage().nbytes(),), (1,)
    )


def _require_root_tensor(
    tensor: torch.Tensor, *, name: str, device_type: str,
) -> None:
    if type(tensor) is not torch.Tensor:
        raise FixedTopologyViolation(f"tensor {name!r} is a subclass")
    if tensor.device.type != device_type or tensor.layout is not torch.strided:
        raise FixedTopologyViolation(
            f"tensor {name!r} must be a dense strided {device_type} tensor"
        )
    if tensor.is_quantized or tensor.is_conj() or tensor.is_neg():
        raise FixedTopologyViolation(
            f"tensor {name!r} has unsupported quantized/conjugate/negative state"
        )
    if tensor.grad_fn is not None or not tensor.is_leaf:
        raise FixedTopologyViolation(
            f"tensor {name!r} carries an autograd graph across the process boundary"
        )
    if tensor.grad is not None:
        raise FixedTopologyViolation(
            f"tensor {name!r} carries hidden .grad state; gradients must be named roots"
        )
    if getattr(tensor, "_backward_hooks", None):
        raise FixedTopologyViolation(
            f"tensor {name!r} carries hooks outside the explicit state graph"
        )


def _require_safe_autograd_topology(
    tensor_entries: tuple[Mapping[str, Any], ...],
) -> None:
    """Reject alias graphs whose PyTorch version lineage we cannot reconstruct."""
    members: dict[str, list[Mapping[str, Any]]] = {}
    for entry in tensor_entries:
        members.setdefault(str(entry["storage_id"]), []).append(entry)
    for storage_id, group in members.items():
        if len(group) > 1 and any(bool(entry.get("requires_grad", False)) for entry in group):
            raise FixedTopologyViolation(
                "V1 cannot preserve autograd version-counter lineage for aliased "
                f"storage {storage_id!r}; name gradients as independent roots"
            )


def _metadata_to_refs(value: Any, tensors: Mapping[str, torch.Tensor]) -> Any:
    """Convert decoded metadata back to the closed canonical encode form."""
    names = {id(tensor): name for name, tensor in tensors.items()}
    active: set[int] = set()

    def convert(item: Any) -> Any:
        if torch.is_tensor(item):
            name = names.get(id(item))
            if name is None:
                raise FixedTopologyViolation("metadata references a tensor outside the root")
            return TensorRef(name)
        if isinstance(item, bytearray):
            return bytes(item)
        if item is None or type(item) in {bool, int, float, str, bytes, TensorRef}:
            return item
        identity = id(item)
        if identity in active:
            raise FixedTopologyViolation("cyclic metadata is not admitted")
        active.add(identity)
        try:
            if isinstance(item, Mapping):
                return {key: convert(child) for key, child in item.items()}
            if isinstance(item, (list, tuple)):
                return [convert(child) for child in item]
        finally:
            active.remove(identity)
        return item

    return convert(value)


def _receipt_copy(value: Any) -> Any:
    """Detach mutable transition values before retaining or returning them."""
    if isinstance(value, Mapping) and "committed_state" in value:
        token = value["committed_state"]
        payload = {
            key: child for key, child in value.items() if key != "committed_state"
        }
        copied = clone_owned_artifact(payload)
        copied["committed_state"] = token
        return copied
    return clone_owned_artifact(value)


def _artifact_bytes(value: Any) -> int:
    return artifact_retained_bytes(value)


class LiveStorageGraphBackend:
    """Minimal fixed-topology CPU/CUDA implementation of ProcessStateBackend V2."""

    # Preserve the original CPU token schema; CUDA is a distinct placement
    # schema rather than silently changing the meaning of persisted CPU tokens.
    name = "live-storage-graph-cpu-v1"
    contract_version = 2

    def __init__(
        self,
        *,
        failpoint: Callable[[str], None] | None = None,
        allow_reference_python: bool = False,
        max_receipts: int = 4096,
        max_receipt_bytes: int = 64 * 1024**2,
        capacity_bytes: int = 8 * 1024**3,
        max_release_tombstones: int = 4096,
        device: torch.device | str = "cpu",
        publication_identity: str = "writable-digest-v2",
    ) -> None:
        if type(max_receipts) is not int or max_receipts < 0:
            raise ValueError("max_receipts must be a non-negative exact integer")
        if type(max_receipt_bytes) is not int or max_receipt_bytes < 0:
            raise ValueError("max_receipt_bytes must be a non-negative exact integer")
        if type(capacity_bytes) is not int or capacity_bytes < 0:
            raise ValueError("capacity_bytes must be a non-negative exact integer")
        if type(max_release_tombstones) is not int or max_release_tombstones <= 0:
            raise ValueError("max_release_tombstones must be a positive exact integer")
        self._backend_id = uuid.uuid4().hex
        self._device = torch.device(device)
        if self._device.type not in {"cpu", "cuda"}:
            raise ValueError("live storage graph supports only CPU or CUDA")
        if self._device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA live storage graph requested without CUDA")
        if publication_identity not in {
            "full-snapshot-v1", "writable-digest-v2", "writable-version-v3",
        }:
            raise ValueError("unknown live publication identity mode")
        self._publication_identity = publication_identity
        schema_version = {
            "full-snapshot-v1": "v1",
            "writable-digest-v2": "v2",
            "writable-version-v3": "v3",
        }[publication_identity]
        self.name = f"live-storage-graph-{self._device.type}-{schema_version}"
        self._lock = threading.RLock()
        self._slots: dict[str, _Slot] = {}
        self._released_handles: OrderedDict[LiveStorageGraphHandle, None] = OrderedDict()
        self._text_lock = threading.RLock()
        self._text_catalog: dict[str, _TextEntry] = {}
        self._failpoint = failpoint
        self._allow_reference_python = bool(allow_reference_python)
        self._max_receipts = max_receipts
        self._max_receipt_bytes = max_receipt_bytes
        self._capacity_bytes = capacity_bytes
        self._max_release_tombstones = max_release_tombstones
        self._ledger_lock = threading.RLock()
        self._committed_state_bytes = 0
        self._committed_receipt_bytes = 0
        self._reserved_bytes = 0
        self._trusted_seed_token = object()
        self._seed_profile: list[dict[str, float]] = []
        self._phase_profile_enabled = False
        self._phase_profile_lock = threading.Lock()
        self._phase_profiles: list[dict[str, Any]] = []
        self._phase_local = threading.local()
        self._seed_stream = (
            torch.cuda.Stream(device=self._device)
            if self._device.type == "cuda" else None
        )

    @contextmanager
    def _reservation(
        self,
        amount: int,
        *,
        components: Mapping[str, int] | None = None,
    ):
        """Reserve a complete backend-owned allocation before it can occur."""
        if type(amount) is not int or amount < 0:
            raise ValueError("reservation must be a non-negative exact integer")
        remaining = amount
        with self._ledger_lock:
            projected = (
                self._committed_state_bytes
                + self._committed_receipt_bytes
                + self._reserved_bytes
                + amount
            )
            if projected > self._capacity_bytes:
                raise ResourceCapacityExceeded(
                    f"capacity exceeded: requested={amount}, "
                    f"accounted={projected - amount}, capacity={self._capacity_bytes}",
                    requested_bytes=amount,
                    accounted_bytes=projected - amount,
                    capacity_bytes=self._capacity_bytes,
                    components=components,
                )
            self._reserved_bytes += amount
        def promote(promoted: int, allocation_class: str) -> None:
            nonlocal remaining
            if type(promoted) is not int or promoted < 0 or promoted > remaining:
                raise ValueError("invalid reservation promotion")
            with self._ledger_lock:
                self._reserved_bytes -= promoted
                remaining -= promoted
                if allocation_class == "state":
                    self._committed_state_bytes += promoted
                elif allocation_class == "receipt":
                    self._committed_receipt_bytes += promoted
                else:
                    self._reserved_bytes += promoted
                    remaining += promoted
                    raise ValueError(f"unknown allocation class {allocation_class!r}")
        try:
            yield promote
        finally:
            with self._ledger_lock:
                self._reserved_bytes -= remaining
                if self._reserved_bytes < 0:  # pragma: no cover - invariant tripwire
                    raise AssertionError("live storage reservation ledger underflow")

    @staticmethod
    def _root_bytes(root: _Root) -> int:
        return sum(int(entry["nbytes"]) for entry in root.storage_entries)

    @staticmethod
    def _text_seed_manifest(
        continuation: ContinuationBundle,
    ) -> _TextSeedManifest | None:
        """Validate the server-produced exact shared-Text seed declaration."""
        try:
            metadata = _decode_metadata(continuation.metadata, {}, "$")
        except InvalidContinuationBundle:
            return None
        if not isinstance(metadata, Mapping) or "shared_text" not in metadata:
            return None
        record = metadata["shared_text"]
        certificate = metadata.get("captured_certificate")
        if not isinstance(record, Mapping) or set(record) != {"schema", "digest", "names"}:
            raise LiveStorageGraphError("shared Text seed metadata is malformed")
        if record.get("schema") != "djinn.shared-text-seed/v1":
            raise LiveStorageGraphError("shared Text seed schema is unsupported")
        digest = record.get("digest")
        raw_names = record.get("names")
        if type(digest) is not str or not digest or type(certificate) is not str or not certificate:
            raise LiveStorageGraphError("shared Text seed identity is incomplete")
        if not isinstance(raw_names, list) or any(type(name) is not str for name in raw_names):
            raise LiveStorageGraphError("shared Text seed names are malformed")
        names = tuple(sorted(raw_names))
        if not names:
            return None
        if len(set(names)) != len(names):
            raise LiveStorageGraphError("shared Text seed names are duplicated")
        tensor_by_name = {
            str(entry["name"]): entry for entry in continuation.tensors
        }
        if not set(names) <= set(tensor_by_name):
            raise LiveStorageGraphError("shared Text seed names are absent from the root")
        storage_ids = frozenset(
            str(tensor_by_name[name]["storage_id"]) for name in names
        )
        aliases = {
            str(entry["name"])
            for entry in continuation.tensors
            if str(entry["storage_id"]) in storage_ids
        }
        if aliases != set(names):
            raise LiveStorageGraphError("shared Text seed is not alias closed")
        from djinn.tensor_process.captured_selective import named_manifest_digest

        computed = named_manifest_digest(
            storages=continuation.storages,
            tensors=continuation.tensors,
            names=names,
        )
        if computed != digest:
            raise LiveStorageGraphError("shared Text seed digest does not match its bytes")
        nbytes = sum(
            int(entry["nbytes"])
            for entry in continuation.storages
            if str(entry["storage_id"]) in storage_ids
        )
        return _TextSeedManifest(
            digest=digest, names=names, storage_ids=storage_ids,
            nbytes=nbytes, certificate_digest=certificate,
        )

    def _materialize_with_text(
        self,
        continuation: ContinuationBundle,
        manifest: _TextSeedManifest,
        entry: _TextEntry,
    ) -> tuple[dict[str, torch.Tensor], Any]:
        """Restore only private storages and alias the catalog's Text views."""
        # The bundle payload is immutable and already validated.  Pack only
        # private Data into one bounded host slab; Text is skipped because its
        # views come from the catalog.  Distinct destination allocations are
        # retained so storage identity and aliases remain exact.
        host = memoryview(continuation.payload)
        private_entries = [
            storage for storage in continuation.storages
            if str(storage["storage_id"]) not in manifest.storage_ids
        ]
        total_private = sum(int(storage["nbytes"]) for storage in private_entries)
        buffers: dict[str, torch.Tensor] = {}
        if self._device.type == "cuda" and total_private:
            try:
                packed_host = torch.empty(
                    total_private, dtype=torch.uint8, device="cpu", pin_memory=True,
                )
                pinned = True
            except RuntimeError:
                packed_host = torch.empty(total_private, dtype=torch.uint8, device="cpu")
                pinned = False
            packed_offset = 0
            for storage in private_entries:
                nbytes = int(storage["nbytes"])
                source = torch.frombuffer(
                    bytearray(host[int(storage["offset"]):int(storage["offset"]) + nbytes]),
                    dtype=torch.uint8,
                )
                packed_host[packed_offset:packed_offset + nbytes].copy_(source)
                packed_offset += nbytes
            stream = self._seed_stream
            assert stream is not None
            with torch.cuda.stream(stream):
                packed_device = torch.empty(
                    total_private, dtype=torch.uint8, device=self._device,
                )
                packed_device.copy_(packed_host, non_blocking=pinned)
                packed_offset = 0
                for storage in private_entries:
                    storage_id = str(storage["storage_id"])
                    nbytes = int(storage["nbytes"])
                    buffer = torch.empty(nbytes, dtype=torch.uint8, device=self._device)
                    if nbytes:
                        buffer.copy_(packed_device[packed_offset:packed_offset + nbytes])
                    buffers[storage_id] = buffer
                    packed_offset += nbytes
                ready = torch.cuda.Event()
                ready.record(stream)
            # The public seed API returns fully usable tensors and does not
            # expose an ownership token for the temporary host slab.  Wait for
            # completion before returning so the slab may be reclaimed safely;
            # a future asynchronous API can replace this with event-backed
            # lifetime tracking and ``record_stream``.
            ready.synchronize()
        else:
            for storage in private_entries:
                storage_id = str(storage["storage_id"])
                nbytes = int(storage["nbytes"])
                offset = int(storage["offset"])
                buffer = torch.empty(nbytes, dtype=torch.uint8, device=self._device)
                if nbytes:
                    source = torch.frombuffer(
                        bytearray(host[offset:offset + nbytes]), dtype=torch.uint8,
                    )
                    buffer.copy_(source)
                buffers[storage_id] = buffer
        restored: dict[str, torch.Tensor] = {}
        for tensor_entry in continuation.tensors:
            name = str(tensor_entry["name"])
            if name in manifest.names:
                restored[name] = entry.tensors[name]
                continue
            dtype = resolve_torch_dtype(str(tensor_entry["dtype"]))
            assert dtype is not None
            view = torch.empty(0, dtype=dtype, device=self._device).set_(
                buffers[str(tensor_entry["storage_id"])].untyped_storage(),
                int(tensor_entry["storage_offset"]),
                tuple(int(value) for value in tensor_entry["shape"]),
                tuple(int(value) for value in tensor_entry["stride"]),
            )
            view.requires_grad_(bool(tensor_entry.get("requires_grad", False)))
            restored[name] = view
        return restored, _decode_metadata(continuation.metadata, restored, "$")

    def _hit(self, name: str) -> None:
        if self._phase_profile_enabled:
            started = getattr(self._phase_local, "started", None)
            if started is not None:
                with self._phase_profile_lock:
                    self._phase_profiles.append({
                        "thread": threading.get_ident(),
                        "phase": name,
                        "elapsed_s": time.perf_counter() - started,
                    })
        if self._failpoint is not None:
            self._failpoint(name)

    def enable_phase_profile(self, enabled: bool = True) -> None:
        """Enable diagnostic phase timestamps; disabled on the normal path."""
        self._phase_profile_enabled = bool(enabled)

    def drain_phase_profile(self) -> list[dict[str, Any]]:
        """Return and clear diagnostic phase timestamps."""
        with self._phase_profile_lock:
            rows = list(self._phase_profiles)
            self._phase_profiles.clear()
        return rows

    def _slot(self, handle: object) -> _Slot:
        if not isinstance(handle, LiveStorageGraphHandle):
            raise TypeError("live backend requires LiveStorageGraphHandle")
        if handle.backend_id != self._backend_id:
            raise TypeError("live graph handle belongs to another backend")
        with self._lock:
            slot = self._slots.get(handle.process_id)
        if slot is None or slot.handle != handle:
            raise IncompleteProcessState("live storage graph has been released")
        return slot

    @staticmethod
    def _topology_digest(
        storages: tuple[Mapping[str, Any], ...],
        tensors: tuple[Mapping[str, Any], ...],
    ) -> str:
        body = {
            "storages": [
                {key: entry[key] for key in ("storage_id", "nbytes", "device_class")}
                for entry in storages
            ],
            "tensors": [dict(entry) for entry in tensors],
        }
        return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @staticmethod
    def _payload_and_digests(root: _Root) -> tuple[bytes, list[str]]:
        if root.tensors is None:
            assert root.parked_bundle is not None
            return root.parked_bundle.payload, [str(e["sha256"]) for e in root.parked_bundle.storages]
        representatives: dict[str, torch.Tensor] = {}
        by_name = {str(entry["name"]): entry for entry in root.tensor_entries}
        for name, tensor in root.tensors.items():
            representatives.setdefault(str(by_name[name]["storage_id"]), tensor)
        chunks: list[bytes] = []
        digests: list[str] = []
        for entry in root.storage_entries:
            storage_bytes = _storage_view(representatives[str(entry["storage_id"])]).detach()
            raw = storage_bytes.to("cpu").contiguous().numpy().tobytes()
            chunks.append(raw)
            digests.append(hashlib.sha256(raw).hexdigest())
        return b"".join(chunks), digests

    @classmethod
    def _snapshot_root(cls, root: _Root, *, session_id: str) -> ContinuationBundle:
        if root.tensors is None:
            assert root.parked_bundle is not None
            return root.parked_bundle
        payload, digests = cls._payload_and_digests(root)
        offset = 0
        storages: list[dict[str, Any]] = []
        for source, digest in zip(root.storage_entries, digests):
            entry = dict(source)
            entry["offset"] = offset
            entry["sha256"] = digest
            offset += int(entry["nbytes"])
            storages.append(entry)
        metadata_refs = _metadata_to_refs(root.metadata, root.tensors)
        encoded_metadata = _encode_metadata(metadata_refs, frozenset(root.tensors), "$")
        header = _canonical_header(
            session_id=session_id,
            continuation_id=root.continuation_id,
            version=root.version,
            storages=storages,
            tensors=tuple(dict(entry) for entry in root.tensor_entries),
            metadata=encoded_metadata,
            generators_consumed=(), unknown=(), produced_by=root.produced_by,
        )
        return ContinuationBundle(
            schema="djinn.continuation/v4", session_id=session_id,
            continuation_id=root.continuation_id, version=root.version,
            storages=tuple(storages), tensors=tuple(dict(e) for e in root.tensor_entries),
            metadata=encoded_metadata, generators_consumed=(), unknown=(),
            payload=payload, digest=_digest(header), produced_by=root.produced_by,
        )

    @staticmethod
    def _snapshot_private_root(
        root: _Root, *, session_id: str, text_names: tuple[str, ...],
    ) -> ContinuationBundle:
        """Persist private Data while catalog-owned Text stays resident once."""

        if root.tensors is None:
            assert root.parked_bundle is not None
            return root.parked_bundle
        text = set(text_names)
        return build_continuation(
            session_id=session_id,
            continuation_id=root.continuation_id,
            tensors={name: value for name, value in root.tensors.items() if name not in text},
            metadata=root.metadata,
            version=root.version,
            produced_by=root.produced_by,
        )

    @classmethod
    def _root_digest(cls, root: _Root, *, session_id: str) -> str:
        return cls._snapshot_root(root, session_id=session_id).digest

    @staticmethod
    def _selected_storage_records(
        root: _Root, storage_ids: frozenset[str],
    ) -> tuple[Mapping[str, Any], ...]:
        """Hash complete selected backing storages in stable logical order.

        CUDA storages are first packed on the current stream, copied into one
        receiver-owned pinned host allocation, and made ready by one event.
        CPU SHA-256 remains per logical storage so the publication receipt
        preserves exact coverage without one synchronization per storage.
        """
        if root.tensors is None:
            raise ProcessStatePlacementError(
                "parked live state must be restored before publication"
            )
        by_name = {str(entry["name"]): entry for entry in root.tensor_entries}
        representatives: dict[str, torch.Tensor] = {}
        for name, tensor in root.tensors.items():
            representatives.setdefault(str(by_name[name]["storage_id"]), tensor)
        known = {str(entry["storage_id"]) for entry in root.storage_entries}
        if not storage_ids <= known:
            raise FixedTopologyViolation(
                "publication write set names an unknown storage"
            )
        selected_entries = tuple(
            entry for entry in root.storage_entries
            if str(entry["storage_id"]) in storage_ids
        )
        payloads: list[bytes] = []
        if selected_entries and next(iter(representatives.values())).device.type == "cuda":
            total = sum(int(entry["nbytes"]) for entry in selected_entries)
            selected_device = representatives[
                str(selected_entries[0]["storage_id"])
            ].device
            packed = torch.empty(total, dtype=torch.uint8, device=selected_device)
            offset = 0
            for entry in selected_entries:
                source = _storage_view(
                    representatives[str(entry["storage_id"])]
                ).detach()
                extent = int(entry["nbytes"])
                packed[offset:offset + extent].copy_(source, non_blocking=True)
                offset += extent
            host = torch.empty(total, dtype=torch.uint8, device="cpu", pin_memory=True)
            host.copy_(packed, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(packed.device))
            ready.synchronize()
            raw_batch = host.numpy().tobytes()
            offset = 0
            for entry in selected_entries:
                extent = int(entry["nbytes"])
                payloads.append(raw_batch[offset:offset + extent])
                offset += extent
        else:
            payloads = [
                _storage_view(representatives[str(entry["storage_id"])]).detach()
                .to("cpu").contiguous().numpy().tobytes()
                for entry in selected_entries
            ]
        records = []
        for entry, raw in zip(selected_entries, payloads):
            storage_id = str(entry["storage_id"])
            records.append(_freeze_dict({
                "storage_id": storage_id,
                "nbytes": int(entry["nbytes"]),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }))
        if len(records) != len(storage_ids):
            raise FixedTopologyViolation(
                "publication write set digest coverage is incomplete"
            )
        return tuple(records)

    def _publication_identity_digest(
        self,
        *,
        prior: _Root,
        provisional: _Root,
        request_digest: str,
        writable_storage_ids: frozenset[str] | None,
        encoded_metadata: Mapping[str, Any],
        text_digest: str | None,
        session_id: str,
    ) -> tuple[str, str, Mapping[str, Any]]:
        """Return root digest, commit digest, and auditable identity summary."""
        if self._publication_identity == "full-snapshot-v1":
            root_digest = self._root_digest(provisional, session_id=session_id)
            commit_digest = hashlib.sha256(
                (request_digest + root_digest).encode()
            ).hexdigest()
            return root_digest, commit_digest, _freeze_dict({
                "scheme": "full-snapshot-v1",
                "logical_root_bytes": self._root_bytes(provisional),
            })
        selected = writable_storage_ids
        if selected is None:
            selected = frozenset(
                str(entry["storage_id"]) for entry in provisional.storage_entries
            )
        if self._publication_identity == "writable-version-v3":
            storage_records = tuple(_freeze_dict({
                "storage_id": str(entry["storage_id"]),
                "nbytes": int(entry["nbytes"]),
                "epoch": int(provisional.storage_epochs[str(entry["storage_id"])]),
            }) for entry in provisional.storage_entries
            if str(entry["storage_id"]) in selected)
            identity_scheme = "writable-version-v3"
        else:
            storage_records = self._selected_storage_records(provisional, selected)
            identity_scheme = "writable-digest-v2"
        metadata_digest = hashlib.sha256(json.dumps(
            encoded_metadata, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        body = {
            "schema": (
                "djinn.live-root-writable/v3"
                if identity_scheme == "writable-version-v3"
                else "djinn.live-root-writable/v2"
            ),
            "prior_root_digest": prior.token.root_digest,
            "root_version": provisional.version,
            "topology_digest": prior.token.topology_digest,
            "text_digest": text_digest,
            "writable_storages": [dict(record) for record in storage_records],
            "metadata_digest": metadata_digest,
            "produced_by": provisional.produced_by,
        }
        root_digest = hashlib.sha256(json.dumps(
            body, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        commit_digest = hashlib.sha256(json.dumps({
            "schema": "djinn.live-commit/v2",
            "request_digest": request_digest,
            "root_digest": root_digest,
        }, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        writable_bytes = sum(int(record["nbytes"]) for record in storage_records)
        return root_digest, commit_digest, _freeze_dict({
                "scheme": identity_scheme,
                "writable_storage_count": len(storage_records),
                "writable_bytes": writable_bytes,
                "metadata_digest": metadata_digest,
                "text_digest": text_digest,
                "storage_epochs": [
                    {"storage_id": str(record["storage_id"]),
                     "epoch": int(record.get("epoch", 0))}
                    for record in storage_records
                ] if identity_scheme == "writable-version-v3" else None,
            })

    def seed(
        self, *, process_id: str, session_id: str, continuation: ContinuationBundle,
        _validated_continuation_token: object | None = None,
    ) -> SeedResult:
        started = time.perf_counter()
        trusted = (
            _validated_continuation_token is not None
            and _validated_continuation_token is self._trusted_seed_token
        )
        if not trusted:
            validate_continuation(continuation)
        validation_s = time.perf_counter() - started
        root_bytes = sum(int(entry["nbytes"]) for entry in continuation.storages)
        manifest_started = time.perf_counter()
        manifest = self._text_seed_manifest(continuation)
        text_guard = self._text_lock if manifest is not None else nullcontext()
        with text_guard:
            text_entry = (
                self._text_catalog.get(manifest.digest)
                if manifest is not None else None
            )
            if text_entry is not None:
                if text_entry.nbytes != manifest.nbytes:
                    raise LiveStorageGraphError("shared Text catalog size mismatch")
                for name, tensor in text_entry.tensors.items():
                    if int(getattr(tensor, "_version", 0)) != int(text_entry.versions[name]):
                        raise LiveStorageGraphError("shared Text catalog bytes were poisoned")
            private_bytes = root_bytes - (manifest.nbytes if manifest is not None else 0)
            state_charge = private_bytes + (
                manifest.nbytes
                if manifest is not None and text_entry is None else 0
            )
            # A miss uses continuation materialization's device staging buffer
            # before the separately allocated root is installed. A hit avoids
            # that device-wide staging path and allocates only private groups.
            # The shared-Text fast path uses a packed private-data device
            # scratch buffer before splitting into receiver-owned storages.
            # Charge it explicitly; otherwise the optimization would bypass
            # the resource ledger while appearing memory-efficient.
            install_scratch = (
                root_bytes if text_entry is None else
                (private_bytes if self._device.type == "cuda" else 0)
            )
            manifest_s = time.perf_counter() - manifest_started
            materialize_started = time.perf_counter()
            with self._reservation(state_charge + install_scratch) as promote:
                if manifest is not None and text_entry is not None:
                    tensors, metadata = self._materialize_with_text(
                        continuation, manifest, text_entry,
                    )
                else:
                    tensors, metadata = materialize_continuation(
                        continuation, device=str(self._device),
                    )
                materialize_s = time.perf_counter() - materialize_started
                for name, tensor in tensors.items():
                    _require_root_tensor(
                        tensor, name=str(name), device_type=self._device.type,
                    )
                if manifest is not None and text_entry is None:
                    text_entry = _TextEntry(
                        digest=manifest.digest,
                        tensors=MappingProxyType({
                            name: tensors[name] for name in manifest.names
                        }),
                        nbytes=manifest.nbytes,
                        versions=MappingProxyType({
                            name: int(getattr(tensors[name], "_version", 0))
                            for name in manifest.names
                        }),
                    )
                storages = tuple(_freeze_dict({
                    "storage_id": str(entry["storage_id"]),
                    "nbytes": int(entry["nbytes"]),
                    "device_class": self._device.type,
                }) for entry in continuation.storages)
                tensor_entries = tuple(
                    _freeze_dict(dict(entry)) for entry in continuation.tensors
                )
                _require_safe_autograd_topology(tensor_entries)
                topology_started = time.perf_counter()
                topology = self._topology_digest(storages, tensor_entries)
                topology_s = time.perf_counter() - topology_started
                token = StateVersionToken(
                    backend_schema=self.name, process_id=process_id,
                    session_id=session_id, root_version=continuation.version,
                    root_digest=continuation.digest, topology_digest=topology,
                )
                root = _Root(
                    version=continuation.version,
                    continuation_id=continuation.continuation_id,
                    storage_entries=storages, tensor_entries=tensor_entries,
                    tensors=MappingProxyType(tensors), metadata=metadata,
                    encoded_metadata=continuation.metadata,
                    produced_by=continuation.produced_by, token=token,
                    residency="resident",
                    storage_epochs=MappingProxyType({
                        str(entry["storage_id"]): 0 for entry in storages
                    }),
                )
                handle = LiveStorageGraphHandle(
                    self._backend_id, process_id, session_id,
                )
                with self._lock:
                    if process_id in self._slots:
                        raise LiveStorageGraphError("process already has a live root")
                promoted = False
                leased = False
                try:
                    promote(state_charge, "state")
                    promoted = True
                    if manifest is not None:
                        assert text_entry is not None
                        if manifest.digest not in self._text_catalog:
                            self._text_catalog[manifest.digest] = text_entry
                        text_entry.leases.add(process_id)
                        leased = True
                    with self._lock:
                        self._slots[process_id] = _Slot(
                            handle=handle,
                            publication=_Publication(
                                root=root, receipts=MappingProxyType({}),
                            ),
                            private_state_bytes=private_bytes,
                            text_digest=(manifest.digest if manifest else None),
                            text_names=(manifest.names if manifest else ()),
                            text_certificate_digest=(
                                manifest.certificate_digest if manifest else None
                            ),
                        )
                except BaseException:
                    with self._lock:
                        self._slots.pop(process_id, None)
                    if leased and text_entry is not None:
                        text_entry.leases.discard(process_id)
                        if not text_entry.leases:
                            self._text_catalog.pop(text_entry.digest, None)
                    if promoted:
                        with self._ledger_lock:
                            self._committed_state_bytes -= state_charge
                    raise
        description_started = time.perf_counter()
        description = self._description(handle, root)
        self._seed_profile.append({
            "validation_s": validation_s,
            "manifest_s": manifest_s,
            "materialize_s": materialize_s,
            "topology_s": topology_s,
            "description_s": time.perf_counter() - description_started,
            "total_s": time.perf_counter() - started,
        })
        return SeedResult(handle=handle, token=token, description=description)

    def _description(self, handle: LiveStorageGraphHandle, root: _Root) -> ProcessStateDescription:
        # The description exposes one logical entry per unique storage group;
        # tensor/view names remain inside the topology digest and snapshot.
        state_ids = {
            f"storage-{index}": str(entry["storage_id"])
            for index, entry in enumerate(root.storage_entries)
        }
        versions = {str(entry["storage_id"]): root.version for entry in root.storage_entries}
        size = sum(int(entry["nbytes"]) for entry in root.storage_entries)
        return ProcessStateDescription(
            session_id=handle.session_id, continuation_id=root.continuation_id,
            state_ids=state_ids, versions=versions, residencies=(root.residency,),
            resident_bytes=size if root.residency == "resident" else 0,
            parked_bytes=size if root.residency == "parked" else 0,
            state_token=root.token,
        )

    def describe(self, handle: object) -> ProcessStateDescription:
        slot = self._slot(handle)
        with slot.lock:
            return self._description(slot.handle, slot.publication.root)

    @staticmethod
    def _clone_root(
        root: _Root,
        *,
        writable_storage_ids: frozenset[str] | None = None,
    ) -> tuple[dict[str, torch.Tensor], Any, dict[str, torch.Tensor]]:
        if root.tensors is None:
            raise ProcessStatePlacementError("parked live state must be restored before advance")
        by_name = {str(entry["name"]): entry for entry in root.tensor_entries}
        representatives: dict[str, torch.Tensor] = {}
        for name, tensor in root.tensors.items():
            representatives.setdefault(str(by_name[name]["storage_id"]), tensor)
        buffers = {
            storage_id: (
                _storage_view(tensor).clone()
                if writable_storage_ids is None or storage_id in writable_storage_ids
                else _storage_view(tensor)
            )
            for storage_id, tensor in representatives.items()
        }
        staging: dict[str, torch.Tensor] = {}
        for entry in root.tensor_entries:
            name = str(entry["name"])
            dtype = resolve_torch_dtype(str(entry["dtype"]))
            assert dtype is not None
            device = buffers[str(entry["storage_id"])].device
            view = torch.empty(0, dtype=dtype, device=device).set_(
                buffers[str(entry["storage_id"])].untyped_storage(),
                int(entry["storage_offset"]), tuple(int(v) for v in entry["shape"]),
                tuple(int(v) for v in entry["stride"]),
            )
            view.requires_grad_(bool(entry.get("requires_grad", False)))
            staging[name] = view
        metadata_refs = _metadata_to_refs(root.metadata, root.tensors)
        encoded_metadata = _encode_metadata(metadata_refs, frozenset(staging), "$")
        return staging, _decode_metadata(encoded_metadata, staging, "$"), buffers

    @staticmethod
    def _stage_into_certified_pool(
        root: _Root,
        *,
        inactive_d: Mapping[str, torch.Tensor],
        writable_storage_ids: frozenset[str],
        inactive_tensors: dict[str, torch.Tensor] | None = None,
        inactive_metadata: Any = None,
        representative_names: Mapping[str, str] | None = None,
        copy_values: bool = True,
    ) -> tuple[dict[str, torch.Tensor], Any]:
        """Copy D into a stable receiver-owned generation descriptor."""
        if root.tensors is None:
            raise ProcessStatePlacementError("parked state has no resident generation")
        by_name = {str(entry["name"]): entry for entry in root.tensor_entries}
        if representative_names is None:
            representative_names = {}
            for name in inactive_d:
                storage_id = str(by_name[name]["storage_id"])
                representative_names.setdefault(storage_id, name)
        if set(representative_names) != set(writable_storage_ids):
            raise FixedTopologyViolation(
                "stable generation descriptor lost a writable storage representative"
            )
        source_representatives = {
            storage_id: root.tensors[name]
            for storage_id, name in representative_names.items()
        }
        destination_representatives = {
            storage_id: inactive_d[name]
            for storage_id, name in representative_names.items()
        }
        if set(source_representatives) != set(writable_storage_ids) or (
            set(destination_representatives) != set(writable_storage_ids)
        ):
            raise FixedTopologyViolation("stable D pool does not cover the certified write set")
        if copy_values:
            with torch.no_grad():
                for storage_id in sorted(writable_storage_ids):
                    _storage_view(destination_representatives[storage_id]).copy_(
                        _storage_view(source_representatives[storage_id]),
                        non_blocking=True,
                    )
        if inactive_tensors is not None:
            if set(inactive_tensors) != set(root.tensors):
                raise FixedTopologyViolation(
                    "stable generation descriptor name set changed"
                )
            if any(
                inactive_tensors[name] is not inactive_d[name]
                for name in inactive_d
            ):
                raise FixedTopologyViolation(
                    "stable generation descriptor lost its D views"
                )
            return inactive_tensors, inactive_metadata
        staging = {
            name: inactive_d[name] if name in inactive_d else tensor
            for name, tensor in root.tensors.items()
        }
        metadata_refs = _metadata_to_refs(root.metadata, root.tensors)
        encoded_metadata = _encode_metadata(metadata_refs, frozenset(staging), "$")
        return staging, _decode_metadata(encoded_metadata, staging, "$")

    @staticmethod
    def _certified_writable_storage_ids(
        root: _Root, prepared: PreparedTransition, slot: _Slot,
    ) -> frozenset[str] | None:
        if prepared.execution_kind != "certified-selective-capsule-v1":
            return None
        from djinn.tensor_process.captured_selective import CapturedSelectiveProgram

        program = prepared.executable_graph
        if type(program) is not CapturedSelectiveProgram:
            raise LiveStorageGraphError("captured execution object has the wrong type")
        program.validate()
        if prepared.deployment_digest != program.deployment_digest:
            raise LiveStorageGraphError("captured deployment digest mismatch")
        bound_policy = slot.publication.execution_policy_digest
        if (
            bound_policy is not None
            and bound_policy != program.execution_policy_digest
        ):
            raise LiveStorageGraphError("process is bound to another execution policy")
        receipt = prepared.compiler_receipt
        certificate = receipt.get("certificate")
        if not isinstance(certificate, Mapping) or (
            certificate.get("identity_digest") != program.deployment_digest
        ):
            raise LiveStorageGraphError("captured compiler receipt identity mismatch")
        if receipt.get("seed_state_digest") != program.seed_state_digest:
            raise LiveStorageGraphError("captured seed identity changed after admission")
        text_binding_changed = (
            receipt.get("text_state_digest") != program.text_state_digest
        )
        if program.read_only_names:
            text_binding_changed = text_binding_changed or (
                slot.text_digest != program.text_state_digest
                or slot.text_certificate_digest != program.deployment_digest
                or set(slot.text_names) != set(program.read_only_names)
            )
        else:
            text_binding_changed = text_binding_changed or slot.text_digest is not None
        if text_binding_changed:
            raise LiveStorageGraphError("captured shared Text binding changed after admission")
        text_enforcement = receipt.get("text_enforcement")
        if text_enforcement != program.text_enforcement:
            raise LiveStorageGraphError("captured Text enforcement receipt changed")
        if (
            receipt.get("execution_policy_digest")
            != program.execution_policy_digest
        ):
            raise LiveStorageGraphError("captured execution policy receipt changed")
        from djinn.tensor_process.captured_selective import CERTIFIED_TEXT_PREWRITE

        # The certified mode admits only the sealed ATen graph whose dispatch
        # barrier refuses schema-visible writes before they run.  Text remains
        # backend-owned between calls, so rescanning it would add O(Text) work
        # without covering a new in-contract writer.  The defensive reference
        # retains the scan.  This is not protection from malicious native code
        # or corruption elsewhere in the trusted worker.
        if slot.text_digest is not None and text_enforcement != CERTIFIED_TEXT_PREWRITE:
            if root.tensors is None:
                raise ProcessStatePlacementError(
                    "parked live state must be restored before advance"
                )
            from djinn.tensor_process.captured_selective import _named_state_digest

            current_text_digest = _named_state_digest({
                name: root.tensors[name] for name in slot.text_names
            })
            if current_text_digest != slot.text_digest:
                raise LiveStorageGraphError(
                    "shared Text bytes changed after catalog admission"
                )
        if (
            receipt.get("workspace_bound_bytes") != prepared.workspace_bound_bytes
            or prepared.workspace_bound_bytes != program.workspace_bound_bytes
            or receipt.get("retained_graph_bound_bytes")
            != prepared.retained_graph_bound_bytes
            or prepared.retained_graph_bound_bytes
            != program.retained_graph_bound_bytes
            or receipt.get("output_bound_bytes") != prepared.output_bound_bytes
            or prepared.output_bound_bytes != program.output_bound_bytes
        ):
            raise LiveStorageGraphError("captured resource bounds changed after admission")
        if set(receipt.get("writable_names", ())) != set(program.writable_names) or set(
            receipt.get("read_only_names", ())
        ) != set(program.read_only_names):
            raise LiveStorageGraphError("captured R/D partition changed after admission")
        named_effects = [
            effect for effect in prepared.effects
            if isinstance(effect, Mapping)
            and effect.get("kind") == "alias_closed_writable_tensor_names"
        ]
        if len(named_effects) != 1:
            raise LiveStorageGraphError("captured writable effect certificate is incomplete")
        names = tuple(named_effects[0].get("names", ()))
        if set(names) != set(program.writable_names):
            raise LiveStorageGraphError("captured writable effect certificate changed")
        by_name = {str(entry["name"]): str(entry["storage_id"]) for entry in root.tensor_entries}
        if not set(names) <= set(by_name):
            raise LiveStorageGraphError("captured writable tensor is absent from the root")
        writable = frozenset(by_name[name] for name in names)
        # The certificate must already be alias closed.
        aliases = {
            str(entry["name"])
            for entry in root.tensor_entries
            if str(entry["storage_id"]) in writable
        }
        if aliases != set(names):
            raise LiveStorageGraphError("captured writable names are not alias closed")
        return writable

    def _check_topology(
        self,
        root: _Root,
        tensors: Any,
        staging_tensors: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        if not isinstance(tensors, Mapping) or set(tensors) != {str(e["name"]) for e in root.tensor_entries}:
            raise FixedTopologyViolation("transition changed the fixed tensor-name set")
        expected_group: dict[str, tuple[Any, ...]] = {}
        actual_group: dict[str, tuple[Any, ...]] = {}
        seen_actual: dict[tuple[Any, ...], str] = {}
        for ordinal, entry in enumerate(root.tensor_entries):
            name = str(entry["name"])
            tensor = tensors[name]
            _require_root_tensor(
                tensor, name=name, device_type=self._device.type,
            )
            fields = (
                str(tensor.dtype), list(tensor.shape), list(tensor.stride()),
                tensor.storage_offset(), bool(tensor.requires_grad), tensor.untyped_storage().nbytes(),
            )
            expected = (
                str(entry["dtype"]), list(entry["shape"]), list(entry["stride"]),
                int(entry["storage_offset"]), bool(entry.get("requires_grad", False)),
                next(int(s["nbytes"]) for s in root.storage_entries if s["storage_id"] == entry["storage_id"]),
            )
            if fields != expected:
                raise FixedTopologyViolation(f"transition changed the layout of tensor {name!r}")
            logical = str(entry["storage_id"])
            key = _storage_key(tensor, ordinal)
            staging_key = _storage_key(staging_tensors[name], ordinal)
            if key != staging_key:
                raise FixedTopologyViolation(
                    f"tensor {name!r} rebound outside its backend-owned staging storage"
                )
            if logical in expected_group and expected_group[logical] != key:
                raise FixedTopologyViolation("transition split an alias group")
            other = seen_actual.get(key)
            if other is not None and other != logical:
                raise FixedTopologyViolation("transition merged distinct storage groups")
            expected_group[logical] = key
            actual_group[name] = key
            seen_actual[key] = logical
        return {str(k): v for k, v in tensors.items()}

    def advance(
        self, handle: object, *, request: AdmittedRequest,
        publication_guard: Callable[[], ContextManager[Any]],
    ) -> dict[str, Any]:
        if self._phase_profile_enabled:
            self._phase_local.started = time.perf_counter()
            self._hit("advance_start")
        if not isinstance(request, AdmittedRequest):
            raise TypeError("advance requires an AdmittedRequest")
        prepared = request.transition
        if not isinstance(prepared, PreparedTransition) or not callable(prepared.executable_graph):
            raise TypeError("advance requires an admitted PreparedTransition")
        certified = prepared.execution_kind == "certified-selective-capsule-v1"
        if not certified and not self._allow_reference_python:
            raise LiveStorageGraphError(
                "captured-program certification is not implemented; "
                "registered Python is available only through the explicit "
                "unsafe reference-test switch"
            )
        slot = self._slot(handle)
        if slot.text_digest is not None and not certified:
            raise LiveStorageGraphError(
                "a shared Text root requires an exact certified executor"
            )
        with slot.lock:
            if request.process_id != slot.handle.process_id or request.session_id != slot.handle.session_id:
                raise LiveStorageGraphError("admitted request identity does not match handle")
            validate_state_token(
                request.expected_state,
                process_id=slot.handle.process_id,
                session_id=slot.handle.session_id,
            )
            publication = slot.publication
            root = publication.root
            request_digest = request.request_digest
            prior = publication.receipts.get(request.request_id)
            if prior is not None:
                if prior[0] != request_digest:
                    raise TransitionCollision("transition id collides with a different request")
                replay = _receipt_copy(prior[1])
                replay["replayed"] = True
                return replay
            if len(publication.receipts) >= self._max_receipts:
                raise LiveStorageGraphError("live receipt count capacity exceeded")
            if request.expected_state != root.token:
                raise LiveStorageGraphError("state token precondition is stale")
            root_bytes = self._root_bytes(root)
            writable_storage_ids = self._certified_writable_storage_ids(
                root, prepared, slot,
            )
            # ProcessAuthority already serializes operations, but the backend
            # owns physical graph/pool safety and must fail closed if called
            # directly or through a future adapter that violates that rule.
            if slot.inflight:
                raise IncompleteProcessState(
                    "concurrent process transitions cannot share staging or graph pools"
                )
            capture_cache_complete = (
                slot.certified_pool is not None
                and len(slot.certified_pool.cuda_graphs) >= 2
            )
            slot.inflight += 1
        # Certified execution stages only the alias-closed writable Data set;
        # shared Text is borrowed from the catalog and must not be charged as a
        # restore allocation.  Keep the legacy whole-root bound for the
        # explicitly unsafe reference-Python path, which is outside the V2
        # claim boundary.
        prospective_retained_graph_bytes = (
            0 if capture_cache_complete else max(
                0, prepared.retained_graph_bound_bytes
                - slot.captured_execution_bytes,
            )
        )
        receipt_bound = 3 * min(
            self._max_receipt_bytes,
            prepared.output_bound_bytes or self._max_receipt_bytes,
        )
        if certified and writable_storage_ids is not None:
            writable_bytes = sum(
                int(entry["nbytes"])
                for entry in root.storage_entries
                if str(entry["storage_id"]) in writable_storage_ids
            )
            # Before a graph slot is committed, the registered graph envelope
            # is the explicit capture-transient bound.  Once the cache is
            # complete, retained_graph_accounting settles the measured graph
            # charge and this term becomes zero.  Keeping the envelope named
            # avoids claiming that capture has no transient allocation.
            component_reservation = {
                "missing_private_data": 0,
                "writable_staging": writable_bytes,
                "second_generation": writable_bytes if slot.certified_pool is None else 0,
                "workspace": int(prepared.workspace_bound_bytes),
                "output": int(prepared.output_bound_bytes or 0),
                "receipt": int(receipt_bound),
                "graph_slot_growth": 0,
                "capture_transient": int(prospective_retained_graph_bytes),
            }
            peak_bytes = sum(component_reservation.values())
        else:
            component_reservation = {
                "legacy_whole_root": 4 * root_bytes,
                "workspace": int(prepared.workspace_bound_bytes),
                "receipt": int(receipt_bound),
                "graph_slot_growth": int(prospective_retained_graph_bytes),
            }
            peak_bytes = sum(component_reservation.values())
        try:
            with self._reservation(
                peak_bytes, components=component_reservation,
            ) as promote:
                return self._advance_reserved(
                    handle=handle,
                    request=request,
                    prepared=prepared,
                    publication_guard=publication_guard,
                    promote=promote,
                    writable_storage_ids=writable_storage_ids,
                    component_reservation=component_reservation,
                )
        finally:
            with slot.lock:
                slot.inflight -= 1
                if slot.inflight < 0:  # pragma: no cover - invariant tripwire
                    raise AssertionError("live storage in-flight ledger underflow")

    def _advance_reserved(
        self,
        *,
        handle: object,
        request: AdmittedRequest,
        prepared: PreparedTransition,
        publication_guard: Callable[[], ContextManager[Any]],
        promote: Callable[[int, str], None],
        writable_storage_ids: frozenset[str] | None,
        component_reservation: Mapping[str, int] | None = None,
    ) -> dict[str, Any]:
        slot = self._slot(handle)
        request_digest = request.request_digest
        stable_pool: _CertifiedGenerationPool | None = None
        stable_cache: dict[frozenset[tuple[str, int]], Any] | None = None
        stable_inactive_d: dict[str, torch.Tensor] | None = None
        stable_inactive_tensors: dict[str, torch.Tensor] | None = None
        stable_inactive_metadata: Any = None
        stable_representative_names: Mapping[str, str] | None = None
        first_stable_generation = False
        stable_generation_bytes = 0
        self._hit("before_staging")
        with slot.lock:
            publication = slot.publication
            root = publication.root
            if publication.root.token != request.expected_state:
                raise LiveStorageGraphError("state token precondition is stale")
            if prepared.execution_kind == "certified-selective-capsule-v1":
                from djinn.tensor_process.captured_selective import (
                    CUDA_GRAPH_EXECUTION,
                    CapturedSelectiveProgram,
                )

                program = prepared.executable_graph
                if type(program) is not CapturedSelectiveProgram:
                    raise LiveStorageGraphError("captured execution object has the wrong type")
                if publication.deployment_digest is None:
                    assert root.tensors is not None
                    program.validate_seed(root.tensors)
                elif publication.deployment_digest != prepared.deployment_digest:
                    raise LiveStorageGraphError("process is bound to another deployment")
                use_stable_pool = (
                    program.execution_engine == CUDA_GRAPH_EXECUTION
                    and self._device.type == "cuda"
                )
            else:
                use_stable_pool = False
            if use_stable_pool:
                assert writable_storage_ids is not None
                assert root.tensors is not None
                stable_pool = slot.certified_pool
                if stable_pool is not None:
                    if (
                        stable_pool.deployment_digest != prepared.deployment_digest
                        or stable_pool.execution_policy_digest
                        != program.execution_policy_digest
                    ):
                        raise LiveStorageGraphError("stable generation pool identity changed")
                    actual_pool_tokens = {
                        name: _storage_key(tensor)
                        for name, tensor in stable_pool.inactive_d.items()
                    }
                    if dict(stable_pool.inactive_tokens) != actual_pool_tokens:
                        raise LiveStorageGraphError(
                            "stable generation pool storage identity changed"
                        )
                    stable_inactive_d = stable_pool.inactive_d
                    stable_inactive_tensors = stable_pool.inactive_tensors
                    stable_inactive_metadata = stable_pool.inactive_metadata
                    stable_representative_names = (
                        stable_pool.writable_storage_representatives
                    )
                    staging, staging_metadata = self._stage_into_certified_pool(
                        root, inactive_d=stable_inactive_d,
                        writable_storage_ids=writable_storage_ids,
                        inactive_tensors=stable_inactive_tensors,
                        inactive_metadata=stable_inactive_metadata,
                        representative_names=stable_representative_names,
                        copy_values=False,
                    )
                    # Cache growth becomes authoritative only with the root.
                    # Failed publication must not retain an uncharged graph.
                    stable_cache = dict(stable_pool.cuda_graphs)
                else:
                    staging, staging_metadata, _buffers = self._clone_root(
                        root, writable_storage_ids=writable_storage_ids,
                    )
                    stable_inactive_d = {
                        name: staging[name] for name in program.writable_names
                    }
                    stable_inactive_tensors = staging
                    stable_inactive_metadata = staging_metadata
                    by_name = {
                        str(entry["name"]): str(entry["storage_id"])
                        for entry in root.tensor_entries
                    }
                    stable_representative_names = {}
                    for name in program.writable_names:
                        stable_representative_names.setdefault(by_name[name], name)
                    stable_cache = {}
                    first_stable_generation = True
                    stable_generation_bytes = sum(
                        int(entry["nbytes"]) for entry in root.storage_entries
                        if str(entry["storage_id"]) in writable_storage_ids
                    )
            else:
                staging, staging_metadata, _buffers = self._clone_root(
                    root, writable_storage_ids=writable_storage_ids,
                )
        self._hit("after_staging")

        def restore_staged() -> None:
            if stable_inactive_d is None or writable_storage_ids is None:
                raise LiveStorageGraphError("stable restore requested without a D pool")
            self._stage_into_certified_pool(
                root, inactive_d=stable_inactive_d,
                writable_storage_ids=writable_storage_ids,
                inactive_tensors=stable_inactive_tensors,
                inactive_metadata=stable_inactive_metadata,
                representative_names=stable_representative_names,
            )

        if use_stable_pool:
            assert stable_cache is not None
            assert stable_inactive_d is not None
            assert stable_representative_names is not None
            assert root.tensors is not None
            state_copy_pairs = tuple(
                (
                    _storage_view(stable_inactive_d[name]),
                    _storage_view(root.tensors[name]),
                )
                for _storage_id, name in sorted(
                    stable_representative_names.items()
                )
            )
            result = program.execute_with_cuda_graph(
                tensors=staging, metadata=staging_metadata, inputs=request.inputs,
                cache=stable_cache, restore_staged=restore_staged,
                state_copy_pairs=state_copy_pairs,
            )
        else:
            result = prepared.executable_graph(
                tensors=staging, metadata=staging_metadata, inputs=request.inputs,
            )
        self._hit("after_execute")
        if not isinstance(result, Mapping) or "tensors" not in result:
            raise LiveStorageGraphError("transition must return a mapping with a 'tensors' key")
        outputs = result.get("outputs", {})
        validate_values(outputs, prepared.output_schema, label="outputs")
        # Preflight the source artifact before the first owned copy. This is
        # deliberately conservative for a view: it charges the complete source
        # backing, preventing a tiny declared view into a huge allocation from
        # amplifying memory before the receipt bound is enforced.
        prospective_output_bytes = _artifact_bytes(outputs)
        output_limit = min(
            self._max_receipt_bytes,
            prepared.output_bound_bytes or self._max_receipt_bytes,
        )
        if prospective_output_bytes > output_limit:
            raise LiveStorageGraphError(
                "transition output exceeds the live receipt byte capacity"
            )
        certified_exact = (
            prepared.execution_kind == "certified-selective-capsule-v1"
        )
        if certified_exact:
            if result["tensors"] is not staging:
                raise FixedTopologyViolation(
                    "exact executor replaced its receiver-owned tensor descriptor"
                )
            if result.get("metadata") is not staging_metadata:
                raise FixedTopologyViolation(
                    "exact executor replaced its receiver-owned metadata descriptor"
                )
            # Physical identities were checked by the sealed capsule after
            # replay.  Rewalking the same fixed view graph and re-encoding
            # unchanged backend-only metadata would add no new invariant.
            next_tensors = staging
            next_metadata = staging_metadata
            # Publication identity needs a canonical metadata value.  Reuse
            # the prior canonical representation because the exact executor
            # cannot replace or mutate metadata.
            encoded_metadata = root.encoded_metadata
        else:
            next_tensors = self._check_topology(root, result["tensors"], staging)
            next_metadata = result.get("metadata")
            # Canonicalize immediately: bytearrays become immutable bytes and
            # TensorRef values resolve against this exact staging generation.
            metadata_refs = _metadata_to_refs(next_metadata, next_tensors)
            encoded_metadata = _encode_metadata(
                metadata_refs, frozenset(next_tensors), "$",
            )
            next_metadata = _decode_metadata(encoded_metadata, next_tensors, "$")
        next_epochs = dict(root.storage_epochs)
        if self._publication_identity == "writable-version-v3":
            if not certified_exact:
                raise LiveStorageGraphError(
                    "writable-version-v3 requires certified execution"
                )
            for storage_id in writable_storage_ids or ():
                next_epochs[str(storage_id)] = next_epochs.get(str(storage_id), 0) + 1
        provisional = _Root(
            version=root.version + 1, continuation_id=root.continuation_id,
            storage_entries=root.storage_entries, tensor_entries=root.tensor_entries,
            tensors=MappingProxyType(next_tensors), metadata=next_metadata,
            encoded_metadata=encoded_metadata,
            produced_by=prepared.source_spec_digest, token=root.token, residency="resident",
            storage_epochs=MappingProxyType(next_epochs),
        )
        if not certified_exact:
            # A reference Python callable can retain its staging tensors or
            # metadata containers. Publish a second backend-owned graph so no
            # escaped reference can mutate the committed generation.
            owned_tensors, owned_metadata, _owned_buffers = self._clone_root(
                provisional, writable_storage_ids=writable_storage_ids,
            )
            provisional = _Root(
                **{
                    **provisional.__dict__,
                    "tensors": MappingProxyType(owned_tensors),
                    "metadata": owned_metadata,
                }
            )
        self._hit("after_result_validation")
        root_digest, commit_digest, identity_summary = (
            self._publication_identity_digest(
                prior=root,
                provisional=provisional,
                request_digest=request_digest,
                writable_storage_ids=writable_storage_ids,
                encoded_metadata=encoded_metadata,
                text_digest=slot.text_digest,
                session_id=slot.handle.session_id,
            )
        )
        committed = CommittedStateToken(
            backend_schema=self.name, process_id=slot.handle.process_id,
            session_id=slot.handle.session_id, root_version=provisional.version,
            root_digest=root_digest, topology_digest=root.token.topology_digest,
            commit_digest=commit_digest,
        )
        next_root = _Root(**{**provisional.__dict__, "token": committed})
        self._hit("after_publication_identity")
        if stable_cache is not None:
            graph_accounting = program.retained_graph_accounting(
                stable_cache,
                complete=len(stable_cache) >= 2,
            )
            next_capture_charge = int(graph_accounting["charge_bytes"])
        else:
            graph_accounting = {
                "charge_bytes": 0,
                "measured_bytes": 0,
                "pool_reserved_bytes": 0,
                "external_storage_bytes": 0,
                "non_allocator_bytes": 0,
                "method": "not-captured-v1",
                "pool_ids": (),
            }
            next_capture_charge = 0
        receipt = {
            "status": "success", "replayed": False,
            "committed_state": committed,
            "outputs": _receipt_copy(outputs),
            "continuation_version": next_root.version,
            "request_digest": request_digest,
            "publication_identity": identity_summary,
            "write_set_policy": (
                "certified-alias-closed-writable-groups-v1"
                if writable_storage_ids is not None
                else "all-private-storage-groups-v1-conservative"
            ),
            "text_enforcement": (
                prepared.compiler_receipt.get("text_enforcement")
                if prepared.execution_kind == "certified-selective-capsule-v1"
                else "not-certified"
            ),
            "generation_ownership": (
                "certified-staging-promoted-v1"
                if certified_exact
                else "escaped-reference-isolation-copy-v1"
            ),
            "digest_transport": (
                "logical-epoch-v3"
                if self._publication_identity == "writable-version-v3"
                else
                "packed-d2h-one-readiness-event-v1"
                if self._device.type == "cuda"
                and self._publication_identity == "writable-digest-v2"
                else "per-storage-host-v1"
            ),
            "executor": result.get("executor", "registered-python-reference"),
            "stable_generation_pool": bool(use_stable_pool),
            "captured_execution_charge_bytes": next_capture_charge,
            "captured_execution_accounting": graph_accounting,
            "server_resource_receipt": {
                "device_type": self._device.type,
                "charged_continuation_bytes": sum(int(e["nbytes"]) for e in root.storage_entries),
                "unique_storage_count": len(root.storage_entries),
                "tensor_count": len(root.tensor_entries),
                "complete_tensor_accounting": True,
            },
            "reservation_components": dict(component_reservation or {}),
        }
        retained = MappingProxyType(_receipt_copy(receipt))
        retained_bytes = _artifact_bytes(retained)
        self._hit("after_receipt_build")
        self._hit("before_publish")
        guard = publication_guard() if publication_guard is not None else nullcontext()
        with guard:
            slot = self._slot(handle)
            with slot.lock:
                publication = slot.publication
                prior = publication.receipts.get(request.request_id)
                if prior is not None:
                    if prior[0] != request_digest:
                        raise TransitionCollision("transition id collides with a different request")
                    replay = _receipt_copy(prior[1])
                    replay["replayed"] = True
                    return replay
                if len(publication.receipts) >= self._max_receipts:
                    raise LiveStorageGraphError("live receipt count capacity exceeded")
                if publication.receipt_bytes + retained_bytes > self._max_receipt_bytes:
                    raise LiveStorageGraphError("live receipt byte capacity exceeded")
                if publication.root.token != request.expected_state:
                    raise LiveStorageGraphError("state token precondition is stale")
                self._hit("inside_publish")
                next_receipts = dict(publication.receipts)
                next_receipts[request.request_id] = (
                    request_digest,
                    retained,
                    retained_bytes,
                )
                # Constructing the complete record may fail; the sole
                # linearization action is the pointer replacement below.
                next_publication = _Publication(
                    root=next_root,
                    receipts=MappingProxyType(next_receipts),
                    receipt_bytes=publication.receipt_bytes + retained_bytes,
                    deployment_digest=(
                        prepared.deployment_digest
                        if prepared.execution_kind == "certified-selective-capsule-v1"
                        else publication.deployment_digest
                    ),
                    execution_policy_digest=(
                        program.execution_policy_digest
                        if prepared.execution_kind == "certified-selective-capsule-v1"
                        else publication.execution_policy_digest
                    ),
                )
                promote(retained_bytes, "receipt")
                if use_stable_pool:
                    assert root.tensors is not None
                    assert stable_cache is not None
                    prior_active_d = {
                        name: root.tensors[name] for name in program.writable_names
                    }
                    if first_stable_generation:
                        promote(stable_generation_bytes, "state")
                        slot.staged_generation_bytes = stable_generation_bytes
                    next_certified_pool = _CertifiedGenerationPool(
                        deployment_digest=prepared.deployment_digest,
                        execution_policy_digest=program.execution_policy_digest,
                        inactive_d=prior_active_d,
                        inactive_tensors=dict(root.tensors),
                        inactive_metadata=root.metadata,
                        writable_storage_representatives=MappingProxyType(
                            dict(stable_representative_names)
                        ),
                        inactive_tokens={
                            name: _storage_key(tensor)
                            for name, tensor in prior_active_d.items()
                        },
                        cuda_graphs=stable_cache,
                        nbytes=(
                            stable_generation_bytes
                            if first_stable_generation
                            else stable_pool.nbytes
                        ),
                        retained_graph_charge_bytes=next_capture_charge,
                        retained_graph_accounting=MappingProxyType(
                            dict(graph_accounting)
                        ),
                    )
                    capture_charge_delta = (
                        next_capture_charge - slot.captured_execution_bytes
                    )
                    if capture_charge_delta > 0:
                        promote(capture_charge_delta, "state")
                    elif capture_charge_delta < 0:
                        # A complete two-slot cache may settle the envelope to
                        # measured retained capacity.  The shared pool was
                        # fully covered before its second capture could grow.
                        with self._ledger_lock:
                            self._committed_state_bytes += capture_charge_delta
                            if self._committed_state_bytes < 0:
                                raise AssertionError(
                                    "live storage committed ledger underflow"
                                )
                    slot.certified_pool = next_certified_pool
                    slot.captured_execution_bytes = next_capture_charge
                slot.publication = next_publication
        self._hit("after_publish")
        self._hit("advance_done")
        return _receipt_copy(retained)

    def snapshot(self, handle: object) -> ContinuationBundle:
        slot = self._slot(handle)
        with slot.lock:
            root = slot.publication.root
            with self._reservation(2 * self._root_bytes(root)):
                snapshot_root = root
                if root.tensors is None and slot.text_digest is not None:
                    assert root.parked_bundle is not None
                    private, metadata = materialize_continuation(
                        root.parked_bundle, device=str(self._device),
                    )
                    with self._text_lock:
                        entry = self._text_catalog.get(slot.text_digest)
                        if entry is None or handle.process_id not in entry.leases:
                            raise ProcessStatePlacementError(
                                "parked snapshot lost its shared Text lease"
                            )
                        tensors = {**entry.tensors, **private}
                    snapshot_root = _Root(**{
                        **root.__dict__, "tensors": MappingProxyType(tensors),
                        "metadata": metadata, "residency": "resident",
                        "parked_bundle": None,
                    })
                bundle = self._snapshot_root(
                    snapshot_root, session_id=slot.handle.session_id,
                )
                validate_continuation(bundle)
                return bundle

    def place(self, handle: object, *, target: str) -> dict[str, Any]:
        if target not in {"resident", "parked"}:
            raise ValueError(f"unknown placement target {target}")
        slot = self._slot(handle)
        with slot.lock:
            publication = slot.publication
            root = publication.root
            if slot.inflight:
                raise IncompleteProcessState(
                    "cannot change placement with an in-flight transition"
                )
            if target == root.residency:
                return {"status": "already_" + target, "target": target}
            classified = slot.text_digest is not None
            if target == "parked" and classified:
                with self._text_lock:
                    entry = self._text_catalog.get(slot.text_digest)
                    if entry is None or slot.handle.process_id not in entry.leases:
                        raise ProcessStatePlacementError(
                            "resident root lost its shared Text lease"
                        )
            restore_bytes = slot.private_state_bytes if target == "resident" else 0
            # Parking transfers to host and must remain possible at a full GPU
            # quota. Restore reserves its complete private image first.
            with self._reservation(restore_bytes) as promote:
                if target == "parked":
                    bundle = (
                        self._snapshot_private_root(
                            root, session_id=slot.handle.session_id,
                            text_names=slot.text_names,
                        )
                        if classified else
                        self._snapshot_root(root, session_id=slot.handle.session_id)
                    )
                    next_root = _Root(**{**root.__dict__, "tensors": None, "metadata": None,
                                         "residency": "parked", "parked_bundle": bundle})
                else:
                    assert root.parked_bundle is not None
                    if not classified:
                        tensors, metadata = materialize_continuation(
                            root.parked_bundle, device=str(self._device),
                        )
                    else:
                        with self._text_lock:
                            entry = self._text_catalog.get(slot.text_digest)
                            if entry is None or slot.handle.process_id not in entry.leases:
                                raise ProcessStatePlacementError(
                                    "parked root lost its shared Text lease"
                                )
                            private, metadata = materialize_continuation(
                                root.parked_bundle, device=str(self._device),
                            )
                            tensors = {**entry.tensors, **private}
                        expected_names = {
                            str(tensor_entry["name"])
                            for tensor_entry in root.tensor_entries
                        }
                        if set(tensors) != expected_names:
                            raise ProcessStatePlacementError(
                                "classified restore changed the root name set"
                            )
                    next_root = _Root(**{**root.__dict__, "tensors": MappingProxyType(tensors),
                                         "metadata": metadata, "residency": "resident",
                                         "parked_bundle": None})
                    promote(restore_bytes, "state")
            slot.publication = _Publication(
                root=next_root,
                receipts=publication.receipts,
                receipt_bytes=publication.receipt_bytes,
                deployment_digest=publication.deployment_digest,
                execution_policy_digest=publication.execution_policy_digest,
            )
            if target == "parked":
                retained_execution = (
                    slot.staged_generation_bytes + slot.captured_execution_bytes
                )
                released_device_bytes = slot.private_state_bytes + retained_execution
                if released_device_bytes:
                    with self._ledger_lock:
                        self._committed_state_bytes -= released_device_bytes
                        if self._committed_state_bytes < 0:
                            raise AssertionError("live storage committed ledger underflow")
                    slot.staged_generation_bytes = 0
                    slot.captured_execution_bytes = 0
                    slot.certified_pool = None
            # Report the private state image transferred by this placement.
            # This is deliberately per-slot (rather than a global stats delta),
            # so concurrent lifecycle operations cannot attribute another
            # session's bytes to this one.  Shared Text is not part of the
            # transfer and remains resident in the catalog.
            return {
                "status": "success",
                "target": target,
                "moved_bytes": int(slot.private_state_bytes),
            }

    def release(self, handle: object) -> ReleaseReceipt:
        if not isinstance(handle, LiveStorageGraphHandle) or handle.backend_id != self._backend_id:
            raise TypeError("live backend requires LiveStorageGraphHandle")
        with self._lock:
            if handle in self._released_handles:
                return ReleaseReceipt(released=0)
        slot = self._slot(handle)
        with slot.lock:
            if slot.inflight:
                raise IncompleteProcessState(
                    "cannot release a live storage graph with in-flight staging"
                )
            publication = slot.publication
            receipt_bytes = publication.receipt_bytes
            text_entry: _TextEntry | None = None
            if slot.text_digest is not None:
                with self._text_lock:
                    text_entry = self._text_catalog.get(slot.text_digest)
                    if (
                        text_entry is None
                        or handle.process_id not in text_entry.leases
                    ):
                        raise IncompleteProcessState(
                            "shared Text lease is missing during release"
                        )
            with self._lock:
                if self._slots.get(handle.process_id) is not slot:
                    if handle in self._released_handles:
                        return ReleaseReceipt(released=0)
                    raise IncompleteProcessState("live storage graph has been released")
                self._slots.pop(handle.process_id)
                self._released_handles[handle] = None
                self._released_handles.move_to_end(handle)
                while len(self._released_handles) > self._max_release_tombstones:
                    self._released_handles.popitem(last=False)
            state_debit = (
                (slot.private_state_bytes if publication.root.residency == "resident" else 0)
                + slot.parked_text_copy_bytes
                + slot.staged_generation_bytes
                + slot.captured_execution_bytes
            )
            if text_entry is not None:
                with self._text_lock:
                    text_entry.leases.remove(handle.process_id)
                    if not text_entry.leases:
                        state_debit += text_entry.nbytes
                        self._text_catalog.pop(text_entry.digest, None)
            with self._ledger_lock:
                self._committed_state_bytes -= state_debit
                self._committed_receipt_bytes -= receipt_bytes
                if self._committed_state_bytes < 0 or self._committed_receipt_bytes < 0:
                    raise AssertionError("live storage committed ledger underflow")
            released = int(slot is not None)
            return ReleaseReceipt(
                released=released,
                remaining_entries=0,
                remaining_receipts=0,
                resident_bytes=0,
                parked_bytes=0,
                receipt_bytes=0,
                staging_bytes=0,
            )

    def stats(self) -> Mapping[str, int]:
        with self._lock:
            slots = tuple(self._slots.values())
        resident = parked = receipt_bytes = resident_states = parked_states = 0
        for slot in slots:
            with slot.lock:
                publication = slot.publication
                size = sum(
                    int(entry["nbytes"])
                    for entry in publication.root.storage_entries
                )
                if publication.root.residency == "resident":
                    resident += size
                    resident_states += 1
                else:
                    parked += (
                        slot.private_state_bytes
                        if slot.text_digest is not None else size
                    )
                    parked_states += 1
                receipt_bytes += publication.receipt_bytes
        private_state_bytes = sum(slot.private_state_bytes for slot in slots)
        parked_text_copy_bytes = sum(
            slot.parked_text_copy_bytes for slot in slots
        )
        staged_generation_bytes = sum(
            slot.staged_generation_bytes for slot in slots
        )
        captured_execution_bytes = sum(
            slot.captured_execution_bytes for slot in slots
        )
        with self._text_lock:
            text_entries = len(self._text_catalog)
            shared_text_bytes = sum(
                entry.nbytes for entry in self._text_catalog.values()
            )
            text_leases = sum(
                len(entry.leases) for entry in self._text_catalog.values()
            )
        with self._ledger_lock:
            ledger = {
                "capacity_bytes": self._capacity_bytes,
                "committed_state_bytes": self._committed_state_bytes,
                "committed_receipt_bytes": self._committed_receipt_bytes,
                "reserved_bytes": self._reserved_bytes,
            }
        return MappingProxyType({
            "entries": len(slots),
            "resident_states": resident_states,
            "parked_states": parked_states,
            "resident_bytes": resident,
            "parked_bytes": parked,
            "receipt_bytes": receipt_bytes,
            "logical_state_bytes": resident + parked,
            "private_state_bytes": private_state_bytes,
            "parked_text_copy_bytes": parked_text_copy_bytes,
            "staged_generation_bytes": staged_generation_bytes,
            "captured_execution_bytes": captured_execution_bytes,
            "shared_text_entries": text_entries,
            "shared_text_bytes": shared_text_bytes,
            "shared_text_leases": text_leases,
            **ledger,
        })


__all__ = [
    "FixedTopologyViolation", "LiveStorageGraphBackend", "LiveStorageGraphError",
    "ResourceCapacityExceeded",
    "LiveStorageGraphHandle", "TransitionCollision",
]
