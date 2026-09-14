"""Immutable T3.5 values prepared before authority publication.

This module deliberately owns no process table and exposes no commit method.
It makes receipt, resource, and snapshot successors constructible and
validatable without creating a second publication authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import threading
from typing import Sequence

from djinn.tensor_process.resources import (
    RESOURCE_CATEGORIES, PreparedResourceTransfer, ResourceLease,
)
from djinn.tensor_process.state_engine import CompletionFence
from djinn.tensor_process.tensor_heap import (
    PreparedTensorHeapSuccessor, TensorHeapRoot, TensorHeapView,
)


class PublicationError(RuntimeError):
    pass


class PublicationCrash(PublicationError):
    pass


def _hex_digest(value: str, *, field: str, allow_empty: bool = False) -> str:
    if allow_empty and value == "":
        return value
    if type(value) is not str or len(value) != 64:
        raise PublicationError(f"{field} must be SHA-256 hex")
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        raise PublicationError(f"{field} must be SHA-256 hex") from exc
    if value != value.lower():
        raise PublicationError(f"{field} must be canonical lowercase hex")
    return value


def _digest(domain: bytes, body: object) -> str:
    encoded = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(domain + b"\0" + encoded).hexdigest()


@dataclass(frozen=True)
class ReceiptEntry:
    request_id: str
    request_digest: str
    payload: bytes
    payload_digest: str

    def __post_init__(self) -> None:
        if type(self.request_id) is not str or not self.request_id:
            raise PublicationError("receipt request_id is required")
        _hex_digest(self.request_digest, field="receipt request digest")
        if type(self.payload) is not bytes:
            raise PublicationError("receipt payload must be immutable bytes")
        expected = hashlib.sha256(self.payload).hexdigest()
        if self.payload_digest != expected:
            raise PublicationError("receipt payload digest changed")

    @classmethod
    def build(
        cls, *, request_id: str, request_digest: str, payload: bytes,
    ) -> "ReceiptEntry":
        if type(request_id) is not str or not request_id:
            raise PublicationError("receipt request_id is required")
        _hex_digest(request_digest, field="receipt request digest")
        if type(payload) is not bytes:
            raise PublicationError("receipt payload must be immutable bytes")
        return cls(
            request_id=request_id, request_digest=request_digest,
            payload=payload, payload_digest=hashlib.sha256(payload).hexdigest(),
        )


@dataclass(frozen=True)
class ReceiptLedgerRoot:
    entries: tuple[ReceiptEntry, ...]
    total_payload_bytes: int
    digest: str

    def __post_init__(self) -> None:
        if any(not isinstance(entry, ReceiptEntry) for entry in self.entries):
            raise PublicationError("receipt root contains an invalid entry")
        if tuple(sorted(self.entries, key=lambda entry: entry.request_id)) != self.entries:
            raise PublicationError("receipt root entries are not canonical")
        ids = tuple(entry.request_id for entry in self.entries)
        if len(ids) != len(set(ids)):
            raise PublicationError("receipt root repeats a request_id")
        total = sum(len(entry.payload) for entry in self.entries)
        if self.total_payload_bytes != total:
            raise PublicationError("receipt root byte total changed")
        body = [
            [entry.request_id, entry.request_digest, entry.payload_digest,
             len(entry.payload)]
            for entry in self.entries
        ]
        if self.digest != _digest(b"djinn/receipt-ledger-root/v1", body):
            raise PublicationError("receipt root digest changed")

    @classmethod
    def empty(cls) -> "ReceiptLedgerRoot":
        return cls._from_entries(())

    @classmethod
    def _from_entries(
        cls, entries: Sequence[ReceiptEntry],
    ) -> "ReceiptLedgerRoot":
        normalized = tuple(entries)
        if any(not isinstance(entry, ReceiptEntry) for entry in normalized):
            raise PublicationError("receipt root contains an invalid entry")
        ids = tuple(entry.request_id for entry in normalized)
        if len(ids) != len(set(ids)):
            raise PublicationError("receipt root repeats a request_id")
        ordered = tuple(sorted(normalized, key=lambda entry: entry.request_id))
        total = sum(len(entry.payload) for entry in ordered)
        body = [
            [entry.request_id, entry.request_digest, entry.payload_digest,
             len(entry.payload)]
            for entry in ordered
        ]
        return cls(
            entries=ordered, total_payload_bytes=total,
            digest=_digest(b"djinn/receipt-ledger-root/v1", body),
        )

    def append(
        self, entry: ReceiptEntry, *, max_entries: int, max_payload_bytes: int,
    ) -> "ReceiptLedgerRoot":
        if type(max_entries) is not int or max_entries <= 0:
            raise PublicationError("receipt entry bound must be positive")
        if type(max_payload_bytes) is not int or max_payload_bytes < 0:
            raise PublicationError("receipt byte bound must be non-negative")
        if any(prior.request_id == entry.request_id for prior in self.entries):
            raise PublicationError("receipt request_id already exists")
        successor = self._from_entries(self.entries + (entry,))
        if len(successor.entries) > max_entries:
            raise PublicationError("receipt entry bound exceeded")
        if successor.total_payload_bytes > max_payload_bytes:
            raise PublicationError("receipt byte bound exceeded")
        return successor


@dataclass(frozen=True)
class ResourceOwnership:
    lease_token_digest: str
    category: str
    owner: str
    nbytes: int

    @classmethod
    def from_lease(cls, lease: ResourceLease) -> "ResourceOwnership":
        if not isinstance(lease, ResourceLease):
            raise PublicationError("resource ownership requires a lease")
        return cls(
            lease_token_digest=hashlib.sha256(
                lease.token.encode("ascii")
            ).hexdigest(),
            category=lease.category, owner=lease.owner, nbytes=lease.nbytes,
        )

    def __post_init__(self) -> None:
        _hex_digest(self.lease_token_digest, field="resource lease token digest")
        if self.category not in RESOURCE_CATEGORIES:
            raise PublicationError("resource ownership category is invalid")
        if type(self.owner) is not str or not self.owner:
            raise PublicationError("resource ownership owner is required")
        if type(self.nbytes) is not int or self.nbytes < 0:
            raise PublicationError("resource ownership bytes are invalid")


@dataclass(frozen=True)
class ResourceOwnershipRoot:
    entries: tuple[ResourceOwnership, ...]
    total_bytes: int
    digest: str

    def __post_init__(self) -> None:
        if any(not isinstance(entry, ResourceOwnership) for entry in self.entries):
            raise PublicationError("resource root contains an invalid entry")
        ordered = tuple(sorted(
            self.entries, key=lambda entry: entry.lease_token_digest,
        ))
        if ordered != self.entries:
            raise PublicationError("resource root entries are not canonical")
        tokens = tuple(entry.lease_token_digest for entry in self.entries)
        if len(tokens) != len(set(tokens)):
            raise PublicationError("resource root repeats a lease")
        total = sum(entry.nbytes for entry in self.entries)
        if self.total_bytes != total:
            raise PublicationError("resource root byte total changed")
        body = [
            [entry.lease_token_digest, entry.category, entry.owner, entry.nbytes]
            for entry in self.entries
        ]
        if self.digest != _digest(b"djinn/resource-ownership-root/v1", body):
            raise PublicationError("resource root digest changed")

    @classmethod
    def from_leases(
        cls, leases: Sequence[ResourceLease],
    ) -> "ResourceOwnershipRoot":
        normalized = tuple(leases)
        if any(not isinstance(lease, ResourceLease) for lease in normalized):
            raise PublicationError("resource root contains an invalid lease")
        tokens = tuple(lease.token for lease in normalized)
        if len(tokens) != len(set(tokens)):
            raise PublicationError("resource root repeats a lease")
        entries = tuple(sorted((
            ResourceOwnership.from_lease(lease)
            for lease in normalized
        ), key=lambda entry: entry.lease_token_digest))
        body = [
            [entry.lease_token_digest, entry.category, entry.owner, entry.nbytes]
            for entry in entries
        ]
        return cls(
            entries=entries, total_bytes=sum(entry.nbytes for entry in entries),
            digest=_digest(b"djinn/resource-ownership-root/v1", body),
        )


@dataclass(frozen=True)
class ProcessSnapshot:
    process_id: str
    process_generation: int
    worker_epoch: str
    placement_epoch: int
    process_image_digest: str
    data_root: TensorHeapRoot
    data_view: TensorHeapView = field(repr=False, compare=False)
    logical_versions: tuple[tuple[str, int], ...]
    receipt_root: ReceiptLedgerRoot
    resource_root: ResourceOwnershipRoot
    lifecycle_state: str
    identity_digest: str

    def __post_init__(self) -> None:
        if type(self.process_id) is not str or not self.process_id:
            raise PublicationError("snapshot process_id is required")
        if type(self.process_generation) is not int or self.process_generation < 0:
            raise PublicationError("snapshot process generation is invalid")
        if type(self.worker_epoch) is not str or not self.worker_epoch:
            raise PublicationError("snapshot worker epoch is required")
        if type(self.placement_epoch) is not int or self.placement_epoch < 0:
            raise PublicationError("snapshot placement epoch is invalid")
        _hex_digest(self.process_image_digest, field="snapshot image digest")
        if not isinstance(self.data_root, TensorHeapRoot):
            raise PublicationError("snapshot requires a TensorHeap root")
        if not isinstance(self.data_view, TensorHeapView):
            raise PublicationError("snapshot requires a pinned TensorHeap view")
        if self.data_view.root != self.data_root:
            raise PublicationError("snapshot Data view differs from its root")
        _hex_digest(
            self.data_root.content_root, field="snapshot Data content root",
            allow_empty=self.data_root.version == 0,
        )
        if not isinstance(self.receipt_root, ReceiptLedgerRoot):
            raise PublicationError("snapshot requires a receipt root")
        if not isinstance(self.resource_root, ResourceOwnershipRoot):
            raise PublicationError("snapshot requires a resource root")
        if self.lifecycle_state not in {"RESIDENT", "QUIESCING", "PARKED"}:
            raise PublicationError("snapshot lifecycle state is invalid")
        versions = tuple(sorted(self.logical_versions))
        if versions != self.logical_versions:
            raise PublicationError("snapshot logical versions are not canonical")
        if any(
            type(name) is not str or not name or type(version) is not int
            or version < 0 for name, version in versions
        ):
            raise PublicationError("snapshot logical versions are invalid")
        if len(versions) != len({name for name, _ in versions}):
            raise PublicationError("snapshot repeats a logical version")
        if tuple(name for name, _ in versions) != tuple(sorted(self.data_root.logical_names)):
            raise PublicationError("snapshot versions differ from Data names")
        if any(version != self.data_root.version for _, version in versions):
            raise PublicationError("snapshot logical version differs from Data root")
        body = self._identity_body()
        if self.identity_digest != _digest(b"djinn/process-snapshot/v1", body):
            raise PublicationError("snapshot identity digest changed")

    def _identity_body(self) -> dict[str, object]:
        return {
            "process_id": self.process_id,
            "process_generation": self.process_generation,
            "worker_epoch": self.worker_epoch,
            "placement_epoch": self.placement_epoch,
            "process_image_digest": self.process_image_digest,
            "data_root": {
                "schema": self.data_root.schema, "version": self.data_root.version,
                "content_root": self.data_root.content_root,
                "logical_names": list(self.data_root.logical_names),
                "resident_bytes": self.data_root.resident_bytes,
            },
            "logical_versions": list(self.logical_versions),
            "receipt_root": self.receipt_root.digest,
            "resource_root": self.resource_root.digest,
            "lifecycle_state": self.lifecycle_state,
        }

    @classmethod
    def build(
        cls, *, process_id: str, process_generation: int, worker_epoch: str,
        placement_epoch: int, process_image_digest: str,
        data_root: TensorHeapRoot, data_view: TensorHeapView,
        logical_versions: Sequence[tuple[str, int]],
        receipt_root: ReceiptLedgerRoot, resource_root: ResourceOwnershipRoot,
        lifecycle_state: str,
    ) -> "ProcessSnapshot":
        if type(process_id) is not str or not process_id:
            raise PublicationError("snapshot process_id is required")
        if type(process_generation) is not int or process_generation < 0:
            raise PublicationError("snapshot process generation is invalid")
        if type(worker_epoch) is not str or not worker_epoch:
            raise PublicationError("snapshot worker epoch is required")
        if type(placement_epoch) is not int or placement_epoch < 0:
            raise PublicationError("snapshot placement epoch is invalid")
        _hex_digest(process_image_digest, field="snapshot image digest")
        if not isinstance(data_root, TensorHeapRoot):
            raise PublicationError("snapshot requires a TensorHeap root")
        if not isinstance(data_view, TensorHeapView):
            raise PublicationError("snapshot requires a pinned TensorHeap view")
        if not isinstance(receipt_root, ReceiptLedgerRoot):
            raise PublicationError("snapshot requires a receipt root")
        if not isinstance(resource_root, ResourceOwnershipRoot):
            raise PublicationError("snapshot requires a resource root")
        if lifecycle_state not in {"RESIDENT", "QUIESCING", "PARKED"}:
            raise PublicationError("snapshot lifecycle state is invalid")
        versions = tuple(sorted(tuple(logical_versions)))
        if any(
            type(name) is not str or not name or type(version) is not int
            or version < 0 for name, version in versions
        ):
            raise PublicationError("snapshot logical versions are invalid")
        if len(versions) != len({name for name, _ in versions}):
            raise PublicationError("snapshot repeats a logical version")
        body = {
            "process_id": process_id,
            "process_generation": process_generation,
            "worker_epoch": worker_epoch,
            "placement_epoch": placement_epoch,
            "process_image_digest": process_image_digest,
            "data_root": {
                "schema": data_root.schema, "version": data_root.version,
                "content_root": data_root.content_root,
                "logical_names": list(data_root.logical_names),
                "resident_bytes": data_root.resident_bytes,
            },
            "logical_versions": list(versions),
            "receipt_root": receipt_root.digest,
            "resource_root": resource_root.digest,
            "lifecycle_state": lifecycle_state,
        }
        return cls(
            process_id=process_id, process_generation=process_generation,
            worker_epoch=worker_epoch, placement_epoch=placement_epoch,
            process_image_digest=process_image_digest, data_root=data_root,
            data_view=data_view,
            logical_versions=versions, receipt_root=receipt_root,
            resource_root=resource_root, lifecycle_state=lifecycle_state,
            identity_digest=_digest(b"djinn/process-snapshot/v1", body),
        )


@dataclass(frozen=True)
class PreparedCommit:
    expected_snapshot: ProcessSnapshot
    successor_snapshot: ProcessSnapshot
    heap_successor: PreparedTensorHeapSuccessor
    heap_install: object = field(repr=False)
    resource_transfer: PreparedResourceTransfer
    receipt_entry: ReceiptEntry
    completion_fence: CompletionFence

    def __post_init__(self) -> None:
        if not self.completion_fence.complete:
            raise PublicationError("prepared commit readiness fence is incomplete")
        if self.heap_successor.prior_root != self.expected_snapshot.data_root:
            raise PublicationError("prepared commit targets another Data root")
        if self.heap_successor.candidate_root != self.successor_snapshot.data_root:
            raise PublicationError("prepared commit omits its candidate Data root")
        if getattr(self.heap_install, "successor", None) is not self.heap_successor:
            raise PublicationError("prepared commit heap install differs")
        if getattr(self.heap_install, "view", None) is not self.successor_snapshot.data_view:
            raise PublicationError("prepared commit snapshot lacks its installed Data view")
        old = self.expected_snapshot
        new = self.successor_snapshot
        if (
            old.process_id != new.process_id
            or old.process_generation != new.process_generation
            or old.worker_epoch != new.worker_epoch
            or old.process_image_digest != new.process_image_digest
        ):
            raise PublicationError("prepared commit changed stable snapshot identity")
        if new.data_root.version != old.data_root.version + 1:
            raise PublicationError("prepared commit Data version is not consecutive")
        if not any(
            entry.request_id == self.receipt_entry.request_id
            and entry == self.receipt_entry
            for entry in new.receipt_root.entries
        ):
            raise PublicationError("prepared commit omits its receipt")
        successor_by_token = {
            entry.lease_token_digest: entry for entry in new.resource_root.entries
        }
        for target in self.resource_transfer.targets:
            expected = ResourceOwnership.from_lease(target)
            if successor_by_token.get(expected.lease_token_digest) != expected:
                raise PublicationError(
                    "prepared commit resource root differs from transfer"
                )
        if len(self.resource_transfer.sources) != 2:
            raise PublicationError("prepared commit requires candidate and retiring transfers")
        by_token = {
            source.token: (source, target) for source, target in zip(
                self.resource_transfer.sources, self.resource_transfer.targets,
            )
        }
        quota_token = getattr(self.heap_install, "quota_lease_token", None)
        quota_bytes = getattr(self.heap_install, "quota_lease_bytes", None)
        quota_pair = by_token.get(quota_token)
        if quota_pair is None:
            raise PublicationError("prepared commit does not transfer heap candidate quota")
        quota_source, quota_target = quota_pair
        if (
            quota_source.category != "candidate" or quota_target.category != "data"
            or quota_source.nbytes != quota_bytes
            or quota_target.nbytes < new.data_root.resident_bytes
        ):
            raise PublicationError("prepared commit candidate quota transfer is invalid")
        other_pairs = tuple(
            pair for token, pair in by_token.items() if token != quota_token
        )
        if len(other_pairs) != 1:
            raise PublicationError("prepared commit requires one retiring Data root")
        old_source, old_target = other_pairs[0]
        if old_source.category != "data" or old_target.category != "retiring":
            raise PublicationError("prepared commit old Data transfer is invalid")

        expected_entries = {
            entry.lease_token_digest: entry for entry in old.resource_root.entries
        }
        for source in self.resource_transfer.sources:
            source_entry = ResourceOwnership.from_lease(source)
            if source.token == quota_token:
                if source_entry.lease_token_digest in expected_entries:
                    raise PublicationError("candidate quota was already committed")
            elif expected_entries.pop(source_entry.lease_token_digest, None) != source_entry:
                raise PublicationError("retiring Data differs from expected resources")
        for target in self.resource_transfer.targets:
            target_entry = ResourceOwnership.from_lease(target)
            expected_entries[target_entry.lease_token_digest] = target_entry
        if tuple(sorted(
            expected_entries.values(), key=lambda entry: entry.lease_token_digest,
        )) != new.resource_root.entries:
            raise PublicationError("successor resource root is not an exact transfer")


class _ProcessSnapshotCell:
    """T3.5 feasibility seam for one final semantic pointer assignment.

    This is intentionally private and is not a second public process
    authority. ProcessAuthority may embed the primitive after the crash and
    concurrency gates pass.
    """

    def __init__(
        self, *, initial: ProcessSnapshot, heap: object, heap_authority: object,
    ) -> None:
        from djinn.tensor_process.tensor_heap import TensorHeap

        if not isinstance(initial, ProcessSnapshot):
            raise PublicationError("snapshot cell requires an initial snapshot")
        if not isinstance(heap, TensorHeap):
            raise PublicationError("snapshot cell requires a TensorHeap")
        if initial.data_view is not heap.committed_view():
            raise PublicationError("initial snapshot does not pin the live heap view")
        self._current = initial
        self._heap = heap
        self._heap_authority = heap_authority
        self._lock = threading.RLock()

    @property
    def current(self) -> ProcessSnapshot:
        with self._lock:
            return self._current

    def publish(
        self, prepared: PreparedCommit, *, crash_cut: str | None = None,
    ) -> ProcessSnapshot:
        if not isinstance(prepared, PreparedCommit):
            raise PublicationError("snapshot publication requires PreparedCommit")
        if crash_cut not in {
            None, "before_validation", "after_validation_before_commit",
            "after_publication",
        }:
            raise PublicationError("unknown publication crash cut")
        with self._lock:
            if crash_cut == "before_validation":
                raise PublicationCrash("injected crash before publication validation")
            if (
                self._current is not prepared.expected_snapshot
                or self._current.identity_digest
                != prepared.expected_snapshot.identity_digest
            ):
                raise PublicationError("prepared commit expected a stale snapshot")
            ledger = prepared.resource_transfer.ledger
            with self._heap._authority_publication_guard(
                prepared.heap_install, authority=self._heap_authority,
            ):
                with ledger._publication_transfer_guard(
                    prepared.resource_transfer,
                ):
                    if crash_cut == "after_validation_before_commit":
                        raise PublicationCrash(
                            "injected crash after publication validation"
                        )

                    # No crash cut or caller callback is permitted inside this
                    # block. Inventory and heap-publication observers block on
                    # the subordinate guards until the snapshot is complete.
                    ledger._commit_prevalidated_transfer_locked(
                        prepared.resource_transfer
                    )
                    self._heap._commit_prevalidated_install(
                        prepared.heap_install
                    )
                    self._current = prepared.successor_snapshot
        if crash_cut == "after_publication":
            raise PublicationCrash("injected crash after publication")
        return prepared.successor_snapshot

    def abort(self, prepared: PreparedCommit) -> None:
        """Release an unpublished prepared commit in dependency order."""

        with self._lock:
            if self._current is not prepared.expected_snapshot:
                raise PublicationError("cannot abort a published or stale commit")
            ledger = prepared.resource_transfer.ledger
            with self._heap._authority_publication_guard(
                prepared.heap_install, authority=self._heap_authority,
            ):
                ledger.abort_transfer(prepared.resource_transfer)
                self._heap._abort_authority_install(
                    prepared.heap_install, authority=self._heap_authority,
                )
                self._heap.abort_prepared(prepared.heap_successor)


__all__ = [
    "PreparedCommit", "ProcessSnapshot", "PublicationCrash", "PublicationError",
    "ReceiptEntry", "ReceiptLedgerRoot", "ResourceOwnership",
    "ResourceOwnershipRoot",
]
