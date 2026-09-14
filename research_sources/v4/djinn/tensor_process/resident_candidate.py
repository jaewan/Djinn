"""Private receiver-owned candidate custody for the T3.5 resident-root seam.

Request code never supplies a candidate ``TensorHeapView``.  The receiver
allocates fresh storage from the current root's schema, adopts the exact quota
lease, and retains both behind one retryable ownership record through sealing,
publication handoff, or abort.

Python cannot revoke tensor references returned to trusted executor code.  The
``execute_write`` callback and ``_view_for_publication`` method are therefore
TCB-only: the admitted executor and publication kernel must not retain or
export their tensors beyond the corresponding authority operation.  Version
and payload validation detects violations, but detection is not revocation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType
import threading
from typing import Callable, Mapping

import torch

from djinn.tensor_process.resources import (
    ResourceAdmissionError, ResourceLease,
)
from djinn.tensor_process.execution_domain import (
    DomainTerminalFence, SingleStreamExecutionDomain,
)
from djinn.tensor_process.tensor_heap import (
    TENSOR_HEAP_SCHEMA, TensorHeapRoot, TensorHeapView, _heap_view,
    _unique_nbytes,
)


class ResidentCandidateError(RuntimeError):
    pass


def _hex_digest(value: str, *, field: str) -> str:
    if type(value) is not str or len(value) != 64:
        raise ResidentCandidateError(f"{field} must be SHA-256 hex")
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        raise ResidentCandidateError(f"{field} must be SHA-256 hex") from exc
    if value != value.lower():
        raise ResidentCandidateError(f"{field} must be canonical lowercase hex")
    return value


def _digest(domain: bytes, body: object) -> str:
    encoded = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(domain + b"\0" + encoded).hexdigest()


def _payload(tensor: torch.Tensor) -> bytes:
    cpu = tensor.detach().contiguous().cpu()
    if cpu.numel() == 0:
        return b""
    return cpu.view(torch.uint8).reshape(-1).numpy().tobytes()


def _storage_key(tensor: torch.Tensor) -> tuple[str, int]:
    return str(tensor.device), int(tensor.untyped_storage().data_ptr())


def _require_dense_schema(view: TensorHeapView) -> tuple[tuple[str, torch.Tensor], ...]:
    if not isinstance(view, TensorHeapView):
        raise ResidentCandidateError("candidate base requires TensorHeapView")
    if tuple(sorted(view.segments)) != tuple(sorted(view.root.logical_names)):
        raise ResidentCandidateError("candidate base names differ from its root")
    result: list[tuple[str, torch.Tensor]] = []
    storages: set[tuple[str, int]] = set()
    for name in sorted(view.root.logical_names):
        segments = view.segments.get(name)
        if segments is None or len(segments) != 1:
            raise ResidentCandidateError("candidate base must be unsegmented")
        tensor = segments[0]
        view.read(name)
        logical = int(tensor.numel() * tensor.element_size())
        storage_bytes = int(tensor.untyped_storage().nbytes())
        if (
            not tensor.is_contiguous() or tensor.storage_offset() != 0
            or logical != storage_bytes
        ):
            raise ResidentCandidateError(
                "candidate base must cover complete dense storage"
            )
        key = _storage_key(tensor)
        if key in storages:
            raise ResidentCandidateError("candidate base contains a storage alias")
        storages.add(key)
        result.append((name, tensor))
    if not result:
        raise ResidentCandidateError("candidate base is empty")
    if _unique_nbytes(tuple(tensor for _, tensor in result)) != view.root.resident_bytes:
        raise ResidentCandidateError(
            "candidate base semantic storage bytes differ from root"
        )
    return tuple(result)


@dataclass(frozen=True)
class _ResidentCandidateDescriptor:
    base_root_digest: str
    root: TensorHeapRoot
    device: str
    semantic_bytes: int
    semantic_storage_bytes: int
    request_commitment: str
    payload_digest: str
    lease_token_digest: str
    identity_digest: str

    @staticmethod
    def _body(
        *, base_root_digest: str, root: TensorHeapRoot, device: str,
        semantic_bytes: int, semantic_storage_bytes: int,
        request_commitment: str,
        payload_digest: str, lease_token_digest: str,
    ) -> dict[str, object]:
        return {
            "base_root_digest": base_root_digest,
            "root": {
                "schema": root.schema, "version": root.version,
                "content_root": root.content_root,
                "logical_names": list(root.logical_names),
                "resident_bytes": root.resident_bytes,
            },
            "device": device, "semantic_bytes": semantic_bytes,
            "semantic_storage_bytes": semantic_storage_bytes,
            "request_commitment": request_commitment,
            "payload_digest": payload_digest,
            "lease_token_digest": lease_token_digest,
        }

    def __post_init__(self) -> None:
        _hex_digest(self.base_root_digest, field="base root digest")
        _hex_digest(self.request_commitment, field="request commitment")
        _hex_digest(self.payload_digest, field="payload digest")
        _hex_digest(self.lease_token_digest, field="lease token digest")
        _hex_digest(self.identity_digest, field="candidate identity")
        if self.root.schema != TENSOR_HEAP_SCHEMA:
            raise ResidentCandidateError("candidate root schema is invalid")
        if type(self.device) is not str or not self.device:
            raise ResidentCandidateError("candidate device is required")
        if (
            type(self.semantic_bytes) is not int or self.semantic_bytes < 0
            or type(self.semantic_storage_bytes) is not int
            or self.semantic_storage_bytes < 0
            or self.semantic_storage_bytes != self.root.resident_bytes
        ):
            raise ResidentCandidateError("candidate byte accounting is invalid")
        body = self._body(
            base_root_digest=self.base_root_digest, root=self.root,
            device=self.device, semantic_bytes=self.semantic_bytes,
            semantic_storage_bytes=self.semantic_storage_bytes,
            request_commitment=self.request_commitment,
            payload_digest=self.payload_digest,
            lease_token_digest=self.lease_token_digest,
        )
        if self.identity_digest != _digest(
            b"djinn/receiver-owned-candidate/v1", body,
        ):
            raise ResidentCandidateError("candidate descriptor digest changed")


class _CandidateOwnership:
    """One record owns tensors and quota until release actually succeeds."""

    def __init__(
        self, *, authority: object, base: TensorHeapView,
        view: TensorHeapView, lease: ResourceLease,
        request_commitment: str, domain: SingleStreamExecutionDomain,
        latest_fence: DomainTerminalFence, latest_sequence: int,
    ) -> None:
        self.authority = authority
        self.base_root = base.root
        self.view: TensorHeapView | None = view
        self.lease: ResourceLease | None = lease
        self.request_commitment = request_commitment
        self.domain = domain
        self.latest_fence = latest_fence
        self.latest_sequence = latest_sequence
        self.state = "OPEN"
        self.writer = False
        self.descriptor: _ResidentCandidateDescriptor | None = None
        self.sealed_versions: Mapping[str, tuple[int, ...]] | None = None
        self.release_role: str | None = None
        self._lock = threading.RLock()

    def _require_authority(self, authority: object) -> None:
        if authority is not self.authority:
            raise ResidentCandidateError("candidate authority differs")

    def _validate_live_locked(self) -> tuple[TensorHeapView, ResourceLease]:
        if self.view is None or self.lease is None:
            raise ResidentCandidateError("candidate custody lost live resources")
        try:
            self.lease.ledger.validate_active(self.lease)
        except ResourceAdmissionError as exc:
            raise ResidentCandidateError("candidate quota is inactive") from exc
        return self.view, self.lease

    def _payload_facts_locked(self) -> tuple[str, int, int]:
        view, _ = self._validate_live_locked()
        digest = hashlib.sha256()
        digest.update(b"djinn/receiver-owned-candidate-payload/v1\0")
        semantic = 0
        tensors: list[torch.Tensor] = []
        for name in sorted(view.segments):
            segments = view.segments[name]
            if len(segments) != 1:
                raise ResidentCandidateError("candidate became segmented")
            tensor = segments[0]
            tensors.append(tensor)
            raw = _payload(tensor)
            semantic += int(tensor.numel() * tensor.element_size())
            descriptor = json.dumps({
                "name": name, "dtype": str(tensor.dtype),
                "shape": list(tensor.shape), "stride": list(tensor.stride()),
                "payload_bytes": len(raw),
            }, sort_keys=True, separators=(",", ":")).encode("ascii")
            digest.update(len(descriptor).to_bytes(8, "big"))
            digest.update(descriptor)
            digest.update(hashlib.sha256(raw).digest())
        semantic_storage = _unique_nbytes(tuple(tensors))
        return digest.hexdigest(), semantic, semantic_storage

    def _wait_latest(self) -> None:
        with self._lock:
            fence = self.latest_fence
            sequence = self.latest_sequence
        self.domain.wait_terminal(
            fence, expected_sequence=sequence,
        )

    def validate_sealed(self, *, authority: object) -> None:
        self._require_authority(authority)
        with self._lock:
            if self.state not in {"SEALED", "HANDED_OFF"}:
                raise ResidentCandidateError("candidate is not sealed")
            view, lease = self._validate_live_locked()
            if self.descriptor is None or self.sealed_versions is None:
                raise ResidentCandidateError("candidate seal is incomplete")
            current = {
                name: tuple(int(tensor._version) for tensor in segments)
                for name, segments in view.segments.items()
            }
            if current != dict(self.sealed_versions):
                raise ResidentCandidateError("candidate storage changed after seal")
            self.domain.validate_terminal(
                self.latest_fence, expected_sequence=self.latest_sequence,
                require_complete=True,
            )
            payload_digest, semantic, semantic_storage = self._payload_facts_locked()
            if (
                payload_digest != self.descriptor.payload_digest
                or semantic != self.descriptor.semantic_bytes
                or semantic_storage != self.descriptor.semantic_storage_bytes
                or hashlib.sha256(lease.token.encode("ascii")).hexdigest()
                != self.descriptor.lease_token_digest
            ):
                raise ResidentCandidateError("candidate semantic content changed")

    def abort(
        self, *, authority: object, role: str,
        allowed_states: frozenset[str],
    ) -> bool:
        self._require_authority(authority)
        with self._lock:
            if self.writer:
                raise ResidentCandidateError("candidate has an active trusted writer")
            if self.state == "RELEASED":
                return True
            if self.state == "RELEASE_PENDING":
                if self.release_role != role:
                    raise ResidentCandidateError("candidate release authority changed")
            elif self.state not in allowed_states:
                raise ResidentCandidateError("candidate is not abortable")
            if self.lease is None:
                raise ResidentCandidateError("candidate custody lost resource lease")
            if self.state != "RELEASE_PENDING" and self.view is None:
                raise ResidentCandidateError("candidate custody lost live tensors")
            lease = self.lease
            if self.state != "RELEASE_PENDING":
                self._validate_live_locked()
                self.release_role = role
            self.state = "RELEASE_PENDING"
        # Allocation, initialization and every admitted mutation are ordered by
        # the receiver's terminal frontier.  Drain it before making either the
        # tensor references or their logical reservation releasable.
        try:
            self._wait_latest()
        except BaseException:
            with self._lock:
                if self.domain.quarantined:
                    self.state = "QUARANTINED_STORAGE"
                    self.release_role = None
            raise
        # Remove authority-owned tensor reachability before reporting quota
        # free. On a pre-release failure this conservatively leaks only the
        # charge; retry still owns the exact lease capability.
        with self._lock:
            self.view = None
        released = lease.ledger.release(lease)
        with self._lock:
            if not released:
                try:
                    lease.ledger.validate_active(lease)
                except ResourceAdmissionError:
                    released = True
            if not released:
                raise ResidentCandidateError("candidate quota release was refused")
            self.view = None
            self.lease = None
            self.sealed_versions = None
            self.release_role = None
            self.state = "RELEASED"
            return True


class _ReceiverOwnedCandidate:
    def __init__(self, ownership: _CandidateOwnership) -> None:
        self._ownership = ownership

    @property
    def state(self) -> str:
        with self._ownership._lock:
            return self._ownership.state

    def execute_write(
        self, *, authority: object,
        admitted_write: Callable[[Mapping[str, torch.Tensor]], None],
    ) -> None:
        """Run one admitted mutation on the receiver-owned execution stream.

        The callback is TCB code. It must return ``None`` and must not retain a
        Tensor from the temporary mapping; Python cannot revoke a reference
        deliberately stashed by trusted code.
        """

        if not callable(admitted_write):
            raise ResidentCandidateError("candidate write must be callable")
        ownership = self._ownership
        ownership._require_authority(authority)
        with ownership._lock:
            if ownership.state != "OPEN" or ownership.writer:
                raise ResidentCandidateError("candidate is not writable")
            view, _ = ownership._validate_live_locked()
            ownership.writer = True
            ownership.state = "EXECUTING"
            tensors = MappingProxyType({
                name: segments[0] for name, segments in view.segments.items()
            })
        try:
            borrow = ownership.domain.acquire()
        except BaseException:
            # No candidate work was submitted, but this attempted transition
            # must not later be mistaken for a successful write transaction.
            with ownership._lock:
                ownership.writer = False
                ownership.state = "ABORT_ONLY"
            raise
        try:
            result = borrow.execute(lambda: admitted_write(tensors))
        except BaseException:
            # ExecutionDomain drains the owned stream before returning a
            # normal failure. If it cannot prove that drain, it quarantines
            # the domain and this storage must remain unreachable until
            # worker/device teardown; ordinary abort could otherwise free
            # storage beneath unknown work.
            with ownership._lock:
                ownership.writer = False
                if ownership.domain.quarantined:
                    ownership.state = "QUARANTINED_STORAGE"
                else:
                    try:
                        drained = ownership.domain.claim_drained_failure(
                            sequence=borrow.sequence,
                        )
                    except BaseException:
                        ownership.state = "QUARANTINED_STORAGE"
                    else:
                        ownership.latest_fence = drained
                        ownership.latest_sequence = borrow.sequence
                        ownership.state = "ABORT_ONLY"
            raise
        try:
            ownership.domain.validate_terminal(
                result.completion_fence, expected_sequence=borrow.sequence,
            )
            with ownership._lock:
                ownership.latest_fence = result.completion_fence
                ownership.latest_sequence = borrow.sequence
            if result.value is not None:
                with ownership._lock:
                    ownership.state = "ABORT_ONLY"
                raise ResidentCandidateError("candidate write must return None")
            # The mutable Python fence object remains authority-private. A
            # production boundary still needs an opaque registry capability;
            # callers must never receive the proof object itself.
            with ownership._lock:
                ownership.state = "OPEN"
            return None
        except BaseException:
            with ownership._lock:
                if ownership.state == "EXECUTING":
                    # A returned-but-unverifiable frontier must never be
                    # released using the preceding fence.
                    ownership.state = "QUARANTINED_STORAGE"
                elif ownership.state == "OPEN":
                    # Defensive: do not leave a failed operation sealable.
                    ownership.state = "ABORT_ONLY"
                ownership.writer = False
            raise
        finally:
            with ownership._lock:
                ownership.writer = False

    def seal(self, *, authority: object) -> _ResidentCandidateDescriptor:
        ownership = self._ownership
        ownership._require_authority(authority)
        with ownership._lock:
            if ownership.state != "OPEN" or ownership.writer:
                raise ResidentCandidateError("candidate is not sealable")
            # Close admission before sampling the terminal frontier. Otherwise
            # a writer could install a newer, incomplete fence while seal waits
            # for the preceding one.
            ownership.state = "SEALING"
        # The authority, not request code, selected the stream and minted this
        # frontier. Waiting here makes payload/version sealing deterministic.
        try:
            ownership._wait_latest()
        except BaseException:
            with ownership._lock:
                if ownership.state == "SEALING":
                    ownership.state = (
                        "QUARANTINED_STORAGE"
                        if ownership.domain.quarantined else "OPEN"
                    )
            raise
        try:
            with ownership._lock:
                if ownership.state != "SEALING" or ownership.writer:
                    raise ResidentCandidateError("candidate is not sealable")
                view, lease = ownership._validate_live_locked()
                payload_digest, semantic, semantic_storage = (
                    ownership._payload_facts_locked()
                )
                if (
                    semantic_storage != lease.nbytes
                    or semantic_storage != view.root.resident_bytes
                ):
                    raise ResidentCandidateError(
                        "candidate quota differs from semantic storage bytes"
                    )
                content_root = _digest(
                    b"djinn/receiver-owned-data-root/v1",
                    {
                        "base": ownership.base_root.content_root,
                        "request_commitment": ownership.request_commitment,
                        "payload": payload_digest,
                    },
                )
                root = TensorHeapRoot(
                    TENSOR_HEAP_SCHEMA, ownership.base_root.version + 1,
                    content_root, ownership.base_root.logical_names,
                    semantic_storage,
                )
                sealed_view = _heap_view(
                    root=root, segments=view.segments,
                    tensor_versions={
                        name: tuple(int(tensor._version) for tensor in segments)
                        for name, segments in view.segments.items()
                    },
                )
                ownership.view = sealed_view
                versions = MappingProxyType(dict(sealed_view.tensor_versions))
                lease_digest = hashlib.sha256(
                    lease.token.encode("ascii")
                ).hexdigest()
                body = _ResidentCandidateDescriptor._body(
                    base_root_digest=ownership.base_root.content_root,
                    root=root,
                    device=str(next(iter(view.segments.values()))[0].device),
                    semantic_bytes=semantic,
                    semantic_storage_bytes=semantic_storage,
                    request_commitment=ownership.request_commitment,
                    payload_digest=payload_digest,
                    lease_token_digest=lease_digest,
                )
                descriptor = _ResidentCandidateDescriptor(
                    base_root_digest=ownership.base_root.content_root,
                    root=root,
                    device=str(next(iter(view.segments.values()))[0].device),
                    semantic_bytes=semantic,
                    semantic_storage_bytes=semantic_storage,
                    request_commitment=ownership.request_commitment,
                    payload_digest=payload_digest,
                    lease_token_digest=lease_digest,
                    identity_digest=_digest(
                        b"djinn/receiver-owned-candidate/v1", body,
                    ),
                )
                ownership.descriptor = descriptor
                ownership.sealed_versions = versions
                ownership.state = "SEALED"
                return descriptor
        except BaseException:
            with ownership._lock:
                if ownership.state == "SEALING":
                    ownership.state = "OPEN"
            raise

    def handoff(self, *, authority: object) -> "_CandidatePublicationCustody":
        ownership = self._ownership
        ownership.validate_sealed(authority=authority)
        handle = _CandidatePublicationCustody(ownership)
        with ownership._lock:
            if ownership.state != "SEALED":
                raise ResidentCandidateError("candidate is not transferable")
            ownership.state = "HANDED_OFF"
        return handle

    def abort(self, *, authority: object) -> bool:
        return self._ownership.abort(
            authority=authority, role="CANDIDATE",
            allowed_states=frozenset({"OPEN", "SEALED", "ABORT_ONLY"}),
        )


class _CandidatePublicationCustody:
    """Authority-private handoff; retains the identical ownership record."""

    def __init__(self, ownership: _CandidateOwnership) -> None:
        self._ownership = ownership

    @property
    def descriptor(self) -> _ResidentCandidateDescriptor:
        with self._ownership._lock:
            if self._ownership.state != "HANDED_OFF":
                raise ResidentCandidateError("publication custody is inactive")
            assert self._ownership.descriptor is not None
            return self._ownership.descriptor

    def _view_for_publication(self, *, authority: object) -> TensorHeapView:
        self._ownership.validate_sealed(authority=authority)
        with self._ownership._lock:
            if self._ownership.state != "HANDED_OFF" or self._ownership.view is None:
                raise ResidentCandidateError("publication custody is inactive")
            return self._ownership.view

    def abort(self, *, authority: object) -> bool:
        return self._ownership.abort(
            authority=authority, role="CUSTODY",
            allowed_states=frozenset({"HANDED_OFF"}),
        )


class _ResidentCandidateFactory:
    """Receiver authority that creates fresh candidates from a current schema."""

    def __init__(
        self, *, authority: object,
        execution_domain: SingleStreamExecutionDomain,
    ) -> None:
        if authority is None:
            raise ValueError("candidate factory requires an authority")
        if not isinstance(execution_domain, SingleStreamExecutionDomain):
            raise ValueError("candidate factory requires an execution domain")
        self._authority = authority
        self._domain = execution_domain
        self._device = execution_domain.device
        self._quarantine_lock = threading.Lock()
        self._quarantined_allocations: list[
            tuple[ResourceLease, Mapping[str, torch.Tensor] | None]
        ] = []
        self._cleanup_failures: list[
            tuple[ResourceLease, Mapping[str, torch.Tensor] | None]
        ] = []

    def _retain_quarantined(
        self, *, lease: ResourceLease,
        tensors: Mapping[str, torch.Tensor] | None,
    ) -> None:
        # This is deliberately a leak-until-teardown record. Releasing either
        # the references or charge after an unprovable stream frontier could
        # permit allocator reuse under still-running device work.
        with self._quarantine_lock:
            self._quarantined_allocations.append((lease, tensors))

    def _quarantine_count(self) -> int:
        with self._quarantine_lock:
            return len(self._quarantined_allocations)

    def _retain_cleanup_failure(
        self, *, lease: ResourceLease,
        tensors: Mapping[str, torch.Tensor] | None,
    ) -> None:
        with self._quarantine_lock:
            self._cleanup_failures.append((lease, tensors))

    def create(
        self, *, base: TensorHeapView, lease: ResourceLease,
        request_commitment: str,
    ) -> _ReceiverOwnedCandidate:
        _hex_digest(request_commitment, field="request commitment")
        schema = _require_dense_schema(base)
        if any(tensor.device != self._device for _, tensor in schema):
            raise ResidentCandidateError("candidate base occupies another device")
        if lease.category != "candidate":
            raise ResidentCandidateError("candidate quota has the wrong category")
        expected_bytes = sum(
            int(tensor.numel() * tensor.element_size()) for _, tensor in schema
        )
        if lease.nbytes != expected_bytes:
            raise ResidentCandidateError("candidate quota differs from semantic bytes")
        lease.ledger.validate_active(lease)

        # Rotate the caller capability before allocating. From this point the
        # receiver owns both the reservation and every possible allocation
        # outcome; another copy of the caller token cannot create an
        # uncharged interval by racing release against clone submission.
        # Allocate this authority-owned container outside the admitted call so
        # partial and complete clone results remain strongly reachable even if
        # terminal-event recording fails after the callback returns.
        owned_tensors: dict[str, torch.Tensor] = {}
        tensors: Mapping[str, torch.Tensor] | None = owned_tensors
        work_entered = False
        adopted = lease.ledger.adopt(
            lease, owner="resident-candidate/receiver-owned",
        )
        try:
            # Receiver-owned copy-on-write storage. Allocation and
            # initialization execute on the receiver stream. Unmodified fields
            # therefore retain committed values; partial updates cannot zero
            # state. Drain the exact initialization frontier before any
            # fallible ownership construction or capability rollback.
            borrow = self._domain.acquire()

            def initialize() -> None:
                nonlocal work_entered
                work_entered = True
                for name, tensor in schema:
                    owned_tensors[name] = tensor.clone(
                        memory_format=torch.contiguous_format,
                    )
                return None

            initialized = borrow.execute(initialize)
            self._domain.wait_terminal(
                initialized.completion_fence, expected_sequence=borrow.sequence,
            )
            if _unique_nbytes(tuple(tensors.values())) != expected_bytes:
                raise ResidentCandidateError(
                    "receiver allocation has unexpected padding"
                )
            if {
                _storage_key(tensor) for tensor in tensors.values()
            } & {
                _storage_key(tensor) for _, tensor in schema
            }:
                raise ResidentCandidateError(
                    "receiver candidate aliases committed Data"
                )
            root = TensorHeapRoot(
                TENSOR_HEAP_SCHEMA, base.root.version + 1,
                "0" * 64, base.root.logical_names, expected_bytes,
            )
            view = _heap_view(
                root=root,
                segments={name: (tensors[name],) for name in sorted(tensors)},
                tensor_versions={
                    name: (int(tensors[name]._version),)
                    for name in sorted(tensors)
                },
            )
            ownership = _CandidateOwnership(
                authority=self._authority, base=base, view=view,
                lease=adopted, request_commitment=request_commitment,
                domain=self._domain,
                latest_fence=initialized.completion_fence,
                latest_sequence=borrow.sequence,
            )
            return _ReceiverOwnedCandidate(ownership)
        except BaseException:
            if work_entered and self._domain.quarantined:
                self._retain_quarantined(lease=adopted, tensors=tensors)
            else:
                # No work was submitted, or the exact submitted frontier was
                # synchronously drained. Restoring the original token is then
                # safe and leaves construction retryable.
                try:
                    adopted.ledger.rollback_adoption(adopted, original=lease)
                except BaseException:
                    # A rollback implementation fault before its sole map
                    # assignment leaves the adopted capability active. Retain
                    # an exact cleanup record rather than losing authority on
                    # stack unwind. If rollback assigned and then raised, the
                    # adopted token is already inactive and the caller token
                    # is the live retry capability.
                    try:
                        adopted.ledger.validate_active(adopted)
                    except ResourceAdmissionError:
                        pass
                    else:
                        self._retain_cleanup_failure(
                            lease=adopted, tensors=tensors,
                        )
                    raise
            raise


# This seam is intentionally absent from the package-root API. Runtime wiring
# may import private names only after the ownership and publication gates pass.
__all__: list[str] = []
