"""Private resident-root ownership kernel.

This module is an isolated T3.5 vertical slice.  It deliberately does not
modify :mod:`authority`, :mod:`tensor_heap`, or the resource ledger during
publication.  A public descriptor contains no tensors or live capabilities;
the private live root owns both the sealed TensorHeap view and its exact
resource lease until retirement is safe.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import secrets
import threading
from djinn.tensor_process.publication import ReceiptEntry, ReceiptLedgerRoot
from djinn.tensor_process.resources import ResourceLease
from djinn.tensor_process.state_engine import CompletionFence
from djinn.tensor_process.tensor_heap import TensorHeapRoot, TensorHeapView
from djinn.tensor_process.tensor_heap import _unique_nbytes


class ResidentRootError(RuntimeError):
    pass


class ResidentRootCrash(ResidentRootError):
    pass


def _hex_digest(value: str, *, field_name: str) -> str:
    if type(value) is not str or len(value) != 64:
        raise ResidentRootError(f"{field_name} must be SHA-256 hex")
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        raise ResidentRootError(f"{field_name} must be SHA-256 hex") from exc
    if value != value.lower():
        raise ResidentRootError(f"{field_name} must be canonical lowercase hex")
    return value


def _digest(domain: bytes, body: object) -> str:
    encoded = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(domain + b"\0" + encoded).hexdigest()


def _view_device(view: TensorHeapView) -> str:
    devices = {
        str(tensor.device)
        for segments in view.segments.values() for tensor in segments
    }
    if len(devices) != 1:
        raise ResidentRootError("resident view must occupy exactly one device")
    return next(iter(devices))


def _validate_view(view: TensorHeapView) -> None:
    """Recompute the physical facts which a caller-supplied root could forge."""

    if not isinstance(view, TensorHeapView):
        raise ResidentRootError("resident Data requires TensorHeapView")
    if set(view.segments) != set(view.root.logical_names):
        raise ResidentRootError("resident Data names differ from its root")
    if set(view.tensor_versions) != set(view.root.logical_names):
        raise ResidentRootError("resident Data versions differ from its root")
    tensors = tuple(
        tensor for segments in view.segments.values() for tensor in segments
    )
    if not tensors:
        raise ResidentRootError("resident Data view is empty")
    actual = _unique_nbytes(tensors)
    if actual != view.root.resident_bytes:
        raise ResidentRootError("resident Data root underreports physical storage")
    for name in view.root.logical_names:
        view.read(name)


@dataclass(frozen=True)
class ResidentResourceDescriptor:
    """Non-authoritative description of one root-owned reservation."""

    token_digest: str
    nbytes: int

    @classmethod
    def from_lease(cls, lease: ResourceLease) -> "ResidentResourceDescriptor":
        if not isinstance(lease, ResourceLease):
            raise ResidentRootError("resident resource requires a live lease")
        return cls(
            token_digest=hashlib.sha256(lease.token.encode("ascii")).hexdigest(),
            nbytes=lease.nbytes,
        )

    def __post_init__(self) -> None:
        _hex_digest(self.token_digest, field_name="resource token digest")
        if type(self.nbytes) is not int or self.nbytes < 0:
            raise ResidentRootError("resource bytes must be a non-negative exact int")


@dataclass(frozen=True)
class ResidentRootDescriptor:
    """Public immutable value; contains no Tensor or ResourceLease."""

    process_id: str
    process_generation: int
    worker_epoch: str
    placement_epoch: int
    process_image_digest: str
    program_digest: str
    data_root: TensorHeapRoot
    logical_versions: tuple[tuple[str, int], ...]
    receipt_root: ReceiptLedgerRoot
    resource: ResidentResourceDescriptor
    lifecycle_state: str
    previous_identity: str
    transition_digest: str
    identity_digest: str

    @staticmethod
    def _body(
        *, process_id: str, process_generation: int, worker_epoch: str,
        placement_epoch: int, process_image_digest: str, program_digest: str,
        data_root: TensorHeapRoot, versions: tuple[tuple[str, int], ...],
        receipt_root: ReceiptLedgerRoot, resource: ResidentResourceDescriptor,
        lifecycle_state: str, previous_identity: str, transition_digest: str,
    ) -> dict[str, object]:
        return {
            "process_id": process_id,
            "process_generation": process_generation,
            "worker_epoch": worker_epoch,
            "placement_epoch": placement_epoch,
            "process_image_digest": process_image_digest,
            "program_digest": program_digest,
            "data_root": {
                "schema": data_root.schema,
                "version": data_root.version,
                "content_root": data_root.content_root,
                "logical_names": list(data_root.logical_names),
                "resident_bytes": data_root.resident_bytes,
            },
            "logical_versions": list(versions),
            "receipt_root": receipt_root.digest,
            "resource": {
                "token_digest": resource.token_digest,
                "nbytes": resource.nbytes,
            },
            "lifecycle_state": lifecycle_state,
            "previous_identity": previous_identity,
            "transition_digest": transition_digest,
        }

    @classmethod
    def build(
        cls, *, process_id: str, process_generation: int, worker_epoch: str,
        placement_epoch: int, process_image_digest: str, program_digest: str,
        data_root: TensorHeapRoot, receipt_root: ReceiptLedgerRoot,
        resource: ResidentResourceDescriptor, lifecycle_state: str = "RESIDENT",
        previous_identity: str = "", transition_digest: str = "",
    ) -> "ResidentRootDescriptor":
        if type(process_id) is not str or not process_id:
            raise ResidentRootError("process_id is required")
        if type(process_generation) is not int or process_generation < 0:
            raise ResidentRootError("process generation is invalid")
        if type(worker_epoch) is not str or not worker_epoch:
            raise ResidentRootError("worker epoch is required")
        if type(placement_epoch) is not int or placement_epoch < 0:
            raise ResidentRootError("placement epoch is invalid")
        _hex_digest(process_image_digest, field_name="process image digest")
        _hex_digest(program_digest, field_name="program digest")
        if lifecycle_state != "RESIDENT":
            raise ResidentRootError("training root must remain RESIDENT")
        if previous_identity:
            _hex_digest(previous_identity, field_name="previous identity")
        if transition_digest:
            _hex_digest(transition_digest, field_name="transition digest")
        if not isinstance(data_root, TensorHeapRoot):
            raise ResidentRootError("resident root requires TensorHeapRoot")
        if not isinstance(receipt_root, ReceiptLedgerRoot):
            raise ResidentRootError("resident root requires ReceiptLedgerRoot")
        if not isinstance(resource, ResidentResourceDescriptor):
            raise ResidentRootError("resident root requires resource descriptor")
        versions = tuple((name, data_root.version) for name in data_root.logical_names)
        body = cls._body(
            process_id=process_id, process_generation=process_generation,
            worker_epoch=worker_epoch, placement_epoch=placement_epoch,
            process_image_digest=process_image_digest,
            program_digest=program_digest, data_root=data_root,
            versions=versions, receipt_root=receipt_root, resource=resource,
            lifecycle_state=lifecycle_state, previous_identity=previous_identity,
            transition_digest=transition_digest,
        )
        return cls(
            process_id=process_id,
            process_generation=process_generation,
            worker_epoch=worker_epoch,
            placement_epoch=placement_epoch,
            process_image_digest=process_image_digest,
            program_digest=program_digest,
            data_root=data_root,
            logical_versions=versions,
            receipt_root=receipt_root,
            resource=resource,
            lifecycle_state=lifecycle_state,
            previous_identity=previous_identity,
            transition_digest=transition_digest,
            identity_digest=_digest(b"djinn/resident-root-descriptor/v1", body),
        )

    def __post_init__(self) -> None:
        if type(self.process_id) is not str or not self.process_id:
            raise ResidentRootError("process_id is required")
        if type(self.process_generation) is not int or self.process_generation < 0:
            raise ResidentRootError("process generation is invalid")
        if type(self.worker_epoch) is not str or not self.worker_epoch:
            raise ResidentRootError("worker epoch is required")
        if type(self.placement_epoch) is not int or self.placement_epoch < 0:
            raise ResidentRootError("placement epoch is invalid")
        _hex_digest(self.process_image_digest, field_name="process image digest")
        _hex_digest(self.program_digest, field_name="program digest")
        if self.lifecycle_state != "RESIDENT":
            raise ResidentRootError("training root must remain RESIDENT")
        if self.previous_identity:
            _hex_digest(self.previous_identity, field_name="previous identity")
        if self.transition_digest:
            _hex_digest(self.transition_digest, field_name="transition digest")
        if not isinstance(self.data_root, TensorHeapRoot):
            raise ResidentRootError("resident root requires TensorHeapRoot")
        if not isinstance(self.receipt_root, ReceiptLedgerRoot):
            raise ResidentRootError("resident root requires ReceiptLedgerRoot")
        if not isinstance(self.resource, ResidentResourceDescriptor):
            raise ResidentRootError("resident root requires resource descriptor")
        versions = tuple(
            (name, self.data_root.version) for name in self.data_root.logical_names
        )
        if self.logical_versions != versions:
            raise ResidentRootError("resident logical versions changed")
        body = self._body(
            process_id=self.process_id, process_generation=self.process_generation,
            worker_epoch=self.worker_epoch, placement_epoch=self.placement_epoch,
            process_image_digest=self.process_image_digest,
            program_digest=self.program_digest,
            data_root=self.data_root, versions=versions,
            receipt_root=self.receipt_root, resource=self.resource,
            lifecycle_state=self.lifecycle_state,
            previous_identity=self.previous_identity,
            transition_digest=self.transition_digest,
        )
        if self.identity_digest != _digest(
            b"djinn/resident-root-descriptor/v1", body,
        ):
            raise ResidentRootError("resident descriptor digest changed")


@dataclass(frozen=True)
class _ExpectedResidentRoot:
    descriptor_digest: str
    capability_nonce_digest: str


class _LiveResidentRoot:
    """Sole private owner of one generation's view and live lease."""

    def __init__(
        self, *, descriptor: ResidentRootDescriptor, view: TensorHeapView,
        lease: ResourceLease, state: str,
        predecessor: "_LiveResidentRoot | None" = None,
    ) -> None:
        if state not in {"PREPARED", "ACTIVE"}:
            raise ResidentRootError("invalid initial resident-root state")
        _validate_view(view)
        if view.root != descriptor.data_root:
            raise ResidentRootError("resident view differs from descriptor")
        if ResidentResourceDescriptor.from_lease(lease) != descriptor.resource:
            raise ResidentRootError("resident lease differs from descriptor")
        if lease.nbytes != view.root.resident_bytes:
            raise ResidentRootError("resident lease differs from exact Data bytes")
        lease.ledger.validate_active(lease)
        self.descriptor = descriptor
        self._view: TensorHeapView | None = view
        self._lease: ResourceLease | None = lease
        self._state = state
        self._nonce = secrets.token_hex(32)
        self._host_pins = 0
        self._frontier: list[CompletionFence] = []
        self._predecessor = predecessor
        self._lock = threading.RLock()

    @property
    def expectation(self) -> _ExpectedResidentRoot:
        return _ExpectedResidentRoot(
            self.descriptor.identity_digest,
            hashlib.sha256(self._nonce.encode("ascii")).hexdigest(),
        )

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def host_pins(self) -> int:
        with self._lock:
            return self._host_pins

    def _matches(self, expected: _ExpectedResidentRoot) -> bool:
        return expected == self.expectation

    def _pin(self) -> "SnapshotReadLease":
        with self._lock:
            if self._state in {"RELEASE_PENDING", "RETIRED", "ABORTED"}:
                raise ResidentRootError("retired root may not acquire readers")
            _validate_view(self._borrow_view())
            self._host_pins += 1
        return SnapshotReadLease(self)

    def _borrow_view(self) -> TensorHeapView:
        with self._lock:
            if self._state not in {"ACTIVE", "PREPARED"} or self._view is None:
                raise ResidentRootError("resident Data is unavailable")
            return self._view

    def _release_pin(self, fence: CompletionFence) -> None:
        if not isinstance(fence, CompletionFence):
            raise ResidentRootError("reader close requires CompletionFence")
        with self._lock:
            if self._host_pins <= 0:
                raise ResidentRootError("resident reader accounting underflow")
            # Register device lifetime before making the host pin disappear.
            self._frontier.append(fence)
            self._host_pins -= 1

    def _abort_prepared(self) -> None:
        with self._lock:
            if self._state == "ABORTED":
                return
            if self._state not in {"PREPARED", "RELEASE_PENDING"}:
                raise ResidentRootError("only a prepared root may abort")
            lease = self._lease
            if self._state == "PREPARED":
                self._view = None
                self._predecessor = None
                self._state = "RELEASE_PENDING"
        if lease is None:
            raise ResidentRootError("prepared root lost its resource lease")
        # Retain only the capability if release raises. Candidate tensors are
        # already unreachable from the authority, so capacity cannot become
        # free before its corresponding references are dropped.
        lease.ledger.release(lease)
        with self._lock:
            self._lease = None
            self._state = "ABORTED"

    def try_retire(self, *, wait: bool = False) -> bool:
        """Release quota only after host pins and registered fences drain."""

        with self._lock:
            if self._state == "RETIRED":
                return False
            if self._state == "RELEASE_PENDING":
                lease = self._lease
                frontier = ()
            elif self._state not in {"ACTIVE", "PREPARED"} or self._host_pins:
                return False
            else:
                lease = None
                frontier = tuple(self._frontier)
        if wait:
            for fence in frontier:
                fence.wait()
        if any(not fence.complete for fence in frontier):
            return False
        if lease is None:
            with self._lock:
                if self._state not in {"ACTIVE", "PREPARED"} or self._host_pins:
                    return False
                if any(not fence.complete for fence in self._frontier):
                    return False
                lease = self._lease
                # Drop the only authority-owned tensor references before
                # reporting their reservation free.
                self._view = None
                self._frontier = []
                self._state = "RELEASE_PENDING"
        if lease is None:
            raise ResidentRootError("retiring root lost its resource lease")
        try:
            lease.ledger.release(lease)
        except BaseException:
            # Quota remains conservatively charged and retryable.
            raise
        # False is an idempotent cleanup retry for this private capability.
        with self._lock:
            self._lease = None
            self._state = "RETIRED"
        return True


class SnapshotReadLease:
    """Linear reader pin. The TensorHeap view remains authority-private."""

    def __init__(self, root: _LiveResidentRoot) -> None:
        self._root: _LiveResidentRoot | None = root
        self._closed = False

    @property
    def descriptor(self) -> ResidentRootDescriptor:
        if self._closed or self._root is None:
            raise ResidentRootError("snapshot read lease is closed")
        return self._root.descriptor

    def _view_for_trusted_executor(self) -> TensorHeapView:
        if self._closed or self._root is None:
            raise ResidentRootError("snapshot read lease is closed")
        return self._root._borrow_view()

    def close(self, *, completion_fence: CompletionFence) -> None:
        if self._closed or self._root is None:
            raise ResidentRootError("snapshot read lease was already closed")
        root = self._root
        root._release_pin(completion_fence)
        self._root = None
        self._closed = True


class _SealedResidentCandidate:
    """Linear sealed candidate; live fields are scrubbed on handoff."""

    def __init__(
        self, *, expected: _ExpectedResidentRoot, program_digest: str,
        contract_digest: str, request_id: str, request_digest: str,
        request_commitment: str, receipt: ReceiptEntry,
        view: TensorHeapView, lease: ResourceLease,
        completion_fence: CompletionFence, binding_digest: str,
    ) -> None:
        self.expected = expected
        self.program_digest = program_digest
        self.contract_digest = contract_digest
        self.request_id = request_id
        self.request_digest = request_digest
        self.request_commitment = request_commitment
        self.receipt = receipt
        self._view: TensorHeapView | None = view
        self._lease: ResourceLease | None = lease
        self.completion_fence = completion_fence
        self._sealed_fence = completion_fence
        self.binding_digest = binding_digest
        self.state = "SEALED"

    def _transfer(self) -> None:
        if self.state != "SEALED" or self._view is None or self._lease is None:
            raise ResidentRootError("sealed candidate is not transferable")
        self._view = None
        self._lease = None
        self.state = "TRANSFERRED"

    def _abort(self) -> None:
        if self.state not in {"SEALED", "RELEASE_PENDING"} or self._lease is None:
            raise ResidentRootError("sealed candidate is not abortable")
        lease = self._lease
        if self.state == "SEALED":
            self._view = None
            self.state = "RELEASE_PENDING"
        lease.ledger.release(lease)
        self._lease = None
        self.state = "ABORTED"


class _PreparedResidentPublication:
    """Linear publication value which never retains the old live root."""

    def __init__(
        self, *, expected: _ExpectedResidentRoot,
        successor: _LiveResidentRoot, receipt: ReceiptEntry,
        completion_fence: CompletionFence, candidate_binding_digest: str,
    ) -> None:
        self.expected = expected
        self._successor: _LiveResidentRoot | None = successor
        self.successor_identity_digest = successor.descriptor.identity_digest
        self.receipt = receipt
        self.completion_fence = completion_fence
        self.candidate_binding_digest = candidate_binding_digest
        self.state = "PREPARED"

    def _consume(self) -> _LiveResidentRoot:
        if self.state == "PUBLISHED":
            raise ResidentRootError("prepared publication was already consumed")
        if self.state != "PREPARED" or self._successor is None:
            raise ResidentRootError("prepared publication is not consumable")
        successor = self._successor
        self._successor = None
        self.state = "PUBLISHED"
        return successor

    def _abort(self) -> None:
        if self.state != "PREPARED" or self._successor is None:
            raise ResidentRootError("prepared publication is not abortable")
        self._successor._abort_prepared()
        self._successor = None
        self.state = "ABORTED"


class ResidentRootKernel:
    """One authority cell whose publication is exactly one root-pointer swap."""

    def __init__(
        self, *, process_id: str, process_generation: int,
        worker_epoch: str, placement_epoch: int, process_image_digest: str,
        program_digest: str, initial_view: TensorHeapView,
        initial_lease: ResourceLease, max_receipt_entries: int = 64,
        max_receipt_payload_bytes: int = 1 << 20,
        allow_raw_candidate_fixture: bool = False,
    ) -> None:
        _validate_view(initial_view)
        if type(allow_raw_candidate_fixture) is not bool:
            raise ResidentRootError("raw candidate fixture flag must be bool")
        if max_receipt_entries <= 0 or max_receipt_payload_bytes < 0:
            raise ResidentRootError("resident receipt bounds are invalid")
        ledger = initial_lease.ledger
        adopted = ledger.adopt(
            initial_lease, owner=f"resident-root/{process_id}/initial",
        )
        try:
            resource = ResidentResourceDescriptor.from_lease(adopted)
            descriptor = ResidentRootDescriptor.build(
                process_id=process_id, process_generation=process_generation,
                worker_epoch=worker_epoch, placement_epoch=placement_epoch,
                process_image_digest=process_image_digest,
                program_digest=program_digest, data_root=initial_view.root,
                receipt_root=ReceiptLedgerRoot.empty(), resource=resource,
            )
            current = _LiveResidentRoot(
                descriptor=descriptor, view=initial_view,
                lease=adopted, state="ACTIVE",
            )
        except BaseException:
            ledger.rollback_adoption(adopted, original=initial_lease)
            raise
        self._current = current
        self._ledger = ledger
        self._device = _view_device(initial_view)
        self._sealed_candidate: _SealedResidentCandidate | None = None
        self._pending: _PreparedResidentPublication | None = None
        self._fresh_writer: object | None = None
        self._max_receipt_entries = max_receipt_entries
        self._max_receipt_payload_bytes = max_receipt_payload_bytes
        self._allow_raw_candidate_fixture = allow_raw_candidate_fixture
        self._lock = threading.RLock()

    @property
    def current_descriptor(self) -> ResidentRootDescriptor:
        with self._lock:
            return self._current.descriptor

    def acquire_read(self) -> SnapshotReadLease:
        with self._lock:
            return self._current._pin()

    def begin_fresh_transition(self) -> tuple[object, SnapshotReadLease]:
        """Atomically reserve the sole writer and pin its exact source root."""

        with self._lock:
            self._settle_published_locked()
            if (
                self._fresh_writer is not None or self._pending is not None
                or self._sealed_candidate is not None
            ):
                raise ResidentRootError("resident root already has a writer")
            if self._current._predecessor is not None:
                raise ResidentRootError(
                    "hard two-image mode waits for predecessor retirement"
                )
            token = object()
            pin = self._current._pin()
            self._fresh_writer = token
            return token, pin

    def cancel_fresh_transition(self, token: object) -> None:
        with self._lock:
            if self._fresh_writer is not token:
                raise ResidentRootError("fresh writer capability is not active")
            self._fresh_writer = None

    def _settle_published_locked(self) -> None:
        """Scrub a published capability outside the linearization interval."""

        prepared = self._pending
        if (
            prepared is None
            or prepared.successor_identity_digest
            != self._current.descriptor.identity_digest
        ):
            return
        if prepared.state == "PREPARED" and prepared._successor is not None:
            prepared._consume()
        elif prepared.state != "PUBLISHED":
            prepared._successor = None
            prepared.state = "PUBLISHED"
        self._pending = None

    def seal_candidate(
        self, *, request_id: str, request_digest: str,
        request_commitment: str, program_digest: str, contract_digest: str,
        view: TensorHeapView, lease: ResourceLease,
        receipt_payload: bytes, completion_fence: CompletionFence,
    ) -> _SealedResidentCandidate:
        """Test-fixture raw intake; production must transfer opaque custody."""

        if not self._allow_raw_candidate_fixture:
            raise ResidentRootError("raw resident candidate intake is disabled")
        return self._seal_candidate(
            request_id=request_id, request_digest=request_digest,
            request_commitment=request_commitment,
            program_digest=program_digest, contract_digest=contract_digest,
            view=view, lease=lease, receipt_payload=receipt_payload,
            completion_fence=completion_fence,
        )

    def _seal_candidate(
        self, *, request_id: str, request_digest: str,
        request_commitment: str, program_digest: str, contract_digest: str,
        view: TensorHeapView, lease: ResourceLease,
        receipt_payload: bytes, completion_fence: CompletionFence,
    ) -> _SealedResidentCandidate:
        with self._lock:
            self._settle_published_locked()
            current = self._current
            if self._pending is not None or self._sealed_candidate is not None:
                raise ResidentRootError("resident root already has an unpublished candidate")
            if program_digest != current.descriptor.program_digest:
                raise ResidentRootError("candidate program differs from resident process")
            _hex_digest(request_digest, field_name="request digest")
            _hex_digest(request_commitment, field_name="request commitment")
            _hex_digest(contract_digest, field_name="contract digest")
            _validate_view(view)
            if _view_device(view) != self._device:
                raise ResidentRootError("candidate Data moved to another device")
            if lease.ledger is not self._ledger:
                raise ResidentRootError("candidate resource uses another ledger")
            if lease.category != "candidate":
                raise ResidentRootError("candidate resource category is not stable")
            if view.root.version != current.descriptor.data_root.version + 1:
                raise ResidentRootError("candidate Data version is not consecutive")
            if view.root.logical_names != current.descriptor.data_root.logical_names:
                raise ResidentRootError("candidate Data names changed")
            if not isinstance(completion_fence, CompletionFence):
                raise ResidentRootError("candidate requires CompletionFence")
            if not completion_fence.complete:
                raise ResidentRootError("candidate completion fence is incomplete")
            if lease.nbytes != view.root.resident_bytes:
                raise ResidentRootError("candidate lease differs from exact Data bytes")
            lease.ledger.validate_active(lease)
            receipt = ReceiptEntry.build(
                request_id=request_id,
                request_digest=request_digest,
                payload=receipt_payload,
            )
            for prior in current.descriptor.receipt_root.entries:
                if prior.request_id == request_id:
                    raise ResidentRootError("request_id already has a receipt")
            adopted = lease.ledger.adopt(
                lease, owner=f"resident-root/{current.descriptor.process_id}/candidate",
            )
            try:
                body = {
                    "expected": current.descriptor.identity_digest,
                    "expected_nonce": current.expectation.capability_nonce_digest,
                    "program": program_digest,
                    "contract": contract_digest,
                    "request_id": request_id,
                    "request_digest": request_digest,
                    "request_commitment": request_commitment,
                    "candidate_root": view.root.content_root,
                    "candidate_version": view.root.version,
                    "candidate_resource": ResidentResourceDescriptor.from_lease(adopted).__dict__,
                    "receipt_payload": receipt.payload_digest,
                }
                candidate = _SealedResidentCandidate(
                    expected=current.expectation,
                    program_digest=program_digest,
                    contract_digest=contract_digest,
                    request_id=request_id, request_digest=request_digest,
                    request_commitment=request_commitment, receipt=receipt,
                    view=view, lease=adopted,
                    completion_fence=completion_fence,
                    binding_digest=_digest(
                        b"djinn/sealed-resident-candidate/v1", body,
                    ),
                )
            except BaseException:
                adopted.ledger.rollback_adoption(adopted, original=lease)
                raise
            self._sealed_candidate = candidate
            return candidate

    def accept_fresh_candidate(self, custody: object) -> _SealedResidentCandidate:
        """Consume one opaque fresh-output custody object.

        The concrete type is imported lazily to keep the root kernel independent
        of training execution. No raw view, lease, or fence appears in the
        production-facing method signature.
        """

        from djinn.tensor_process.fresh_training_transition import (
            _FreshOutputCustody,
        )

        if not isinstance(custody, _FreshOutputCustody):
            raise ResidentRootError("fresh candidate custody type is invalid")
        with self._lock:
            if self._fresh_writer is not custody._writer_token:
                raise ResidentRootError("fresh writer capability is not active")
        material = custody._borrow_for_resident_root(root=self)
        candidate = self._seal_candidate(**material)
        try:
            custody._mark_transferred(root=self)
        except BaseException:
            if custody.state != "TRANSFERRED":
                # Adoption rotated the caller's lease. Roll it back through
                # the root-owned candidate before scrubbing stale references.
                self.abort_candidate(candidate)
                custody._mark_root_rejected(root=self)
                with self._lock:
                    if self._fresh_writer is not custody._writer_token:
                        raise ResidentRootError(
                            "fresh writer capability changed during rejection"
                        )
                    self._fresh_writer = None
                raise
            # Transfer-then-raise is success: the caller has already scrubbed
            # its material and the root is the sole live owner.
        with self._lock:
            if self._fresh_writer is not custody._writer_token:
                raise ResidentRootError("fresh writer capability changed")
            self._fresh_writer = None
        return candidate

    def prepare_publication(
        self, candidate: _SealedResidentCandidate,
    ) -> _PreparedResidentPublication:
        if not isinstance(candidate, _SealedResidentCandidate):
            raise ResidentRootError("publication requires sealed resident candidate")
        with self._lock:
            if self._pending is not None:
                raise ResidentRootError("resident root already has a pending publication")
            if self._sealed_candidate is not candidate or candidate.state != "SEALED":
                raise ResidentRootError("sealed candidate capability is not active")
            current = self._current
            if not current._matches(candidate.expected):
                raise ResidentRootError("candidate targets a stale resident root")
            view = candidate._view
            lease = candidate._lease
            if view is None or lease is None:
                raise ResidentRootError("sealed candidate lost its live resources")
            _validate_view(view)
            lease.ledger.validate_active(lease)
            if not candidate.completion_fence.complete:
                raise ResidentRootError("candidate completion fence became incomplete")
            if candidate.completion_fence is not candidate._sealed_fence:
                raise ResidentRootError("candidate completion fence identity changed")
            body = {
                "expected": current.descriptor.identity_digest,
                "expected_nonce": current.expectation.capability_nonce_digest,
                "program": candidate.program_digest,
                "contract": candidate.contract_digest,
                "request_id": candidate.request_id,
                "request_digest": candidate.request_digest,
                "request_commitment": candidate.request_commitment,
                "candidate_root": view.root.content_root,
                "candidate_version": view.root.version,
                "candidate_resource": ResidentResourceDescriptor.from_lease(lease).__dict__,
                "receipt_payload": candidate.receipt.payload_digest,
            }
            if candidate.binding_digest != _digest(
                b"djinn/sealed-resident-candidate/v1", body,
            ):
                raise ResidentRootError("sealed candidate binding changed")
            receipts = current.descriptor.receipt_root.append(
                candidate.receipt,
                max_entries=self._max_receipt_entries,
                max_payload_bytes=self._max_receipt_payload_bytes,
            )
            resource = ResidentResourceDescriptor.from_lease(lease)
            descriptor = ResidentRootDescriptor.build(
                process_id=current.descriptor.process_id,
                process_generation=current.descriptor.process_generation,
                worker_epoch=current.descriptor.worker_epoch,
                placement_epoch=current.descriptor.placement_epoch,
                process_image_digest=current.descriptor.process_image_digest,
                program_digest=current.descriptor.program_digest,
                data_root=view.root,
                receipt_root=receipts,
                resource=resource,
                lifecycle_state=current.descriptor.lifecycle_state,
                previous_identity=current.descriptor.identity_digest,
                transition_digest=candidate.binding_digest,
            )
            successor = _LiveResidentRoot(
                descriptor=descriptor, view=view,
                lease=lease, state="PREPARED", predecessor=current,
            )
            prepared = _PreparedResidentPublication(
                expected=candidate.expected,
                successor=successor,
                receipt=candidate.receipt,
                completion_fence=candidate.completion_fence,
                candidate_binding_digest=candidate.binding_digest,
            )
            try:
                candidate._transfer()
                self._sealed_candidate = None
                self._pending = prepared
            except BaseException:
                if candidate.state == "TRANSFERRED":
                    # Ownership reached `prepared`; preserve that sole cleanup
                    # path even if the transfer raised after its state change.
                    self._sealed_candidate = None
                    self._pending = prepared
                raise
            return prepared

    def recover_transferred_candidate(
        self, candidate: _SealedResidentCandidate,
    ) -> _PreparedResidentPublication:
        """Recover the sole prepared owner after a transfer-then-raise cut."""

        with self._lock:
            prepared = self._pending
            if (
                candidate.state != "TRANSFERRED" or prepared is None
                or prepared.candidate_binding_digest != candidate.binding_digest
            ):
                raise ResidentRootError(
                    "transferred candidate has no recoverable publication"
                )
            return prepared

    def publish(
        self, prepared: _PreparedResidentPublication, *,
        fault_at: str | None = None,
    ) -> bytes:
        if not isinstance(prepared, _PreparedResidentPublication):
            raise ResidentRootError("resident publication capability is invalid")
        if fault_at not in {None, "before_pointer", "after_pointer"}:
            raise ResidentRootError("unknown resident publication fault cut")
        with self._lock:
            if (
                prepared.successor_identity_digest
                == self._current.descriptor.identity_digest
            ):
                payload = prepared.receipt.payload
                self._settle_published_locked()
                return payload
            if self._pending is not prepared or prepared.state != "PREPARED":
                raise ResidentRootError("resident publication capability is not active")
            old = self._current
            if not old._matches(prepared.expected):
                raise ResidentRootError("resident publication expected a stale root")
            successor = prepared._successor
            if successor is None:
                raise ResidentRootError("resident publication lost its successor")
            successor_lease = successor._lease
            if successor_lease is None:
                raise ResidentRootError("successor lost the candidate resource capability")
            successor_lease.ledger.validate_active(successor_lease)
            if not prepared.completion_fence.complete:
                raise ResidentRootError("successor completion fence became incomplete")
            _validate_view(old._borrow_view())
            _validate_view(successor._borrow_view())
            if successor.descriptor.previous_identity != old.descriptor.identity_digest:
                raise ResidentRootError("successor predecessor identity changed")
            if successor.descriptor.transition_digest != prepared.candidate_binding_digest:
                raise ResidentRootError("successor transition binding changed")
            expected_receipts = old.descriptor.receipt_root.append(
                prepared.receipt,
                max_entries=self._max_receipt_entries,
                max_payload_bytes=self._max_receipt_payload_bytes,
            )
            if successor.descriptor.receipt_root != expected_receipts:
                raise ResidentRootError("successor receipt transition is not exact")
            payload = prepared.receipt.payload
            if fault_at == "before_pointer":
                raise ResidentRootCrash("fault before resident-root pointer")

            # The literal, sole publication mutation. The successor already
            # owns its Data, receipt history and predecessor reclamation chain.
            self._current = successor
            if fault_at == "after_pointer":
                raise ResidentRootCrash("fault after resident-root pointer")
            return payload

    def abort(self, prepared: _PreparedResidentPublication) -> None:
        with self._lock:
            if (
                prepared.successor_identity_digest
                == self._current.descriptor.identity_digest
            ):
                self._settle_published_locked()
                raise ResidentRootError("resident publication was already published")
            if self._pending is not prepared:
                raise ResidentRootError("resident publication capability is not active")
            prepared._abort()
            self._pending = None

    def abort_candidate(self, candidate: _SealedResidentCandidate) -> None:
        """Release a sealed candidate which was never prepared."""

        with self._lock:
            if self._sealed_candidate is not candidate:
                raise ResidentRootError("sealed candidate capability is not active")
            candidate._abort()
            self._sealed_candidate = None

    def replay(self, *, request_id: str, request_digest: str) -> bytes | None:
        _hex_digest(request_digest, field_name="request digest")
        with self._lock:
            for entry in self._current.descriptor.receipt_root.entries:
                if entry.request_id != request_id:
                    continue
                if entry.request_digest != request_digest:
                    raise ResidentRootError("request_id collided with another request")
                return bytes(entry.payload)
            return None

    def reap(self, *, wait: bool = False) -> int:
        """Retire eligible historical roots; never touches the active root."""

        with self._lock:
            pairs = []
            child = self._current
            while child._predecessor is not None:
                pairs.append((child, child._predecessor))
                child = child._predecessor
        retired = 0
        for _, root in pairs:
            if root.try_retire(wait=wait):
                retired += 1
                with self._lock:
                    # Find the root's live parent again: an earlier splice in
                    # this same pass may have detached the snapshotted child.
                    parent = self._current
                    while (
                        parent._predecessor is not None
                        and parent._predecessor is not root
                    ):
                        parent = parent._predecessor
                    if parent._predecessor is root:
                        parent._predecessor = root._predecessor
        return retired

    def diagnostic_state(self) -> dict[str, object]:
        with self._lock:
            retiring = []
            root = self._current._predecessor
            while root is not None:
                retiring.append((
                    root.descriptor.identity_digest,
                    "RETIRED" if root.state == "RETIRED" else "RETIRING",
                    root.host_pins,
                ))
                root = root._predecessor
            return {
                "current": self._current.descriptor.identity_digest,
                "current_state": "ACTIVE",
                "current_pins": self._current.host_pins,
                "retiring": tuple(retiring),
                "pending": self._pending is not None,
                "sealed_candidate": self._sealed_candidate is not None,
                "fresh_writer": self._fresh_writer is not None,
            }


__all__ = [
    "ResidentResourceDescriptor", "ResidentRootDescriptor",
    "ResidentRootCrash", "ResidentRootError", "ResidentRootKernel",
    "SnapshotReadLease",
]
