"""Phase-1 model for receiver-owned Tensor Process ingress.

This module intentionally contains no CUDA or runtime integration.  It makes
the wire identity, aggregate attempt history, and logical quota conservation
executable before a receiver emulator is authorized.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import asdict, dataclass, replace
from enum import Enum
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple


SCHEMA = "djinn.receiver-ingress.v1"
LEDGER_QUANTUM_BYTES = 256
_AUTHENTICATION_DOMAIN = b"DJINN-RECEIVER-INGRESS-DESCRIPTOR-V1\x00"
MAX_DESCRIPTOR_BYTES = 64 * 1024
MAX_STRING_BYTES = 1024
MAX_TENSOR_RANK = 32
MAX_INTEGER = (1 << 63) - 1


class IngressProtocolError(ValueError):
    """A descriptor or state transition violates the frozen protocol."""


class QuotaExceeded(IngressProtocolError):
    """A logical capacity or reservation-count limit would be exceeded."""


def charged_storage_bytes(nbytes: int) -> int:
    if type(nbytes) is not int or nbytes < 0:
        raise IngressProtocolError("nbytes must be a non-negative integer")
    if nbytes == 0:
        return 0
    return ((nbytes + LEDGER_QUANTUM_BYTES - 1) // LEDGER_QUANTUM_BYTES) * LEDGER_QUANTUM_BYTES


def _require_exact_keys(value: Mapping[str, Any], expected: Iterable[str], name: str) -> None:
    actual = set(value)
    wanted = set(expected)
    if actual != wanted:
        raise IngressProtocolError(
            "%s fields mismatch: missing=%s extra=%s"
            % (name, sorted(wanted - actual), sorted(actual - wanted))
        )


def _string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise IngressProtocolError("%s must be a non-empty string" % field)
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise IngressProtocolError("%s contains invalid Unicode" % field) from error
    if len(encoded) > MAX_STRING_BYTES:
        raise IngressProtocolError("%s exceeds the protocol string bound" % field)
    return value


def _integer(value: Any, field: str, *, minimum: int = 0) -> int:
    # bool is an int subclass and must not cross the wire as an integer.
    if type(value) is not int or value < minimum or value > MAX_INTEGER:
        raise IngressProtocolError("%s must be an integer in [%d, %d]" % (field, minimum, MAX_INTEGER))
    return value


def _shape(value: Any, field: str) -> Tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise IngressProtocolError("%s must be a non-empty integer sequence" % field)
    if len(value) > MAX_TENSOR_RANK:
        raise IngressProtocolError("%s exceeds the tensor rank bound" % field)
    return tuple(_integer(item, field, minimum=0) for item in value)


@dataclass(frozen=True)
class SenderTensorDeclaration:
    path: str
    extent_ordinal: int
    start: int
    length: int
    byte_start: int
    byte_length: int
    dtype: str
    shape: Tuple[int, ...]
    nbytes: int
    whole_leaf_shape: Tuple[int, ...]
    whole_leaf_nbytes: int
    whole_leaf_payload_sha256: str
    whole_leaf: bool

    def __post_init__(self) -> None:
        _string(self.path, "path")
        _integer(self.extent_ordinal, "extent_ordinal")
        _integer(self.start, "start")
        _integer(self.length, "length", minimum=1)
        _integer(self.byte_start, "byte_start")
        _integer(self.byte_length, "byte_length", minimum=1)
        _string(self.dtype, "dtype")
        if len(self.shape) > MAX_TENSOR_RANK or not self.shape or any(
            type(dim) is not int or dim < 0 or dim > MAX_INTEGER for dim in self.shape
        ):
            raise IngressProtocolError("shape must be a non-empty non-negative integer tuple")
        _integer(self.nbytes, "nbytes", minimum=1)
        if self.nbytes != self.byte_length:
            raise IngressProtocolError("nbytes must equal byte_length")
        if len(self.whole_leaf_shape) > MAX_TENSOR_RANK or not self.whole_leaf_shape or any(
            type(dim) is not int or dim < 0 or dim > MAX_INTEGER for dim in self.whole_leaf_shape
        ):
            raise IngressProtocolError("whole_leaf_shape is invalid")
        _integer(self.whole_leaf_nbytes, "whole_leaf_nbytes", minimum=1)
        if self.byte_start + self.byte_length > self.whole_leaf_nbytes:
            raise IngressProtocolError("extent exceeds whole leaf")
        digest = _string(self.whole_leaf_payload_sha256, "whole_leaf_payload_sha256")
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise IngressProtocolError("whole_leaf_payload_sha256 must be lowercase hex sha256")
        if type(self.whole_leaf) is not bool:
            raise IngressProtocolError("whole_leaf must be boolean")
        if self.whole_leaf and (self.byte_start != 0 or self.byte_length != self.whole_leaf_nbytes):
            raise IngressProtocolError("whole_leaf declaration must cover every byte")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SenderTensorDeclaration":
        _require_exact_keys(value, cls.__dataclass_fields__, "declaration")
        parsed = dict(value)
        parsed["shape"] = _shape(parsed["shape"], "shape")
        parsed["whole_leaf_shape"] = _shape(parsed["whole_leaf_shape"], "whole_leaf_shape")
        return cls(**parsed)


@dataclass(frozen=True)
class IngressTransactionBinding:
    authority_id: str
    worker_process_epoch: str
    process_id: str
    generation: int
    session_epoch: int
    transition_id: str
    transition_digest: str
    base_version: int
    base_resource_epoch: int
    request_digest: str
    input_root: str
    envelope_nonce: str
    envelope_sequence: int
    attempt_id: str

    def __post_init__(self) -> None:
        for field in (
            "authority_id", "worker_process_epoch", "process_id", "transition_id",
            "transition_digest", "request_digest", "input_root", "envelope_nonce", "attempt_id",
        ):
            _string(getattr(self, field), field)
        for field in (
            "generation", "session_epoch", "base_version", "base_resource_epoch", "envelope_sequence",
        ):
            _integer(getattr(self, field), field)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "IngressTransactionBinding":
        _require_exact_keys(value, cls.__dataclass_fields__, "binding")
        return cls(**dict(value))


@dataclass(frozen=True)
class ReceiverTransportDescriptor:
    schema: str
    receiver_id: str
    worker_process_epoch: str
    batch_id: str
    descriptor_id: str
    allocation_id: str
    declaration: SenderTensorDeclaration
    device_type: str
    device_index: int
    charged_storage_bytes: int
    quota_ticket_id: str
    expires_at_monotonic_ns: int
    authentication_tag: str = ""

    def __post_init__(self) -> None:
        if self.schema != SCHEMA:
            raise IngressProtocolError("unsupported descriptor schema")
        for field in (
            "receiver_id", "worker_process_epoch", "batch_id", "descriptor_id",
            "allocation_id", "quota_ticket_id",
        ):
            _string(getattr(self, field), field)
        if self.device_type != "cuda":
            raise IngressProtocolError("v1 receiver descriptor requires device_type=cuda")
        _integer(self.device_index, "device_index")
        _integer(self.charged_storage_bytes, "charged_storage_bytes", minimum=1)
        if self.charged_storage_bytes != charged_storage_bytes(self.declaration.nbytes):
            raise IngressProtocolError("descriptor charge does not match declaration")
        _integer(self.expires_at_monotonic_ns, "expires_at_monotonic_ns", minimum=1)
        if self.authentication_tag:
            tag = _string(self.authentication_tag, "authentication_tag")
            if len(tag) != 64 or any(char not in "0123456789abcdef" for char in tag):
                raise IngressProtocolError("authentication_tag must be lowercase hex sha256")

    def unsigned(self) -> "ReceiverTransportDescriptor":
        return replace(self, authentication_tag="")

    def to_dict(self) -> Dict[str, Any]:
        value = asdict(self)
        value["declaration"]["shape"] = list(self.declaration.shape)
        value["declaration"]["whole_leaf_shape"] = list(self.declaration.whole_leaf_shape)
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ReceiverTransportDescriptor":
        _require_exact_keys(value, cls.__dataclass_fields__, "descriptor")
        parsed = dict(value)
        declaration = parsed.get("declaration")
        if not isinstance(declaration, Mapping):
            raise IngressProtocolError("declaration must be an object")
        parsed["declaration"] = SenderTensorDeclaration.from_dict(declaration)
        return cls(**parsed)


def _canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _authentication_message(
    binding: IngressTransactionBinding, descriptor: ReceiverTransportDescriptor
) -> bytes:
    return _AUTHENTICATION_DOMAIN + _canonical_json(
        {"binding": asdict(binding), "descriptor": descriptor.unsigned().to_dict()}
    )


def authenticate_descriptor(
    binding: IngressTransactionBinding,
    descriptor: ReceiverTransportDescriptor,
    secret: bytes,
) -> ReceiverTransportDescriptor:
    if not isinstance(secret, bytes) or len(secret) < 16:
        raise IngressProtocolError("descriptor secret must contain at least 16 bytes")
    if binding.worker_process_epoch != descriptor.worker_process_epoch:
        raise IngressProtocolError("descriptor worker epoch does not match binding")
    tag = hmac.new(secret, _authentication_message(binding, descriptor), hashlib.sha256).hexdigest()
    return replace(descriptor, authentication_tag=tag)


def verify_descriptor(
    binding: IngressTransactionBinding,
    descriptor: ReceiverTransportDescriptor,
    secret: bytes,
    *,
    expected_receiver_id: str,
    receiver_monotonic_ns: int,
) -> None:
    if descriptor.receiver_id != expected_receiver_id:
        raise IngressProtocolError("descriptor belongs to a different receiver")
    _integer(receiver_monotonic_ns, "receiver_monotonic_ns")
    if receiver_monotonic_ns >= descriptor.expires_at_monotonic_ns:
        raise IngressProtocolError("descriptor expired at receiver")
    if not descriptor.authentication_tag:
        raise IngressProtocolError("descriptor is unauthenticated")
    expected = authenticate_descriptor(binding, descriptor.unsigned(), secret).authentication_tag
    if not hmac.compare_digest(expected, descriptor.authentication_tag):
        raise IngressProtocolError("descriptor authentication failed")


def serialize_descriptor(descriptor: ReceiverTransportDescriptor) -> bytes:
    return _canonical_json(descriptor.to_dict())


def parse_descriptor(payload: bytes) -> ReceiverTransportDescriptor:
    if not isinstance(payload, bytes):
        raise IngressProtocolError("descriptor payload must be bytes")
    if len(payload) > MAX_DESCRIPTOR_BYTES:
        raise IngressProtocolError("descriptor exceeds the protocol byte bound")
    try:
        value = json.loads(payload.decode("ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise IngressProtocolError("descriptor is not canonical JSON") from error
    if not isinstance(value, Mapping):
        raise IngressProtocolError("descriptor must be an object")
    descriptor = ReceiverTransportDescriptor.from_dict(value)
    if serialize_descriptor(descriptor) != payload:
        raise IngressProtocolError("descriptor encoding is not canonical")
    return descriptor


@dataclass(frozen=True)
class ReceiverTensorCommitment:
    """Receiver-held certified metadata for one whole request leaf."""

    path: str
    dtype: str
    shape: Tuple[int, ...]
    nbytes: int
    payload_sha256: str

    def __post_init__(self) -> None:
        _string(self.path, "path")
        _string(self.dtype, "dtype")
        if len(self.shape) > MAX_TENSOR_RANK or not self.shape:
            raise IngressProtocolError("commitment shape is invalid")
        for dim in self.shape:
            _integer(dim, "commitment shape")
        _integer(self.nbytes, "commitment nbytes", minimum=1)
        digest = _string(self.payload_sha256, "payload_sha256")
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise IngressProtocolError("payload_sha256 must be lowercase hex sha256")


def validate_complete_coverage(
    declarations: Iterable[SenderTensorDeclaration],
    commitments: Mapping[str, ReceiverTensorCommitment],
) -> Tuple[SenderTensorDeclaration, ...]:
    """Validate a plan against receiver-held commitments, not sender claims."""
    ordered = tuple(declarations)
    if not ordered:
        raise IngressProtocolError("ingress plan is empty")
    by_path: Dict[str, list[SenderTensorDeclaration]] = {}
    for declaration in ordered:
        by_path.setdefault(declaration.path, []).append(declaration)
    if set(by_path) != set(commitments):
        raise IngressProtocolError("declaration paths do not exactly cover commitments")
    for path, extents in by_path.items():
        commitment = commitments[path]
        if commitment.path != path:
            raise IngressProtocolError("commitment key/path mismatch")
        logical_cursor = 0
        byte_cursor = 0
        row_count = commitment.shape[0]
        if row_count <= 0 or commitment.nbytes % row_count:
            raise IngressProtocolError("whole-leaf bytes are not evenly row-addressable")
        row_bytes = commitment.nbytes // row_count
        for ordinal, extent in enumerate(extents):
            if extent.extent_ordinal != ordinal:
                raise IngressProtocolError("extent ordinals are not contiguous")
            if extent.start != logical_cursor or extent.byte_start != byte_cursor:
                raise IngressProtocolError("extent coverage has a gap, overlap, or reorder")
            if (
                extent.dtype != commitment.dtype
                or extent.whole_leaf_shape != commitment.shape
                or extent.whole_leaf_nbytes != commitment.nbytes
                or extent.whole_leaf_payload_sha256 != commitment.payload_sha256
            ):
                raise IngressProtocolError("declaration disagrees with receiver commitment")
            if not extent.shape or extent.shape[0] != extent.length:
                raise IngressProtocolError("extent shape does not match logical length")
            if extent.shape[1:] != commitment.shape[1:]:
                raise IngressProtocolError("extent trailing shape disagrees with commitment")
            if extent.byte_start != extent.start * row_bytes or extent.byte_length != extent.length * row_bytes:
                raise IngressProtocolError("extent byte range disagrees with its logical row range")
            logical_cursor += extent.length
            byte_cursor += extent.byte_length
        if logical_cursor != commitment.shape[0] or byte_cursor != commitment.nbytes:
            raise IngressProtocolError("extent coverage is incomplete")
        if len(extents) == 1 and not extents[0].whole_leaf:
            raise IngressProtocolError("single full extent must be marked whole_leaf")
        if len(extents) > 1 and any(extent.whole_leaf for extent in extents):
            raise IngressProtocolError("partial extents cannot be marked whole_leaf")
    return ordered


class ReceiverDescriptorRegistryModel:
    """Receiver-private mint, exact-claim, and tombstone table."""

    def __init__(
        self, *, receiver_id: str, worker_process_epoch: str, secret: bytes,
        max_descriptors: int = 4096,
    ) -> None:
        self.receiver_id = _string(receiver_id, "receiver_id")
        self.worker_process_epoch = _string(worker_process_epoch, "worker_process_epoch")
        if not isinstance(secret, bytes) or len(secret) < 16:
            raise IngressProtocolError("descriptor secret must contain at least 16 bytes")
        self._secret = secret
        self._max_descriptors = _integer(max_descriptors, "max_descriptors", minimum=1)
        self._records: Dict[str, Tuple[bytes, IngressTransactionBinding]] = {}
        self._batches: Dict[
            str, Tuple[Tuple[str, ...], Tuple[str, ...], str, IngressTransactionBinding]
        ] = {}
        self._claimed: set[str] = set()
        self._tombstones: set[str] = set()

    def mint_batch(
        self,
        *,
        binding: IngressTransactionBinding,
        descriptors: Iterable[ReceiverTransportDescriptor],
        commitments: Mapping[str, ReceiverTensorCommitment],
        receiver_monotonic_ns: int,
    ) -> Tuple[ReceiverTransportDescriptor, ...]:
        unsigned = tuple(descriptors)
        if not unsigned:
            raise IngressProtocolError("descriptor batch is empty")
        validate_complete_coverage((item.declaration for item in unsigned), commitments)
        descriptor_ids = [item.descriptor_id for item in unsigned]
        allocation_ids = [item.allocation_id for item in unsigned]
        if len(descriptor_ids) != len(set(descriptor_ids)) or len(allocation_ids) != len(set(allocation_ids)):
            raise IngressProtocolError("descriptor and allocation ids must be unique per batch")
        if len(self._records) + len(unsigned) > self._max_descriptors:
            raise QuotaExceeded("receiver descriptor-table bound exceeded")
        if set(descriptor_ids) & (set(self._records) | self._tombstones):
            raise IngressProtocolError("descriptor id was already minted")
        if len({item.batch_id for item in unsigned}) != 1 or len({item.quota_ticket_id for item in unsigned}) != 1:
            raise IngressProtocolError("descriptor batch/ticket identity differs")
        if len({(item.device_type, item.device_index) for item in unsigned}) != 1:
            raise IngressProtocolError("v1 batch must target one concrete CUDA device")
        batch_id = unsigned[0].batch_id
        if batch_id in self._batches:
            raise IngressProtocolError("batch id was already minted")
        signed = []
        for item in unsigned:
            if item.authentication_tag:
                raise IngressProtocolError("receiver mint requires an unsigned descriptor")
            if item.receiver_id != self.receiver_id or item.worker_process_epoch != self.worker_process_epoch:
                raise IngressProtocolError("descriptor receiver/worker identity differs")
            if binding.worker_process_epoch != self.worker_process_epoch:
                raise IngressProtocolError("binding worker epoch differs from receiver")
            if receiver_monotonic_ns >= item.expires_at_monotonic_ns:
                raise IngressProtocolError("cannot mint an expired descriptor")
            signed.append(authenticate_descriptor(binding, item, self._secret))
        for item in signed:
            self._records[item.descriptor_id] = (serialize_descriptor(item), binding)
        self._batches[batch_id] = (
            tuple(item.descriptor_id for item in signed),
            tuple(item.allocation_id for item in signed),
            signed[0].quota_ticket_id,
            binding,
        )
        return tuple(signed)

    def prepare_claim(
        self,
        *,
        binding: IngressTransactionBinding,
        descriptors: Iterable[ReceiverTransportDescriptor],
        quota_ticket_id: str,
        receiver_monotonic_ns: int,
    ) -> Tuple[str, ...]:
        batch = tuple(descriptors)
        ids = tuple(item.descriptor_id for item in batch)
        if not batch or len(ids) != len(set(ids)):
            raise IngressProtocolError("claim must contain a nonempty unique descriptor set")
        if len({item.batch_id for item in batch}) != 1:
            raise IngressProtocolError("claim splices multiple receiver batches")
        minted_batch = self._batches.get(batch[0].batch_id)
        allocation_ids = tuple(item.allocation_id for item in batch)
        if minted_batch != (ids, allocation_ids, quota_ticket_id, binding):
            raise IngressProtocolError("claim is not the exact ordered minted batch")
        for item in batch:
            verify_descriptor(
                binding, item, self._secret, expected_receiver_id=self.receiver_id,
                receiver_monotonic_ns=receiver_monotonic_ns,
            )
            record = self._records.get(item.descriptor_id)
            if record is None or record != (serialize_descriptor(item), binding):
                raise IngressProtocolError("descriptor is unknown or differs from receiver record")
            if item.descriptor_id in self._claimed or item.descriptor_id in self._tombstones:
                raise IngressProtocolError("descriptor is consumed or tombstoned")
            if item.quota_ticket_id != quota_ticket_id:
                raise IngressProtocolError("descriptor belongs to another quota ticket")
        return ids

    def commit_claim(self, prepared_ids: Tuple[str, ...]) -> None:
        if any(item in self._claimed or item in self._tombstones for item in prepared_ids):
            raise IngressProtocolError("prepared descriptor claim became stale")
        self._claimed.update(prepared_ids)

    def tombstone(self, descriptor_ids: Iterable[str]) -> None:
        ids = tuple(descriptor_ids)
        self._claimed.difference_update(ids)
        self._tombstones.update(ids)

    def is_tombstoned(self, descriptor_id: str) -> bool:
        return descriptor_id in self._tombstones

    def evict_terminal_batch(
        self,
        *,
        batch_id: str,
        binding: IngressTransactionBinding,
        authoritative_receipt_exists: bool = False,
        generation_terminal: bool = False,
    ) -> None:
        batch = self._batches.get(batch_id)
        if batch is None:
            return
        descriptor_ids, _allocation_ids, _ticket_id, stored_binding = batch
        if stored_binding != binding:
            raise IngressProtocolError("cannot evict a foreign descriptor batch")
        if not authoritative_receipt_exists and not generation_terminal:
            raise IngressProtocolError("descriptor eviction lacks an authoritative replay fence")
        if any(descriptor_id not in self._tombstones for descriptor_id in descriptor_ids):
            raise IngressProtocolError("descriptor batch is not terminal")
        for descriptor_id in descriptor_ids:
            self._records.pop(descriptor_id, None)
            self._claimed.discard(descriptor_id)
            self._tombstones.discard(descriptor_id)
        self._batches.pop(batch_id, None)


class AttemptPhase(str, Enum):
    PLANNED = "planned"
    RESERVED = "reserved"
    ALLOCATED = "allocated"
    RECEIVING = "receiving"
    SEALED = "sealed"
    READY = "ready"
    ARMED = "armed"
    COMMITTED = "committed"
    DRAINING = "draining"
    RELEASED = "released"


_FORWARD = {
    AttemptPhase.PLANNED: AttemptPhase.RESERVED,
    AttemptPhase.RESERVED: AttemptPhase.ALLOCATED,
    AttemptPhase.ALLOCATED: AttemptPhase.RECEIVING,
    AttemptPhase.RECEIVING: AttemptPhase.SEALED,
    AttemptPhase.SEALED: AttemptPhase.READY,
    AttemptPhase.READY: AttemptPhase.ARMED,
    AttemptPhase.ARMED: AttemptPhase.COMMITTED,
    AttemptPhase.DRAINING: AttemptPhase.RELEASED,
}
_ABORTABLE = {
    AttemptPhase.RESERVED, AttemptPhase.ALLOCATED, AttemptPhase.RECEIVING, AttemptPhase.SEALED,
    AttemptPhase.READY, AttemptPhase.ARMED,
}


@dataclass(frozen=True)
class _IngressAttemptRecord:
    binding: IngressTransactionBinding
    descriptor_ids: Tuple[str, ...]
    allocation_ids: Tuple[str, ...]
    quota_ticket_id: Optional[str]
    phase: AttemptPhase = AttemptPhase.PLANNED

    def __post_init__(self) -> None:
        if not isinstance(self.phase, AttemptPhase):
            raise IngressProtocolError("attempt phase must be an AttemptPhase")
        if len(set(self.descriptor_ids)) != len(self.descriptor_ids):
            raise IngressProtocolError("descriptor ids must be unique")
        if len(set(self.allocation_ids)) != len(self.allocation_ids):
            raise IngressProtocolError("allocation ids must be unique")
        if self.phase is AttemptPhase.PLANNED and (
            self.quota_ticket_id is not None or self.descriptor_ids or self.allocation_ids
        ):
            raise IngressProtocolError("planned attempt cannot already own quota or allocation identities")
        if self.phase is not AttemptPhase.PLANNED and not self.quota_ticket_id:
            raise IngressProtocolError("post-plan attempt requires a quota ticket")
        allocated_phases = {
            AttemptPhase.ALLOCATED, AttemptPhase.RECEIVING, AttemptPhase.SEALED,
            AttemptPhase.READY, AttemptPhase.ARMED, AttemptPhase.COMMITTED,
        }
        if self.phase in allocated_phases and (not self.descriptor_ids or not self.allocation_ids):
            raise IngressProtocolError("allocated attempt requires descriptor and allocation identities")
        if self.phase is AttemptPhase.RESERVED and (self.descriptor_ids or self.allocation_ids):
            raise IngressProtocolError("reserved attempt cannot expose allocation identities")

    def advance(self, target: AttemptPhase) -> "_IngressAttemptRecord":
        if target in (AttemptPhase.RESERVED, AttemptPhase.ALLOCATED):
            raise IngressProtocolError("reserve/allocate transitions require their atomic identity methods")
        if _FORWARD.get(self.phase) is not target:
            raise IngressProtocolError("invalid attempt transition %s -> %s" % (self.phase, target))
        return replace(self, phase=target)

    def reserve(self, quota_ticket_id: str) -> "_IngressAttemptRecord":
        if self.phase is not AttemptPhase.PLANNED:
            raise IngressProtocolError("only a planned attempt can reserve quota")
        _string(quota_ticket_id, "quota_ticket_id")
        return replace(self, phase=AttemptPhase.RESERVED, quota_ticket_id=quota_ticket_id)

    def allocate(
        self, descriptor_ids: Iterable[str], allocation_ids: Iterable[str]
    ) -> "_IngressAttemptRecord":
        if self.phase is not AttemptPhase.RESERVED:
            raise IngressProtocolError("only a reserved attempt can allocate")
        descriptors = tuple(descriptor_ids)
        allocations = tuple(allocation_ids)
        return replace(
            self, phase=AttemptPhase.ALLOCATED,
            descriptor_ids=descriptors, allocation_ids=allocations,
        )

    def abort(self) -> "_IngressAttemptRecord":
        if self.phase is AttemptPhase.DRAINING:
            return self
        if self.phase not in _ABORTABLE:
            raise IngressProtocolError("attempt cannot abort from %s" % self.phase)
        return replace(self, phase=AttemptPhase.DRAINING)

    def projections(self) -> Dict[str, str]:
        """Return derived descriptor, batch, and ticket views.

        These are projections of one phase, never independently mutable state.
        """
        descriptor = {
            AttemptPhase.PLANNED: "declared",
            AttemptPhase.RESERVED: "declared",
        }.get(self.phase, self.phase.value)
        batch = {
            AttemptPhase.RESERVED: "planned",
        }.get(self.phase, self.phase.value)
        ticket = {
            AttemptPhase.PLANNED: "none",
            AttemptPhase.RESERVED: "reserved",
            AttemptPhase.ALLOCATED: "materialized",
            AttemptPhase.RECEIVING: "materialized",
            AttemptPhase.SEALED: "materialized",
            AttemptPhase.READY: "materialized",
            AttemptPhase.ARMED: "armed",
            AttemptPhase.COMMITTED: "resident",
            AttemptPhase.DRAINING: "draining",
            AttemptPhase.RELEASED: "released",
        }[self.phase]
        return {"descriptor": descriptor, "batch": batch, "ticket": ticket}


class TicketPhase(str, Enum):
    RESERVED = "reserved"
    MATERIALIZED = "materialized"
    ARMED = "armed"
    RESIDENT = "resident"
    DRAINING = "draining"
    RELEASED = "released"


@dataclass(frozen=True)
class QuotaTicket:
    ticket_id: str
    owner_id: str
    process_id: str
    generation: int
    worker_process_epoch: str
    attempt_id: str
    base_resource_epoch: int
    planned_bytes: int
    allocation_count: int
    phase: TicketPhase = TicketPhase.RESERVED
    charged_bytes: int = 0
    allocation_ids: Tuple[str, ...] = ()
    allocation_charges: Tuple[Tuple[str, int], ...] = ()

    @property
    def capacity_charge(self) -> int:
        return self.planned_bytes if self.phase is TicketPhase.RESERVED else self.charged_bytes

    @property
    def charged_bytes_by_id(self) -> Dict[str, int]:
        return dict(self.allocation_charges)


class DeviceQuotaLedgerModel:
    """Mutable Phase-1 oracle for the future store-owned device ledger.

    It accounts deterministic logical storage, not CUDA allocator reservation.
    Existing runtime residency is intentionally not wired to this model yet.
    """

    def __init__(
        self,
        capacity_bytes: int,
        *,
        per_process_limit_bytes: Optional[int] = None,
        per_owner_limit_bytes: Optional[int] = None,
        max_reservations: int = 1024,
        system_reserved_bytes: int = 0,
    ) -> None:
        self.capacity_bytes = _integer(capacity_bytes, "capacity_bytes", minimum=1)
        self.per_process_limit_bytes = per_process_limit_bytes
        self.per_owner_limit_bytes = per_owner_limit_bytes
        self.max_reservations = _integer(max_reservations, "max_reservations", minimum=1)
        self.system_reserved_bytes = _integer(system_reserved_bytes, "system_reserved_bytes")
        if self.system_reserved_bytes > self.capacity_bytes:
            raise IngressProtocolError("system reservation exceeds capacity")
        for name, limit in (
            ("per_process_limit_bytes", per_process_limit_bytes),
            ("per_owner_limit_bytes", per_owner_limit_bytes),
        ):
            if limit is not None:
                _integer(limit, name, minimum=1)
        self._tickets: Dict[str, QuotaTicket] = {}
        self._seen_allocation_ids: set[str] = set()

    def _active(self) -> Tuple[QuotaTicket, ...]:
        return tuple(ticket for ticket in self._tickets.values() if ticket.phase is not TicketPhase.RELEASED)

    def _charge(self, tickets: Iterable[QuotaTicket]) -> int:
        return sum(ticket.capacity_charge for ticket in tickets)

    @property
    def charged_bytes(self) -> int:
        return self.system_reserved_bytes + self._charge(self._active())

    @property
    def free_bytes(self) -> int:
        return self.capacity_bytes - self.charged_bytes

    def ticket(self, ticket_id: str) -> QuotaTicket:
        try:
            return self._tickets[ticket_id]
        except KeyError as error:
            raise IngressProtocolError("unknown quota ticket") from error

    def tickets_for_process(self, process_id: str, generation: int) -> Tuple[QuotaTicket, ...]:
        return tuple(
            ticket for ticket in self._active()
            if ticket.process_id == process_id and ticket.generation == generation
        )

    def reserve(
        self,
        *,
        ticket_id: str,
        owner_id: str,
        binding: IngressTransactionBinding,
        planned_bytes: int,
        allocation_count: int,
    ) -> QuotaTicket:
        for value, field in ((ticket_id, "ticket_id"), (owner_id, "owner_id")):
            _string(value, field)
        _integer(planned_bytes, "planned_bytes", minimum=1)
        _integer(allocation_count, "allocation_count", minimum=1)
        if planned_bytes % LEDGER_QUANTUM_BYTES:
            raise IngressProtocolError("planned_bytes must be ledger-quantized")
        if ticket_id in self._tickets:
            raise IngressProtocolError("quota ticket id already exists")
        active = self._active()
        if len(active) >= self.max_reservations:
            raise QuotaExceeded("reservation-count limit exceeded")
        if self.charged_bytes + planned_bytes > self.capacity_bytes:
            raise QuotaExceeded("global device quota exceeded")
        if self.per_process_limit_bytes is not None:
            used = self._charge(t for t in active if t.process_id == binding.process_id)
            if used + planned_bytes > self.per_process_limit_bytes:
                raise QuotaExceeded("process device quota exceeded")
        if self.per_owner_limit_bytes is not None:
            used = self._charge(t for t in active if t.owner_id == owner_id)
            if used + planned_bytes > self.per_owner_limit_bytes:
                raise QuotaExceeded("owner device quota exceeded")
        ticket = QuotaTicket(
            ticket_id=ticket_id, owner_id=owner_id, process_id=binding.process_id,
            generation=binding.generation, worker_process_epoch=binding.worker_process_epoch,
            attempt_id=binding.attempt_id, base_resource_epoch=binding.base_resource_epoch,
            planned_bytes=planned_bytes, allocation_count=allocation_count,
        )
        self._tickets[ticket_id] = ticket
        self.assert_conserved()
        return ticket

    def admit_resident(
        self,
        *,
        ticket_id: str,
        owner_id: str,
        binding: IngressTransactionBinding,
        allocation_id: str,
        charged_bytes: int,
    ) -> QuotaTicket:
        """Bootstrap one pre-existing resident allocation into this ledger.

        Phase 1 deliberately uses one ticket per bootstrap allocation so later
        retirement cannot split an accounting ticket.
        """
        _integer(charged_bytes, "charged_bytes", minimum=1)
        if charged_bytes % LEDGER_QUANTUM_BYTES:
            raise IngressProtocolError("resident charge must be ledger-quantized")
        self.reserve(
            ticket_id=ticket_id, owner_id=owner_id, binding=binding,
            planned_bytes=charged_bytes, allocation_count=1,
        )
        self.materialize(ticket_id, {allocation_id: charged_bytes})
        self.arm(ticket_id, (allocation_id,))
        return self.commit(ticket_id)

    def materialize(self, ticket_id: str, allocations: Mapping[str, int]) -> QuotaTicket:
        ticket = self.ticket(ticket_id)
        if ticket.phase is not TicketPhase.RESERVED:
            raise IngressProtocolError("ticket is not reserved")
        if len(allocations) != ticket.allocation_count or len(set(allocations)) != len(allocations):
            raise IngressProtocolError("allocation set does not match reserved count")
        if any(not allocation_id for allocation_id in allocations):
            raise IngressProtocolError("allocation ids must be non-empty")
        if any(type(nbytes) is not int or nbytes <= 0 for nbytes in allocations.values()):
            raise IngressProtocolError("allocation sizes must be positive integers")
        charge = sum(charged_storage_bytes(nbytes) for nbytes in allocations.values())
        if self._seen_allocation_ids.intersection(allocations):
            raise IngressProtocolError("allocation id was already minted in this worker epoch")
        # Minting is irreversible even if the subsequent charge check refuses:
        # a failed physical allocation attempt cannot create an ABA identity.
        self._seen_allocation_ids.update(allocations)
        if charge > ticket.planned_bytes:
            raise QuotaExceeded("materialized charge exceeds reservation")
        updated = replace(
            ticket, phase=TicketPhase.MATERIALIZED, charged_bytes=charge,
            allocation_ids=tuple(sorted(allocations)),
            allocation_charges=tuple(sorted(
                (allocation_id, charged_storage_bytes(nbytes))
                for allocation_id, nbytes in allocations.items()
            )),
        )
        self._tickets[ticket_id] = updated
        self.assert_conserved()
        return updated

    def arm(self, ticket_id: str, allocation_ids: Iterable[str]) -> QuotaTicket:
        ticket = self.ticket(ticket_id)
        if ticket.phase is not TicketPhase.MATERIALIZED:
            raise IngressProtocolError("ticket is not materialized")
        if tuple(sorted(allocation_ids)) != ticket.allocation_ids:
            raise IngressProtocolError("armed allocation set differs from materialized set")
        updated = replace(ticket, phase=TicketPhase.ARMED)
        self._tickets[ticket_id] = updated
        self.assert_conserved()
        return updated

    def commit(self, ticket_id: str) -> QuotaTicket:
        ticket = self.ticket(ticket_id)
        if ticket.phase is not TicketPhase.ARMED:
            raise IngressProtocolError("ticket is not armed")
        updated = replace(ticket, phase=TicketPhase.RESIDENT)
        self._tickets[ticket_id] = updated
        self.assert_conserved()
        return updated

    def retire(self, ticket_id: str) -> QuotaTicket:
        ticket = self.ticket(ticket_id)
        if ticket.phase is not TicketPhase.RESIDENT:
            raise IngressProtocolError("only resident allocations can retire")
        updated = replace(ticket, phase=TicketPhase.DRAINING)
        self._tickets[ticket_id] = updated
        self.assert_conserved()
        return updated

    def abort(self, ticket_id: str) -> QuotaTicket:
        ticket = self.ticket(ticket_id)
        if ticket.phase is TicketPhase.DRAINING:
            return ticket
        if ticket.phase in (TicketPhase.RESIDENT, TicketPhase.RELEASED):
            raise IngressProtocolError("resident or released ticket cannot abort")
        # A pre-materialization abort remains conservatively charged at its
        # reservation until the reaper releases the ticket.
        retained_charge = ticket.charged_bytes or ticket.planned_bytes
        updated = replace(ticket, phase=TicketPhase.DRAINING, charged_bytes=retained_charge)
        self._tickets[ticket_id] = updated
        self.assert_conserved()
        return updated

    def release(self, ticket_id: str) -> QuotaTicket:
        ticket = self.ticket(ticket_id)
        if ticket.phase is TicketPhase.RELEASED:
            return ticket
        if ticket.phase is not TicketPhase.DRAINING:
            raise IngressProtocolError("ticket must drain before release")
        updated = replace(
            ticket, phase=TicketPhase.RELEASED, charged_bytes=0,
            allocation_ids=(), allocation_charges=(),
        )
        self._tickets[ticket_id] = updated
        self.assert_conserved()
        return updated

    def categories(self) -> Dict[str, int]:
        result = {"staged": 0, "resident": 0, "retiring": 0}
        for ticket in self._active():
            if ticket.phase is TicketPhase.RESIDENT:
                result["resident"] += ticket.capacity_charge
            elif ticket.phase is TicketPhase.DRAINING:
                result["retiring"] += ticket.capacity_charge
            else:
                result["staged"] += ticket.capacity_charge
        return result

    def assert_conserved(self) -> None:
        categories = self.categories()
        total = (
            self.free_bytes + categories["staged"] + categories["resident"]
            + categories["retiring"] + self.system_reserved_bytes
        )
        if self.free_bytes < 0 or total != self.capacity_bytes:
            raise AssertionError("device quota conservation violated")
        allocation_ids = [
            allocation_id for ticket in self._active() for allocation_id in ticket.allocation_ids
        ]
        if len(allocation_ids) != len(set(allocation_ids)):
            raise AssertionError("allocation id occurs in multiple quota records")


@dataclass(frozen=True)
class ResidentAllocationDelta:
    retained_resident_ids: Tuple[str, ...]
    adopted_staged_ids: Tuple[str, ...]
    retired_resident_ids: Tuple[str, ...]


@dataclass(frozen=True)
class PreparedPublication:
    process_id: str
    generation: int
    base_resource_epoch: int
    next_resource_epoch: int
    old_resident: Tuple[Tuple[str, int], ...]
    next_resident: Tuple[Tuple[str, int], ...]
    receipt_bytes: bytes


@dataclass(frozen=True)
class IngressModelSnapshot:
    phase: AttemptPhase
    ticket_phase: Optional[TicketPhase]
    resource_epoch: int
    resident_allocations: Tuple[Tuple[str, int], ...]
    poisoned: bool
    conservative_allocation_ids: Tuple[str, ...]
    conservative_charged_bytes: int
    receipt_bytes: Optional[bytes]


class IngressAttemptCoordinatorModel:
    """Single Phase-1 authority for attempt, quota, publication, and replay.

    The independent value classes above are implementation details.  Protocol
    histories are valid only when driven through this coordinator.
    """

    def __init__(
        self,
        *,
        binding: IngressTransactionBinding,
        owner_id: str,
        ledger: DeviceQuotaLedgerModel,
        registry: ReceiverDescriptorRegistryModel,
        resident_allocations: Optional[Mapping[str, int]] = None,
        resource_epoch: Optional[int] = None,
    ) -> None:
        self.binding = binding
        self.owner_id = _string(owner_id, "owner_id")
        self.ledger = ledger
        self.registry = registry
        self.resource_epoch = binding.base_resource_epoch if resource_epoch is None else resource_epoch
        _integer(self.resource_epoch, "resource_epoch")
        if self.resource_epoch != binding.base_resource_epoch:
            raise IngressProtocolError("binding starts at a stale resource epoch")
        initial = dict(resident_allocations or {})
        for allocation_id, charge in initial.items():
            _string(allocation_id, "resident allocation id")
            _integer(charge, "resident allocation charge", minimum=1)
        self._resident: Dict[str, int] = initial
        self._resident_ticket_by_allocation: Dict[str, str] = {}
        for ordinal, (allocation_id, charge) in enumerate(sorted(initial.items())):
            ticket_id = "bootstrap:%s:%s:%d" % (
                binding.process_id, binding.base_resource_epoch,
                ordinal,
            )
            ledger.admit_resident(
                ticket_id=ticket_id, owner_id=self.owner_id, binding=binding,
                allocation_id=allocation_id, charged_bytes=charge,
            )
            self._resident_ticket_by_allocation[allocation_id] = ticket_id
        self._record = _IngressAttemptRecord(
            binding=binding, descriptor_ids=(), allocation_ids=(), quota_ticket_id=None,
        )
        self._prepared: Optional[PreparedPublication] = None
        self._receipt_bytes: Optional[bytes] = None
        self._poisoned = False
        self._poison_cleanup_complete = False
        self._conservative_ids: Tuple[str, ...] = ()
        self._conservative_charged_bytes = 0
        self._descriptor_tombstones: set[str] = set()
        self._batch_ids: set[str] = set()
        self._retiring_ticket_ids: set[str] = set()

    @property
    def record(self) -> _IngressAttemptRecord:
        return self._record

    def _ticket(self) -> Optional[QuotaTicket]:
        if self._record.quota_ticket_id is None:
            return None
        return self.ledger.ticket(self._record.quota_ticket_id)

    def _check_live(self) -> None:
        if self._poisoned:
            raise IngressProtocolError("process generation is poisoned")
        if self.resource_epoch != self.binding.base_resource_epoch:
            raise IngressProtocolError("resource epoch changed during ingress attempt")

    def _check_ticket_binding(self, ticket: QuotaTicket) -> None:
        expected = (
            self.binding.process_id, self.binding.generation,
            self.binding.worker_process_epoch, self.binding.attempt_id,
            self.binding.base_resource_epoch,
        )
        actual = (
            ticket.process_id, ticket.generation, ticket.worker_process_epoch,
            ticket.attempt_id, ticket.base_resource_epoch,
        )
        if actual != expected or ticket.ticket_id != self._record.quota_ticket_id:
            raise IngressProtocolError("quota ticket is foreign to the aggregate attempt")

    def reserve(self, *, ticket_id: str, planned_bytes: int, allocation_count: int) -> None:
        self._check_live()
        if self._record.phase is not AttemptPhase.PLANNED:
            raise IngressProtocolError("attempt is already reserved")
        ticket = self.ledger.reserve(
            ticket_id=ticket_id, owner_id=self.owner_id, binding=self.binding,
            planned_bytes=planned_bytes, allocation_count=allocation_count,
        )
        self._record = self._record.reserve(ticket.ticket_id)
        self.assert_consistent()

    def allocate(
        self,
        *,
        descriptors: Iterable[ReceiverTransportDescriptor],
        allocation_nbytes: Mapping[str, int],
        receiver_monotonic_ns: int,
    ) -> None:
        self._check_live()
        ticket = self._ticket()
        if ticket is None:
            raise IngressProtocolError("attempt has no quota ticket")
        self._check_ticket_binding(ticket)
        descriptor_batch = tuple(descriptors)
        descriptor_to_allocation = {
            item.descriptor_id: item.allocation_id for item in descriptor_batch
        }
        if len(descriptor_batch) != len(descriptor_to_allocation):
            raise IngressProtocolError("descriptor ids are duplicated")
        if len(descriptor_to_allocation) != len(allocation_nbytes):
            raise IngressProtocolError("descriptor/allocation cardinality differs")
        if set(descriptor_to_allocation.values()) != set(allocation_nbytes):
            raise IngressProtocolError("descriptor mapping does not exactly cover allocations")
        if len(set(descriptor_to_allocation.values())) != len(descriptor_to_allocation):
            raise IngressProtocolError("one allocation cannot satisfy multiple descriptors")
        for item in descriptor_batch:
            allocation_size = allocation_nbytes[item.allocation_id]
            if allocation_size != item.declaration.nbytes:
                raise IngressProtocolError("allocation size differs from certified declaration")
            if charged_storage_bytes(allocation_size) != item.charged_storage_bytes:
                raise IngressProtocolError("allocation charge differs from receiver descriptor")
        prepared_claim = self.registry.prepare_claim(
            binding=self.binding, descriptors=descriptor_batch,
            quota_ticket_id=ticket.ticket_id,
            receiver_monotonic_ns=receiver_monotonic_ns,
        )
        self._batch_ids.update(item.batch_id for item in descriptor_batch)
        try:
            materialized = self.ledger.materialize(ticket.ticket_id, allocation_nbytes)
            self.registry.commit_claim(prepared_claim)
        except Exception:
            self.registry.tombstone(prepared_claim)
            current_ticket = self.ledger.ticket(ticket.ticket_id)
            if current_ticket.phase not in (TicketPhase.DRAINING, TicketPhase.RELEASED):
                self.ledger.abort(ticket.ticket_id)
            self._record = self._record.abort()
            self.assert_consistent()
            raise
        self._record = self._record.allocate(
            tuple(sorted(descriptor_to_allocation)), materialized.allocation_ids,
        )
        self.assert_consistent()

    def mark_receiving(self) -> None:
        self._advance_materialized(AttemptPhase.RECEIVING)

    def seal(self) -> None:
        self._advance_materialized(AttemptPhase.SEALED)

    def mark_ready(self) -> None:
        self._advance_materialized(AttemptPhase.READY)

    def _advance_materialized(self, target: AttemptPhase) -> None:
        self._check_live()
        ticket = self._ticket()
        if ticket is None:
            raise IngressProtocolError("attempt has no ticket")
        self._check_ticket_binding(ticket)
        if ticket.phase is not TicketPhase.MATERIALIZED:
            raise IngressProtocolError("attempt/ticket phase mismatch")
        self._record = self._record.advance(target)
        self.assert_consistent()

    def prepare_publication(
        self, *, delta: ResidentAllocationDelta, receipt: Mapping[str, Any]
    ) -> PreparedPublication:
        self._check_live()
        if self._record.phase is not AttemptPhase.READY:
            raise IngressProtocolError("only a ready attempt can prepare publication")
        ticket = self._ticket()
        if ticket is None:
            raise IngressProtocolError("attempt has no ticket")
        self._check_ticket_binding(ticket)
        retained = set(delta.retained_resident_ids)
        adopted = set(delta.adopted_staged_ids)
        retired = set(delta.retired_resident_ids)
        if any(len(values) != len(set(values)) for values in (
            delta.retained_resident_ids, delta.adopted_staged_ids, delta.retired_resident_ids,
        )):
            raise IngressProtocolError("allocation delta contains duplicates")
        if retained & adopted or retained & retired or adopted & retired:
            raise IngressProtocolError("allocation delta sets must be disjoint")
        if retained | retired != set(self._resident):
            raise IngressProtocolError("allocation delta does not partition current resident state")
        if adopted != set(ticket.allocation_ids):
            raise IngressProtocolError("allocation delta does not adopt the exact staged ticket")
        by_ticket: Dict[str, set[str]] = {}
        for allocation_id, resident_ticket_id in self._resident_ticket_by_allocation.items():
            by_ticket.setdefault(resident_ticket_id, set()).add(allocation_id)
        for allocation_group in by_ticket.values():
            if allocation_group & retained and allocation_group & retired:
                raise IngressProtocolError("allocation delta cannot split one resident quota ticket")
        next_resident = {allocation_id: self._resident[allocation_id] for allocation_id in retained}
        for allocation_id in adopted:
            next_resident[allocation_id] = ticket.charged_bytes_by_id[allocation_id]
        receipt_bytes = _canonical_json(dict(receipt))
        prepared = PreparedPublication(
            process_id=self.binding.process_id,
            generation=self.binding.generation,
            base_resource_epoch=self.resource_epoch,
            next_resource_epoch=self.resource_epoch + 1,
            old_resident=tuple(sorted(self._resident.items())),
            next_resident=tuple(sorted(next_resident.items())),
            receipt_bytes=receipt_bytes,
        )
        self._prepared = prepared
        return prepared

    def arm(self, prepared: PreparedPublication) -> None:
        self._check_live()
        if prepared is not self._prepared or prepared.base_resource_epoch != self.resource_epoch:
            raise IngressProtocolError("publication plan is stale or foreign")
        ticket = self._ticket()
        if ticket is None:
            raise IngressProtocolError("attempt has no ticket")
        self._check_ticket_binding(ticket)
        armed = self.ledger.arm(ticket.ticket_id, self._record.allocation_ids)
        if armed.phase is not TicketPhase.ARMED:
            raise AssertionError("quota arm did not take effect")
        self._record = self._record.advance(AttemptPhase.ARMED)
        self.assert_consistent()

    def _poison_publication(self, prepared: PreparedPublication) -> None:
        self._poisoned = True
        # A receipt assigned before the failure is not authoritative until the
        # aggregate COMMITTED record exists.  Poison revokes it immediately.
        self._receipt_bytes = None
        self._conservative_ids = tuple(sorted(
            set(dict(prepared.old_resident)) | set(dict(prepared.next_resident))
        ))
        union_charges = dict(prepared.old_resident)
        union_charges.update(dict(prepared.next_resident))
        self._conservative_charged_bytes = sum(union_charges.values())
        self._descriptor_tombstones.update(self._record.descriptor_ids)
        self.registry.tombstone(self._record.descriptor_ids)

    def commit(
        self,
        prepared: PreparedPublication,
        *,
        inject_assignment_failure: bool = False,
        inject_assignment_failure_at: Optional[str] = None,
    ) -> None:
        self._check_live()
        if prepared is not self._prepared or self._record.phase is not AttemptPhase.ARMED:
            raise IngressProtocolError("publication is not armed")
        ticket = self._ticket()
        if ticket is None:
            raise IngressProtocolError("attempt has no ticket")
        self._check_ticket_binding(ticket)
        if inject_assignment_failure:
            self._poison_publication(prepared)
            return
        allowed_cuts = {
            None, "after_quota_commit", "after_retire", "after_ticket_map",
            "after_resident_root", "after_resource_epoch", "after_receipt",
            "after_tombstone", "before_record_commit",
        }
        if inject_assignment_failure_at not in allowed_cuts:
            raise IngressProtocolError("unknown assignment failure cut")

        def cut(name: str) -> None:
            if inject_assignment_failure_at == name:
                raise RuntimeError("injected publication assignment failure at %s" % name)

        try:
            committed = self.ledger.commit(ticket.ticket_id)
            if committed.phase is not TicketPhase.RESIDENT:
                raise AssertionError("quota commit did not take effect")
            cut("after_quota_commit")
            old_ids = set(dict(prepared.old_resident))
            next_ids = set(dict(prepared.next_resident))
            for retired_id in old_ids - next_ids:
                retired_ticket_id = self._resident_ticket_by_allocation[retired_id]
                self.ledger.retire(retired_ticket_id)
                self._retiring_ticket_ids.add(retired_ticket_id)
            cut("after_retire")
            next_ticket_map = {
                allocation_id: ticket_id
                for allocation_id, ticket_id in self._resident_ticket_by_allocation.items()
                if allocation_id in next_ids
            }
            for adopted_id in set(committed.allocation_ids):
                next_ticket_map[adopted_id] = committed.ticket_id
            self._resident_ticket_by_allocation = next_ticket_map
            cut("after_ticket_map")
            self._resident = dict(prepared.next_resident)
            cut("after_resident_root")
            self.resource_epoch = prepared.next_resource_epoch
            cut("after_resource_epoch")
            self._receipt_bytes = prepared.receipt_bytes
            cut("after_receipt")
            self._descriptor_tombstones.update(self._record.descriptor_ids)
            self.registry.tombstone(self._record.descriptor_ids)
            cut("after_tombstone")
            cut("before_record_commit")
            self._record = self._record.advance(AttemptPhase.COMMITTED)
        except Exception:
            self._poison_publication(prepared)
            raise
        self.assert_consistent(allow_advanced_resource_epoch=True)

    def reap_retired(self, ticket_id: str) -> bool:
        """Release a replacement's old allocation after its retirement event."""
        if self._poisoned:
            raise IngressProtocolError("poisoned generation requires generation cleanup")
        if ticket_id not in self._retiring_ticket_ids:
            ticket = self.ledger.ticket(ticket_id)
            if ticket.phase is TicketPhase.RELEASED:
                return False
            raise IngressProtocolError("ticket is not owned by this retirement set")
        ticket = self.ledger.ticket(ticket_id)
        if ticket.process_id != self.binding.process_id or ticket.generation != self.binding.generation:
            raise IngressProtocolError("retiring ticket belongs to another process generation")
        self.ledger.release(ticket_id)
        self._retiring_ticket_ids.remove(ticket_id)
        return True

    def evict_descriptor_tombstones(self, *, generation_terminal: bool = False) -> None:
        if self._poisoned and not self._poison_cleanup_complete:
            raise IngressProtocolError("poisoned generation requires generation cleanup")
        if self._poisoned and not generation_terminal:
            raise IngressProtocolError("poisoned descriptor eviction requires terminal generation")
        for batch_id in tuple(self._batch_ids):
            self.registry.evict_terminal_batch(
                batch_id=batch_id,
                binding=self.binding,
                authoritative_receipt_exists=self._receipt_bytes is not None,
                generation_terminal=generation_terminal,
            )
            self._batch_ids.remove(batch_id)

    def receiver_abort(self) -> None:
        if self._poisoned:
            raise IngressProtocolError("poisoned generation requires generation cleanup")
        if self._record.phase is AttemptPhase.DRAINING:
            return
        ticket = self._ticket()
        if ticket is None:
            raise IngressProtocolError("nothing was reserved")
        self._check_ticket_binding(ticket)
        self.ledger.abort(ticket.ticket_id)
        self._descriptor_tombstones.update(self._record.descriptor_ids)
        self.registry.tombstone(self._record.descriptor_ids)
        self._record = self._record.abort()
        self.assert_consistent()

    def reap(self) -> None:
        if self._poisoned:
            raise IngressProtocolError("poisoned generation requires generation cleanup")
        if self._record.phase is not AttemptPhase.DRAINING:
            raise IngressProtocolError("attempt is not draining")
        ticket = self._ticket()
        if ticket is None:
            raise IngressProtocolError("attempt has no ticket")
        self.ledger.release(ticket.ticket_id)
        self._record = self._record.advance(AttemptPhase.RELEASED)
        self.assert_consistent()

    def cleanup_poisoned_generation(self) -> None:
        """Release all process-generation charges after that generation is dead."""
        if not self._poisoned:
            raise IngressProtocolError("generation is not poisoned")
        for ticket in self.ledger.tickets_for_process(
            self.binding.process_id, self.binding.generation,
        ):
            if ticket.phase is TicketPhase.RESIDENT:
                self.ledger.retire(ticket.ticket_id)
            elif ticket.phase is not TicketPhase.DRAINING:
                self.ledger.abort(ticket.ticket_id)
            self.ledger.release(ticket.ticket_id)
        if self._record.phase not in (AttemptPhase.DRAINING, AttemptPhase.RELEASED):
            self._record = self._record.abort()
        if self._record.phase is AttemptPhase.DRAINING:
            self._record = self._record.advance(AttemptPhase.RELEASED)
        self._resident.clear()
        self._resident_ticket_by_allocation.clear()
        self._retiring_ticket_ids.clear()
        self._conservative_ids = ()
        self._conservative_charged_bytes = 0
        self.resource_epoch += 1
        self._receipt_bytes = None
        self._prepared = None
        self._poison_cleanup_complete = True

    def replay_receipt(self, *, request_digest: str, transition_digest: str) -> bytes:
        if self._poisoned:
            raise IngressProtocolError("poisoned generation has no authoritative receipt")
        if self._receipt_bytes is None:
            raise IngressProtocolError("no stored receipt")
        if request_digest != self.binding.request_digest or transition_digest != self.binding.transition_digest:
            raise IngressProtocolError("transition/request collision")
        # bytes() makes the isolation contract explicit even though bytes are immutable.
        return bytes(bytearray(self._receipt_bytes))

    def descriptor_is_tombstoned(self, descriptor_id: str) -> bool:
        return descriptor_id in self._descriptor_tombstones and self.registry.is_tombstoned(descriptor_id)

    def snapshot(self) -> IngressModelSnapshot:
        ticket = self._ticket()
        return IngressModelSnapshot(
            phase=self._record.phase,
            ticket_phase=None if ticket is None else ticket.phase,
            resource_epoch=self.resource_epoch,
            resident_allocations=tuple(sorted(self._resident.items())),
            poisoned=self._poisoned,
            conservative_allocation_ids=self._conservative_ids,
            conservative_charged_bytes=self._conservative_charged_bytes,
            receipt_bytes=self._receipt_bytes,
        )

    def assert_consistent(self, *, allow_advanced_resource_epoch: bool = False) -> None:
        ticket = self._ticket()
        projected = self._record.projections()["ticket"]
        actual = "none" if ticket is None else ticket.phase.value
        if projected != actual:
            raise AssertionError("aggregate attempt and quota ticket diverged: %s != %s" % (projected, actual))
        if ticket is not None:
            self._check_ticket_binding(ticket)
            if (
                ticket.phase is not TicketPhase.RELEASED
                and self._record.allocation_ids
                and self._record.allocation_ids != ticket.allocation_ids
            ):
                raise AssertionError("aggregate allocation ids diverged")
            if len(self._record.descriptor_ids) != len(self._record.allocation_ids):
                raise AssertionError("descriptor/allocation cardinality diverged")
        if not allow_advanced_resource_epoch and self.resource_epoch != self.binding.base_resource_epoch:
            raise AssertionError("resource epoch advanced before publication")
