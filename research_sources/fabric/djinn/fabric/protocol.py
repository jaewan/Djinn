"""Serialization-independent protocol-v1 value objects.

The wire encoding is intentionally not frozen.  These types define the fields and typed
outcomes that a later encoding must preserve.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


PROTOCOL_VERSION = 1
MAX_IDEMPOTENCY_KEY_BYTES = 128
MAX_IDENTIFIER_BYTES = 256
MAX_INTEGER = (1 << 63) - 1
MAX_JSON_DEPTH = 16
MAX_JSON_NODES = 1024
MAX_CONTAINER_ITEMS = 256
MAX_STRING_BYTES = 8 * 1024

_MANIFEST_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")


class Operation(str, Enum):
    CREATE = "create"
    REGISTER = "register"
    EXECUTE = "execute"
    EXECUTION_STATUS = "execution_status"
    PARK = "park"
    RESTORE = "restore"
    MOVE = "move"
    MATERIALIZE = "materialize"
    CANCEL = "cancel"
    RENEW_LEASE = "renew_lease"
    CLOSE = "close"


_PAYLOAD_FIELDS = {
    Operation.CREATE: (frozenset(), frozenset({"worker_id"})),
    Operation.REGISTER: (frozenset({"model_manifest_digest"}), frozenset()),
    Operation.EXECUTE: (
        frozenset({"execution_id"}),
        frozenset({"value", "queue_timeout_ms"}),
    ),
    Operation.EXECUTION_STATUS: (frozenset({"execution_id"}), frozenset()),
    Operation.PARK: (frozenset(), frozenset()),
    Operation.RESTORE: (frozenset(), frozenset({"target_worker"})),
    Operation.MOVE: (frozenset({"target_worker"}), frozenset()),
    Operation.MATERIALIZE: (frozenset({"output_id"}), frozenset()),
    Operation.CANCEL: (frozenset({"execution_id"}), frozenset()),
    Operation.RENEW_LEASE: (frozenset(), frozenset()),
    Operation.CLOSE: (frozenset(), frozenset()),
}


class SessionPhase(str, Enum):
    CREATED = "created"
    READY = "ready"
    EXECUTING = "executing"
    PARKED = "parked"
    CLOSED = "closed"
    EXPIRED = "expired"


class ExecutionStatus(str, Enum):
    QUEUED = "queued"
    DISPATCHED = "dispatched"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"
    WORKER_REJECTED = "worker_rejected"


class ErrorCode(str, Enum):
    INCOMPATIBLE_VERSION = "incompatible_version"
    MALFORMED_REQUEST = "malformed_request"
    ADMISSION_REJECTED = "admission_rejected"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    UNKNOWN_SESSION = "unknown_session"
    SESSION_COLLECTED = "session_collected"
    UNAUTHORIZED = "unauthorized"
    STALE_EPOCH = "stale_epoch"
    OUT_OF_ORDER = "out_of_order"
    IDEMPOTENCY_CONFLICT = "idempotency_conflict"
    INVALID_TRANSITION = "invalid_transition"
    SESSION_CLOSED = "session_closed"
    LEASE_EXPIRED = "lease_expired"
    MODEL_MANIFEST_NOT_FOUND = "model_manifest_not_found"
    EXECUTION_NOT_FOUND = "execution_not_found"
    OUTPUT_NOT_FOUND = "output_not_found"
    WORKER_REJECTED = "worker_rejected"


class RequestValidationError(ValueError):
    """A programmatic request violates protocol-v1's typed control schema."""


class UnsupportedProtocolVersion(RequestValidationError):
    """The request is structurally valid but uses an unsupported protocol version."""


@dataclass(frozen=True)
class SessionHandle:
    """A public session name plus an opaque bearer capability.

    The session ID is not secret.  The capability must be generated with a CSPRNG in a real
    deployment and is always checked together with the authenticated tenant identity.
    """

    session_id: str
    capability: str


@dataclass(frozen=True)
class Request:
    operation: Operation
    idempotency_key: str
    sequence: int = 0
    protocol_version: int = PROTOCOL_VERSION
    handle: Optional[SessionHandle] = None
    epoch: Optional[int] = None
    payload: Dict[str, Any] = field(default_factory=dict)

    def fingerprint(self) -> str:
        """Return a stable identity used to detect idempotency-key misuse."""

        encoded = json.dumps(
            {
                "protocol_version": self.protocol_version,
                "operation": self.operation.value,
                "idempotency_key": self.idempotency_key,
                "sequence": self.sequence,
                "session_id": self.handle.session_id if self.handle else None,
                "capability": self.handle.capability if self.handle else None,
                "epoch": self.epoch,
                "payload": self.payload,
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class Response:
    ok: bool
    operation: Optional[Operation]
    idempotency_key: str
    epoch: Optional[int] = None
    phase: Optional[SessionPhase] = None
    data: Dict[str, Any] = field(default_factory=dict)
    error: Optional[ErrorCode] = None
    message: str = ""
    replayed: bool = False

    def as_replay(self) -> "Response":
        return Response(
            ok=self.ok,
            operation=self.operation,
            idempotency_key=self.idempotency_key,
            epoch=self.epoch,
            phase=self.phase,
            data=deepcopy(self.data),
            error=self.error,
            message=self.message,
            replayed=True,
        )


def validate_request(request: Request) -> None:
    """Validate the shared programmatic/wire request schema without side effects."""

    if not isinstance(request, Request):
        raise RequestValidationError("request must be a Request")
    if isinstance(request.protocol_version, bool) or not isinstance(request.protocol_version, int):
        raise RequestValidationError("protocol_version must be an integer")
    if request.protocol_version != PROTOCOL_VERSION:
        raise UnsupportedProtocolVersion(
            "protocol version %s is unsupported; expected %s"
            % (request.protocol_version, PROTOCOL_VERSION)
        )
    if not isinstance(request.operation, Operation):
        raise RequestValidationError("operation must be an Operation")
    _validate_text(request.idempotency_key, "idempotency_key", MAX_IDEMPOTENCY_KEY_BYTES)
    _validate_integer(request.sequence, "sequence", minimum=0)
    if request.epoch is not None:
        _validate_integer(request.epoch, "epoch", minimum=1)
    if request.handle is not None:
        if not isinstance(request.handle, SessionHandle):
            raise RequestValidationError("handle must be a SessionHandle or null")
        _validate_text(request.handle.session_id, "handle.session_id", MAX_IDENTIFIER_BYTES)
        _validate_text(request.handle.capability, "handle.capability", MAX_IDENTIFIER_BYTES)
    if not isinstance(request.payload, dict):
        raise RequestValidationError("payload must be an object")
    _validate_json_value(request.payload)

    if request.operation == Operation.CREATE:
        if request.handle is not None or request.epoch is not None or request.sequence != 0:
            raise RequestValidationError("create requires null handle/epoch and sequence 0")
    elif request.handle is None or request.epoch is None or request.sequence < 1:
        raise RequestValidationError(
            "session operation requires handle, epoch, and sequence >= 1"
        )

    required, optional = _PAYLOAD_FIELDS[request.operation]
    actual = set(request.payload)
    if not required.issubset(actual) or not actual.issubset(required | optional):
        raise RequestValidationError(
            "%s payload keys differ; missing=%s unknown=%s"
            % (
                request.operation.value,
                sorted(required - actual),
                sorted(actual - required - optional),
            )
        )

    for field_name in ("worker_id", "target_worker", "execution_id", "output_id"):
        if field_name in request.payload:
            _validate_text(request.payload[field_name], field_name, MAX_IDENTIFIER_BYTES)
    if "queue_timeout_ms" in request.payload:
        _validate_integer(request.payload["queue_timeout_ms"], "queue_timeout_ms", minimum=0)
    if request.operation == Operation.REGISTER:
        digest = request.payload["model_manifest_digest"]
        if not isinstance(digest, str) or not _MANIFEST_DIGEST.fullmatch(digest):
            raise RequestValidationError(
                "model_manifest_digest must be sha256:<64 lowercase hex digits>"
            )


def _validate_integer(value: Any, field_name: str, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RequestValidationError("%s must be an integer" % field_name)
    if value < minimum or value > MAX_INTEGER:
        raise RequestValidationError(
            "%s must be in [%d, %d]" % (field_name, minimum, MAX_INTEGER)
        )


def _validate_text(value: Any, field_name: str, maximum: int) -> None:
    if not isinstance(value, str) or not value:
        raise RequestValidationError("%s must be a non-empty string" % field_name)
    try:
        size = len(value.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise RequestValidationError("%s is not valid UTF-8: %s" % (field_name, exc))
    if size > maximum:
        raise RequestValidationError(
            "%s length %d exceeds limit %d" % (field_name, size, maximum)
        )


def _validate_json_value(root: Any) -> None:
    nodes = [0]
    ancestors = set()

    def visit(value: Any, depth: int, path: str) -> None:
        nodes[0] += 1
        if nodes[0] > MAX_JSON_NODES:
            raise RequestValidationError(
                "payload JSON node count exceeds limit %d" % MAX_JSON_NODES
            )
        if depth > MAX_JSON_DEPTH:
            raise RequestValidationError(
                "payload JSON depth exceeds limit %d" % MAX_JSON_DEPTH
            )
        if value is None or isinstance(value, bool):
            return
        if isinstance(value, str):
            _validate_json_text(value, path)
            return
        if isinstance(value, int):
            if abs(value) > MAX_INTEGER:
                raise RequestValidationError("%s integer exceeds signed 63-bit limit" % path)
            return
        if isinstance(value, float):
            if not math.isfinite(value):
                raise RequestValidationError("%s number must be finite" % path)
            return
        if isinstance(value, (list, dict)):
            identity = id(value)
            if identity in ancestors:
                raise RequestValidationError("%s contains a container cycle" % path)
            if len(value) > MAX_CONTAINER_ITEMS:
                raise RequestValidationError(
                    "%s item count exceeds limit %d" % (path, MAX_CONTAINER_ITEMS)
                )
            ancestors.add(identity)
            try:
                if isinstance(value, list):
                    for index, child in enumerate(value):
                        visit(child, depth + 1, "%s[%d]" % (path, index))
                else:
                    for key, child in value.items():
                        if not isinstance(key, str):
                            raise RequestValidationError("%s key must be a string" % path)
                        _validate_json_text(key, path + " key")
                        visit(child, depth + 1, "%s.%s" % (path, key))
            finally:
                ancestors.remove(identity)
            return
        raise RequestValidationError(
            "%s has unsupported value type %s" % (path, type(value).__name__)
        )

    visit(root, 1, "payload")


def _validate_json_text(value: str, path: str) -> None:
    try:
        size = len(value.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise RequestValidationError("%s is not valid UTF-8: %s" % (path, exc))
    if size > MAX_STRING_BYTES:
        raise RequestValidationError(
            "%s length %d exceeds limit %d" % (path, size, MAX_STRING_BYTES)
        )
