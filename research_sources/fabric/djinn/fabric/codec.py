"""Bounded canonical JSON request framing for Djinn Fabric protocol v1.

The control frame is a four-byte unsigned big-endian body length followed by one UTF-8 JSON
object.  Length validation is deliberately exposed separately so a network transport can reject
an oversized declaration before allocating or reading its body.
"""

from __future__ import annotations

import json
import math
from enum import Enum
from typing import Any, Dict, Iterable, Tuple, Union

from .protocol import (
    MAX_CONTAINER_ITEMS,
    MAX_IDEMPOTENCY_KEY_BYTES,
    MAX_IDENTIFIER_BYTES,
    MAX_INTEGER,
    MAX_JSON_DEPTH,
    MAX_JSON_NODES,
    MAX_STRING_BYTES,
    PROTOCOL_VERSION,
    Operation,
    Request,
    RequestValidationError,
    Response,
    SessionHandle,
    UnsupportedProtocolVersion,
    validate_request,
)


FRAME_HEADER_BYTES = 4
MAX_FRAME_BYTES = 64 * 1024
MAX_NUMBER_TOKEN_CHARS = 64

_ROOT_KEYS = {
    "protocol_version",
    "operation",
    "idempotency_key",
    "sequence",
    "handle",
    "epoch",
    "payload",
}
_HANDLE_KEYS = {"session_id", "capability"}
BytesLike = Union[bytes, bytearray, memoryview]


class ParseErrorCode(str, Enum):
    INVALID_FRAME = "invalid_frame"
    FRAME_TOO_SHORT = "frame_too_short"
    FRAME_TOO_LARGE = "frame_too_large"
    LENGTH_MISMATCH = "length_mismatch"
    INVALID_UTF8 = "invalid_utf8"
    INVALID_JSON = "invalid_json"
    DUPLICATE_KEY = "duplicate_key"
    UNSUPPORTED_VERSION = "unsupported_version"
    INVALID_SCHEMA = "invalid_schema"
    LIMIT_EXCEEDED = "limit_exceeded"


class ProtocolParseError(ValueError):
    """A typed, client-caused frame or schema failure."""

    def __init__(self, code: ParseErrorCode, message: str):
        super().__init__(message)
        self.code = code
        self.message = message

    def as_dict(self) -> Dict[str, str]:
        return {"error": self.code.value, "message": self.message}


class _DuplicateKey(ValueError):
    def __init__(self, key: str):
        super().__init__(key)
        self.key = key


class _InvalidConstant(ValueError):
    pass


class _NumberLimit(ValueError):
    pass


def decode_length_prefix(prefix: BytesLike) -> int:
    """Validate a complete four-byte header before a transport reads the body."""

    if not isinstance(prefix, (bytes, bytearray, memoryview)):
        raise ProtocolParseError(ParseErrorCode.INVALID_FRAME, "frame prefix must be bytes")
    if len(prefix) < FRAME_HEADER_BYTES:
        raise ProtocolParseError(
            ParseErrorCode.FRAME_TOO_SHORT,
            "frame header requires exactly %d bytes" % FRAME_HEADER_BYTES,
        )
    if len(prefix) != FRAME_HEADER_BYTES:
        raise ProtocolParseError(
            ParseErrorCode.INVALID_FRAME,
            "length-prefix decoder accepts exactly %d bytes" % FRAME_HEADER_BYTES,
        )
    declared = int.from_bytes(prefix, "big", signed=False)
    if declared == 0:
        raise ProtocolParseError(ParseErrorCode.INVALID_FRAME, "zero-length JSON body is invalid")
    if declared > MAX_FRAME_BYTES:
        raise ProtocolParseError(
            ParseErrorCode.FRAME_TOO_LARGE,
            "declared body length %d exceeds limit %d" % (declared, MAX_FRAME_BYTES),
        )
    return declared


def encode_frame(request: Request) -> bytes:
    """Encode a valid request as one deterministic length-prefixed frame."""

    if not isinstance(request, Request):
        raise ProtocolParseError(ParseErrorCode.INVALID_SCHEMA, "encoder requires a Request")
    obj = _request_to_object(request)
    _validate_tree(obj)
    try:
        validate_request(request)
    except UnsupportedProtocolVersion as exc:
        raise ProtocolParseError(ParseErrorCode.UNSUPPORTED_VERSION, str(exc))
    except RequestValidationError as exc:
        raise ProtocolParseError(ParseErrorCode.INVALID_SCHEMA, str(exc))
    try:
        body = json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise ProtocolParseError(ParseErrorCode.INVALID_SCHEMA, "request is not JSON-safe: %s" % exc)
    if len(body) > MAX_FRAME_BYTES:
        raise ProtocolParseError(
            ParseErrorCode.FRAME_TOO_LARGE,
            "encoded body length %d exceeds limit %d" % (len(body), MAX_FRAME_BYTES),
        )
    return len(body).to_bytes(FRAME_HEADER_BYTES, "big") + body


def decode_frame(frame: BytesLike) -> Request:
    """Decode one complete request frame or raise ``ProtocolParseError``."""

    if not isinstance(frame, (bytes, bytearray, memoryview)):
        raise ProtocolParseError(ParseErrorCode.INVALID_FRAME, "frame must be bytes")
    if len(frame) < FRAME_HEADER_BYTES:
        raise ProtocolParseError(
            ParseErrorCode.FRAME_TOO_SHORT,
            "frame is shorter than the %d-byte header" % FRAME_HEADER_BYTES,
        )
    view = memoryview(frame)
    declared = decode_length_prefix(view[:FRAME_HEADER_BYTES])
    actual = len(view) - FRAME_HEADER_BYTES
    if actual != declared:
        raise ProtocolParseError(
            ParseErrorCode.LENGTH_MISMATCH,
            "declared body length %d does not match actual length %d" % (declared, actual),
        )
    body = view[FRAME_HEADER_BYTES:].tobytes()
    try:
        text = body.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ProtocolParseError(ParseErrorCode.INVALID_UTF8, "body is not valid UTF-8: %s" % exc)
    try:
        obj = json.loads(
            text,
            object_pairs_hook=_object_without_duplicates,
            parse_constant=_reject_json_constant,
            parse_int=_parse_json_int,
            parse_float=_parse_json_float,
        )
    except _DuplicateKey as exc:
        raise ProtocolParseError(ParseErrorCode.DUPLICATE_KEY, "duplicate JSON key: %s" % exc.key)
    except _InvalidConstant as exc:
        raise ProtocolParseError(ParseErrorCode.INVALID_JSON, str(exc))
    except _NumberLimit as exc:
        raise ProtocolParseError(ParseErrorCode.LIMIT_EXCEEDED, str(exc))
    except (json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise ProtocolParseError(ParseErrorCode.INVALID_JSON, "invalid JSON: %s" % exc)
    _validate_tree(obj)
    return _request_from_object(obj)


def dispatch_frame(coordinator: Any, authenticated_tenant: str, frame: BytesLike) -> Response:
    """Parse before invoking the coordinator, making parse failure side-effect free."""

    request = decode_frame(frame)
    return coordinator.handle(authenticated_tenant, request)


def _object_without_duplicates(pairs: Iterable[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKey(key)
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise _InvalidConstant("non-finite JSON constant is forbidden: %s" % value)


def _parse_json_int(token: str) -> int:
    if len(token) > MAX_NUMBER_TOKEN_CHARS:
        raise _NumberLimit("integer token exceeds %d characters" % MAX_NUMBER_TOKEN_CHARS)
    value = int(token)
    if abs(value) > MAX_INTEGER:
        raise _NumberLimit("integer magnitude exceeds signed 63-bit limit")
    return value


def _parse_json_float(token: str) -> float:
    if len(token) > MAX_NUMBER_TOKEN_CHARS:
        raise _NumberLimit("float token exceeds %d characters" % MAX_NUMBER_TOKEN_CHARS)
    value = float(token)
    if not math.isfinite(value):
        raise _InvalidConstant("non-finite JSON number is forbidden: %s" % token)
    return value


def _utf8_size(value: str, path: str) -> int:
    try:
        return len(value.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise ProtocolParseError(
            ParseErrorCode.INVALID_UTF8,
            "%s contains a non-UTF-8 Unicode surrogate: %s" % (path, exc),
        )


def _validate_tree(root: Any) -> None:
    nodes = [0]

    def visit(value: Any, depth: int, path: str) -> None:
        nodes[0] += 1
        if nodes[0] > MAX_JSON_NODES:
            raise ProtocolParseError(
                ParseErrorCode.LIMIT_EXCEEDED,
                "JSON node count exceeds limit %d" % MAX_JSON_NODES,
            )
        if depth > MAX_JSON_DEPTH:
            raise ProtocolParseError(
                ParseErrorCode.LIMIT_EXCEEDED,
                "JSON depth exceeds limit %d" % MAX_JSON_DEPTH,
            )
        if value is None or isinstance(value, bool):
            return
        if isinstance(value, str):
            size = _utf8_size(value, path)
            if size > MAX_STRING_BYTES:
                raise ProtocolParseError(
                    ParseErrorCode.LIMIT_EXCEEDED,
                    "%s string length %d exceeds limit %d" % (path, size, MAX_STRING_BYTES),
                )
            return
        if isinstance(value, int):
            if abs(value) > MAX_INTEGER:
                raise ProtocolParseError(
                    ParseErrorCode.LIMIT_EXCEEDED,
                    "%s integer magnitude exceeds signed 63-bit limit" % path,
                )
            return
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ProtocolParseError(ParseErrorCode.INVALID_JSON, "%s number is non-finite" % path)
            return
        if isinstance(value, list):
            if len(value) > MAX_CONTAINER_ITEMS:
                raise ProtocolParseError(
                    ParseErrorCode.LIMIT_EXCEEDED,
                    "%s item count %d exceeds limit %d" % (path, len(value), MAX_CONTAINER_ITEMS),
                )
            for index, child in enumerate(value):
                visit(child, depth + 1, "%s[%d]" % (path, index))
            return
        if isinstance(value, dict):
            if len(value) > MAX_CONTAINER_ITEMS:
                raise ProtocolParseError(
                    ParseErrorCode.LIMIT_EXCEEDED,
                    "%s item count %d exceeds limit %d" % (path, len(value), MAX_CONTAINER_ITEMS),
                )
            for key, child in value.items():
                if not isinstance(key, str):
                    raise ProtocolParseError(ParseErrorCode.INVALID_SCHEMA, "%s key is not a string" % path)
                key_size = _utf8_size(key, path + " key")
                if key_size > MAX_STRING_BYTES:
                    raise ProtocolParseError(
                        ParseErrorCode.LIMIT_EXCEEDED,
                        "%s key length %d exceeds limit %d" % (path, key_size, MAX_STRING_BYTES),
                    )
                visit(child, depth + 1, "%s.%s" % (path, key))
            return
        raise ProtocolParseError(
            ParseErrorCode.INVALID_SCHEMA,
            "%s has unsupported value type %s" % (path, type(value).__name__),
        )

    visit(root, 1, "request")


def _require_exact_keys(obj: Dict[str, Any], expected: set, path: str) -> None:
    actual = set(obj)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        raise ProtocolParseError(
            ParseErrorCode.INVALID_SCHEMA,
            "%s keys differ; missing=%s unknown=%s" % (path, missing, unknown),
        )


def _require_int(value: Any, path: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProtocolParseError(ParseErrorCode.INVALID_SCHEMA, "%s must be an integer" % path)
    if value < minimum or value > MAX_INTEGER:
        raise ProtocolParseError(
            ParseErrorCode.INVALID_SCHEMA,
            "%s must be in [%d, %d]" % (path, minimum, MAX_INTEGER),
        )
    return value


def _require_identifier(value: Any, path: str, maximum: int = MAX_IDENTIFIER_BYTES) -> str:
    if not isinstance(value, str) or not value:
        raise ProtocolParseError(ParseErrorCode.INVALID_SCHEMA, "%s must be a non-empty string" % path)
    size = _utf8_size(value, path)
    if size > maximum:
        raise ProtocolParseError(
            ParseErrorCode.LIMIT_EXCEEDED,
            "%s length %d exceeds limit %d" % (path, size, maximum),
        )
    return value


def _request_from_object(obj: Any) -> Request:
    if not isinstance(obj, dict):
        raise ProtocolParseError(ParseErrorCode.INVALID_SCHEMA, "request root must be an object")
    _require_exact_keys(obj, _ROOT_KEYS, "request")

    version = _require_int(obj["protocol_version"], "protocol_version", 0)
    if version != PROTOCOL_VERSION:
        raise ProtocolParseError(
            ParseErrorCode.UNSUPPORTED_VERSION,
            "protocol version %d is unsupported; expected %d" % (version, PROTOCOL_VERSION),
        )
    try:
        operation = Operation(obj["operation"])
    except (TypeError, ValueError):
        raise ProtocolParseError(ParseErrorCode.INVALID_SCHEMA, "operation is unknown or not a string")

    idempotency_key = _require_identifier(
        obj["idempotency_key"], "idempotency_key", MAX_IDEMPOTENCY_KEY_BYTES
    )
    sequence = _require_int(obj["sequence"], "sequence", 0)
    payload = obj["payload"]
    if not isinstance(payload, dict):
        raise ProtocolParseError(ParseErrorCode.INVALID_SCHEMA, "payload must be an object")

    raw_handle = obj["handle"]
    handle = None
    if raw_handle is not None:
        if not isinstance(raw_handle, dict):
            raise ProtocolParseError(ParseErrorCode.INVALID_SCHEMA, "handle must be an object or null")
        _require_exact_keys(raw_handle, _HANDLE_KEYS, "handle")
        handle = SessionHandle(
            session_id=_require_identifier(raw_handle["session_id"], "handle.session_id"),
            capability=_require_identifier(raw_handle["capability"], "handle.capability"),
        )

    raw_epoch = obj["epoch"]
    epoch = None if raw_epoch is None else _require_int(raw_epoch, "epoch", 1)
    if operation == Operation.CREATE:
        if handle is not None or epoch is not None or sequence != 0:
            raise ProtocolParseError(
                ParseErrorCode.INVALID_SCHEMA,
                "create requires null handle/epoch and sequence 0",
            )
    elif handle is None or epoch is None or sequence < 1:
        raise ProtocolParseError(
            ParseErrorCode.INVALID_SCHEMA,
            "session operation requires handle, epoch, and sequence >= 1",
        )

    request = Request(
        operation=operation,
        idempotency_key=idempotency_key,
        sequence=sequence,
        protocol_version=version,
        handle=handle,
        epoch=epoch,
        payload=payload,
    )
    try:
        validate_request(request)
    except UnsupportedProtocolVersion as exc:
        raise ProtocolParseError(ParseErrorCode.UNSUPPORTED_VERSION, str(exc))
    except RequestValidationError as exc:
        raise ProtocolParseError(ParseErrorCode.INVALID_SCHEMA, str(exc))
    return request


def _request_to_object(request: Request) -> Dict[str, Any]:
    try:
        operation = request.operation.value
    except AttributeError:
        raise ProtocolParseError(ParseErrorCode.INVALID_SCHEMA, "request operation must be an Operation")
    handle = None
    if request.handle is not None:
        if not isinstance(request.handle, SessionHandle):
            raise ProtocolParseError(ParseErrorCode.INVALID_SCHEMA, "request handle must be a SessionHandle")
        handle = {
            "session_id": request.handle.session_id,
            "capability": request.handle.capability,
        }
    return {
        "protocol_version": request.protocol_version,
        "operation": operation,
        "idempotency_key": request.idempotency_key,
        "sequence": request.sequence,
        "handle": handle,
        "epoch": request.epoch,
        "payload": request.payload,
    }
