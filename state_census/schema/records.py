"""Strict immutable records emitted by state-census instrumentation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from enum import Enum
from typing import Any, Dict, Optional, Tuple, Type, TypeVar, Union, get_type_hints

from .enums import BoundaryPhase, EvidenceLevel, ReasonCode, RootProvenance, TerminalStatus


SCHEMA_VERSION = "0.1.0"
MAX_ISSUE_DETAIL_UTF8_BYTES = 512


class SchemaDecodeError(ValueError):
    """Raised when serialized telemetry does not exactly match this schema."""


RecordT = TypeVar("RecordT", bound="StrictRecord")


def _encode(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, tuple):
        return [_encode(item) for item in value]
    if value is None or type(value) in (bool, int, float, str):
        return value
    raise TypeError("unsupported schema value: {!r}".format(type(value).__name__))


def _decode(annotation: Any, value: Any, path: str) -> Any:
    origin = getattr(annotation, "__origin__", None)
    args = getattr(annotation, "__args__", ())

    if origin is Union:
        non_none = tuple(arg for arg in args if arg is not type(None))
        if value is None and len(non_none) != len(args):
            return None
        if len(non_none) == 1:
            return _decode(non_none[0], value, path)
        raise SchemaDecodeError("{} uses an unsupported union".format(path))

    if origin in (tuple, Tuple):
        if not isinstance(value, list):
            raise SchemaDecodeError("{} must be a JSON array".format(path))
        if len(args) != 2 or args[1] is not Ellipsis:
            raise SchemaDecodeError("{} uses an unsupported tuple type".format(path))
        return tuple(_decode(args[0], item, "{}[{}]".format(path, index)) for index, item in enumerate(value))

    if isinstance(annotation, type) and issubclass(annotation, Enum):
        if not isinstance(value, str):
            raise SchemaDecodeError("{} must be a string enum value".format(path))
        try:
            return annotation(value)
        except ValueError as exc:
            raise SchemaDecodeError("{} has unknown {} value {!r}".format(path, annotation.__name__, value)) from exc

    if annotation is bool:
        if type(value) is not bool:
            raise SchemaDecodeError("{} must be a boolean".format(path))
        return value
    if annotation is int:
        if type(value) is not int:
            raise SchemaDecodeError("{} must be an integer".format(path))
        return value
    if annotation is float:
        if type(value) is not float:
            raise SchemaDecodeError("{} must be a float".format(path))
        return value
    if annotation is str:
        if type(value) is not str:
            raise SchemaDecodeError("{} must be a string".format(path))
        return value

    raise SchemaDecodeError("{} has unsupported annotation {!r}".format(path, annotation))


def _reject_duplicate_keys(pairs: Any) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SchemaDecodeError("duplicate JSON field {!r}".format(key))
        result[key] = value
    return result


class StrictRecord:
    """Serialization behavior shared by all frozen records."""

    def to_dict(self) -> Dict[str, Any]:
        return {item.name: _encode(getattr(self, item.name)) for item in fields(self)}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls: Type[RecordT], payload: Dict[str, Any]) -> RecordT:
        if type(payload) is not dict:
            raise SchemaDecodeError("{} payload must be an object".format(cls.__name__))

        record_fields = tuple(fields(cls))
        expected = {item.name for item in record_fields}
        supplied = set(payload)
        missing = sorted(expected - supplied)
        extra = sorted(supplied - expected)
        if missing or extra:
            raise SchemaDecodeError(
                "{} fields do not match schema; missing={}, extra={}".format(cls.__name__, missing, extra)
            )
        if payload["schema_version"] != SCHEMA_VERSION:
            raise SchemaDecodeError(
                "unsupported schema_version {!r}; expected {!r}".format(payload["schema_version"], SCHEMA_VERSION)
            )

        type_hints = get_type_hints(cls)
        kwargs = {
            item.name: _decode(type_hints[item.name], payload[item.name], "{}.{}".format(cls.__name__, item.name))
            for item in record_fields
            if item.init
        }
        try:
            return cls(**kwargs)
        except (TypeError, ValueError) as exc:
            raise SchemaDecodeError("invalid {}: {}".format(cls.__name__, exc)) from exc

    @classmethod
    def from_json(cls: Type[RecordT], payload: str) -> RecordT:
        try:
            decoded = json.loads(payload, object_pairs_hook=_reject_duplicate_keys)
        except SchemaDecodeError:
            raise
        except (TypeError, ValueError) as exc:
            raise SchemaDecodeError("invalid JSON: {}".format(exc)) from exc
        return cls.from_dict(decoded)


def _require_identifier(name: str, value: str) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError("{} must be non-empty".format(name))


def _require_nonnegative(name: str, value: Optional[int]) -> None:
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError("{} must be non-negative".format(name))


def _require_reason_codes(reason_codes: Tuple[ReasonCode, ...]) -> None:
    if type(reason_codes) is not tuple or any(type(code) is not ReasonCode for code in reason_codes):
        raise ValueError("reason_codes must be a tuple of ReasonCode values")
    if len(set(reason_codes)) != len(reason_codes):
        raise ValueError("reason_codes must not contain duplicates")


def _require_enum(name: str, value: Any, enum_type: Type[Enum]) -> None:
    if type(value) is not enum_type:
        raise ValueError("{} must be a {} value".format(name, enum_type.__name__))


def _require_optional_string(name: str, value: Optional[str]) -> None:
    if value is not None and (type(value) is not str or not value):
        raise ValueError("{} must be a non-empty string when present".format(name))


@dataclass(frozen=True)
class ApplicationRecord(StrictRecord):
    application_id: str
    lineage_id: str
    display_name: str
    framework: str
    framework_version: str
    implementation_locator: str
    source_evidence: EvidenceLevel
    reason_codes: Tuple[ReasonCode, ...] = ()
    schema_version: str = field(default=SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        for name in ("application_id", "lineage_id", "display_name", "framework", "implementation_locator"):
            _require_identifier(name, getattr(self, name))
        if type(self.framework_version) is not str:
            raise ValueError("framework_version must be a string")
        _require_enum("source_evidence", self.source_evidence, EvidenceLevel)
        _require_reason_codes(self.reason_codes)


@dataclass(frozen=True)
class RunRecord(StrictRecord):
    application_id: str
    run_id: str
    lineage_id: str
    terminal_status: TerminalStatus
    collector_version: str
    reproduction_attempt: int
    started_at_ns: int
    ended_at_ns: int
    status_evidence: EvidenceLevel
    reason_codes: Tuple[ReasonCode, ...] = ()
    schema_version: str = field(default=SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        for name in ("application_id", "run_id", "lineage_id", "collector_version"):
            _require_identifier(name, getattr(self, name))
        for name in ("reproduction_attempt", "started_at_ns", "ended_at_ns"):
            _require_nonnegative(name, getattr(self, name))
        if self.ended_at_ns < self.started_at_ns:
            raise ValueError("ended_at_ns must not precede started_at_ns")
        _require_enum("terminal_status", self.terminal_status, TerminalStatus)
        _require_enum("status_evidence", self.status_evidence, EvidenceLevel)
        _require_reason_codes(self.reason_codes)


@dataclass(frozen=True)
class BoundaryRecord(StrictRecord):
    application_id: str
    run_id: str
    boundary_id: str
    lineage_id: str
    sequence_index: int
    phase: BoundaryPhase
    phase_evidence: EvidenceLevel
    captured_at_ns: int
    total_supported_rooted_storage_bytes: int
    rooted_storage_evidence: EvidenceLevel
    reason_codes: Tuple[ReasonCode, ...] = ()
    schema_version: str = field(default=SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        for name in ("application_id", "run_id", "boundary_id", "lineage_id"):
            _require_identifier(name, getattr(self, name))
        for name in (
            "sequence_index",
            "captured_at_ns",
            "total_supported_rooted_storage_bytes",
        ):
            _require_nonnegative(name, getattr(self, name))
        _require_enum("phase", self.phase, BoundaryPhase)
        _require_enum("phase_evidence", self.phase_evidence, EvidenceLevel)
        _require_enum("rooted_storage_evidence", self.rooted_storage_evidence, EvidenceLevel)
        _require_reason_codes(self.reason_codes)


@dataclass(frozen=True)
class DeviceCoverageRecord(StrictRecord):
    """Root-to-allocator coverage for exactly one runtime device."""

    application_id: str
    run_id: str
    boundary_id: str
    lineage_id: str
    device: str
    matched_rooted_storage_bytes: int
    rooted_storage_evidence: EvidenceLevel
    allocator_active_bytes: Optional[int]
    allocator_reserved_bytes: Optional[int]
    unmatched_allocator_active_bytes: Optional[int]
    allocator_evidence: EvidenceLevel
    reason_codes: Tuple[ReasonCode, ...] = ()
    schema_version: str = field(default=SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        for name in ("application_id", "run_id", "boundary_id", "lineage_id", "device"):
            _require_identifier(name, getattr(self, name))
        for name in (
            "matched_rooted_storage_bytes",
            "allocator_active_bytes",
            "allocator_reserved_bytes",
            "unmatched_allocator_active_bytes",
        ):
            _require_nonnegative(name, getattr(self, name))
        _require_enum("rooted_storage_evidence", self.rooted_storage_evidence, EvidenceLevel)
        _require_enum("allocator_evidence", self.allocator_evidence, EvidenceLevel)
        if self.allocator_active_bytes is not None:
            expected = max(0, self.allocator_active_bytes - self.matched_rooted_storage_bytes)
            if self.unmatched_allocator_active_bytes != expected:
                raise ValueError("unmatched_allocator_active_bytes must equal max(0, active - matched)")
        elif self.unmatched_allocator_active_bytes is not None:
            raise ValueError("unmatched allocator bytes require allocator_active_bytes")
        if self.allocator_evidence is EvidenceLevel.UNKNOWN and (
            self.allocator_active_bytes is not None or self.allocator_reserved_bytes is not None
        ):
            raise ValueError("unknown allocator evidence cannot carry allocator byte counts")
        _require_reason_codes(self.reason_codes)


@dataclass(frozen=True)
class CollectorIssueRecord(StrictRecord):
    """One explicit collector limitation or unsupported observation."""

    application_id: str
    run_id: str
    boundary_id: str
    lineage_id: str
    issue_id: str
    path: str
    object_type: str
    reason_code: ReasonCode
    evidence: EvidenceLevel
    detail: Optional[str] = None
    schema_version: str = field(default=SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        for name in (
            "application_id",
            "run_id",
            "boundary_id",
            "lineage_id",
            "issue_id",
            "path",
            "object_type",
        ):
            _require_identifier(name, getattr(self, name))
        _require_enum("reason_code", self.reason_code, ReasonCode)
        _require_enum("evidence", self.evidence, EvidenceLevel)
        _require_optional_string("detail", self.detail)
        if self.detail is not None and len(self.detail.encode("utf-8")) > MAX_ISSUE_DETAIL_UTF8_BYTES:
            raise ValueError("detail exceeds {} UTF-8 bytes".format(MAX_ISSUE_DETAIL_UTF8_BYTES))


@dataclass(frozen=True)
class StorageRecord(StrictRecord):
    application_id: str
    run_id: str
    boundary_id: str
    storage_record_id: str
    lineage_id: str
    storage_epoch: int
    size_bytes: int
    device: str
    implementation_token: Optional[str]
    token_evidence: EvidenceLevel
    data_ptr: Optional[int]
    data_ptr_evidence: EvidenceLevel
    identity_evidence: EvidenceLevel
    root_paths: Tuple[str, ...]
    root_provenance: Tuple[RootProvenance, ...]
    matched_to_allocator: Optional[bool]
    allocator_match_evidence: EvidenceLevel
    content_digest: Optional[str]
    content_hash_algorithm: Optional[str]
    content_hash_evidence: EvidenceLevel
    reason_codes: Tuple[ReasonCode, ...] = ()
    schema_version: str = field(default=SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        for name in ("application_id", "run_id", "boundary_id", "storage_record_id", "lineage_id", "device"):
            _require_identifier(name, getattr(self, name))
        for name in ("storage_epoch", "size_bytes", "data_ptr"):
            _require_nonnegative(name, getattr(self, name))
        _require_optional_string("implementation_token", self.implementation_token)
        _require_optional_string("content_digest", self.content_digest)
        _require_optional_string("content_hash_algorithm", self.content_hash_algorithm)
        if type(self.root_paths) is not tuple or any(type(path) is not str for path in self.root_paths):
            raise ValueError("root_paths must be a tuple of strings")
        if type(self.root_provenance) is not tuple or any(
            type(provenance) is not RootProvenance for provenance in self.root_provenance
        ):
            raise ValueError("root_provenance must be a tuple of RootProvenance values")
        if len(self.root_paths) != len(self.root_provenance):
            raise ValueError("root_paths and root_provenance must have equal length")
        if len(set(self.root_paths)) != len(self.root_paths):
            raise ValueError("root_paths must not contain duplicates")
        if any(not path for path in self.root_paths):
            raise ValueError("root_paths must be non-empty strings")
        if (self.content_digest is None) != (self.content_hash_algorithm is None):
            raise ValueError("content digest and algorithm must either both be present or both be absent")
        if self.content_digest is None and self.content_hash_evidence is not EvidenceLevel.UNKNOWN:
            raise ValueError("missing content hash must have unknown evidence")
        if self.content_digest is not None and self.content_hash_evidence is EvidenceLevel.UNKNOWN:
            raise ValueError("present content hash must identify its evidence")
        if self.implementation_token is None and self.token_evidence is not EvidenceLevel.UNKNOWN:
            raise ValueError("missing implementation token must have unknown evidence")
        if self.data_ptr is None and self.data_ptr_evidence is not EvidenceLevel.UNKNOWN:
            raise ValueError("missing data_ptr must have unknown evidence")
        if self.matched_to_allocator is None and self.allocator_match_evidence is not EvidenceLevel.UNKNOWN:
            raise ValueError("unknown allocator match must have unknown evidence")
        if self.matched_to_allocator is not None and type(self.matched_to_allocator) is not bool:
            raise ValueError("matched_to_allocator must be a boolean when present")
        for name in (
            "token_evidence",
            "data_ptr_evidence",
            "identity_evidence",
            "allocator_match_evidence",
            "content_hash_evidence",
        ):
            _require_enum(name, getattr(self, name), EvidenceLevel)
        _require_reason_codes(self.reason_codes)


@dataclass(frozen=True)
class ViewRecord(StrictRecord):
    application_id: str
    run_id: str
    boundary_id: str
    storage_record_id: str
    view_id: str
    lineage_id: str
    tensor_token: Optional[str]
    tensor_token_evidence: EvidenceLevel
    root_path: str
    root_provenance: RootProvenance
    storage_offset_elements: int
    shape: Tuple[int, ...]
    stride: Tuple[int, ...]
    dtype: str
    layout: str
    device: str
    requires_grad: bool
    view_evidence: EvidenceLevel
    reason_codes: Tuple[ReasonCode, ...] = ()
    schema_version: str = field(default=SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        for name in (
            "application_id",
            "run_id",
            "boundary_id",
            "storage_record_id",
            "view_id",
            "lineage_id",
            "root_path",
            "dtype",
            "layout",
            "device",
        ):
            _require_identifier(name, getattr(self, name))
        _require_nonnegative("storage_offset_elements", self.storage_offset_elements)
        _require_optional_string("tensor_token", self.tensor_token)
        if type(self.shape) is not tuple or any(type(dimension) is not int for dimension in self.shape):
            raise ValueError("shape must be a tuple of integers")
        if type(self.stride) is not tuple or any(type(dimension) is not int for dimension in self.stride):
            raise ValueError("stride must be a tuple of integers")
        if len(self.shape) != len(self.stride):
            raise ValueError("shape and stride must have equal rank")
        if any(dimension < 0 for dimension in self.shape):
            raise ValueError("shape dimensions must be non-negative")
        if self.tensor_token is None and self.tensor_token_evidence is not EvidenceLevel.UNKNOWN:
            raise ValueError("missing tensor token must have unknown evidence")
        if type(self.requires_grad) is not bool:
            raise ValueError("requires_grad must be a boolean")
        _require_enum("tensor_token_evidence", self.tensor_token_evidence, EvidenceLevel)
        _require_enum("root_provenance", self.root_provenance, RootProvenance)
        _require_enum("view_evidence", self.view_evidence, EvidenceLevel)
        _require_reason_codes(self.reason_codes)
