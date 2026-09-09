"""Immutable evidence records for the semantic-gate telemetry vertical slice."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Iterable


SCHEMA = "djinn.semantic-telemetry/v1"


class EvidenceState(str, Enum):
    OBSERVED = "OBSERVED"
    UNKNOWN = "UNKNOWN"
    IRRELEVANT = "IRRELEVANT"


class LedgerConflict(ValueError):
    pass


def _nonempty(label: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")


def _safe_text(label: str, value: str) -> None:
    _nonempty(label, value)
    lowered = value.lower()
    if any(marker in lowered for marker in ("tensor(", "data_ptr", "_cdata", "0x")):
        raise ValueError(f"{label} contains a raw tensor or pointer representation")
    if re.search(r"\bptr:\d{6,}\b", lowered):
        raise ValueError(f"{label} contains a decimal pointer representation")


def _digest(label: str, value: str) -> None:
    _nonempty(label, value)
    digest = value.removeprefix("sha256:")
    if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError(f"{label} must be a SHA-256 digest")


def _canonical_digest(value: str) -> str:
    """Return one representation for a validated SHA-256 identity."""

    return value.removeprefix("sha256:")


def _logical_id(label: str, value: str) -> None:
    _safe_text(label, value)
    lowered = value.lower()
    if lowered.startswith("ptr:"):
        raise ValueError(f"{label} must be a logical ID, not a process pointer")


def _nonnegative_int(label: str, value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")


@dataclass(frozen=True)
class ArtifactIdentity:
    component_digest: str
    generation: str
    runtime_digest: str
    configuration_digest: str

    def __post_init__(self) -> None:
        _digest("component_digest", self.component_digest)
        _safe_text("generation", self.generation)
        _digest("runtime_digest", self.runtime_digest)
        _digest("configuration_digest", self.configuration_digest)
        object.__setattr__(self, "component_digest", _canonical_digest(self.component_digest))
        object.__setattr__(self, "runtime_digest", _canonical_digest(self.runtime_digest))
        object.__setattr__(
            self, "configuration_digest", _canonical_digest(self.configuration_digest)
        )


@dataclass(frozen=True)
class StorageRecord:
    logical_id: str
    nbytes: int
    content_digest: str
    version: int

    def __post_init__(self) -> None:
        _logical_id("storage logical_id", self.logical_id)
        _digest("storage content_digest", self.content_digest)
        _nonnegative_int("storage nbytes", self.nbytes)
        _nonnegative_int("storage version", self.version)
        object.__setattr__(self, "content_digest", _canonical_digest(self.content_digest))


@dataclass(frozen=True)
class ViewRecord:
    name: str
    storage_id: str
    dtype: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    storage_offset: int

    def __post_init__(self) -> None:
        _safe_text("view name", self.name)
        _logical_id("view storage_id", self.storage_id)
        _safe_text("view dtype", self.dtype)
        if not isinstance(self.shape, tuple) or not isinstance(self.stride, tuple):
            raise ValueError("view shape and stride must be tuples")
        if any(type(v) is not int for v in (*self.shape, *self.stride)):
            raise ValueError("view shape and stride entries must be integers")
        if len(self.shape) != len(self.stride):
            raise ValueError("view shape and stride ranks differ")
        _nonnegative_int("view storage_offset", self.storage_offset)
        if any(v < 0 for v in self.shape):
            raise ValueError("view shape and offset must be nonnegative")


@dataclass(frozen=True)
class SemanticFieldRecord:
    state: EvidenceState
    authority: str
    evidence_digest: str | None = None
    natural_physical_link: bool | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if type(self.state) is not EvidenceState:
            raise ValueError("semantic state must be an EvidenceState")
        if self.natural_physical_link is not None and type(self.natural_physical_link) is not bool:
            raise ValueError("natural_physical_link must be boolean or None")
        _safe_text("semantic authority", self.authority)
        if self.state is EvidenceState.OBSERVED:
            if (
                not self.evidence_digest
                or self.natural_physical_link is None
                or self.reason is not None
            ):
                raise ValueError("observed evidence needs a digest/link and no reason")
            _digest("semantic evidence_digest", self.evidence_digest)
            object.__setattr__(
                self, "evidence_digest", _canonical_digest(self.evidence_digest)
            )
        elif self.state is EvidenceState.UNKNOWN:
            if (
                not self.reason
                or self.evidence_digest is not None
                or self.natural_physical_link is not None
            ):
                raise ValueError("unknown evidence needs a reason and no digest/link")
            _safe_text("unknown reason", self.reason)
        else:
            if (
                not self.reason
                or not self.evidence_digest
                or self.natural_physical_link is not None
            ):
                raise ValueError("irrelevance requires positive evidence and a reason")
            _safe_text("irrelevance reason", self.reason)
            _digest("irrelevance evidence_digest", self.evidence_digest)
            object.__setattr__(
                self, "evidence_digest", _canonical_digest(self.evidence_digest)
            )


@dataclass(frozen=True)
class PhysicalSample:
    event_id: str
    observed_at_ns: int
    allocated_bytes: int
    reserved_bytes: int
    device_total_bytes: int

    def __post_init__(self) -> None:
        _nonempty("physical event_id", self.event_id)
        _nonnegative_int("sample observed_at_ns", self.observed_at_ns)
        _nonnegative_int("sample allocated_bytes", self.allocated_bytes)
        _nonnegative_int("sample reserved_bytes", self.reserved_bytes)
        _nonnegative_int("sample device_total_bytes", self.device_total_bytes)
        if self.allocated_bytes > self.reserved_bytes:
            raise ValueError("allocated bytes cannot exceed reserved bytes")
        if self.reserved_bytes > self.device_total_bytes:
            raise ValueError("reserved bytes cannot exceed device total")


@dataclass(frozen=True)
class ActionOutcome:
    event_id: str
    decision_input_digest: str
    policy_digest: str
    action: str
    action_at_ns: int
    outcome: str
    outcome_at_ns: int
    load_latency_ns: int

    def __post_init__(self) -> None:
        _safe_text("action event_id", self.event_id)
        _digest("decision_input_digest", self.decision_input_digest)
        _digest("policy_digest", self.policy_digest)
        if self.action not in {"RETAIN", "LOAD", "EVICT", "PREFETCH", "REFUSE_UNKNOWN"}:
            raise ValueError("action is outside the frozen controller vocabulary")
        if self.outcome not in {"SUCCESS", "FAILED", "REFUSED"}:
            raise ValueError("outcome is outside the frozen evidence vocabulary")
        _nonnegative_int("action_at_ns", self.action_at_ns)
        _nonnegative_int("outcome_at_ns", self.outcome_at_ns)
        _nonnegative_int("load_latency_ns", self.load_latency_ns)
        if self.action_at_ns > self.outcome_at_ns:
            raise ValueError("outcome cannot precede action")
        if self.load_latency_ns != self.outcome_at_ns - self.action_at_ns:
            raise ValueError("load_latency_ns must bind the action/outcome interval")
        object.__setattr__(
            self, "decision_input_digest", _canonical_digest(self.decision_input_digest)
        )
        object.__setattr__(self, "policy_digest", _canonical_digest(self.policy_digest))


@dataclass(frozen=True)
class SemanticObservation:
    run_id: str
    event_id: str
    request_digest: str
    artifact: ArtifactIdentity
    source: str
    source_attestation_digest: str | None
    provenance_kind: str
    storages: tuple[StorageRecord, ...]
    views: tuple[ViewRecord, ...]
    topology: SemanticFieldRecord
    effects: SemanticFieldRecord
    guard: SemanticFieldRecord
    before: PhysicalSample
    action_outcome: ActionOutcome
    after: PhysicalSample
    schema: str = SCHEMA

    def __post_init__(self) -> None:
        for label in ("run_id", "event_id", "source", "provenance_kind"):
            _safe_text(label, getattr(self, label))
        _digest("request_digest", self.request_digest)
        object.__setattr__(self, "request_digest", _canonical_digest(self.request_digest))
        if self.source_attestation_digest is not None:
            _digest("source_attestation_digest", self.source_attestation_digest)
            object.__setattr__(
                self,
                "source_attestation_digest",
                _canonical_digest(self.source_attestation_digest),
            )
        if self.provenance_kind not in {"natural_operator", "public_trace", "synthetic"}:
            raise ValueError("provenance_kind is not a recognized evidence class")
        if self.schema != SCHEMA:
            raise ValueError(f"unsupported semantic telemetry schema {self.schema!r}")
        if not isinstance(self.artifact, ArtifactIdentity):
            raise ValueError("artifact must be an ArtifactIdentity")
        if not isinstance(self.storages, tuple) or any(
            not isinstance(item, StorageRecord) for item in self.storages
        ):
            raise ValueError("storages must be an immutable tuple of StorageRecord")
        if not isinstance(self.views, tuple) or any(
            not isinstance(item, ViewRecord) for item in self.views
        ):
            raise ValueError("views must be an immutable tuple of ViewRecord")
        for label in ("topology", "effects", "guard"):
            if not isinstance(getattr(self, label), SemanticFieldRecord):
                raise ValueError(f"{label} must be a SemanticFieldRecord")
        if not isinstance(self.before, PhysicalSample) or not isinstance(
            self.after, PhysicalSample
        ):
            raise ValueError("physical samples have invalid types")
        if not isinstance(self.action_outcome, ActionOutcome):
            raise ValueError("action_outcome has invalid type")
        storage_ids = [item.logical_id for item in self.storages]
        if len(storage_ids) != len(set(storage_ids)):
            raise ValueError("duplicate logical storage IDs would double-count bytes")
        if any(view.storage_id not in set(storage_ids) for view in self.views):
            raise ValueError("view references an absent logical storage")
        if self.topology.state is EvidenceState.OBSERVED and not self.storages:
            raise ValueError("observed topology requires storage records")
        if self.topology.state is EvidenceState.OBSERVED:
            expected_topology = topology_digest(self.storages, self.views)
            if self.topology.evidence_digest != expected_topology:
                raise ValueError("topology digest does not bind storage/view records")
        if self.before.event_id != self.event_id or self.after.event_id != self.event_id:
            raise ValueError("physical samples must bind the observation event")
        if self.action_outcome.event_id != self.event_id:
            raise ValueError("action/outcome must bind the observation event")
        if self.action_outcome.decision_input_digest != self.request_digest:
            raise ValueError("action/outcome must bind the request decision input")
        if not (
            self.before.observed_at_ns
            <= self.action_outcome.action_at_ns
            <= self.action_outcome.outcome_at_ns
            <= self.after.observed_at_ns
        ):
            raise ValueError("before/action/outcome/after timestamps are not monotonic")

    @property
    def unique_storage_bytes(self) -> int:
        return sum(item.nbytes for item in self.storages)

    def _payload(self, *, include_attestation: bool = True) -> dict[str, object]:
        def semantic(item: SemanticFieldRecord) -> dict[str, object]:
            return {
                "authority": item.authority,
                "evidence_digest": item.evidence_digest,
                "natural_physical_link": item.natural_physical_link,
                "reason": item.reason,
                "state": item.state.value,
            }

        return {
            "schema": self.schema,
            "run_id": self.run_id,
            "event_id": self.event_id,
            "request_digest": self.request_digest,
            "artifact": dict(sorted(self.artifact.__dict__.items())),
            "source": self.source,
            "source_attestation_digest": (
                self.source_attestation_digest if include_attestation else None
            ),
            "provenance_kind": self.provenance_kind,
            "storages": [item.__dict__ for item in sorted(self.storages, key=lambda x: x.logical_id)],
            "views": [
                {
                    **item.__dict__,
                    "shape": list(item.shape),
                    "stride": list(item.stride),
                }
                for item in sorted(
                    self.views,
                    key=lambda x: (
                        x.name, x.storage_id, x.dtype, x.shape, x.stride, x.storage_offset
                    ),
                )
            ],
            "topology": semantic(self.topology),
            "effects": semantic(self.effects),
            "guard": semantic(self.guard),
            "before": self.before.__dict__,
            "action_outcome": self.action_outcome.__dict__,
            "after": self.after.__dict__,
        }

    def canonical_json(self) -> str:
        return json.dumps(self._payload(), sort_keys=True, separators=(",", ":"))

    @property
    def identity_digest(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    @property
    def attestation_payload_digest(self) -> str:
        """Digest an observation without its detached attestation value."""

        payload = json.dumps(
            self._payload(include_attestation=False),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ObservationLedger:
    """Append-only in-memory research ledger keyed by sealed observation digest."""

    def __init__(
        self,
        natural_attestation_verifier: Callable[[SemanticObservation], bool] | None = None,
    ) -> None:
        self._by_digest: dict[str, SemanticObservation] = {}
        self._by_event: dict[tuple[str, str], str] = {}
        if natural_attestation_verifier is not None and not callable(
            natural_attestation_verifier
        ):
            raise TypeError("natural_attestation_verifier must be callable")
        self._natural_attestation_verifier = natural_attestation_verifier

    def _validate(self, observation: SemanticObservation) -> None:
        if not isinstance(observation, SemanticObservation):
            raise TypeError("ledger accepts only SemanticObservation records")
        # Frozen dataclasses are only deeply immutable if their fields are too.
        # Revalidation catches object.__setattr__ abuse and mutable replacements.
        observation.__post_init__()
        if observation.provenance_kind == "natural_operator":
            if (
                self._natural_attestation_verifier is None
                or not self._natural_attestation_verifier(observation)
            ):
                raise ValueError("natural operator evidence lacks a valid detached attestation")

    def seal(self, observation: SemanticObservation) -> str:
        self._validate(observation)
        digest = observation.identity_digest
        event_key = (observation.run_id, observation.event_id)
        prior = self._by_event.get(event_key)
        if prior is not None and prior != digest:
            raise LedgerConflict("one run/event cannot be rebound to different evidence")
        self._by_event[event_key] = digest
        self._by_digest.setdefault(digest, observation)
        return digest

    def resolve(self, digest: str) -> SemanticObservation:
        try:
            observation = self._by_digest[digest]
        except KeyError as error:
            raise KeyError("observation digest is not sealed in this ledger") from error
        if observation.identity_digest != digest:
            raise LedgerConflict("sealed observation no longer matches its ledger digest")
        self._validate(observation)
        return observation

    def natural_link_observed(self, digest: str) -> bool:
        observation = self.resolve(digest)
        return (
            observation.provenance_kind == "natural_operator"
            and self._natural_attestation_verifier is not None
            and self._natural_attestation_verifier(observation)
        )

    def __len__(self) -> int:
        return len(self._by_digest)


def topology_digest(
    storages: Iterable[StorageRecord], views: Iterable[ViewRecord]
) -> str:
    payload = {
        "storages": [
            item.__dict__ for item in sorted(storages, key=lambda item: item.logical_id)
        ],
        "views": [
            {
                **item.__dict__,
                "shape": list(item.shape),
                "stride": list(item.stride),
            }
            for item in sorted(
                views,
                key=lambda item: (
                    item.name,
                    item.storage_id,
                    item.dtype,
                    item.shape,
                    item.stride,
                    item.storage_offset,
                ),
            )
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def capture_storage_graph(
    named_tensors,
    *,
    versions: dict[str, int] | None = None,
) -> tuple[tuple[StorageRecord, ...], tuple[ViewRecord, ...]]:
    """Derive alias-aware logical storage records from real PyTorch tensors.

    ContinuationBundle may use process pointers internally while capturing, but
    only its run-scoped ``sN`` partition and content digests cross this boundary.
    Callers cannot manufacture the alias partition by choosing logical IDs.
    """

    from djinn.core.continuation_bundle import build_continuation

    bundle = build_continuation(
        session_id="semantic-telemetry",
        continuation_id="storage-observation",
        tensors=named_tensors,
    )
    versions = dict(versions or {})
    id_map = {
        str(entry["storage_id"]): f"storage:{entry['storage_id']}"
        for entry in bundle.storages
    }
    storages = tuple(
        StorageRecord(
            logical_id=id_map[str(entry["storage_id"])],
            nbytes=int(entry["nbytes"]),
            content_digest=str(entry["sha256"]),
            version=versions.get(id_map[str(entry["storage_id"])], 0),
        )
        for entry in bundle.storages
    )
    views = tuple(
        ViewRecord(
            name=str(entry["name"]),
            storage_id=id_map[str(entry["storage_id"])],
            dtype=str(entry["dtype"]),
            shape=tuple(int(v) for v in entry["shape"]),
            stride=tuple(int(v) for v in entry["stride"]),
            storage_offset=int(entry["storage_offset"]),
        )
        for entry in bundle.tensors
    )
    return storages, views
