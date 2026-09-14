"""Private state-backend seam for the Tensor Process authority.

The authority owns process identity and lifecycle.  A backend owns the
representation, versions, receipts, publication, and placement of one process's
tensor state.  This module first wraps the canonical continuation path without
changing its behavior; a live storage-graph backend can later implement the
same contract without becoming a second process authority.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, ContextManager, Mapping, Protocol

from djinn.core.continuation_bundle import ContinuationBundle
from djinn.core.owned_artifact import clone_owned_artifact
from djinn.core.request_merkle import (
    RequestMerkleAccounting,
    VerifiedInputMapping,
)
from djinn.core.transition_registry import TransitionRegistry, TransitionSpec
from djinn.server.persistent_state_store import PersistentStateStore
from djinn.server.registered_transition import (
    execute_registered_transition,
    read_continuation,
    seed_continuation,
)


class ProcessStateBackendError(RuntimeError):
    """A backend invariant failed without authorizing a lifecycle decision."""


class IncompleteProcessState(ProcessStateBackendError):
    """A process's backend representation is missing or internally incomplete."""


class ProcessStatePlacementError(ProcessStateBackendError):
    """A backend placement operation did not leave one complete placement."""


def _freeze_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    frozen = clone_owned_artifact(value, freeze_containers=True)
    if not isinstance(frozen, Mapping):  # pragma: no cover - caller contract
        raise TypeError("expected a mapping artifact")
    return frozen


@dataclass(frozen=True)
class StateVersionToken:
    """Backend-neutral public CAS precondition for one process state root."""

    backend_schema: str
    process_id: str
    session_id: str
    root_version: int
    root_digest: str
    topology_digest: str


@dataclass(frozen=True)
class CommittedStateToken(StateVersionToken):
    """State token returned by a successful atomic publication."""

    commit_digest: str


@dataclass(frozen=True)
class PreparedTransition:
    """One immutable deployed transition selected by the authority.

    Request identity, state preconditions, and owned inputs deliberately live in
    :class:`AdmittedRequest`; keeping them out of this object prevents a backend
    from confusing program admission with invocation identity.
    """

    deployment_digest: str
    source_spec_digest: str
    schema_version: int
    executable_graph: Callable[..., Any]
    guards: tuple[Any, ...]
    effects: tuple[Any, ...]
    input_schema: Mapping[str, Any]
    output_schema: Mapping[str, Any]
    text_bindings: Mapping[str, str]
    compiler_receipt: Mapping[str, Any]
    output_contract: Mapping[str, Any]
    execution_kind: str = "registered-python-reference"
    # Transient execution/capture capacity and retained CUDA Graph capacity
    # are deliberately separate contracts.  A retained graph must never be
    # charged once per slot from the transient workspace estimate.
    workspace_bound_bytes: int = 0
    retained_graph_bound_bytes: int = 0
    output_bound_bytes: int = 0
    _spec: TransitionSpec | None = None

    def __post_init__(self) -> None:
        if any(
            type(value) is not int or value < 0
            for value in (
                self.workspace_bound_bytes,
                self.retained_graph_bound_bytes,
                self.output_bound_bytes,
            )
        ):
            raise ValueError("transition resource bounds require non-negative exact integers")
        for field_name in (
            "input_schema", "output_schema", "text_bindings",
            "compiler_receipt", "output_contract",
        ):
            object.__setattr__(
                self, field_name, _freeze_mapping(getattr(self, field_name)),
            )
        object.__setattr__(self, "guards", tuple(_freeze_mapping({"v": v})["v"] for v in self.guards))
        object.__setattr__(self, "effects", tuple(_freeze_mapping({"v": v})["v"] for v in self.effects))


@dataclass(frozen=True)
class AdmittedRequest:
    """Authenticated, generation-fenced invocation passed to a V2 backend."""

    process_id: str
    session_id: str
    capability_generation: int
    session_epoch: int
    request_id: str
    request_digest: str
    transition: PreparedTransition
    expected_state: StateVersionToken
    inputs: Mapping[str, Any]
    expected_producer: str | None = None
    legacy_expected_versions: Mapping[str, int] | None = None
    ingress_certifier: object | None = None
    ingress_accounting: RequestMerkleAccounting | None = None

    def __post_init__(self) -> None:
        if isinstance(self.inputs, VerifiedInputMapping):
            if not self.inputs.certified_by(self.ingress_certifier):
                raise ValueError("verified inputs lack their authority certifier")
            self.inputs.validate_unchanged()
        else:
            if self.ingress_certifier is not None or self.ingress_accounting is not None:
                raise ValueError("ordinary inputs cannot carry verified ingress authority")
            object.__setattr__(self, "inputs", _freeze_mapping(self.inputs))
        if self.ingress_accounting is not None and not isinstance(
            self.ingress_accounting, RequestMerkleAccounting,
        ):
            raise TypeError("ingress accounting has the wrong type")
        if self.legacy_expected_versions is not None:
            object.__setattr__(
                self,
                "legacy_expected_versions",
                MappingProxyType(dict(self.legacy_expected_versions)),
            )


@dataclass(frozen=True)
class SeedResult:
    """Failure-atomic backend result ready for directory publication."""

    handle: object
    token: StateVersionToken
    description: "ProcessStateDescription"


@dataclass(frozen=True, eq=False)
class ReleaseReceipt:
    """Typed accounting after a state release attempt."""

    released: int
    remaining_entries: int = 0
    remaining_receipts: int = 0
    resident_bytes: int = 0
    parked_bytes: int = 0
    receipt_bytes: int = 0
    staging_bytes: int = 0

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 0 for value in self.__dict__.values()):
            raise ValueError("release accounting requires non-negative exact integers")

    def __int__(self) -> int:
        return self.released

    def __eq__(self, other: object) -> bool:
        if type(other) is int:
            return self.released == other
        return isinstance(other, ReleaseReceipt) and self.__dict__ == other.__dict__


@dataclass(frozen=True)
class CanonicalStateHandle:
    """Opaque handle for the manifest/payload continuation backend."""

    process_id: str
    session_id: str
    continuation_id: str
    state_ids: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "state_ids", MappingProxyType(dict(self.state_ids)))


@dataclass(frozen=True)
class ProcessStateDescription:
    """Value-only metadata safe for authority validation and inventory."""

    session_id: str
    continuation_id: str
    state_ids: Mapping[str, str]
    versions: Mapping[str, int]
    residencies: tuple[str, ...]
    resident_bytes: int
    parked_bytes: int
    state_token: StateVersionToken | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "state_ids", MappingProxyType(dict(self.state_ids)))
        object.__setattr__(self, "versions", MappingProxyType(dict(self.versions)))

    @property
    def version_token(self) -> StateVersionToken | None:
        """Compatibility spelling retained for the initial seam."""
        return self.state_token


def validate_state_token(
    token: StateVersionToken, *, process_id: str, session_id: str,
) -> StateVersionToken:
    """Validate identity and scalar invariants of a public CAS token."""
    if not isinstance(token, StateVersionToken):
        raise ProcessStateBackendError("backend returned an invalid state token")
    if token.process_id != process_id or token.session_id != session_id:
        raise ProcessStateBackendError("state token identity does not match its process")
    if type(token.backend_schema) is not str or not token.backend_schema:
        raise ProcessStateBackendError("state token has no backend schema")
    if type(token.root_version) is not int or token.root_version < 0:
        raise ProcessStateBackendError("state token has an invalid root version")
    for value, label in (
        (token.root_digest, "root"), (token.topology_digest, "topology"),
    ):
        if type(value) is not str or not value:
            raise ProcessStateBackendError(f"state token has no {label} digest")
    if isinstance(token, CommittedStateToken) and (
        type(token.commit_digest) is not str or not token.commit_digest
    ):
        raise ProcessStateBackendError("committed state token has no commit digest")
    return token


def validate_state_description(
    description: ProcessStateDescription,
    *,
    process_id: str,
    session_id: str,
    continuation_id: str | None = None,
    backend_schema: str | None = None,
    expected_token: StateVersionToken | None = None,
) -> ProcessStateDescription:
    """Central validation for every backend description crossing authority."""
    if not isinstance(description, ProcessStateDescription):
        raise ProcessStateBackendError("backend returned an invalid state description")
    if description.session_id != session_id:
        raise ProcessStateBackendError("state description belongs to a different session")
    if type(description.continuation_id) is not str or not description.continuation_id:
        raise ProcessStateBackendError("state description has no continuation identity")
    if continuation_id is not None and description.continuation_id != continuation_id:
        raise ProcessStateBackendError("state description belongs to a different continuation")
    if any(
        type(item) is not str or item not in {"resident", "parked"}
        for item in description.residencies
    ):
        raise ProcessStateBackendError("state description has invalid residencies")
    if tuple(sorted(set(description.residencies))) != description.residencies:
        raise ProcessStateBackendError("state description residencies are not canonical")
    if any(type(value) is not int or value < 0 for value in (
        description.resident_bytes, description.parked_bytes,
    )):
        raise ProcessStateBackendError("state description has invalid byte accounting")
    if any(type(key) is not str or not key for key in description.state_ids):
        raise ProcessStateBackendError("state description has invalid state identities")
    state_id_values = tuple(description.state_ids.values())
    if any(type(value) is not str or not value for value in state_id_values):
        raise ProcessStateBackendError("state description has invalid physical state ids")
    if len(set(state_id_values)) != len(state_id_values):
        raise ProcessStateBackendError("state description aliases physical state ids")
    if any(
        type(key) is not str or type(value) is not int or value < 0
        for key, value in description.versions.items()
    ):
        raise ProcessStateBackendError("state description has invalid legacy versions")
    if description.versions and set(description.versions) != set(description.state_ids.values()):
        raise ProcessStateBackendError("state description version topology is inconsistent")
    token = description.state_token
    if token is not None:
        validate_state_token(token, process_id=process_id, session_id=session_id)
        if backend_schema is not None and token.backend_schema != backend_schema:
            raise ProcessStateBackendError("state token backend schema changed")
        if expected_token is not None and token != expected_token:
            raise ProcessStateBackendError("state description token does not match seed result")
    elif expected_token is not None:
        raise ProcessStateBackendError("state description omitted its state token")
    return description


def canonical_version_token(
    *, process_id: str, session_id: str, continuation_id: str,
    state_ids: Mapping[str, str], versions: Mapping[str, int],
) -> StateVersionToken:
    """Derive a stable logical token while keeping physical ids inside backend."""
    topology = json.dumps(dict(sorted(state_ids.items())), separators=(",", ":"))
    logical = json.dumps(dict(sorted(versions.items())), separators=(",", ":"))
    return StateVersionToken(
        backend_schema="canonical-continuation-v4",
        process_id=process_id,
        session_id=session_id,
        root_version=max(versions.values(), default=0),
        root_digest=hashlib.sha256(
            f"{continuation_id}\0{logical}".encode("utf-8")
        ).hexdigest(),
        topology_digest=hashlib.sha256(topology.encode("utf-8")).hexdigest(),
    )


class ProcessStateBackend(Protocol):
    """Representation authority beneath one capability/lifecycle authority."""

    name: str
    contract_version: int

    def seed(
        self, *, process_id: str, session_id: str, continuation: ContinuationBundle,
    ) -> SeedResult: ...

    def advance(
        self,
        handle: object,
        *,
        request: AdmittedRequest,
        publication_guard: Callable[[], ContextManager[Any]],
    ) -> dict[str, Any]: ...

    def describe(self, handle: object) -> ProcessStateDescription: ...

    def snapshot(self, handle: object) -> ContinuationBundle: ...

    def place(self, handle: object, *, target: str) -> dict[str, Any]: ...

    def release(self, handle: object) -> ReleaseReceipt: ...

    def stats(self) -> Mapping[str, int]: ...


class CanonicalContinuationBackend:
    """Current continuation/v4 path behind the ProcessStateBackend contract."""

    name = "canonical-continuation-v4"
    contract_version = 2

    def __init__(self, store: PersistentStateStore) -> None:
        if not isinstance(store, PersistentStateStore):
            raise TypeError("store must be a PersistentStateStore")
        self.store = store

    @staticmethod
    def _handle(handle: object) -> CanonicalStateHandle:
        if not isinstance(handle, CanonicalStateHandle):
            raise TypeError("canonical backend requires CanonicalStateHandle")
        return handle

    def seed(
        self, *, process_id: str, session_id: str, continuation: ContinuationBundle,
    ) -> SeedResult:
        try:
            state_ids, _versions = seed_continuation(
                self.store,
                session_id=session_id,
                bundle=continuation,
                prefix=process_id,
            )
        except BaseException:
            # Backend seed is failure-atomic: ProcessAuthority cannot clean up
            # an opaque handle that was never returned.
            self.store.release_session(session_id)
            raise
        handle = CanonicalStateHandle(
            process_id=process_id,
            session_id=session_id,
            continuation_id=continuation.continuation_id,
            state_ids=dict(state_ids),
        )
        description = self.describe(handle)
        assert description.state_token is not None
        return SeedResult(handle, description.state_token, description)

    def advance(
        self,
        handle: object,
        *,
        request: AdmittedRequest,
        publication_guard: Callable[[], ContextManager[Any]],
    ) -> dict[str, Any]:
        admitted_request = request
        state = self._handle(handle)
        prepared = admitted_request.transition
        if prepared._spec is None:
            raise ProcessStateBackendError("canonical transition omitted admitted spec")
        current = self.describe(state)
        if current.state_token is None:
            raise ProcessStateBackendError("canonical transition omitted state token")
        validate_state_token(
            admitted_request.expected_state,
            process_id=state.process_id,
            session_id=state.session_id,
        )
        if admitted_request.expected_state.backend_schema != self.name:
            raise ProcessStateBackendError("state token targets another backend schema")
        expected_versions = admitted_request.legacy_expected_versions
        if expected_versions is None:
            # Canonical continuation states advance manifest and payload in
            # lockstep. Reconstructing the historical vector permits a lost
            # reply to replay after later commits while a new stale operation
            # still fails the store's ordinary CAS.
            expected_versions = {
                state_id: admitted_request.expected_state.root_version
                for state_id in current.versions
            }

        class _AdmittedRegistry:
            def resolve(self, digest: str) -> TransitionSpec:
                if digest != prepared.source_spec_digest:
                    raise ProcessStateBackendError("prepared digest changed")
                return prepared._spec  # type: ignore[return-value]

        registry = _AdmittedRegistry()
        request_payload: dict[str, Any] = {
            "session_id": state.session_id,
            "continuation_id": state.continuation_id,
            "transition_id": admitted_request.request_id,
            "transition_digest": prepared.source_spec_digest,
            "schema_version": prepared.schema_version,
            "continuation_states": dict(state.state_ids),
            "expected_versions": dict(expected_versions),
            "inputs": dict(admitted_request.inputs),
        }
        if admitted_request.expected_producer is not None:
            request_payload["expected_producer"] = admitted_request.expected_producer
        return dict(execute_registered_transition(
            store=self.store,
            registry=registry,  # type: ignore[arg-type]
            request=request_payload,
            publication_guard=publication_guard,
        ))

    def advance_legacy(
        self, handle: object, *, registry: TransitionRegistry,
        transition_id: str, transition_digest: str, schema_version: int,
        expected_versions: Mapping[str, int], inputs: Mapping[str, Any],
        publication_guard: Callable[[], ContextManager[Any]],
        expected_producer: str | None = None,
    ) -> dict[str, Any]:
        """Explicit adapter for direct V1 backend callers."""
        state = self._handle(handle)
        request: dict[str, Any] = {
            "session_id": state.session_id, "continuation_id": state.continuation_id,
            "transition_id": transition_id, "transition_digest": transition_digest,
            "schema_version": schema_version, "continuation_states": dict(state.state_ids),
            "expected_versions": dict(expected_versions), "inputs": dict(inputs),
        }
        if expected_producer is not None:
            request["expected_producer"] = expected_producer
        return dict(execute_registered_transition(
            store=self.store, registry=registry, request=request,
            publication_guard=publication_guard,
        ))

    def describe(self, handle: object) -> ProcessStateDescription:
        state = self._handle(handle)
        expected_ids = set(state.state_ids.values())
        entries = {
            item["state_id"]: item
            for item in self.store.inventory()
            if item["state_id"] in expected_ids
        }
        if set(entries) != expected_ids:
            raise IncompleteProcessState("process continuation state is incomplete")
        ordered = [entries[state_id] for state_id in sorted(entries)]
        versions = {
            state_id: int(entries[state_id]["version"])
            for state_id in sorted(entries)
        }
        return ProcessStateDescription(
            session_id=state.session_id,
            continuation_id=state.continuation_id,
            state_ids=dict(state.state_ids),
            versions=versions,
            residencies=tuple(sorted({str(item["residency"]) for item in ordered})),
            resident_bytes=sum(
                int(item["bytes"])
                for item in ordered if item["residency"] == "resident"
            ),
            parked_bytes=sum(
                int(item["bytes"])
                for item in ordered if item["residency"] == "parked"
            ),
            state_token=canonical_version_token(
                process_id=state.process_id,
                session_id=state.session_id,
                continuation_id=state.continuation_id,
                state_ids=state.state_ids,
                versions=versions,
            ),
        )

    def snapshot(self, handle: object) -> ContinuationBundle:
        state = self._handle(handle)
        return read_continuation(
            self.store,
            session_id=state.session_id,
            state_ids=dict(state.state_ids),
        )

    def place(self, handle: object, *, target: str) -> dict[str, Any]:
        state = self._handle(handle)
        before = self.describe(state)
        if target == "parked":
            receipt = self.store.park_session_atomic(
                state.session_id,
                expected_state_ids=set(state.state_ids.values()),
            )
        elif target == "resident":
            receipt = self.store.restore_session_atomic(
                state.session_id,
                expected_state_ids=set(state.state_ids.values()),
            )
        else:
            raise ValueError(f"unknown placement target {target}")
        after = self.describe(state)
        if after.state_token != before.state_token:
            raise ProcessStatePlacementError(
                "placement changed the logical state token"
            )
        if not after.residencies or after.residencies != (target,):
            raise ProcessStatePlacementError(
                f"placement did not leave every state {target}"
            )
        return dict(receipt)

    def release(self, handle: object) -> ReleaseReceipt:
        state = self._handle(handle)
        released = int(self.store.release_session(state.session_id))
        stats = self.store.session_stats(state.session_id)
        return ReleaseReceipt(
            released=released,
            remaining_entries=int(stats.get("entries", 0)),
            remaining_receipts=int(stats.get("transition_receipts", 0)),
            resident_bytes=int(stats.get("resident_bytes", 0)),
            parked_bytes=int(stats.get("parked_bytes", 0)),
            receipt_bytes=int(stats.get("transition_receipt_bytes", 0)),
            staging_bytes=int(stats.get("staging_bytes", 0)),
        )

    def stats(self) -> Mapping[str, int]:
        stats = self.store.stats()
        return {
            "entries": int(stats["entries"]),
            "resident_states": int(stats["resident_states"]),
            "parked_states": int(stats["parked_states"]),
        }


__all__ = [
    "AdmittedRequest",
    "CanonicalContinuationBackend",
    "CanonicalStateHandle",
    "CommittedStateToken",
    "IncompleteProcessState",
    "PreparedTransition",
    "ProcessStateBackend",
    "ProcessStateBackendError",
    "ProcessStateDescription",
    "ProcessStatePlacementError",
    "ReleaseReceipt",
    "SeedResult",
    "StateVersionToken",
    "canonical_version_token",
    "clone_owned_artifact",
    "validate_state_description",
    "validate_state_token",
]
