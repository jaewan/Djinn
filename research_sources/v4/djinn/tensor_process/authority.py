"""One authority for a storage-faithful transactional Tensor Process.

The class composes existing, independently tested Djinn mechanisms.  It does
not duplicate their state: continuation bytes and versions remain in
``PersistentStateStore``, admission remains in ``TransitionRegistry``, and the
session epoch remains in ``SessionManager``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import threading
import weakref
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field, replace as dataclass_replace
from types import MappingProxyType
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

from djinn.core.continuation_bundle import ContinuationBundle, validate_continuation
from djinn.core.transition_registry import (
    TransitionRegistry, TransitionSpec, admit_transition,
    validate_values,
)
from djinn.core.request_merkle import (
    RequestMerkleAccounting,
    VerifiedInputMapping,
    measure_request_inputs,
    request_merkle_digest,
    request_snapshot_nbytes,
    snapshot_verified_inputs,
)
from djinn.core.owned_artifact import clone_owned_artifact
from djinn.server.persistent_state_store import PersistentStateStore
from djinn.server.session_manager import SessionManager
from djinn.tensor_process.effect_once import (
    EffectOnceJournal, PersistentMap, V4_EFFECT_ONCE_SAFETY_FUSE,
)
from djinn.tensor_process.process_state import (
    AdmittedRequest,
    CanonicalContinuationBackend,
    CommittedStateToken,
    PreparedTransition,
    IncompleteProcessState,
    ProcessStateBackend,
    ProcessStateBackendError,
    ProcessStatePlacementError,
    ReleaseReceipt,
    SeedResult,
    StateVersionToken,
    canonical_version_token,
    validate_state_description,
    validate_state_token,
)


_BACKEND_BINDINGS_LOCK = threading.Lock()
_BACKEND_BINDINGS: "weakref.WeakKeyDictionary[object, ProcessAuthority]" = (
    weakref.WeakKeyDictionary()
)


class ProcessAuthorityError(RuntimeError):
    """A Tensor Process operation was refused without changing logical state."""


class ProcessNotFound(ProcessAuthorityError):
    """The named process is not active on this authority."""


class StaleProcessCapability(ProcessAuthorityError):
    """A bearer capability failed owner, generation, or token validation."""


class ProcessDetached(ProcessAuthorityError):
    """An operation requiring an attached client targeted an orphan."""


class ProcessPlacementError(ProcessAuthorityError):
    """A complete process placement transition could not be committed."""


@dataclass(frozen=True, repr=False)
class ProcessCapability:
    """Opaque bearer authority for one attached process generation."""

    process_id: str
    owner_id: str
    generation: int
    token: str

    def __repr__(self) -> str:
        return (
            "ProcessCapability("
            f"process_id={self.process_id!r}, owner_id={self.owner_id!r}, "
            f"generation={self.generation}, token=<redacted>)"
        )


@dataclass(frozen=True, repr=False)
class VerifiedAdvanceEnvelope:
    """Authority-authenticated owned ingress for one exact process request."""

    process_id: str
    capability_generation: int
    session_epoch: int
    transition_id: str
    transition_digest: str
    schema_version: int
    expected_state: StateVersionToken
    request_digest: str
    input_root: str
    sequence: int
    nonce: str
    authentication_tag: str
    ingress_accounting: RequestMerkleAccounting

    def __repr__(self) -> str:
        return (
            "VerifiedAdvanceEnvelope("
            f"process_id={self.process_id!r}, "
            f"capability_generation={self.capability_generation}, "
            f"transition_id={self.transition_id!r}, "
            f"request_digest={self.request_digest[:12]!r}..., "
            "authentication_tag=<redacted>)"
        )


@dataclass(frozen=True)
class _PendingVerifiedIngress:
    process_id: str
    capability_generation: int
    session_epoch: int
    sequence: int
    input_root: str
    inputs: VerifiedInputMapping = field(repr=False)
    snapshot_bytes: int


@dataclass(frozen=True, repr=False)
class AdoptionReceipt:
    """Receipt echoing the caller-retained adoption token with redacted repr."""

    process_id: str
    request_id: str
    generation: int
    session_epoch: int
    adoption_token: str
    parked: bool

    def __repr__(self) -> str:
        return (
            "AdoptionReceipt("
            f"process_id={self.process_id!r}, request_id={self.request_id!r}, "
            f"generation={self.generation}, session_epoch={self.session_epoch}, "
            "adoption_token=<redacted>, "
            f"parked={self.parked})"
        )


@dataclass(frozen=True)
class _V4Retirement:
    backend: object = field(repr=False)
    predecessor: object
    successor: object
    resource_leases: tuple[object, ...]


@dataclass(frozen=True)
class _V4AuthorityState:
    """One replace-only authority pointer for live-worker publication atomicity."""

    binding: object | None = None
    intent: object | None = None
    finalization: object | None = field(default=None, repr=False)
    journal: EffectOnceJournal = field(
        default_factory=EffectOnceJournal, repr=False,
    )
    attempt_id: int = 0
    retiring: tuple[object, ...] = field(default=(), repr=False)
    # Physical commit whose rollback failed closed. Abort must not clear
    # intent/PENDING while this object refuses unpublished lease reclaim.
    rollback_failed_physical: object | None = field(default=None, repr=False)

    @property
    def requests(self):
        return self.journal.requests

    @property
    def receipts(self):
        return self.journal.receipts

    @property
    def outputs(self):
        return self.journal.outputs


@dataclass
class _ProcessRecord:
    process_id: str
    owner_id: str
    generation: int
    session_id: str
    continuation_id: str
    session_epoch: int
    state: object
    state_token: StateVersionToken
    capability_digest: str
    attached: bool = True
    adoption_digest: Optional[str] = None
    detach_request_id: Optional[str] = None
    detach_request_digest: Optional[str] = None
    consumed_adoption_digest: Optional[str] = None
    adopt_request_id: Optional[str] = None
    adopt_request_digest: Optional[str] = None
    destroying: bool = False
    # Serialize operations for this process without serializing unrelated
    # processes behind ProcessAuthority's directory lock.  The record object is
    # stable while a caller holds this lock; destroy and cleanup use it too.
    operation_lock: threading.RLock = field(
        default_factory=threading.RLock, repr=False, compare=False,
    )
    v4: _V4AuthorityState = field(
        default_factory=_V4AuthorityState, repr=False, compare=False,
    )


@dataclass(frozen=True)
class _DestroyedRecord:
    owner_id: str
    generation: int
    capability_digest: str


def _require_nonempty(value: str, *, field: str, max_length: int = 256) -> str:
    if type(value) is not str or not value or len(value) > max_length:
        raise ValueError(f"{field} must be a nonempty exact str")
    return value


def _token_digest(token: str) -> str:
    if type(token) is not str or re.fullmatch(r"[A-Za-z0-9_-]{43}", token) is None:
        raise ValueError("bearer token must be a 256-bit URL-safe token")
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _capability_token_digest(capability: "ProcessCapability") -> str:
    """Digest one bearer token once per capability object.

    ``ProcessCapability`` is frozen and its ``token`` cannot change, so the
    digest is a pure function of the instance.  Caching it on the instance
    keeps the secret's lifetime exactly the capability's lifetime, which a
    module-level cache would extend.  A malformed token still raises on every
    call because nothing is cached in that case.  ``eq``/``hash`` are generated
    from the declared fields only, so the extra attribute changes neither.
    """
    cached = capability.__dict__.get("_token_digest_cache")
    if cached is not None:
        return cached
    digest = _token_digest(capability.token)
    object.__setattr__(capability, "_token_digest_cache", digest)
    return digest


def _new_token() -> str:
    # 256 random bits; the plaintext exists only in the returned bearer object.
    return secrets.token_urlsafe(32)


def generate_process_token() -> str:
    """Generate one client-held token suitable for lifecycle retry fencing."""
    return _new_token()


def _lifecycle_digest(*values: str) -> str:
    encoded = "\0".join(values).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ProcessAuthority:
    """Generation-fenced process lifecycle over Djinn's existing authorities."""

    def __init__(
        self,
        *,
        sessions: SessionManager,
        store: Optional[PersistentStateStore] = None,
        registry: Optional[TransitionRegistry] = None,
        state_backend: Optional[ProcessStateBackend] = None,
        v4_administration_token: object | None = None,
        v4_publication_token: object | None = None,
        v4_max_receipts: int = V4_EFFECT_ONCE_SAFETY_FUSE,
    ) -> None:
        if not isinstance(sessions, SessionManager):
            raise TypeError("sessions must be a SessionManager")
        if store is not None and not isinstance(store, PersistentStateStore):
            raise TypeError("store must be a PersistentStateStore")
        if registry is not None and not isinstance(registry, TransitionRegistry):
            raise TypeError("registry must be a TransitionRegistry")
        if state_backend is None and store is None:
            raise TypeError("store is required for the canonical state backend")
        if store is not None and store._session_manager is not sessions:
            raise ValueError("store and ProcessAuthority must share the identical SessionManager")
        self.sessions = sessions
        self.store = store
        self.registry = registry or TransitionRegistry()
        self.state_backend: ProcessStateBackend = (
            state_backend if state_backend is not None
            else CanonicalContinuationBackend(store)  # type: ignore[arg-type]
        )
        self._trusted_seed_token = getattr(self.state_backend, "_trusted_seed_token", None)
        if getattr(self.state_backend, "contract_version", None) != 2:
            raise TypeError("state_backend must implement ProcessStateBackend contract V2")
        required_backend_methods = {
            "seed", "advance", "describe", "snapshot", "place", "release", "stats",
        }
        if any(
            not callable(getattr(self.state_backend, method, None))
            for method in required_backend_methods
        ):
            raise TypeError("state_backend does not implement ProcessStateBackend")
        with _BACKEND_BINDINGS_LOCK:
            if self.state_backend in _BACKEND_BINDINGS:
                raise ValueError(
                    "a ProcessStateBackend instance may be bound to only one authority"
                )
            _BACKEND_BINDINGS[self.state_backend] = self
        self._processes: dict[str, _ProcessRecord] = {}
        self._session_to_process: dict[str, str] = {}
        self._destroyed: OrderedDict[str, _DestroyedRecord] = OrderedDict()
        self._reserved_sessions: set[str] = set()
        self._creation_states: dict[str, object] = {}
        self._prepared_transitions: dict[str, PreparedTransition] = {}
        self._ingress_secret = secrets.token_bytes(32)
        self._ingress_certifier = object()
        self._ingress_lock = threading.RLock()
        self._pending_ingress: OrderedDict[str, _PendingVerifiedIngress] = OrderedDict()
        self._pending_ingress_bytes = 0
        self._pending_ingress_reservations = 0
        self._max_pending_ingress_count = 64
        self._max_pending_ingress_bytes = 256 * 1024 * 1024
        self._next_ingress_sequence = 1
        self._consumed_ingress_nonces: OrderedDict[str, None] = OrderedDict()
        self._consumed_ingress_receipts: dict[str, dict[str, Any] | None] = {}
        self._max_consumed_ingress_tombstones = 4096
        self._lock = threading.RLock()
        self._v4_administration_token = v4_administration_token
        self._v4_publication_token = v4_publication_token
        # Test-only publication plants. Production never installs these.
        self._v4_publication_faults: dict[str, object] = {}
        if type(v4_max_receipts) is not int or v4_max_receipts < 1:
            raise ValueError("v4_max_receipts must be positive")
        # Worker-lifetime safety fuse, not a 4,096-request process contract.
        # Effect-once tombstones are never evicted to admit a later request.
        self._v4_max_receipts = v4_max_receipts
        # Process cleanup must acquire the per-process operation lock before
        # state is drained. PersistentStateStore registers itself first during
        # construction, so move that idempotent callback behind this authority
        # rather than depending on incidental callback order.
        canonical_store = (
            self.state_backend.store
            if isinstance(self.state_backend, CanonicalContinuationBackend) else None
        )
        store_cleanup_registered = bool(canonical_store) and (
            self.sessions.unregister_cleanup_callback(canonical_store.release_session)
        )
        self.sessions.register_cleanup_callback(self._on_session_cleanup)
        if store_cleanup_registered:
            self.sessions.register_cleanup_callback(canonical_store.release_session)
        self.sessions.register_cleanup_success_callback(
            self._on_session_cleanup_success,
        )

    def close(self) -> None:
        """Detach the observer only after all hosted processes are gone."""
        with self._lock:
            if (
                self._processes or self._reserved_sessions or self._creation_states
                or self._pending_ingress or self._pending_ingress_reservations
            ):
                raise ProcessAuthorityError(
                    "cannot close an authority while it hosts or creates processes"
                )
            self.sessions.unregister_cleanup_callback(self._on_session_cleanup)
            self.sessions.unregister_cleanup_success_callback(
                self._on_session_cleanup_success,
            )
            with _BACKEND_BINDINGS_LOCK:
                if _BACKEND_BINDINGS.get(self.state_backend) is self:
                    del _BACKEND_BINDINGS[self.state_backend]

    def install_v4_binding(
        self, capability: ProcessCapability, *, plan: object, snapshot: object,
        backend: object, administration_token: object,
    ) -> None:
        """Administratively bind V4 execution to this canonical process record."""
        if (
            self._v4_administration_token is None
            or administration_token is not self._v4_administration_token
        ):
            raise ProcessAuthorityError(
                "V4 deployment requires administrative authority"
            )
        from djinn.tensor_process.v4.backend import (
            V4BackendBinding, require_v4_backend,
        )
        from djinn.tensor_process.v4.contract import ProgramPlan
        from djinn.tensor_process.v4.transaction import ProcessSnapshot
        if not isinstance(plan, ProgramPlan) or not isinstance(snapshot, ProcessSnapshot):
            raise TypeError("V4 binding requires ProgramPlan and ProcessSnapshot")
        concrete = require_v4_backend(backend)
        binding = V4BackendBinding(plan, snapshot, concrete)
        concrete.validate_snapshot(snapshot, plan)
        if concrete.topology_digest(snapshot) != plan.data_topology_digest:
            raise ProcessAuthorityError(
                "V4 backend snapshot differs from the admitted topology"
            )
        with self._process_operation(capability, require_attached=True) as record:
            state = record.v4
            if (
                state.binding is not None or state.intent is not None
                or state.finalization is not None
            ):
                raise ProcessAuthorityError("process already has V4 deployment state")
            with self._ingress_lock:
                if any(
                    pending.process_id == record.process_id
                    for pending in self._pending_ingress.values()
                ):
                    raise ProcessAuthorityError(
                        "cannot deploy V4 while legacy ingress is pending"
                    )
            record.v4 = dataclass_replace(state, binding=binding)

    def v4_binding(self, capability: ProcessCapability):
        """Return immutable V4 metadata without leaking backend authority."""
        from djinn.tensor_process.v4.backend import V4BindingDescriptor
        with self._process_operation(capability, require_attached=False) as record:
            binding = record.v4.binding
            if binding is None:
                raise ProcessAuthorityError("process has no V4 binding")
            return V4BindingDescriptor.from_binding(binding)

    def v4_physical_identity(self, capability: ProcessCapability):
        """Return immutable admission evidence without backend mutation custody.

        This is intentionally separate from ``v4_binding`` so ordinary
        transitions do not pay configuration-observation cost on their hot
        path.  Measurement/application factories call it during admission.
        """
        return self.v4_admission_identity(capability)[1]

    def v4_admission_identity(self, capability: ProcessCapability):
        """Atomically observe logical binding and physical admission evidence."""
        from djinn.tensor_process.v4.backend import V4BindingDescriptor
        from djinn.tensor_process.v4.contract import _deep_freeze
        with self._process_operation(capability, require_attached=False) as record:
            binding = record.v4.binding
            if binding is None:
                raise ProcessAuthorityError("process has no V4 binding")
            observer = getattr(binding.backend, "physical_identity", None)
            if not callable(observer):
                raise ProcessAuthorityError(
                    "V4 backend has no physical identity observer"
                )
            return (
                V4BindingDescriptor.from_binding(binding),
                _deep_freeze(observer(binding.snapshot)),
            )

    def begin_v4_attempt(
        self, capability: ProcessCapability, *, expected_root: str,
        request_id: str, request_digest: str,
    ):
        """Reserve the sole mutation intent, or return an exact prior receipt."""
        from djinn.tensor_process.v4.backend import V4AttemptAdmission
        admitted = self.admit_v4_attempt(
            capability, expected_root=expected_root,
            request_id=request_id, request_digest=request_digest,
        )
        if isinstance(admitted, V4AttemptAdmission):
            return admitted.permit
        return admitted

    def admit_v4_attempt(
        self, capability: ProcessCapability, *, request_id: str,
        request_digest: str, expected_root: str | None = None,
    ):
        """Atomically return a permit plus predecessor binding, or a prior receipt.

        One process-operation entry observes the live binding and either
        reserves the mutation intent or replays an exact prior receipt.
        """
        from djinn.tensor_process.v4.backend import (
            V4AttemptAdmission, V4BindingDescriptor,
        )
        from djinn.tensor_process.v4.transaction import (
            AttemptPermit, RequestRecord, RequestState,
        )
        request_id = _require_nonempty(request_id, field="request_id")
        request_digest = _require_nonempty(request_digest, field="request_digest")
        if expected_root is not None:
            expected_root = _require_nonempty(expected_root, field="expected_root")
        with self._process_operation(capability, require_attached=True) as record:
            state = record.v4
            binding = state.binding
            if binding is None:
                raise ProcessAuthorityError("process has no V4 binding")
            prior = state.requests.get(request_id)
            if prior is not None:
                if prior.request_digest != request_digest:
                    raise ProcessAuthorityError(
                        "changed retry collided with V4 request id"
                    )
                if prior.state in {
                    RequestState.PUBLISHED, RequestState.ACKNOWLEDGED,
                }:
                    return state.receipts[prior.receipt_handle]
                if prior.state is RequestState.PENDING:
                    raise ProcessAuthorityError("V4 request is already pending")
            elif len(state.requests) >= self._v4_max_receipts:
                # Effect-once history is process semantics, not output cache.
                # Never evict an ACK tombstone to admit a new mutation.
                raise ProcessAuthorityError(
                    "V4 effect-once history capacity exceeded"
                )
            if state.intent is not None or state.finalization is not None:
                raise ProcessAuthorityError("process already has an active V4 intent")
            if (
                expected_root is not None
                and binding.snapshot.causal_root != expected_root
            ):
                raise ProcessAuthorityError("stale V4 process root")
            attempt_id = state.attempt_id + 1
            nonce = secrets.token_hex(32)
            permit = AttemptPermit(
                process_id=record.process_id,
                process_generation=record.generation,
                attempt_id=attempt_id,
                request_id=request_id,
                request_digest=request_digest,
                base_root=binding.snapshot.causal_root,
                base_version=binding.snapshot.logical_version,
                plan_digest=binding.plan.plan_digest,
                permit_nonce=nonce,
            )
            request = RequestRecord(request_id, request_digest, nonce)
            predecessor = V4BindingDescriptor.from_binding(binding)
            journal = state.journal.with_request(request_id, request)
            record.v4 = dataclass_replace(
                state, journal=journal, attempt_id=attempt_id,
                intent=permit,
            )
            return V4AttemptAdmission(permit, predecessor)

    def publish_v4_attempt(
        self, capability: ProcessCapability, *, package: object,
        publication_token: object,
    ):
        """Consume a prepared package under the frozen process→ledger order."""
        if (
            self._v4_publication_token is None
            or publication_token is not self._v4_publication_token
        ):
            raise ProcessAuthorityError(
                "V4 publication requires completion-reactor authority"
            )
        from djinn.tensor_process.v4.backend import (
            V4BackendBinding, _PHYSICAL_COMMIT_AUTHORITY,
        )
        from djinn.tensor_process.v4.publication import (
            PreparedPublication, PublicationError, output_artifact_id,
        )
        from djinn.tensor_process.v4.transaction import (
            RequestState, causal_successor_root,
        )
        if not isinstance(package, PreparedPublication):
            raise TypeError("package must be a PreparedPublication")
        if not package.terminal.done:
            raise PublicationError("terminal completion is not ready")
        # Observe a recorded execution failure before taking authority locks.
        package.terminal.wait()
        permit = package.permit
        expected_root = causal_successor_root(
            predecessor_root=permit.base_root,
            plan_digest=permit.plan_digest,
            request_digest=permit.request_digest,
            next_logical_version=permit.base_version + 1,
            deterministic_effect_metadata=package.deterministic_effect_metadata,
        )
        if package.successor.causal_root != expected_root:
            raise PublicationError("successor causal root is not certified")
        expected_artifact = output_artifact_id(
            process_id=permit.process_id,
            request_id=permit.request_id,
            request_digest=permit.request_digest,
            successor_root=expected_root,
        )
        if package.output.handle.artifact_id != expected_artifact:
            raise PublicationError("output artifact identity is not causal")

        # Backend validation is fallible and may execute backend code.  Never
        # run it while holding the process or ledger publication locks.
        finalization = object()
        with self._process_operation(capability, require_attached=True) as record:
            state = record.v4
            binding = state.binding
            if (
                binding is None or state.intent != permit
                or state.finalization is not None
            ):
                raise PublicationError("stale or forged V4 publication permit")
            predecessor = binding.snapshot
            plan = binding.plan
            backend = binding.backend
            record.v4 = dataclass_replace(state, finalization=finalization)
        try:
            backend.validate_successor(predecessor, package.successor, plan)
            if (
                bool(getattr(backend, "requires_physical_commit", False))
                and package.physical_commit is None
            ):
                raise PublicationError(
                    "backend requires a prepared physical commit"
                )
            if package.physical_commit is not None:
                package.physical_commit.validate(
                    backend=backend, predecessor=predecessor,
                    successor=package.successor, plan=plan,
                    authority_token=_PHYSICAL_COMMIT_AUTHORITY,
                )
            if backend.topology_digest(package.successor) != plan.data_topology_digest:
                raise PublicationError(
                    "V4 successor differs from the admitted topology"
                )
            successor_binding = V4BackendBinding(plan, package.successor, backend)
        except BaseException:
            self._clear_v4_finalization(capability, finalization)
            raise

        try:
            with self._process_operation(capability, require_attached=True) as record:
                state = record.v4
                binding = state.binding
                request = state.requests.get(permit.request_id)
                if (
                    binding is None or state.intent != permit
                    or state.finalization is not finalization
                    or permit.process_id != record.process_id
                    or permit.process_generation != record.generation
                    or binding.snapshot.causal_root != permit.base_root
                    or binding.snapshot.logical_version != permit.base_version
                    or binding.plan.plan_digest != permit.plan_digest
                    or request is None or request.state is not RequestState.PENDING
                    or request.permit_nonce != permit.permit_nonce
                ):
                    raise PublicationError("stale or forged V4 publication permit")
                old_by_token = {
                    lease.token: lease
                    for lease in binding.snapshot.resource_leases
                }
                target_by_token = {
                    lease.token: lease for lease in package.transfer.targets
                }
                for lease in package.successor.resource_leases:
                    if (
                        old_by_token.get(lease.token) != lease
                        and target_by_token.get(lease.token) != lease
                    ):
                        raise PublicationError(
                            "successor resource is neither retained nor transferred"
                        )
                new_tokens = {
                    lease.token for lease in package.successor.resource_leases
                }
                retired_leases = tuple(
                    lease for lease in binding.snapshot.resource_leases
                    if lease.token not in new_tokens
                )
                receipt_key = package.receipt.output_handle.artifact_id
                if receipt_key in state.receipts or receipt_key in state.outputs:
                    raise PublicationError("V4 output artifact already exists")
                if len(state.outputs) >= self._v4_max_receipts:
                    raise PublicationError("V4 receipt retention limit reached")
                published_request = request.transition(
                    RequestState.PUBLISHED, receipt_handle=receipt_key,
                )
                # All potentially allocating construction precedes the ledger
                # lock. Publication below has one ProcessAuthority pointer
                # assignment after the ledger's prepared map is installed.
                published_journal = state.journal.with_publication(
                    permit.request_id, published_request,
                    receipt_key, package.receipt, package.output,
                )
                published_state = dataclass_replace(
                    state, binding=successor_binding, intent=None,
                    finalization=None, journal=published_journal,
                )
                retirement = _V4Retirement(
                    binding.backend, binding.snapshot, package.successor,
                    retired_leases,
                )
                ledger = package.transfer.ledger
                physical_applied = False
                ledger_applied = False
                logical_applied = False
                try:
                    with ledger._publication_transfer_guard(package.transfer):
                        if package.physical_commit is not None:
                            try:
                                package.physical_commit.commit(
                                    package.successor.resource_leases,
                                    authority_token=_PHYSICAL_COMMIT_AUTHORITY,
                                )
                                physical_applied = True
                            except BaseException:
                                if package.physical_commit.requires_rollback():
                                    physical_applied = True
                                raise
                            self._run_v4_publication_fault("after_physical_commit")
                        ledger._commit_prevalidated_transfer_locked(
                            package.transfer,
                        )
                        ledger_applied = True
                        self._run_v4_publication_fault("after_ledger_transfer")
                        self._run_v4_publication_fault("before_logical_install")
                        record.v4 = published_state
                        logical_applied = True
                        self._run_v4_publication_fault("after_logical_install")
                except BaseException:
                    if logical_applied:
                        # Logical install is the linearization point. Physical
                        # and ledger already match the successor; a later
                        # plant cannot unpublish or split the triple.
                        # Swallow stays after this point only; do not expand
                        # it to the pre-linearization rollback window.
                        pass
                    else:
                        rollback_error = None
                        try:
                            if ledger_applied:
                                ledger._rollback_prevalidated_transfer_locked(
                                    package.transfer,
                                )
                        except BaseException as exc:
                            rollback_error = exc
                        try:
                            if (
                                physical_applied
                                and package.physical_commit is not None
                            ):
                                package.physical_commit.rollback(
                                    authority_token=_PHYSICAL_COMMIT_AUTHORITY,
                                )
                        except BaseException as exc:
                            rollback_error = rollback_error or exc
                        if rollback_error is not None:
                            if package.physical_commit is not None:
                                package.physical_commit.fail_closed()
                                self._mark_v4_rollback_failed(
                                    capability, package.physical_commit,
                                )
                        raise
        except BaseException:
            self._clear_v4_finalization(capability, finalization)
            raise
        try:
            retirement.backend.retire_snapshot(
                retirement.predecessor, retirement.successor,
            )
            for lease in retirement.resource_leases:
                lease.ledger.release(lease)
        except BaseException:
            # Publication is already authoritative. Preserve the retired root
            # for deterministic teardown/reaping instead of reporting failure.
            with self._process_operation(capability, require_attached=False) as record:
                state = record.v4
                record.v4 = dataclass_replace(
                    state, retiring=state.retiring + (retirement,),
                )
        return package.receipt

    def abort_v4_attempt(
        self, capability: ProcessCapability, *, permit: object, cancelled: bool = False,
    ) -> None:
        """Terminally discard an unpublished attempt without changing its root.

        A ``rollback_failed`` physical commit is a named fail-closed terminal:
        intent and PENDING stay, so the same request cannot be re-admitted as a
        second effect while physical may still be the successor. There is no
        abort/lease-reclaim recovery from that quarantine.
        """
        from djinn.tensor_process.v4.transaction import (
            AttemptPermit, RequestState,
        )
        if not isinstance(permit, AttemptPermit):
            raise TypeError("permit must be an AttemptPermit")
        with self._process_operation(capability, require_attached=False) as record:
            state = record.v4
            request = state.requests.get(permit.request_id)
            if (
                state.intent != permit or state.finalization is not None
                or request is None
            ):
                raise ProcessAuthorityError("stale V4 attempt permit")
            physical = state.rollback_failed_physical
            if physical is not None:
                raise ProcessAuthorityError(
                    "physical publication rollback failed closed"
                )
            target = RequestState.CANCELLED if cancelled else RequestState.FAILED
            journal = state.journal.with_request(
                permit.request_id, request.transition(target),
            )
            record.v4 = dataclass_replace(
                state, journal=journal, intent=None,
            )

    def discard_v4_publication(
        self, capability: ProcessCapability, *, package: object,
        publication_token: object, cancelled: bool = False,
    ) -> None:
        """Discard a submitted candidate only after terminal safety."""
        if (
            self._v4_publication_token is None
            or publication_token is not self._v4_publication_token
        ):
            raise ProcessAuthorityError(
                "V4 discard requires completion-reactor authority"
            )
        from djinn.tensor_process.v4.publication import PreparedPublication
        from djinn.tensor_process.v4.transaction import RequestState
        if not isinstance(package, PreparedPublication):
            raise TypeError("package must be a PreparedPublication")
        if not package.terminal.done:
            raise ProcessAuthorityError("candidate is not terminally safe")
        try:
            package.terminal.wait()
        except BaseException:
            # A recorded device/program failure is precisely why this path is
            # needed; terminal safety, not success, authorizes reclamation.
            pass
        permit = package.permit
        finalization = object()
        with self._process_operation(capability, require_attached=False) as record:
            state = record.v4
            request = state.requests.get(permit.request_id)
            if (
                state.intent != permit or state.finalization is not None
                or request is None
            ):
                raise ProcessAuthorityError("stale V4 candidate discard")
            binding = state.binding
            if binding is None:
                raise ProcessAuthorityError("process has no V4 binding")
            backend = binding.backend
            record.v4 = dataclass_replace(state, finalization=finalization)

        # Backend disposal is idempotent and owns physical objects only.  The
        # ledger remains the sole quota authority and atomically releases every
        # prepared attempt source afterward.
        try:
            allows_release = True
            if package.physical_commit is not None:
                allows_release = (
                    package.physical_commit.allows_unpublished_lease_release()
                )
                if allows_release:
                    package.physical_commit.discard()
            else:
                backend.discard_candidate(package.successor)
            if not allows_release:
                # Named terminal: keep intent/PENDING, hold quota, refuse
                # unpublished reclaim. Abort is also refused. Production
                # quarantines the lane rather than recovering.
                raise ProcessAuthorityError(
                    "physical publication rollback failed closed"
                )
            package.transfer.ledger.abort_transfer_and_release(package.transfer)
        except BaseException:
            self._clear_v4_finalization(capability, finalization)
            raise

        with self._process_operation(capability, require_attached=False) as record:
            state = record.v4
            request = state.requests.get(permit.request_id)
            if (
                state.intent != permit or state.finalization is not finalization
                or request is None
            ):
                raise ProcessAuthorityError("V4 candidate changed during discard")
            target = RequestState.CANCELLED if cancelled else RequestState.FAILED
            journal = state.journal.with_request(
                permit.request_id, request.transition(target),
            )
            record.v4 = dataclass_replace(
                state, journal=journal, intent=None,
                finalization=None,
            )

    def _run_v4_publication_fault(self, name: str) -> None:
        fault = self._v4_publication_faults.get(name)
        if fault is not None:
            fault()

    def _mark_v4_rollback_failed(
        self, capability: ProcessCapability, physical_commit: object,
    ) -> None:
        """Remember a fail-closed physical commit so abort cannot reopen it."""
        with self._process_operation(capability, require_attached=False) as record:
            record.v4 = dataclass_replace(
                record.v4, rollback_failed_physical=physical_commit,
            )

    def _clear_v4_finalization(
        self, capability: ProcessCapability, claim: object,
    ) -> None:
        """Best-effort release of an unpublished validation/discard claim."""
        try:
            with self._process_operation(
                capability, require_attached=False,
            ) as record:
                state = record.v4
                if state.finalization is claim:
                    record.v4 = dataclass_replace(state, finalization=None)
        except (ProcessNotFound, StaleProcessCapability):
            # Teardown is forbidden while a claim is installed. This exception
            # is only defensive for authority shutdown or a corrupt caller.
            return

    def v4_receipt(
        self, capability: ProcessCapability, *, request_id: str,
        request_digest: str,
    ):
        from djinn.tensor_process.v4.transaction import RequestState
        with self._process_operation(capability, require_attached=False) as record:
            state = record.v4
            request = state.requests.get(request_id)
            if request is None:
                return None
            if request.request_digest != request_digest:
                raise ProcessAuthorityError(
                    "changed retry collided with V4 request id"
                )
            if request.state not in {
                RequestState.PUBLISHED, RequestState.ACKNOWLEDGED,
            }:
                return None
            return state.receipts[request.receipt_handle]

    def v4_output(self, capability: ProcessCapability, *, handle: object):
        import torch
        from djinn.tensor_process.v4.publication import (
            OutputHandle, OutputView, _deeply_immutable,
        )
        if not isinstance(handle, OutputHandle):
            raise TypeError("handle must be an OutputHandle")
        with self._process_operation(capability, require_attached=False) as record:
            if handle.process_id != record.process_id:
                raise ProcessAuthorityError("output handle belongs to another process")
            artifact = record.v4.outputs.get(handle.artifact_id)
            if artifact is None or artifact.handle != handle:
                raise ProcessAuthorityError("stale or forged V4 output handle")
            if _deeply_immutable(artifact._payload):
                return OutputView(handle, artifact._payload)
            if not isinstance(artifact._payload, torch.Tensor):
                raise ProcessAuthorityError("unsupported mutable V4 output payload")

        # The returned resolver captures identifiers, never the authority-owned
        # tensor.  ACK can therefore retire the artifact without an uncharged
        # Python view keeping its allocation alive.
        def copy_from_authority():
            with self._process_operation(capability, require_attached=False) as current:
                stored = current.v4.outputs.get(handle.artifact_id)
                if stored is None or stored.handle != handle:
                    raise ProcessAuthorityError("V4 output was acknowledged or retired")
                return stored._payload.detach().clone()

        return OutputView(handle, _copy_factory=copy_from_authority)

    def acknowledge_v4_output(
        self, capability: ProcessCapability, *, handle: object,
    ):
        """Idempotently retire replay custody and return the updated receipt."""
        from djinn.tensor_process.v4.publication import OutputHandle
        from djinn.tensor_process.v4.transaction import RequestState
        if not isinstance(handle, OutputHandle):
            raise TypeError("handle must be an OutputHandle")
        with self._process_operation(capability, require_attached=False) as record:
            if handle.process_id != record.process_id:
                raise ProcessAuthorityError("output handle belongs to another process")
            state = record.v4
            artifact = state.outputs.get(handle.artifact_id)
            if artifact is None:
                request = state.requests.get(handle.request_id)
                receipt = state.receipts.get(handle.artifact_id)
                if (
                    request is not None
                    and request.state is RequestState.ACKNOWLEDGED
                    and request.receipt_handle == handle.artifact_id
                    and receipt is not None
                    and receipt.output_handle == handle
                    and not receipt.output_retained
                ):
                    return receipt
                raise ProcessAuthorityError("stale or forged V4 output handle")
            if artifact.handle != handle:
                raise ProcessAuthorityError("stale or forged V4 output handle")
            request = state.requests.get(handle.request_id)
            if request is None or request.receipt_handle != handle.artifact_id:
                raise ProcessAuthorityError("output request index is inconsistent")
            journal = state.journal.with_acknowledgement(
                handle.request_id,
                request.transition(
                    RequestState.ACKNOWLEDGED, receipt_handle=handle.artifact_id,
                ),
                handle.artifact_id,
                dataclass_replace(
                    state.receipts[handle.artifact_id], output_retained=False,
                ),
            )
            successor = dataclass_replace(state, journal=journal)
            if not artifact.lease.ledger.release(artifact.lease):
                raise ProcessAuthorityError("output quota lease is not active")
            record.v4 = successor
            return successor.receipts[handle.artifact_id]

    def remove_v4_binding(
        self, capability: ProcessCapability, *, administration_token: object,
    ) -> None:
        if (
            self._v4_administration_token is None
            or administration_token is not self._v4_administration_token
        ):
            raise ProcessAuthorityError(
                "V4 deployment requires administrative authority"
            )
        with self._process_operation(capability, require_attached=False) as record:
            if (
                record.v4.intent is not None
                or record.v4.finalization is not None
            ):
                raise ProcessAuthorityError(
                    "cannot remove V4 while an intent is active"
                )
            self._release_v4_binding(record)

    @staticmethod
    def _release_v4_binding(record: _ProcessRecord) -> None:
        state = record.v4
        binding = state.binding
        first_error = None
        remaining_binding = binding
        if binding is not None:
            try:
                binding.backend.release_snapshot(binding.snapshot)
                for lease in binding.snapshot.resource_leases:
                    lease.ledger.release(lease)
                remaining_binding = None
            except BaseException as exc:
                first_error = exc
        remaining_retiring = []
        for retiring in state.retiring:
            try:
                retiring.backend.retire_snapshot(
                    retiring.predecessor, retiring.successor,
                )
                for lease in retiring.resource_leases:
                    lease.ledger.release(lease)
            except BaseException as exc:
                first_error = first_error or exc
                remaining_retiring.append(retiring)
        remaining_outputs = {}
        for key, artifact in state.outputs.items():
            try:
                artifact.lease.ledger.release(artifact.lease)
            except BaseException as exc:
                first_error = first_error or exc
                remaining_outputs[key] = artifact
        if remaining_binding is None and not remaining_retiring and not remaining_outputs:
            record.v4 = _V4AuthorityState(attempt_id=state.attempt_id)
        else:
            record.v4 = dataclass_replace(
                state, binding=remaining_binding,
                retiring=tuple(remaining_retiring),
                journal=state.journal.with_outputs(
                    PersistentMap.from_mapping(remaining_outputs),
                ), intent=None,
                finalization=None,
            )
        if first_error is not None:
            raise first_error

    @staticmethod
    def _require_legacy_mutation_authority(record: _ProcessRecord) -> None:
        if record.v4.binding is not None:
            raise ProcessAuthorityError(
                "legacy mutation is disabled while V4 owns this process"
            )

    def create_process(
        self, owner_id: str, continuation: ContinuationBundle,
        *, _validated_continuation_token: object | None = None,
    ) -> ProcessCapability:
        """Create epoch zero and seed one validated storage-faithful continuation."""
        owner_id = _require_nonempty(owner_id, field="owner_id")
        trusted = (
            _validated_continuation_token is not None
            and _validated_continuation_token is self._trusted_seed_token
        )
        if not trusted:
            validate_continuation(continuation)
        session_id = _require_nonempty(continuation.session_id, field="session_id")
        continuation_id = _require_nonempty(
            continuation.continuation_id, field="continuation_id",
        )
        process_id = f"process-{secrets.token_hex(16)}"
        bearer_token = _new_token()

        # Reserve only the namespace under the directory lock. Backend seeding
        # may allocate/copy for an arbitrary amount of time and must not block
        # unrelated process lookup or publication.
        with self._lock:
            if session_id in self._session_to_process or session_id in self._reserved_sessions:
                raise ProcessAuthorityError("continuation session is already hosted")
            if self.sessions.get_session_info(session_id) is not None:
                raise ProcessAuthorityError("continuation session id is already in use")
            self._reserved_sessions.add(session_id)

        state: object | None = None
        session_created = False
        try:
            self.sessions.create_session(session_id=session_id, must_be_new=True)
            session_created = True
            epoch = self.sessions.accept_epoch(session_id, 0)
            if trusted:
                seeded = self.state_backend.seed(
                    process_id=process_id, session_id=session_id,
                    continuation=continuation,
                    _validated_continuation_token=self._trusted_seed_token,
                )
            else:
                seeded = self.state_backend.seed(
                    process_id=process_id, session_id=session_id,
                    continuation=continuation,
                )
            if not isinstance(seeded, SeedResult):
                raise ProcessAuthorityError("V2 backend returned an invalid seed result")
            state = seeded.handle
            with self._lock:
                self._creation_states[session_id] = state
            state_token = validate_state_token(
                seeded.token, process_id=process_id, session_id=session_id,
            )
            validate_state_description(
                seeded.description, process_id=process_id,
                session_id=session_id, continuation_id=continuation_id,
                backend_schema=self.state_backend.name,
                expected_token=state_token,
            )
            if not self.sessions.heartbeat(session_id, expected_epoch=epoch):
                raise ProcessAuthorityError(
                    "process session expired while backend state was being seeded"
                )
            record = _ProcessRecord(
                process_id=process_id,
                owner_id=owner_id,
                generation=0,
                session_id=session_id,
                continuation_id=continuation_id,
                session_epoch=epoch,
                state=state,
                state_token=state_token,
                capability_digest=_token_digest(bearer_token),
            )
            with self._lock:
                if session_id not in self._reserved_sessions:
                    raise ProcessAuthorityError("process creation reservation was lost")
                self._processes[process_id] = record
                self._session_to_process[session_id] = process_id
                self._reserved_sessions.remove(session_id)
                self._creation_states.pop(session_id, None)
            return ProcessCapability(process_id, owner_id, 0, bearer_token)
        except BaseException:
            try:
                if state is not None:
                    receipt = self._release_state(state)
                    self._require_complete_release(receipt)
            finally:
                try:
                    if session_created:
                        self.sessions.kill_session(session_id, expected_epoch=0)
                finally:
                    info = self.sessions.get_session_info(session_id)
                    if info is None or info.get("state") == "cleaned":
                        with self._lock:
                            self._creation_states.pop(session_id, None)
                            self._reserved_sessions.discard(session_id)
            raise

    def register_transition(
        self,
        *,
        name: str,
        implementation: Callable[..., Any],
        input_schema: Mapping[str, Any],
        output_schema: Mapping[str, Any],
        schema_version: int = 2,
        dependencies: Sequence[str] = (),
        binds: Optional[Mapping[str, str]] = None,
        generators_consumed: Sequence[str] = (),
        expected_digest: Optional[str] = None,
    ) -> TransitionSpec:
        """Register one content-addressed admitted transition."""
        return self.registry.register(
            name=name,
            implementation=implementation,
            input_schema=input_schema,
            output_schema=output_schema,
            schema_version=schema_version,
            dependencies=dependencies,
            binds=binds,
            generators_consumed=generators_consumed,
            expected_digest=expected_digest,
        )

    def register_captured_selective(
        self, *, name: str, program: "CapturedSelectiveProgram",
    ) -> TransitionSpec:
        """Bind an existing paired-export certificate to Contract V2 admission."""
        from djinn.tensor_process.captured_selective import (
            CapturedSelectiveProgram,
            captured_selective_marker,
        )
        if type(program) is not CapturedSelectiveProgram:
            raise TypeError("program must be CapturedSelectiveProgram")
        if program.seed_state_digest is None or program.text_state_digest is None:
            raise ProcessAuthorityError(
                "captured seed must be detached before transition registration"
            )
        program.validate(full=True)
        spec = self.registry.register(
            name=name,
            implementation=captured_selective_marker,
            input_schema=program.input_schema,
            output_schema=program.output_schema,
            binds={
                "captured_deployment_digest": program.deployment_digest,
                "captured_execution_policy_digest": program.execution_policy_digest,
            },
        )
        prepared = PreparedTransition(
            deployment_digest=program.deployment_digest,
            source_spec_digest=spec.digest,
            schema_version=spec.schema_version,
            executable_graph=program,
            guards=(),
            effects=({
                "kind": "alias_closed_writable_tensor_names",
                "names": program.writable_names,
            }, {"kind": "external_effects", "value": "none"}),
            input_schema=spec.input_schema,
            output_schema=spec.output_schema,
            text_bindings={
                "certificate": program.deployment_digest,
                "execution_policy": program.execution_policy_digest,
            },
            compiler_receipt=program.compiler_receipt,
            output_contract=spec.output_schema,
            execution_kind=program.execution_kind,
            workspace_bound_bytes=program.workspace_bound_bytes,
            retained_graph_bound_bytes=program.retained_graph_bound_bytes,
            output_bound_bytes=program.output_bound_bytes,
            _spec=spec,
        )
        with self._lock:
            existing = self._prepared_transitions.get(spec.digest)
            if existing is not None and existing.deployment_digest != prepared.deployment_digest:
                raise ProcessAuthorityError("captured transition identity collision")
            self._prepared_transitions[spec.digest] = prepared
        return spec

    def _prepared_for_spec(self, spec: TransitionSpec) -> PreparedTransition:
        with self._lock:
            prepared = self._prepared_transitions.get(spec.digest)
        if prepared is not None:
            return prepared
        return PreparedTransition(
            deployment_digest=spec.code_sha256,
            source_spec_digest=spec.digest,
            schema_version=spec.schema_version,
            executable_graph=spec.implementation,
            guards=(), effects=(),
            input_schema=spec.input_schema,
            output_schema=spec.output_schema,
            text_bindings=spec.binds,
            compiler_receipt={
                "module": dict(spec.module),
                "dependencies": dict(spec.dependencies),
            },
            output_contract=spec.output_schema,
            _spec=spec,
        )

    def _dispatch_backend_advance(
        self,
        record: _ProcessRecord,
        *,
        request_id: str,
        request_digest: str,
        prepared: PreparedTransition,
        expected_state: StateVersionToken,
        inputs: Mapping[str, Any],
        expected_producer: str | None = None,
        legacy_expected_versions: Mapping[str, int] | None = None,
        ingress_certifier: object | None = None,
        ingress_accounting: RequestMerkleAccounting | None = None,
    ) -> dict[str, Any]:
        admitted_request = AdmittedRequest(
            process_id=record.process_id,
            session_id=record.session_id,
            capability_generation=record.generation,
            session_epoch=record.session_epoch,
            request_id=request_id,
            request_digest=request_digest,
            transition=prepared,
            expected_state=expected_state,
            inputs=inputs,
            expected_producer=expected_producer,
            legacy_expected_versions=legacy_expected_versions,
            ingress_certifier=ingress_certifier,
            ingress_accounting=ingress_accounting,
        )
        publication_guard = lambda: self.sessions.publication_guard(
            record.session_id, record.session_epoch,
        )
        receipt = self.state_backend.advance(
            record.state,
            request=admitted_request,
            publication_guard=publication_guard,
        )
        # A replay may return an old receipt after later transitions have
        # committed. The backend description, not that receipt, is current.
        committed, public_receipt = self._normalize_advance_receipt(receipt)
        if committed is not None:
            validate_state_token(
                committed, process_id=record.process_id,
                session_id=record.session_id,
            )
        description = self._describe_state(record)
        described_token = description.state_token
        is_replay = bool(public_receipt.get("replayed", False))
        if committed is not None and described_token is not None and not is_replay:
            if (
                committed.backend_schema != described_token.backend_schema
                or committed.process_id != described_token.process_id
                or committed.session_id != described_token.session_id
                or committed.root_version != described_token.root_version
                or committed.root_digest != described_token.root_digest
                or committed.topology_digest != described_token.topology_digest
            ):
                raise ProcessAuthorityError(
                    "committed state token disagrees with backend description"
                )
        record.state_token = described_token or committed or record.state_token
        return public_receipt

    @staticmethod
    def _token_record(token: StateVersionToken) -> dict[str, Any]:
        result = {
            "backend_schema": token.backend_schema,
            "process_id": token.process_id,
            "session_id": token.session_id,
            "root_version": token.root_version,
            "root_digest": token.root_digest,
            "topology_digest": token.topology_digest,
        }
        if isinstance(token, CommittedStateToken):
            result["commit_digest"] = token.commit_digest
        return result

    def _ingress_tag(
        self,
        *,
        process_id: str,
        capability_generation: int,
        session_epoch: int,
        transition_id: str,
        transition_digest: str,
        schema_version: int,
        expected_state: StateVersionToken,
        request_digest: str,
        input_root: str,
        sequence: int,
        ingress_accounting: RequestMerkleAccounting,
        nonce: str,
    ) -> str:
        payload = json.dumps({
            "process_id": process_id,
            "capability_generation": capability_generation,
            "session_epoch": session_epoch,
            "transition_id": transition_id,
            "transition_digest": transition_digest,
            "schema_version": schema_version,
            "expected_state": self._token_record(expected_state),
            "request_digest": request_digest,
            "input_root": input_root,
            "sequence": sequence,
            "ingress_accounting": ingress_accounting.as_dict(),
            "nonce": nonce,
        }, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hmac.new(self._ingress_secret, payload, hashlib.sha256).hexdigest()

    def prepare_verified_advance(
        self,
        capability: ProcessCapability,
        *,
        transition_id: str,
        transition_digest: str,
        schema_version: int,
        inputs: Mapping[str, Any],
        expected_state: StateVersionToken | None = None,
        expected_versions: Mapping[str, int] | None = None,
    ) -> VerifiedAdvanceEnvelope:
        """Own and authenticate one request snapshot before backend execution."""
        _require_nonempty(transition_id, field="transition_id")
        _require_nonempty(transition_digest, field="transition_digest")
        with self._process_operation(capability, require_attached=True) as record:
            self._require_legacy_mutation_authority(record)
            spec = self.registry.resolve(transition_digest)
            if schema_version != spec.schema_version:
                raise ProcessAuthorityError("transition schema version mismatch")
            validate_values(inputs, spec.input_schema, label="inputs")
            description = self._describe_state(record)
            current = description.state_token
            if current is None:  # pragma: no cover - authority already enforces
                raise ProcessAuthorityError("backend omitted its current state token")
            if expected_state is None:
                if expected_versions is None:
                    expected_state = current
                else:
                    normalized = self._validate_expected_versions(
                        record, expected_versions,
                    )
                    if normalized != dict(description.versions):
                        raise ProcessAuthorityError(
                            "verified ingress requires the current complete state root"
                        )
                    expected_state = current
            else:
                validate_state_token(
                    expected_state,
                    process_id=record.process_id,
                    session_id=record.session_id,
                )
                if expected_versions is not None:
                    normalized = self._validate_expected_versions(
                        record, expected_versions,
                    )
                    if normalized != dict(description.versions):
                        raise ProcessAuthorityError(
                            "expected versions differ from the current state root"
                        )
                if expected_state != current:
                    raise ProcessAuthorityError(
                        "verified ingress requires the current state token"
                    )

            reserved_bytes = request_snapshot_nbytes(inputs)
            with self._ingress_lock:
                if (
                    len(self._pending_ingress) + self._pending_ingress_reservations
                    >= self._max_pending_ingress_count
                    or self._pending_ingress_bytes + reserved_bytes
                    > self._max_pending_ingress_bytes
                ):
                    raise ProcessAuthorityError("verified ingress capacity exhausted")
                self._pending_ingress_reservations += 1
                self._pending_ingress_bytes += reserved_bytes
            verified: VerifiedInputMapping | None = None
            reservation_open = True
            try:
                verified, accounting = snapshot_verified_inputs(
                    inputs, _certifier=self._ingress_certifier,
                )
                validate_values(verified, spec.input_schema, label="owned inputs")
                if request_snapshot_nbytes(verified) > reserved_bytes:
                    raise ProcessAuthorityError(
                        "verified ingress retained input grew during snapshot"
                    )
                digest = request_merkle_digest(
                    session_id=record.session_id,
                    continuation_id=record.continuation_id,
                    transition_id=transition_id,
                    transition_digest=spec.digest,
                    schema_version=spec.schema_version,
                    continuation_states=description.state_ids,
                    expected_versions=description.versions,
                    input_root=verified.input_root,
                    generators_consumed=spec.generators_consumed,
                )
                with self._ingress_lock:
                    self._pending_ingress_reservations -= 1
                    reservation_open = False
                    sequence = self._next_ingress_sequence
                    self._next_ingress_sequence += 1
                    nonce = secrets.token_hex(16)
                    while nonce in self._pending_ingress:
                        nonce = secrets.token_hex(16)
                    tag = self._ingress_tag(
                        process_id=record.process_id,
                        capability_generation=record.generation,
                        session_epoch=record.session_epoch,
                        transition_id=transition_id,
                        transition_digest=spec.digest,
                        schema_version=spec.schema_version,
                        expected_state=expected_state,
                        request_digest=digest,
                        input_root=verified.input_root,
                        sequence=sequence,
                        ingress_accounting=accounting,
                        nonce=nonce,
                    )
                    envelope = VerifiedAdvanceEnvelope(
                        process_id=record.process_id,
                        capability_generation=record.generation,
                        session_epoch=record.session_epoch,
                        transition_id=transition_id,
                        transition_digest=spec.digest,
                        schema_version=spec.schema_version,
                        expected_state=expected_state,
                        request_digest=digest,
                        input_root=verified.input_root,
                        sequence=sequence,
                        nonce=nonce,
                        authentication_tag=tag,
                        ingress_accounting=accounting,
                    )
                    self._pending_ingress[nonce] = _PendingVerifiedIngress(
                        process_id=record.process_id,
                        capability_generation=record.generation,
                        session_epoch=record.session_epoch,
                        sequence=sequence,
                        input_root=verified.input_root,
                        inputs=verified,
                        snapshot_bytes=reserved_bytes,
                    )
                return envelope
            except BaseException:
                if verified is not None:
                    verified.close()
                with self._ingress_lock:
                    if reservation_open:
                        self._pending_ingress_reservations -= 1
                    self._pending_ingress_bytes -= reserved_bytes
                raise

    def _validate_verified_envelope(
        self,
        record: _ProcessRecord,
        envelope: VerifiedAdvanceEnvelope,
    ) -> _PendingVerifiedIngress:
        if not isinstance(envelope, VerifiedAdvanceEnvelope):
            raise TypeError("envelope must be VerifiedAdvanceEnvelope")
        expected_tag = self._ingress_tag(
            process_id=envelope.process_id,
            capability_generation=envelope.capability_generation,
            session_epoch=envelope.session_epoch,
            transition_id=envelope.transition_id,
            transition_digest=envelope.transition_digest,
            schema_version=envelope.schema_version,
            expected_state=envelope.expected_state,
            request_digest=envelope.request_digest,
            input_root=envelope.input_root,
            sequence=envelope.sequence,
            ingress_accounting=envelope.ingress_accounting,
            nonce=envelope.nonce,
        )
        if not hmac.compare_digest(expected_tag, envelope.authentication_tag):
            raise ProcessAuthorityError("verified ingress authentication failed")
        if (
            envelope.process_id != record.process_id
            or envelope.capability_generation != record.generation
            or envelope.session_epoch != record.session_epoch
        ):
            raise ProcessAuthorityError(
                "verified ingress targets another process generation"
            )
        with self._ingress_lock:
            consumed = envelope.nonce in self._consumed_ingress_nonces
            pending = self._pending_ingress.get(envelope.nonce)
        if consumed:
            raise ProcessAuthorityError("verified ingress envelope was already consumed")
        if pending is None:
            raise ProcessAuthorityError("verified ingress envelope is unknown or cancelled")
        if (
            pending.process_id != envelope.process_id
            or pending.capability_generation != envelope.capability_generation
            or pending.session_epoch != envelope.session_epoch
            or pending.sequence != envelope.sequence
            or pending.input_root != envelope.input_root
        ):
            raise ProcessAuthorityError("verified ingress envelope state disagrees")
        try:
            pending.inputs.validate_unchanged()
        except ValueError as exc:
            raise ProcessAuthorityError("verified ingress inputs changed") from exc
        return pending

    def _consume_ingress(
        self,
        nonce: str,
        sequence: int,
        *,
        receipt: Mapping[str, Any] | None = None,
    ) -> None:
        with self._ingress_lock:
            pending = self._pending_ingress.get(nonce)
            if pending is None or pending.sequence != sequence:
                raise ProcessAuthorityError("verified ingress consumption is stale")
            self._pending_ingress.pop(nonce)
            self._pending_ingress_bytes -= pending.snapshot_bytes
            self._consumed_ingress_nonces[nonce] = None
            self._consumed_ingress_receipts[nonce] = (
                dict(clone_owned_artifact(receipt)) if receipt is not None else None
            )
            while len(self._consumed_ingress_nonces) > self._max_consumed_ingress_tombstones:
                retired, _ = self._consumed_ingress_nonces.popitem(last=False)
                self._consumed_ingress_receipts.pop(retired, None)
        pending.inputs.close()

    def _replay_consumed_ingress(
        self,
        envelope: VerifiedAdvanceEnvelope,
    ) -> dict[str, Any] | None:
        with self._ingress_lock:
            if envelope.nonce not in self._consumed_ingress_nonces:
                return None
            retained = self._consumed_ingress_receipts.get(envelope.nonce)
        if retained is None:
            raise ProcessAuthorityError("verified ingress envelope was cancelled")
        replay = dict(clone_owned_artifact(retained))
        replay["replayed"] = True
        return replay

    def _release_pending_ingress_for_process(self, process_id: str) -> None:
        with self._ingress_lock:
            doomed = [
                nonce for nonce, pending in self._pending_ingress.items()
                if pending.process_id == process_id
            ]
            released = [self._pending_ingress.pop(nonce) for nonce in doomed]
            self._pending_ingress_bytes -= sum(
                pending.snapshot_bytes for pending in released
            )
        for pending in released:
            pending.inputs.close()

    def cancel_verified_advance(
        self,
        capability: ProcessCapability,
        envelope: VerifiedAdvanceEnvelope,
    ) -> None:
        with self._process_operation(capability, require_attached=True) as record:
            self._require_legacy_mutation_authority(record)
            self._validate_verified_envelope(record, envelope)
            self._consume_ingress(envelope.nonce, envelope.sequence)

    def advance_verified(
        self,
        capability: ProcessCapability,
        envelope: VerifiedAdvanceEnvelope,
    ) -> dict[str, Any]:
        """Consume one authority-minted input snapshot through Contract V2."""
        if not isinstance(envelope, VerifiedAdvanceEnvelope):
            raise TypeError("envelope must be VerifiedAdvanceEnvelope")
        with self._process_operation(capability, require_attached=True) as record:
            self._require_legacy_mutation_authority(record)
            # Authenticate every envelope field before consulting the replay
            # tombstone; a guessed nonce must reveal nothing.
            expected_tag = self._ingress_tag(
                process_id=envelope.process_id,
                capability_generation=envelope.capability_generation,
                session_epoch=envelope.session_epoch,
                transition_id=envelope.transition_id,
                transition_digest=envelope.transition_digest,
                schema_version=envelope.schema_version,
                expected_state=envelope.expected_state,
                request_digest=envelope.request_digest,
                input_root=envelope.input_root,
                sequence=envelope.sequence,
                ingress_accounting=envelope.ingress_accounting,
                nonce=envelope.nonce,
            )
            if not hmac.compare_digest(expected_tag, envelope.authentication_tag):
                raise ProcessAuthorityError("verified ingress authentication failed")
            if (
                envelope.process_id != record.process_id
                or envelope.capability_generation != record.generation
                or envelope.session_epoch != record.session_epoch
            ):
                raise ProcessAuthorityError(
                    "verified ingress targets another process generation"
                )
            replay = self._replay_consumed_ingress(envelope)
            if replay is not None:
                return replay
            pending = self._validate_verified_envelope(record, envelope)
            spec = self.registry.resolve(envelope.transition_digest)
            if spec.schema_version != envelope.schema_version:
                raise ProcessAuthorityError("transition schema version mismatch")
            validate_values(pending.inputs, spec.input_schema, label="owned inputs")
            prepared = self._prepared_for_spec(spec)
            try:
                receipt = self._dispatch_backend_advance(
                    record,
                    request_id=envelope.transition_id,
                    request_digest=envelope.request_digest,
                    prepared=prepared,
                    expected_state=envelope.expected_state,
                    inputs=pending.inputs,
                    ingress_certifier=self._ingress_certifier,
                    ingress_accounting=envelope.ingress_accounting,
                )
            except BaseException:
                pending.inputs.abort_transfers()
                raise
            self._consume_ingress(
                envelope.nonce, envelope.sequence, receipt=receipt,
            )
            return receipt

    def advance(
        self,
        capability: ProcessCapability,
        *,
        transition_id: str,
        transition_digest: str,
        schema_version: int,
        expected_versions: Optional[Mapping[str, int]] = None,
        inputs: Mapping[str, Any],
        expected_producer: Optional[str] = None,
        expected_state: Optional[StateVersionToken] = None,
    ) -> dict[str, Any]:
        """Execute and conditionally publish one generation-scoped transition."""
        _require_nonempty(transition_id, field="transition_id")
        _require_nonempty(transition_digest, field="transition_digest")
        with self._process_operation(capability, require_attached=True) as record:
            self._require_legacy_mutation_authority(record)
            # Load-bearing order: bearer authority is checked before the called
            # transition path is allowed to inspect or replay a receipt.
            admitted = admit_transition(self.registry, {
                "transition_digest": transition_digest,
                "schema_version": schema_version,
                "inputs": inputs,
            })
            normalized_versions = None
            if expected_state is None:
                if expected_versions is None:
                    raise TypeError("expected_state or expected_versions is required")
                normalized_versions = self._validate_expected_versions(record, expected_versions)
                description = self._describe_state(record)
                expected_state = canonical_version_token(
                    process_id=record.process_id, session_id=record.session_id,
                    continuation_id=description.continuation_id,
                    state_ids=description.state_ids, versions=normalized_versions,
                )
            else:
                validate_state_token(
                    expected_state, process_id=record.process_id,
                    session_id=record.session_id,
                )
                if expected_versions is not None:
                    normalized_versions = self._validate_expected_versions(record, expected_versions)
                    description = self._describe_state(record)
                    represented = dataclass_replace(
                        canonical_version_token(
                            process_id=record.process_id,
                            session_id=record.session_id,
                            continuation_id=description.continuation_id,
                            state_ids=description.state_ids,
                            versions=normalized_versions,
                        ),
                        backend_schema=self.state_backend.name,
                    )
                    if represented != expected_state:
                        raise ProcessAuthorityError(
                            "expected_versions and expected_state describe different roots"
                        )
            spec = admitted.spec
            prepared = self._prepared_for_spec(spec)
            identity_description = self._describe_state(record)
            input_root, _request_accounting = measure_request_inputs(admitted.inputs)
            identity_versions = (
                dict(normalized_versions)
                if normalized_versions is not None else {
                    state_id: expected_state.root_version
                    for state_id in identity_description.state_ids.values()
                }
            )
            request_digest = request_merkle_digest(
                session_id=record.session_id,
                continuation_id=record.continuation_id,
                transition_id=transition_id,
                transition_digest=spec.digest,
                schema_version=spec.schema_version,
                continuation_states=identity_description.state_ids,
                expected_versions=identity_versions,
                input_root=input_root,
                generators_consumed=spec.generators_consumed,
            )
            return self._dispatch_backend_advance(
                record,
                request_id=transition_id,
                request_digest=request_digest,
                prepared=prepared,
                expected_state=expected_state,
                inputs=admitted.inputs,
                expected_producer=expected_producer,
                legacy_expected_versions=normalized_versions,
            )

    def state_version(self, capability: ProcessCapability) -> StateVersionToken:
        """Return the backend-neutral CAS token for the current logical root."""
        with self._process_operation(capability, require_attached=False) as record:
            description = self._describe_state(record)
            if description.state_token is not None:
                record.state_token = description.state_token
            return record.state_token

    def park(self, capability: ProcessCapability) -> dict[str, Any]:
        """Park every continuation state without changing logical versions."""
        with self._process_operation(capability, require_attached=True) as record:
            self._require_legacy_mutation_authority(record)
            return self._place(record, target="parked")

    def restore(self, capability: ProcessCapability) -> dict[str, Any]:
        """Restore every continuation state without changing logical versions."""
        with self._process_operation(capability, require_attached=True) as record:
            self._require_legacy_mutation_authority(record)
            return self._place(record, target="resident")

    def detach(
        self,
        capability: ProcessCapability,
        *,
        request_id: str,
        adoption_token: str,
        park: bool = False,
    ) -> AdoptionReceipt:
        """Make a process adoptable with an acknowledgement-loss-safe request.

        The caller generates and retains ``adoption_token`` before sending the
        request.  Djinn stores only its digest, so retry safety does not require
        retaining plaintext authority server-side.
        """
        request_id = _require_nonempty(request_id, field="request_id")
        adoption_digest = _token_digest(adoption_token)
        request_digest = _lifecycle_digest(
            capability.process_id, str(capability.generation), request_id,
            adoption_digest, str(bool(park)),
        )
        with self._process_operation(capability, require_attached=False) as record:
            self._require_legacy_mutation_authority(record)
            if not record.attached:
                if (
                    record.detach_request_id == request_id
                    and record.detach_request_digest == request_digest
                    and record.adoption_digest == adoption_digest
                ):
                    return AdoptionReceipt(
                        process_id=record.process_id,
                        request_id=request_id,
                        generation=record.generation,
                        session_epoch=record.session_epoch,
                        adoption_token=adoption_token,
                        parked=self._is_fully_parked(record),
                    )
                raise ProcessDetached("process is already detached")
            if park:
                self._place(record, target="parked")
            # Prepared ingress is generation-scoped and cannot survive the
            # detach/adopt epoch transition. Retire it before publishing the
            # detached capability state.
            self._release_pending_ingress_for_process(record.process_id)
            record.adoption_digest = adoption_digest
            record.detach_request_id = request_id
            record.detach_request_digest = request_digest
            record.attached = False
            parked = self._is_fully_parked(record)
            return AdoptionReceipt(
                process_id=record.process_id,
                request_id=request_id,
                generation=record.generation,
                session_epoch=record.session_epoch,
                adoption_token=adoption_token,
                parked=parked,
            )

    def adopt(
        self,
        owner_id: str,
        adoption_token: str,
        *,
        request_id: str,
        next_capability_token: str,
    ) -> ProcessCapability:
        """Attach a fresh generation with a retry-safe client-held next token."""
        owner_id = _require_nonempty(owner_id, field="owner_id")
        try:
            offered = _token_digest(adoption_token)
            next_digest = _token_digest(next_capability_token)
        except ValueError as exc:
            raise StaleProcessCapability("adoption authority was refused") from exc
        request_id = _require_nonempty(request_id, field="request_id")
        request_digest = _lifecycle_digest(
            owner_id, request_id, offered, next_digest,
        )
        with self._lock:
            candidates: dict[int, _ProcessRecord] = {}
            # Scan all detached records and compare every candidate in constant
            # time. The token itself carries no process identifier.
            for record in self._processes.values():
                expected = record.adoption_digest or ("0" * 64)
                token_matches = hmac.compare_digest(expected, offered)
                if token_matches and not record.attached:
                    candidates[id(record)] = record
            for record in self._processes.values():
                if (
                    record.attached
                    and record.consumed_adoption_digest is not None
                    and hmac.compare_digest(record.consumed_adoption_digest, offered)
                    and record.adopt_request_id == request_id
                    and record.adopt_request_digest == request_digest
                    and hmac.compare_digest(record.capability_digest, next_digest)
                    and record.owner_id == owner_id
                ):
                    candidates[id(record)] = record
            # Owner identifiers are routing identities, not secrets; token
            # comparison above is the authentication decision. Plain equality
            # also accepts non-ASCII application identities, which
            # hmac.compare_digest(str, str) deliberately refuses.
            # Caller-selected adoption tokens are allowed, so two records can
            # accidentally or maliciously share one. Never choose by scan
            # order: authority is ambiguous unless exactly one record matches.
            if len(candidates) != 1:
                raise StaleProcessCapability("adoption authority was refused")
            target = next(iter(candidates.values()))
            if target.owner_id != owner_id:
                raise StaleProcessCapability("adoption authority was refused")
        # Adoption participates in the same per-process serialization as
        # advance, placement and destruction.  Revalidate after waiting.
        with target.operation_lock:
            with self._lock:
                if self._processes.get(target.process_id) is not target:
                    raise ProcessNotFound("process is not hosted by this authority")
                # Determine the state after waiting, not from the pre-lock scan.
                # Two identical callers may both initially observe DETACHED;
                # the loser must replay the winner after acquiring this lock.
                replay_valid = (
                    target.attached
                    and target.consumed_adoption_digest is not None
                    and hmac.compare_digest(
                        target.consumed_adoption_digest, offered,
                    )
                    and target.adopt_request_id == request_id
                    and target.adopt_request_digest == request_digest
                    and hmac.compare_digest(
                        target.capability_digest, next_digest,
                    )
                    and target.owner_id == owner_id
                )
                if replay_valid:
                    if not self.sessions.heartbeat(
                        target.session_id, expected_epoch=target.session_epoch,
                    ):
                        raise ProcessNotFound(
                            "adopted process session lease is not alive"
                        )
                    return ProcessCapability(
                        target.process_id, target.owner_id,
                        target.generation, next_capability_token,
                    )
                match_valid = (
                    not target.attached
                    and target.adoption_digest is not None
                    and hmac.compare_digest(target.adoption_digest, offered)
                    and target.owner_id == owner_id
                )
                if not match_valid:
                    raise StaleProcessCapability("adoption authority was refused")
                next_generation = target.generation + 1
                next_epoch = target.session_epoch + 1
                self.sessions.adopt_epoch(
                    target.session_id,
                    expected_epoch=target.session_epoch,
                    new_epoch=next_epoch,
                )
                target.generation = next_generation
                target.session_epoch = next_epoch
                target.capability_digest = next_digest
                target.consumed_adoption_digest = offered
                target.adopt_request_id = request_id
                target.adopt_request_digest = request_digest
                target.adoption_digest = None
                target.attached = True
                return ProcessCapability(
                    target.process_id, target.owner_id, target.generation,
                    next_capability_token,
                )

    def destroy(self, capability: ProcessCapability) -> dict[str, Any]:
        """Idempotently destroy state and close the capability's exact epoch."""
        with self._lock:
            record = self._processes.get(capability.process_id)
            if record is None:
                tombstone = self._destroyed.get(capability.process_id)
                if tombstone is None or not self._matches_tombstone(capability, tombstone):
                    raise ProcessNotFound("process is not hosted by this authority")
                return {
                    "status": "success",
                    "process_id": capability.process_id,
                    "destroyed": True,
                    "replayed": True,
                    "released_states": 0,
                }
            # Authenticate before waiting on another process's serialization
            # domain. A guessed process id must not be able to enqueue work.
            self._authenticate_capability(capability, record)
        # Do not wait for this process while holding the directory lock: an
        # unrelated process must remain discoverable and runnable.
        with record.operation_lock:
            with self._lock:
                if self._processes.get(record.process_id) is not record:
                    tombstone = self._destroyed.get(capability.process_id)
                    if tombstone is not None and self._matches_tombstone(
                        capability, tombstone,
                    ):
                        return {
                            "status": "success",
                            "process_id": capability.process_id,
                            "destroyed": True,
                            "replayed": True,
                            "released_states": 0,
                        }
                    raise ProcessNotFound("process is not hosted by this authority")
                self._authenticate_capability(capability, record)
                if (
                    record.v4.intent is not None
                    or record.v4.finalization is not None
                ):
                    raise ProcessAuthorityError(
                        "cannot destroy while a V4 attempt intent or "
                        "finalization is active"
                    )
                record.destroying = True
            try:
                self._release_pending_ingress_for_process(record.process_id)
                self._release_v4_binding(record)
                release_receipt = self._release_state(record.state)
                self._require_complete_release(release_receipt)
                self.sessions.kill_session(
                    record.session_id, expected_epoch=record.session_epoch,
                )
                session_info = self.sessions.get_session_info(record.session_id)
                if session_info is None or session_info.get("state") != "cleaned":
                    raise ProcessAuthorityError(
                        "session cleanup did not commit; destruction is retryable"
                    )
            except BaseException:
                raise
            with self._lock:
                self._processes.pop(record.process_id, None)
                self._session_to_process.pop(record.session_id, None)
                self._destroyed[record.process_id] = _DestroyedRecord(
                    record.owner_id, record.generation, record.capability_digest,
                )
                self._destroyed.move_to_end(record.process_id)
                while len(self._destroyed) > 1024:
                    self._destroyed.popitem(last=False)
            return {
                "status": "success",
                "process_id": record.process_id,
                "destroyed": True,
                "replayed": False,
                "released_states": release_receipt.released,
            }

    def inventory(
        self, capability: Optional[ProcessCapability] = None,
    ) -> dict[str, Any]:
        """Return metadata-only process and physical placement accounting."""
        if capability is not None:
            with self._process_operation(
                capability, require_attached=False,
            ) as record:
                processes = [self._record_inventory(record)]
        else:
            with self._lock:
                records = list(self._processes.values())
            processes = []
            for record in records:
                with record.operation_lock:
                    with self._lock:
                        if self._processes.get(record.process_id) is not record:
                            continue
                    processes.append(self._record_inventory(record))
        state_stats = self.state_backend.stats()
        session_stats = self.sessions.get_stats()
        with self._lock:
            active_processes = len(self._processes)
            attached_processes = sum(
                record.attached for record in self._processes.values()
            )
        return {
            "active_processes": active_processes,
            "attached_processes": attached_processes,
            "processes": processes,
            "store_entries": int(state_stats["entries"]),
            "resident_states": int(state_stats["resident_states"]),
            "parked_states": int(state_stats["parked_states"]),
            "active_sessions": int(session_stats["active_sessions"]),
            "session_refs": int(session_stats["total_refs"]),
        }

    def v4_resource_census(self) -> dict[str, int]:
        """Return logical V4 ownership counts without exposing capabilities."""
        with self._lock:
            records = tuple(self._processes.values())
        retained_outputs = 0
        inflight_attempts = 0
        pending_candidates = 0
        active_bindings = 0
        for record in records:
            with record.operation_lock:
                with self._lock:
                    if self._processes.get(record.process_id) is not record:
                        continue
                retained_outputs += len(record.v4.outputs)
                inflight_attempts += int(record.v4.intent is not None)
                pending_candidates += int(record.v4.finalization is not None)
                active_bindings += int(record.v4.binding is not None)
        return {
            "retained_outputs": retained_outputs,
            "inflight_attempts": inflight_attempts,
            "pending_candidates": pending_candidates,
            "active_bindings": active_bindings,
        }

    def v4_effect_once_census(self, capability: ProcessCapability):
        """Return effect-once journal sizes without exposing request contents.

        This is a diagnostic observation of retained tombstones and receipts.
        It does not change lookup, retention, replay, or publication semantics.
        """
        with self._process_operation(capability, require_attached=False) as record:
            state = record.v4
            if state.binding is None:
                raise ProcessAuthorityError("process has no V4 binding")
            return MappingProxyType({
                "request_count": len(state.requests),
                "receipt_count": len(state.receipts),
                "output_count": len(state.outputs),
                "attempt_id": state.attempt_id,
                "max_receipts": self._v4_max_receipts,
            })

    def snapshot(self, capability: ProcessCapability) -> ContinuationBundle:
        """Return a validated value snapshot without changing residency.

        This is the explicit materialization boundary for the first vertical
        slice. ``PersistentStateStore.read`` clones the authoritative backing
        tensor whether resident or parked, so inspection cannot silently
        restore a parked process.
        """
        with self._process_operation(capability, require_attached=True) as record:
            return self.state_backend.snapshot(record.state)

    @contextmanager
    def _process_operation(
        self, capability: ProcessCapability, *, require_attached: bool,
    ) -> Iterator[_ProcessRecord]:
        """Pin and serialize one process without holding the directory lock.

        Lookup and authentication happen once before waiting and again after the
        per-process lock is acquired.  Destroy/adopt may win the race in
        between; the second validation fences that stale operation.  Waiting on
        one process never blocks lookup or execution of another process.
        """
        with self._lock:
            record = self._validate_capability(
                capability, require_attached=require_attached,
            )
        with record.operation_lock:
            with self._lock:
                if self._processes.get(record.process_id) is not record:
                    raise ProcessNotFound("process is not hosted by this authority")
                self._validate_capability(
                    capability, require_attached=require_attached,
                )
            yield record

    def _validate_capability(
        self, capability: ProcessCapability, *, require_attached: bool,
    ) -> _ProcessRecord:
        if not isinstance(capability, ProcessCapability):
            raise StaleProcessCapability("invalid capability type")
        if (
            type(capability.process_id) is not str
            or type(capability.owner_id) is not str
            or type(capability.generation) is not int
            or type(capability.token) is not str
        ):
            raise StaleProcessCapability("capability fields have invalid types")
        record = self._processes.get(capability.process_id)
        if record is None:
            raise ProcessNotFound("process is not hosted by this authority")
        self._authenticate_capability(capability, record)
        if record.destroying:
            raise ProcessNotFound("process destruction is in progress")
        if require_attached and not record.attached:
            raise ProcessDetached("process is detached and must be adopted first")
        if not self.sessions.heartbeat(
            record.session_id, expected_epoch=record.session_epoch,
        ):
            raise ProcessNotFound("process session lease is not alive")
        return record

    @staticmethod
    def _authenticate_capability(
        capability: ProcessCapability, record: _ProcessRecord,
    ) -> None:
        """Authenticate identity without consulting mutable session liveness."""
        try:
            offered_digest = _capability_token_digest(capability)
        except ValueError as exc:
            raise StaleProcessCapability("bearer token is malformed") from exc
        token_matches = hmac.compare_digest(record.capability_digest, offered_digest)
        identity_matches = (
            record.owner_id == capability.owner_id
            and record.generation == capability.generation
        )
        if not token_matches or not identity_matches:
            raise StaleProcessCapability("owner, generation, or bearer token is stale")

    @staticmethod
    def _matches_tombstone(
        capability: ProcessCapability, tombstone: _DestroyedRecord,
    ) -> bool:
        try:
            digest = _capability_token_digest(capability)
        except ValueError:
            return False
        return (
            capability.generation == tombstone.generation
            and capability.owner_id == tombstone.owner_id
            and hmac.compare_digest(
                digest, tombstone.capability_digest,
            )
        )

    def _validate_expected_versions(
        self, record: _ProcessRecord, expected_versions: Mapping[str, int],
    ) -> dict[str, int]:
        if not isinstance(expected_versions, Mapping):
            raise TypeError("expected_versions must be a mapping")
        normalized: dict[str, int] = {}
        for key, value in expected_versions.items():
            if type(key) is not str or type(value) is not int or value < 0:
                raise ProcessAuthorityError(
                    "expected_versions requires non-negative exact-int versions by state id",
                )
            normalized[key] = value
        description = self._describe_state(record)
        if set(normalized) != set(description.state_ids.values()):
            raise ProcessAuthorityError(
                "expected_versions must name exactly the backend state set",
            )
        return normalized

    def _place(self, record: _ProcessRecord, *, target: str) -> dict[str, Any]:
        before = self._describe_state(record)
        try:
            receipt = self.state_backend.place(record.state, target=target)
        except ProcessPlacementError:
            raise
        except ProcessStatePlacementError as exc:
            raise ProcessPlacementError(str(exc)) from exc
        except BaseException as exc:
            operation = "park" if target == "parked" else "restore"
            raise ProcessPlacementError(f"atomic {operation} rejected: {exc}") from exc
        description = self._describe_state(record)
        if description.residencies != (target,):
            raise ProcessPlacementError(
                f"placement did not leave every state {target}"
            )
        if before.state_token != description.state_token:
            raise ProcessPlacementError("placement changed the logical state token")
        after = dict(description.versions)
        result = dict(receipt)
        result.update({
            "status": "success",
            "process_id": record.process_id,
            "target": target,
            "versions": after,
        })
        return result

    def _current_versions(self, record: _ProcessRecord) -> dict[str, int]:
        return dict(self._describe_state(record).versions)

    def _is_fully_parked(self, record: _ProcessRecord) -> bool:
        return self._describe_state(record).residencies == ("parked",)

    def _describe_state(self, record: _ProcessRecord):
        try:
            description = self.state_backend.describe(record.state)
        except IncompleteProcessState as exc:
            raise ProcessNotFound("process continuation state is incomplete") from exc
        try:
            validated = validate_state_description(
                description, process_id=record.process_id,
                session_id=record.session_id,
                continuation_id=record.continuation_id,
                backend_schema=self.state_backend.name,
            )
            if validated.state_token is None:
                raise ProcessStateBackendError(
                    "V2 state backend omitted its public state token"
                )
            return validated
        except ProcessStateBackendError as exc:
            raise ProcessAuthorityError(str(exc)) from exc

    def _release_state(self, state: object) -> ReleaseReceipt:
        receipt = self.state_backend.release(state)
        if isinstance(receipt, ReleaseReceipt):
            return receipt
        if type(receipt) is int and receipt >= 0:
            return ReleaseReceipt(released=receipt)
        raise ProcessAuthorityError("state backend returned an invalid release receipt")

    @staticmethod
    def _require_complete_release(receipt: ReleaseReceipt) -> None:
        if any((
            receipt.remaining_entries,
            receipt.remaining_receipts,
            receipt.resident_bytes,
            receipt.parked_bytes,
            receipt.receipt_bytes,
            receipt.staging_bytes,
        )):
            raise ProcessAuthorityError(
                "state backend release left process resources; destruction is retryable"
            )

    @staticmethod
    def _normalize_advance_receipt(
        receipt: object,
    ) -> tuple[CommittedStateToken | None, dict[str, Any]]:
        """Accept V2 typed results and the V1 dictionary during migration."""
        if isinstance(receipt, CommittedStateToken):
            return receipt, {"status": "success"}
        if (
            isinstance(receipt, tuple) and len(receipt) == 2
            and isinstance(receipt[0], CommittedStateToken)
            and isinstance(receipt[1], Mapping)
        ):
            return receipt[0], dict(receipt[1])
        if isinstance(receipt, Mapping):
            result = dict(receipt)
            committed = result.pop("committed_state", None)
            if committed is not None and not isinstance(committed, CommittedStateToken):
                raise ProcessAuthorityError("backend returned an invalid committed state token")
            return committed, result
        raise ProcessAuthorityError("state backend returned an invalid transition receipt")

    def _record_inventory(self, record: _ProcessRecord) -> dict[str, Any]:
        description = self._describe_state(record)
        return {
            "process_id": record.process_id,
            "owner_id": record.owner_id,
            "generation": record.generation,
            "session_id": record.session_id,
            "session_epoch": record.session_epoch,
            "state_backend": self.state_backend.name,
            "continuation_id": description.continuation_id,
            "attached": record.attached,
            "adoptable": record.adoption_digest is not None,
            "state_ids": dict(description.state_ids),
            "versions": dict(description.versions),
            "residencies": list(description.residencies),
            "resident_bytes": description.resident_bytes,
            "parked_bytes": description.parked_bytes,
        }

    def _on_session_cleanup(self, session_id: str) -> None:
        """Drain process state under its operation lock during cleanup."""
        with self._lock:
            process_id = self._session_to_process.get(session_id)
            record = self._processes.get(process_id) if process_id is not None else None
            creation_state = self._creation_states.get(session_id)
        if record is None:
            if creation_state is not None:
                receipt = self._release_state(creation_state)
                self._require_complete_release(receipt)
            return
        # Cleanup can race with a transition or lifecycle operation. It must
        # join that process's serialization domain before draining state, but
        # it must not wait while holding the directory lock.
        with record.operation_lock:
            # This callback is the serialized cleanup authority for process
            # state. The store's later callback is deliberately idempotent.
            if (
                record.v4.intent is not None
                or record.v4.finalization is not None
            ):
                raise ProcessAuthorityError(
                    "cannot clean up while a V4 attempt intent or "
                    "finalization is active"
                )
            self._release_pending_ingress_for_process(record.process_id)
            self._release_v4_binding(record)
            receipt = self._release_state(record.state)
            self._require_complete_release(receipt)

    def _on_session_cleanup_success(self, session_id: str) -> None:
        """Retire metadata only after the complete cleanup transaction succeeds."""
        with self._lock:
            process_id = self._session_to_process.get(session_id)
            record = self._processes.get(process_id) if process_id is not None else None
        if record is None:
            with self._lock:
                self._creation_states.pop(session_id, None)
                self._reserved_sessions.discard(session_id)
            return
        with record.operation_lock:
            with self._lock:
                if record.destroying:
                    # Explicit destroy installs the authenticated tombstone.
                    return
                if self._processes.get(record.process_id) is record:
                    self._session_to_process.pop(session_id, None)
                    self._processes.pop(record.process_id, None)


__all__ = [
    "AdoptionReceipt",
    "ProcessAuthority",
    "ProcessAuthorityError",
    "ProcessCapability",
    "ProcessDetached",
    "ProcessNotFound",
    "ProcessPlacementError",
    "StaleProcessCapability",
    "VerifiedAdvanceEnvelope",
    "generate_process_token",
]
