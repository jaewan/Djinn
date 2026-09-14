"""Asynchronous binding from Fabric intent to the reviewed Djinn runtime.

The CPU reference coordinator intentionally remains synchronous.  Production
RPCs use this separate boundary so no network wait occurs while its global
lock is held.  Resource translation is deliberately strict: every value is
either supplied by the worker report, derived from a checked accounting
identity, or supplied by explicit adapter configuration.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Mapping, MutableMapping, Optional, Protocol, Tuple

from .resource_report import (
    MAX_RESOURCE_VALUE,
    MemoryAccounting,
    PrivateState,
    QueueAccounting,
    ResidentModel,
    ResourceReportValidationError,
    StaleResourceReportError,
    WorkerResourceReport,
)


RUNTIME_RESOURCE_SCHEMA = "djinn.worker-resource/v1"


class ProductionAdapterError(RuntimeError):
    """Base error for a rejected production-adapter operation."""


class AdapterWorkerMismatchError(ProductionAdapterError):
    """An operation or reply names a worker other than the configured worker."""


class AdapterStaleEpochError(ProductionAdapterError):
    """Local Fabric belief rejects a stale epoch before any runtime effect."""


class AdapterCommitConflictError(ProductionAdapterError):
    """Fabric belief changed while an unlocked runtime effect was in flight."""


class UnsupportedResourceSemanticsError(ResourceReportValidationError):
    """The runtime report lacks an honest Fabric interpretation."""


class AdapterCapability(str, Enum):
    FENCE = "fence"
    ASYNC_EXECUTION = "async_execution"
    EXECUTION_STATUS = "execution_status"
    PARK_RESTORE = "park_restore"
    RESOURCE_REPORT = "resource_report"
    EXPLICIT_STATE_MOVE = "explicit_state_move"
    CANCELLATION = "cancellation"
    CANONICAL_MANIFEST_REGISTRATION = "canonical_manifest_registration"
    GENERAL_SESSION_CLOSE = "general_session_close"


@dataclass(frozen=True)
class AdapterCapabilities:
    fence: bool = True
    async_execution: bool = True
    execution_status: bool = True
    park_restore: bool = True
    resource_report: bool = True
    explicit_state_move: bool = True
    cancellation: bool = False
    canonical_manifest_registration: bool = False
    general_session_close: bool = False


@dataclass(frozen=True)
class UnsupportedOperationResult:
    operation: str
    capability: AdapterCapability
    supported: bool = False
    effect_performed: bool = False
    reason: str = ""


@dataclass(frozen=True)
class ModelResourceBinding:
    """Verified Fabric attribution for one runtime-resident model key.

    The runtime model key is not itself Fabric's canonical content manifest.
    A caller must therefore provide this binding from a separately verified
    registry; a nonempty unbound runtime inventory is rejected.
    """

    manifest_digest: str
    hbm_bytes: int
    hbm_reclaimable_bytes: int = 0
    pinned_host_bytes: int = 0
    pinned_host_reclaimable_bytes: int = 0


@dataclass(frozen=True)
class ResourceTranslationConfig:
    """Non-report facts required for the bounded Fabric schema.

    Queue maxima are deployment configuration, not live usage counters.  The
    runtime v1 report does not publish these limits, so the translator refuses
    to guess them.  Model bindings are similarly explicit because runtime
    fingerprints are not canonical Fabric manifests.
    """

    max_active_executions: int
    max_queued_executions: int
    model_bindings: Mapping[str, ModelResourceBinding] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _counter(self.max_active_executions, "max_active_executions")
        _counter(self.max_queued_executions, "max_queued_executions")
        if not isinstance(self.model_bindings, Mapping):
            raise TypeError("model_bindings must be a mapping")
        for key, binding in self.model_bindings.items():
            if not isinstance(key, str) or not key:
                raise ValueError("runtime model keys must be nonempty strings")
            if not isinstance(binding, ModelResourceBinding):
                raise TypeError("every model binding must be ModelResourceBinding")


class DjinnRuntime(Protocol):
    """Reviewed asynchronous runtime surface consumed by the adapter."""

    async def fence_remote_session(
        self, session_id: str, epoch: int, *, worker_id: Optional[str] = None
    ) -> int: ...

    async def execute_remote_model(self, fingerprint: str, inputs: Dict[str, Any], **kwargs: Any) -> Any: ...

    async def query_execution_result(self, execution_id: str, **kwargs: Any) -> Dict[str, Any]: ...

    async def send_signal_phase(
        self, session_id: str, phase: str, estimated_resume_ms: Optional[int] = None,
        epoch: Optional[int] = None, worker_id: Optional[str] = None,
    ) -> bool: ...

    async def get_worker_resource_report(self, worker_id: Optional[str] = None) -> Dict[str, Any]: ...

    async def move_remote_session_state(self, **kwargs: Any) -> Dict[str, Any]: ...


class RuntimeResourceTranslator:
    """Stateful, fail-closed runtime-to-Fabric resource translator."""

    def __init__(
        self,
        expected_worker_id: str,
        config: ResourceTranslationConfig,
        *,
        expected_process_epoch: Optional[str] = None,
    ) -> None:
        if not isinstance(expected_worker_id, str) or not expected_worker_id:
            raise ValueError("expected_worker_id must be a nonempty string")
        if expected_process_epoch is not None and (
            not isinstance(expected_process_epoch, str) or not expected_process_epoch
        ):
            raise ValueError("expected_process_epoch must be a nonempty string")
        self.expected_worker_id = expected_worker_id
        self.config = config
        self._process_epoch = expected_process_epoch
        self._generation: Optional[int] = None
        self._fabric_worker_epoch = 1

    @property
    def process_epoch(self) -> Optional[str]:
        return self._process_epoch

    def translate(
        self,
        report: Mapping[str, Any],
        *,
        session_epochs: Mapping[str, int],
        active_transfers: int,
    ) -> WorkerResourceReport:
        if not isinstance(report, Mapping):
            raise ResourceReportValidationError("runtime resource report must be a mapping")
        _reject_tensor_values(report)
        required = {
            "status", "worker_id", "generation", "worker_process_epoch", "schema",
            "sampled_at_unix_s", "hbm", "pinned_host", "queue_depth",
            "resident_model_keys", "private_states",
        }
        optional_transport_fields = {"_request_id"}
        missing = required.difference(report)
        unknown = set(report).difference(required | optional_transport_fields)
        if missing or unknown:
            raise UnsupportedResourceSemanticsError(
                "runtime resource-report fields are not exactly understood "
                "(missing=%s unknown=%s)" % (sorted(missing), sorted(unknown))
            )
        if "_request_id" in report:
            request_id = report["_request_id"]
            if (
                not isinstance(request_id, str)
                or not request_id
                or len(request_id.encode("utf-8")) > 256
            ):
                raise ResourceReportValidationError(
                    "resource-report transport request ID is invalid"
                )
        if report["status"] != "success" or report["schema"] != RUNTIME_RESOURCE_SCHEMA:
            raise ResourceReportValidationError("unsupported runtime resource-report contract")
        sampled_at = report["sampled_at_unix_s"]
        if (
            isinstance(sampled_at, bool)
            or not isinstance(sampled_at, (int, float))
            or not math.isfinite(sampled_at)
            or sampled_at < 0
        ):
            raise ResourceReportValidationError(
                "sampled_at_unix_s must be finite and nonnegative"
            )
        if report["worker_id"] != self.expected_worker_id:
            raise AdapterWorkerMismatchError(
                "adapter for %r received report for %r"
                % (self.expected_worker_id, report["worker_id"])
            )
        process_epoch = report["worker_process_epoch"]
        if not isinstance(process_epoch, str) or not process_epoch:
            raise ResourceReportValidationError("worker_process_epoch must be nonempty")
        generation = _positive(report["generation"], "generation")
        next_worker_epoch = self._fabric_worker_epoch
        prior_generation = self._generation
        if self._process_epoch is not None and process_epoch != self._process_epoch:
            prior_generation = None
            next_worker_epoch += 1
        if prior_generation is not None and generation <= prior_generation:
            raise StaleResourceReportError(
                "runtime resource generation is stale or non-monotonic"
            )

        hbm_raw = _exact_mapping(
            report["hbm"],
            {"total_bytes", "free_bytes", "allocated_bytes", "reclaimable_bytes"},
            "hbm",
        )
        hbm_total = _counter(hbm_raw["total_bytes"], "hbm.total_bytes")
        hbm_free = _counter(hbm_raw["free_bytes"], "hbm.free_bytes")
        hbm_runtime_allocated = _counter(
            hbm_raw["allocated_bytes"], "hbm.allocated_bytes"
        )
        hbm_reclaimable = _counter(
            hbm_raw["reclaimable_bytes"], "hbm.reclaimable_bytes"
        )
        if hbm_reclaimable > hbm_runtime_allocated:
            raise ResourceReportValidationError("reclaimable HBM exceeds allocated HBM")
        if hbm_free + hbm_runtime_allocated > hbm_total:
            raise ResourceReportValidationError("runtime HBM accounting exceeds total")
        # The runtime exposes torch live allocation but no distinct reserved or
        # in-flight byte counters.  All other non-free bytes are conservatively
        # external; none are asserted to belong to those unsupported classes.
        hbm = MemoryAccounting(
            total_bytes=hbm_total,
            free_bytes=hbm_free,
            reserved_bytes=0,
            allocated_bytes=hbm_runtime_allocated - hbm_reclaimable,
            reclaimable_bytes=hbm_reclaimable,
            in_flight_bytes=0,
            external_bytes=hbm_total - hbm_free - hbm_runtime_allocated,
        )

        host_raw = _exact_mapping(
            report["pinned_host"],
            {"capacity_bytes", "used_bytes", "free_bytes", "reclaimable_bytes"},
            "pinned_host",
        )
        host_capacity = _counter(host_raw["capacity_bytes"], "pinned_host.capacity_bytes")
        host_used = _counter(host_raw["used_bytes"], "pinned_host.used_bytes")
        host_free = _counter(host_raw["free_bytes"], "pinned_host.free_bytes")
        host_reclaimable = _counter(
            host_raw["reclaimable_bytes"], "pinned_host.reclaimable_bytes"
        )
        if host_used + host_free != host_capacity or host_reclaimable > host_used:
            raise ResourceReportValidationError("runtime pinned-host accounting is inconsistent")
        pinned_host = MemoryAccounting(
            total_bytes=host_capacity,
            free_bytes=host_free,
            reserved_bytes=0,
            allocated_bytes=host_used - host_reclaimable,
            reclaimable_bytes=host_reclaimable,
            in_flight_bytes=0,
            external_bytes=0,
        )

        queues_raw = _exact_mapping(
            report["queue_depth"],
            {"registration", "execution", "prefill", "total"},
            "queue_depth",
        )
        registration = _counter(queues_raw["registration"], "queue.registration")
        execution = _counter(queues_raw["execution"], "queue.execution")
        prefill = _counter(queues_raw["prefill"], "queue.prefill")
        total = _counter(queues_raw["total"], "queue.total")
        if total != registration + execution + prefill:
            raise ResourceReportValidationError("runtime queue total is inconsistent")
        queued = registration + prefill
        if execution > self.config.max_active_executions:
            raise ResourceReportValidationError("active execution depth exceeds configured limit")
        if queued > self.config.max_queued_executions:
            raise ResourceReportValidationError("queued depth exceeds configured limit")
        queues = QueueAccounting(
            active_executions=execution,
            queued_executions=queued,
            max_active_executions=self.config.max_active_executions,
            max_queued_executions=self.config.max_queued_executions,
            active_transfers=_counter(active_transfers, "active_transfers"),
        )

        resident_models = self._translate_models(report["resident_model_keys"])
        private_states = self._translate_states(report["private_states"], session_epochs)
        translated = WorkerResourceReport(
            worker_id=self.expected_worker_id,
            worker_epoch=next_worker_epoch,
            generation=generation,
            hbm=hbm,
            pinned_host=pinned_host,
            queues=queues,
            resident_models=resident_models,
            private_states=private_states,
        )
        # Publish freshness state only after every field and inventory item has
        # validated and the bounded Fabric object has been constructed.
        self._process_epoch = process_epoch
        self._fabric_worker_epoch = next_worker_epoch
        self._generation = generation
        return translated

    def _translate_models(self, value: Any) -> Tuple[ResidentModel, ...]:
        if not isinstance(value, list):
            raise ResourceReportValidationError("resident_model_keys must be a list")
        result = []
        for key in value:
            if not isinstance(key, str) or not key:
                raise ResourceReportValidationError("resident model key must be nonempty")
            binding = self.config.model_bindings.get(key)
            if binding is None:
                raise UnsupportedResourceSemanticsError(
                    "runtime model key %r has no verified Fabric manifest/byte binding" % key
                )
            result.append(ResidentModel(**binding.__dict__))
        return tuple(result)

    def _translate_states(
        self, value: Any, session_epochs: Mapping[str, int]
    ) -> Tuple[PrivateState, ...]:
        if not isinstance(value, list):
            raise ResourceReportValidationError("private_states must be a list")
        result = []
        required = {"state_id", "session_id", "name", "residency", "bytes", "shape", "dtype"}
        for raw in value:
            item = _exact_mapping(raw, required, "private_state")
            session_id = item["session_id"]
            state_id = item["state_id"]
            if not isinstance(session_id, str) or not isinstance(state_id, str):
                raise ResourceReportValidationError("private state IDs must be strings")
            name = item["name"]
            if name is not None and (not isinstance(name, str) or len(name.encode("utf-8")) > 256):
                raise ResourceReportValidationError("private state name is invalid")
            shape = item["shape"]
            if not isinstance(shape, list) or len(shape) > 64:
                raise ResourceReportValidationError("private state shape is invalid")
            for dimension in shape:
                _counter(dimension, "private_state.shape dimension")
            dtype = item["dtype"]
            if not isinstance(dtype, str) or not dtype or len(dtype.encode("utf-8")) > 256:
                raise ResourceReportValidationError("private state dtype is invalid")
            if session_id not in session_epochs:
                raise UnsupportedResourceSemanticsError(
                    "private state %r has no bound Fabric session epoch" % state_id
                )
            size = _positive(item["bytes"], "private_state.bytes")
            residency = item["residency"]
            if residency == "resident":
                values = dict(
                    hbm_bytes=size, hbm_reclaimable_bytes=size,
                    pinned_host_bytes=0, pinned_host_reclaimable_bytes=0,
                )
            elif residency == "parked":
                values = dict(
                    hbm_bytes=0, hbm_reclaimable_bytes=0,
                    pinned_host_bytes=size, pinned_host_reclaimable_bytes=size,
                )
            else:
                raise UnsupportedResourceSemanticsError(
                    "unknown private-state residency %r" % residency
                )
            result.append(PrivateState(
                session_id=session_id,
                state_id=state_id,
                session_epoch=_positive(session_epochs[session_id], "session_epoch"),
                reconstructible=False,
                **values,
            ))
        return tuple(result)


class AsyncWorkerAdapter:
    """One identity-bound, nonblocking production worker adapter."""

    capabilities = AdapterCapabilities()

    def __init__(
        self,
        worker_id: str,
        runtime: DjinnRuntime,
        translation: ResourceTranslationConfig,
    ) -> None:
        if not isinstance(worker_id, str) or not worker_id:
            raise ValueError("worker_id must be a nonempty string")
        self.worker_id = worker_id
        self.runtime = runtime
        self._epochs: MutableMapping[str, int] = {}
        self._active_transfers = 0
        self._translator = RuntimeResourceTranslator(worker_id, translation)

    def require_worker(self, worker_id: str) -> None:
        if worker_id != self.worker_id:
            raise AdapterWorkerMismatchError(
                "adapter for %r cannot act for %r" % (self.worker_id, worker_id)
            )

    async def fence(self, session_id: str, epoch: int) -> int:
        _session_epoch(session_id, epoch)
        current = self._epochs.get(session_id)
        if current is not None and epoch < current:
            raise AdapterStaleEpochError(
                "session %r epoch %d is stale; current epoch is %d"
                % (session_id, epoch, current)
            )
        accepted = await self.runtime.fence_remote_session(
            session_id, epoch, worker_id=self.worker_id
        )
        if accepted != epoch:
            raise ProductionAdapterError("runtime fence acknowledgement changed the epoch")
        current = self._epochs.get(session_id)
        if current is not None and accepted < current:
            raise AdapterStaleEpochError(
                "a concurrent fence advanced the retained session epoch"
            )
        self._epochs[session_id] = epoch
        return accepted

    async def execute(
        self,
        session_id: str,
        epoch: int,
        execution_id: str,
        fingerprint: str,
        inputs: Dict[str, Any],
    ) -> Any:
        self._require_epoch(session_id, epoch)
        if not isinstance(execution_id, str) or not execution_id:
            raise ValueError("execution_id must be nonempty")
        if not isinstance(fingerprint, str) or not fingerprint:
            raise ValueError("fingerprint must be nonempty")
        return await self.runtime.execute_remote_model(
            fingerprint,
            inputs,
            execution_id=execution_id,
            async_mode=True,
            worker_id=self.worker_id,
            semantic_hints={
                "session_id": session_id,
                "epoch": epoch,
                "_worker_id": self.worker_id,
            },
        )

    async def complete(self, session_id: str, epoch: int, execution_id: str) -> Dict[str, Any]:
        self._require_epoch(session_id, epoch)
        return await self.runtime.query_execution_result(
            execution_id,
            session_id=session_id,
            epoch=epoch,
            worker_id=self.worker_id,
        )

    async def park(self, session_id: str, epoch: int) -> bool:
        return await self._phase(session_id, epoch, "IO_WAIT")

    async def restore(self, session_id: str, epoch: int) -> bool:
        return await self._phase(session_id, epoch, "COMPUTE")

    async def resource_report(self) -> WorkerResourceReport:
        raw = await self.runtime.get_worker_resource_report(self.worker_id)
        return self._translator.translate(
            raw,
            session_epochs=dict(self._epochs),
            active_transfers=self._active_transfers,
        )

    async def move_state_to(
        self,
        target: "AsyncWorkerAdapter",
        session_id: str,
        epoch: int,
        *,
        release_source: bool = True,
    ) -> Dict[str, Any]:
        if not isinstance(target, AsyncWorkerAdapter):
            raise TypeError("target must be an AsyncWorkerAdapter")
        if target.runtime is not self.runtime:
            raise ProductionAdapterError("source and target must share one runtime coordinator")
        if target.worker_id == self.worker_id:
            raise ValueError("source and target workers must differ")
        self._require_epoch(session_id, epoch)
        target._require_epoch(session_id, epoch)
        self._active_transfers += 1
        target._active_transfers += 1
        try:
            return await self.runtime.move_remote_session_state(
                source_worker_id=self.worker_id,
                target_worker_id=target.worker_id,
                session_id=session_id,
                epoch=epoch,
                release_source=release_source,
            )
        finally:
            self._active_transfers -= 1
            target._active_transfers -= 1

    def cancel(self, session_id: str, epoch: int, execution_id: str) -> UnsupportedOperationResult:
        self._require_epoch(session_id, epoch)
        return UnsupportedOperationResult(
            operation="cancel",
            capability=AdapterCapability.CANCELLATION,
            reason="the reviewed runtime has no execution-cancellation operation",
        )

    def register(
        self, session_id: str, epoch: int, model_manifest_digest: str
    ) -> UnsupportedOperationResult:
        self._require_epoch(session_id, epoch)
        return UnsupportedOperationResult(
            operation="register",
            capability=AdapterCapability.CANONICAL_MANIFEST_REGISTRATION,
            reason=(
                "runtime fingerprints/pinned revisions do not implement Fabric's "
                "canonical content-manifest contract"
            ),
        )

    def close(self, session_id: str, epoch: int) -> UnsupportedOperationResult:
        self._require_epoch(session_id, epoch)
        return UnsupportedOperationResult(
            operation="close",
            capability=AdapterCapability.GENERAL_SESSION_CLOSE,
            reason="the runtime only closes explicit handles through their narrower lifecycle",
        )

    async def _phase(self, session_id: str, epoch: int, phase: str) -> bool:
        self._require_epoch(session_id, epoch)
        acknowledged = await self.runtime.send_signal_phase(
            session_id, phase, None, epoch, self.worker_id
        )
        if not acknowledged:
            raise ProductionAdapterError("runtime did not acknowledge %s" % phase)
        return True

    def _require_epoch(self, session_id: str, epoch: int) -> None:
        _session_epoch(session_id, epoch)
        current = self._epochs.get(session_id)
        if current != epoch:
            raise AdapterStaleEpochError(
                "session %r epoch %d is stale or unfenced; current epoch is %r"
                % (session_id, epoch, current)
            )


@dataclass(frozen=True)
class SessionBinding:
    session_id: str
    epoch: int
    worker_id: str


class AsyncFabricIntegrationCoordinator:
    """Reservation/effect/commit boundary around async worker adapters.

    Only local belief is touched while ``reference_lock`` is held.  Every
    awaited adapter call happens between lock scopes, permitting unrelated
    sessions to progress while one worker is slow.
    """

    def __init__(
        self,
        adapters: Mapping[str, AsyncWorkerAdapter],
        *,
        reference_lock: Optional[threading.RLock] = None,
    ) -> None:
        if not adapters:
            raise ValueError("at least one adapter is required")
        if any(key != adapter.worker_id for key, adapter in adapters.items()):
            raise ValueError("adapter mapping keys must match worker identities")
        self.adapters = dict(adapters)
        self._lock = reference_lock if reference_lock is not None else threading.RLock()
        self._bindings: Dict[str, SessionBinding] = {}

    def bind_session(self, session_id: str, epoch: int, worker_id: str) -> SessionBinding:
        _session_epoch(session_id, epoch)
        self._adapter(worker_id)
        binding = SessionBinding(session_id, epoch, worker_id)
        with self._lock:
            prior = self._bindings.get(session_id)
            if prior is not None and epoch < prior.epoch:
                raise AdapterStaleEpochError("cannot lower a bound session epoch")
            self._bindings[session_id] = binding
        return binding

    async def fence(self, session_id: str, epoch: int, worker_id: str) -> int:
        adapter = self._adapter(worker_id)
        with self._lock:
            prior = self._bindings.get(session_id)
            if prior is not None and epoch < prior.epoch:
                raise AdapterStaleEpochError("cannot lower a bound session epoch")
        accepted = await adapter.fence(session_id, epoch)
        with self._lock:
            if self._bindings.get(session_id) != prior:
                raise AdapterCommitConflictError("session binding changed during fence RPC")
            self._bindings[session_id] = SessionBinding(session_id, epoch, worker_id)
        return accepted

    async def execute(
        self, session_id: str, epoch: int, worker_id: str,
        execution_id: str, fingerprint: str, inputs: Dict[str, Any],
    ) -> Any:
        binding = self._reserve(session_id, epoch, worker_id)
        result = await self._adapter(worker_id).execute(
            session_id, epoch, execution_id, fingerprint, inputs
        )
        self._validate_commit(binding)
        return result

    async def complete(
        self, session_id: str, epoch: int, worker_id: str, execution_id: str
    ) -> Dict[str, Any]:
        binding = self._reserve(session_id, epoch, worker_id)
        result = await self._adapter(worker_id).complete(
            session_id, epoch, execution_id
        )
        self._validate_commit(binding)
        return result

    async def park(self, session_id: str, epoch: int, worker_id: str) -> bool:
        return await self._phase(session_id, epoch, worker_id, restore=False)

    async def restore(self, session_id: str, epoch: int, worker_id: str) -> bool:
        return await self._phase(session_id, epoch, worker_id, restore=True)

    async def move_state(
        self, session_id: str, epoch: int, source_worker_id: str, target_worker_id: str
    ) -> Dict[str, Any]:
        binding = self._reserve(session_id, epoch, source_worker_id)
        target = self._adapter(target_worker_id)
        await target.fence(session_id, epoch)
        result = await self._adapter(source_worker_id).move_state_to(
            target, session_id, epoch
        )
        with self._lock:
            if self._bindings.get(session_id) != binding:
                raise AdapterCommitConflictError("session binding changed during state-move RPC")
            self._bindings[session_id] = SessionBinding(
                session_id, epoch, target_worker_id
            )
        return result

    async def resource_report(self, worker_id: str) -> WorkerResourceReport:
        return await self._adapter(worker_id).resource_report()

    def _reserve(self, session_id: str, epoch: int, worker_id: str) -> SessionBinding:
        with self._lock:
            binding = self._bindings.get(session_id)
            expected = SessionBinding(session_id, epoch, worker_id)
            if binding != expected:
                raise AdapterStaleEpochError(
                    "session binding does not match requested worker/epoch"
                )
            return binding

    def _validate_commit(self, reservation: SessionBinding) -> None:
        with self._lock:
            if self._bindings.get(reservation.session_id) != reservation:
                raise AdapterCommitConflictError(
                    "session binding changed while adapter effect was in flight"
                )

    async def _phase(
        self, session_id: str, epoch: int, worker_id: str, *, restore: bool
    ) -> bool:
        binding = self._reserve(session_id, epoch, worker_id)
        adapter = self._adapter(worker_id)
        result = await (adapter.restore(session_id, epoch) if restore else adapter.park(session_id, epoch))
        self._validate_commit(binding)
        return result

    def _adapter(self, worker_id: str) -> AsyncWorkerAdapter:
        try:
            return self.adapters[worker_id]
        except KeyError as exc:
            raise AdapterWorkerMismatchError("unknown configured worker %r" % worker_id) from exc


def _session_epoch(session_id: Any, epoch: Any) -> int:
    if not isinstance(session_id, str) or not session_id:
        raise ValueError("session_id must be nonempty")
    return _positive(epoch, "epoch")


def _exact_mapping(value: Any, keys: set[str], name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ResourceReportValidationError("%s must be a mapping" % name)
    missing = keys.difference(value)
    unknown = set(value).difference(keys)
    if missing or unknown:
        raise UnsupportedResourceSemanticsError(
            "%s fields are not exactly understood (missing=%s unknown=%s)"
            % (name, sorted(missing), sorted(unknown))
        )
    return value


def _counter(value: Any, name: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        or value > MAX_RESOURCE_VALUE
    ):
        raise ResourceReportValidationError(
            "%s must be a bounded nonnegative integer" % name
        )
    return value


def _positive(value: Any, name: str) -> int:
    result = _counter(value, name)
    if result == 0:
        raise ResourceReportValidationError("%s must be positive" % name)
    return result


def _reject_tensor_values(value: Any, path: str = "report") -> None:
    module = type(value).__module__
    if module == "torch" or module.startswith("torch."):
        raise ResourceReportValidationError("tensor value is forbidden at %s" % path)
    if isinstance(value, Mapping):
        for key, item in value.items():
            _reject_tensor_values(item, "%s.%s" % (path, key))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_tensor_values(item, "%s[%d]" % (path, index))
