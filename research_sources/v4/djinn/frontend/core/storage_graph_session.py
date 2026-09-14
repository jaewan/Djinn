"""Bounded compiled-session frontend for transactional StorageGraph execution.

The application callable remains ordinary PyTorch.  Deployment captures it once
through StorageGraph M0; a bound session owns named tensor state and reconstructs
returned aliases against a synchronized local mirror.  This is intentionally a
bounded explicit state binding, not a claim of arbitrary transparent Python.
"""

from __future__ import annotations

import hashlib
import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import torch
from torch.utils import _pytree as pytree

from djinn.core.continuation_bundle import build_continuation, restore_continuation
from djinn.server.guard_qualified_admission import (
    AdmissionAction,
    AdmissionDecision,
    GuardQualifiedAdmission,
    ResourceEnvelope,
    StorageObservation,
    logical_versions_digest,
    tensor_storage_bytes,
)
from djinn.server.storage_graph_m0 import StorageGraphM0Worker
from djinn.server.storage_graph_m0_rpc import StorageGraphM0Client


class LocalMirrorChanged(RuntimeError):
    """A caller changed synchronized local state outside the remote transaction."""


class AdmissionRefused(RuntimeError):
    def __init__(self, decision: AdmissionDecision):
        self.decision = decision
        super().__init__(f"{decision.action.value}: {decision.reason}")


def _state_digest(tensors: Mapping[str, torch.Tensor]) -> str:
    bundle = build_continuation(
        session_id="storage-graph-frontend", continuation_id="local-mirror",
        tensors=tensors,
    )
    return bundle.digest


def _runtime_identity(device: torch.device) -> str:
    material = {
        "torch": str(torch.__version__), "cuda_runtime": str(torch.version.cuda),
        "device_type": device.type,
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
    }
    return ";".join(f"{key}={material[key]}" for key in sorted(material))


def _examples_on_device(examples: Sequence[Any], device: torch.device) -> tuple[Any, ...]:
    """Move one example pytree as a graph, retaining its alias partition."""
    leaves, spec = pytree.tree_flatten(tuple(examples))
    tensors = {
        f"leaf.{index}": leaf for index, leaf in enumerate(leaves)
        if torch.is_tensor(leaf)
    }
    if tensors:
        bundle = build_continuation(
            session_id="storage-graph-frontend", continuation_id="compile-examples",
            tensors=tensors,
        )
        moved, _ = restore_continuation(bundle, device=device)
    else:
        moved = {}
    rebuilt = [
        moved[f"leaf.{index}"] if torch.is_tensor(leaf) else leaf
        for index, leaf in enumerate(leaves)
    ]
    return tuple(pytree.tree_unflatten(rebuilt, spec))


@dataclass
class BoundStorageState:
    local_tensors: dict[str, torch.Tensor]
    description: dict[str, Any]
    local_digest: str
    local_synchronized: bool = True
    last_metrics_ns: dict[str, int] = field(default_factory=dict)
    last_receipt: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CompiledStorageProgram:
    name: str
    digest: str
    schema_version: int
    tensor_argument_names: tuple[str, ...]
    scalar_argument_names: tuple[str, ...]
    guard_digest: str
    envelope: ResourceEnvelope
    registration_ns: int


@dataclass(frozen=True)
class ResidentTensorView:
    storage_id: str
    dtype: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    storage_offset: int


@dataclass(frozen=True)
class ResidentResult:
    values: Any
    continuation_digest: str
    logical_versions: Mapping[str, int]


class StorageGraphCompiledSession:
    """One worker-deployed program family and TCP client session."""

    def __init__(
        self, *, worker: StorageGraphM0Worker, client: StorageGraphM0Client,
        session_id: str | None = None, epoch: int = 1,
        admission: GuardQualifiedAdmission | None = None,
        publication_mode: str = "canonical",
        native_transaction_engine: str = "optimized",
        heartbeat_interval_secs: float | None = None,
    ):
        self.worker = worker
        self.client = client
        self.session_id = session_id or f"sg-session-{uuid.uuid4().hex}"
        self.epoch = epoch
        opened = client.open_session(session_id=self.session_id, epoch=epoch)
        self.worker_generation = int(opened["worker_generation"])
        self.admission = admission
        if publication_mode not in {"canonical", "storage_native"}:
            raise ValueError("unknown publication mode")
        self.publication_mode = publication_mode
        if native_transaction_engine not in {"optimized", "legacy_control"}:
            raise ValueError("unknown storage-native transaction engine")
        if publication_mode != "storage_native" and native_transaction_engine != "optimized":
            raise ValueError("legacy transaction control requires storage-native mode")
        self.native_transaction_engine = native_transaction_engine
        # Receipt identity is scoped by logical session in PersistentStateStore.
        # A per-object sequence alone restarts at ``compiled-1`` after reconnect
        # and also collides when one session owns multiple graph frontends.  Bind
        # a fresh client-incarnation nonce so request IDs cover their producer.
        self._request_namespace = uuid.uuid4().hex
        self._sequence = 0
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self._heartbeat_error: BaseException | None = None
        self._closed = False
        if heartbeat_interval_secs is not None:
            if (not math.isfinite(heartbeat_interval_secs)
                    or heartbeat_interval_secs <= 0):
                raise ValueError("heartbeat interval must be positive and finite")
            self._heartbeat_thread = threading.Thread(
                target=self._heartbeat_loop,
                args=(float(heartbeat_interval_secs),),
                name=f"djinn-heartbeat-{self.session_id}", daemon=True,
            )
            self._heartbeat_thread.start()

    def _heartbeat_loop(self, interval: float) -> None:
        while not self._heartbeat_stop.wait(interval):
            try:
                self.client.heartbeat(session_id=self.session_id, epoch=self.epoch)
            except BaseException as exc:
                self._heartbeat_error = exc
                return

    @property
    def heartbeat_error(self) -> BaseException | None:
        return self._heartbeat_error

    def close(self) -> None:
        if self._closed:
            return
        self._heartbeat_stop.set()
        if self._heartbeat_thread is not None:
            self._heartbeat_thread.join(timeout=5)
        try:
            self.client.close_session(session_id=self.session_id, epoch=self.epoch)
        finally:
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def compile(
        self, *, name: str, implementation: Callable[..., Any],
        example_args: Sequence[Any], tensor_argument_names: Sequence[str],
        scalar_argument_names: Sequence[str] = (), stack_upper_bound_bytes: int,
        certified_no_external_effects: bool = False,
    ) -> CompiledStorageProgram:
        names = tuple(tensor_argument_names) + tuple(scalar_argument_names)
        if len(names) != len(example_args) or len(set(names)) != len(names):
            raise ValueError("argument names must uniquely cover every example argument")
        if any(not isinstance(name, str) or not name for name in names):
            raise ValueError("argument names must be non-empty strings")
        started = time.perf_counter_ns()
        worker_examples = _examples_on_device(example_args, self.worker.device)
        spec = self.worker.register_program(
            name=name, implementation=implementation, example_args=worker_examples,
            certified_no_external_effects=certified_no_external_effects,
        )
        registration_ns = time.perf_counter_ns() - started
        guard_digest = str(spec.binds["captured_guards_digest"])
        device = self.worker.device
        envelope = ResourceEnvelope(
            program_digest=spec.digest, guard_digest=guard_digest,
            runtime_identity=_runtime_identity(device), device_type=device.type,
            stack_upper_bound_bytes=stack_upper_bound_bytes,
        )
        return CompiledStorageProgram(
            name=name, digest=spec.digest, schema_version=spec.schema_version,
            tensor_argument_names=tuple(tensor_argument_names),
            scalar_argument_names=tuple(scalar_argument_names),
            guard_digest=guard_digest, envelope=envelope,
            registration_ns=registration_ns,
        )

    def bind(self, tensors: Mapping[str, torch.Tensor], *, continuation_id: str) -> BoundStorageState:
        if any(not isinstance(name, str) or not torch.is_tensor(value)
               for name, value in tensors.items()):
            raise TypeError("bound state must map string names to tensors")
        local = dict(tensors)
        bundle = build_continuation(
            session_id=self.session_id, continuation_id=continuation_id,
            tensors=local,
        )
        started = time.perf_counter_ns()
        description = self.client.seed(
            session_id=self.session_id, epoch=self.epoch,
            continuation_id=continuation_id, bundle=bundle,
            publication_mode=self.publication_mode,
            native_transaction_engine=self.native_transaction_engine,
        )
        seed_ns = time.perf_counter_ns() - started
        return BoundStorageState(
            local_tensors=local, description=description,
            local_digest=_state_digest(local), last_metrics_ns={"seed": seed_ns},
        )

    def _observation(
        self, program: CompiledStorageProgram, state: BoundStorageState,
    ) -> StorageObservation:
        unique, naive = tensor_storage_bytes(state.local_tensors)
        return StorageObservation(
            program_digest=program.digest, guard_digest=program.guard_digest,
            runtime_identity=_runtime_identity(self.worker.device),
            device_type=self.worker.device.type,
            continuation_digest=str(state.description["continuation_digest"]),
            logical_versions_digest=logical_versions_digest(
                state.description["logical_versions"]),
            unique_storage_bytes=unique, naive_view_bytes=naive,
            topology_complete=True,
        )

    def admission_decisions(
        self, program: CompiledStorageProgram, state: BoundStorageState,
    ) -> dict[str, AdmissionDecision]:
        if self.admission is None:
            raise RuntimeError("no admission controller is configured")
        observation = self._observation(program, state)
        return {
            "static_worst_case": self.admission.decide(
                observation, program.envelope, use_unique_storage=False),
            "shape_profile": self.admission.decide(
                observation, program.envelope, use_unique_storage=False),
            "storage_guard": self.admission.decide(
                observation, program.envelope, use_unique_storage=True),
            # The strongest explicit arm receives identical information.
            "equal_information_explicit": self.admission.decide(
                observation, program.envelope, use_unique_storage=True),
        }

    @staticmethod
    def _sync_local(
        local: Mapping[str, torch.Tensor], committed: Mapping[str, torch.Tensor],
    ) -> None:
        if set(local) != set(committed):
            raise RuntimeError("committed state names changed")
        with torch.no_grad():
            for name in sorted(local):
                target, source = local[name], committed[name]
                if (
                    target.shape != source.shape or target.stride() != source.stride()
                    or target.storage_offset() != source.storage_offset()
                    or target.dtype != source.dtype
                ):
                    raise RuntimeError(f"committed view metadata changed for {name!r}")
                target.copy_(source.to(target.device))

    @staticmethod
    def _reconstruct_outputs(
        *, state: BoundStorageState, output_bundle,
    ) -> Any:
        outputs, metadata = restore_continuation(output_bundle, device="cpu")
        logical_views = metadata.get("logical_views")
        if not isinstance(logical_views, list) or len(logical_views) != len(outputs):
            raise RuntimeError("output logical-view metadata is incomplete")
        local_by_logical: dict[str, torch.Tensor] = {}
        for name, logical in state.description["logical_by_name"].items():
            local_by_logical.setdefault(str(logical), state.local_tensors[name])
        rebuilt = []
        for index, view in enumerate(logical_views):
            logical = str(view["storage_id"])
            if logical in local_by_logical:
                root = local_by_logical[logical]
                if str(root.dtype) != str(view["dtype"]):
                    raise RuntimeError(
                        "output aliases state with a different dtype; bounded frontend "
                        "cannot safely reconstruct this view"
                    )
                tensor = root.as_strided(
                    tuple(int(v) for v in view["shape"]),
                    tuple(int(v) for v in view["stride"]),
                    int(view["storage_offset"]),
                )
            else:
                tensor = outputs[f"output.{index}"]
            rebuilt.append(tensor)
        return rebuilt[0] if len(rebuilt) == 1 else tuple(rebuilt)

    def materialize(self, state: BoundStorageState) -> BoundStorageState:
        """Synchronize authoritative worker state into the existing local mirrors."""
        started = time.perf_counter_ns()
        committed_bundle, description = self.client.read(
            graph_id=state.description["graph_id"], session_id=self.session_id,
        )
        committed, _ = restore_continuation(committed_bundle, device="cpu")
        self._sync_local(state.local_tensors, committed)
        state.description = description
        state.local_digest = _state_digest(state.local_tensors)
        state.local_synchronized = True
        state.last_metrics_ns = {"materialize": time.perf_counter_ns() - started}
        return state

    def _prepare_request(
        self, program: CompiledStorageProgram, state: BoundStorageState,
        scalars: Mapping[str, Any] | None, enforce_admission: bool,
        *, output_mode: str, require_synchronized_local: bool,
    ) -> tuple[dict[str, Any], dict[str, AdmissionDecision] | None]:
        if require_synchronized_local and not state.local_synchronized:
            raise LocalMirrorChanged(
                "local mirrors are stale after resident execution; materialize first"
            )
        if state.local_synchronized and _state_digest(state.local_tensors) != state.local_digest:
            raise LocalMirrorChanged("bound local tensors changed outside the transaction")
        decisions = None
        if self.admission is not None:
            decisions = self.admission_decisions(program, state)
            if enforce_admission and decisions["storage_guard"].action is not AdmissionAction.ADMIT:
                raise AdmissionRefused(decisions["storage_guard"])
        scalars = dict(scalars or {})
        if set(scalars) != set(program.scalar_argument_names):
            raise ValueError("scalars must exactly cover the compiled scalar arguments")
        args = [
            *({"tensor": name} for name in program.tensor_argument_names),
            *(scalars[name] for name in program.scalar_argument_names),
        ]
        self._sequence += 1
        return {
            "session_id": self.session_id,
            "graph_id": state.description["graph_id"],
            "continuation_id": state.description["continuation_id"],
            "request_id": f"compiled-{self._request_namespace}-{self._sequence}",
            "program_digest": program.digest,
            "schema_version": program.schema_version,
            "worker_generation": self.worker_generation,
            "session_epoch": self.epoch,
            "expected_physical_versions": state.description["physical_versions"],
            "expected_logical_versions": state.description["logical_versions"],
            "expected_continuation_digest": state.description["continuation_digest"],
            "output_mode": output_mode,
            "args": args,
        }, decisions

    def run(
        self, program: CompiledStorageProgram, state: BoundStorageState,
        *, scalars: Mapping[str, Any] | None = None,
        enforce_admission: bool = True,
    ) -> Any:
        request, decisions = self._prepare_request(
            program, state, scalars, enforce_admission,
            output_mode="materialize", require_synchronized_local=True,
        )
        execute_started = time.perf_counter_ns()
        receipt = self.client.execute(request)
        state.last_receipt = dict(receipt)
        execute_ns = time.perf_counter_ns() - execute_started
        read_started = time.perf_counter_ns()
        committed_bundle, description = self.client.read(
            graph_id=state.description["graph_id"], session_id=self.session_id,
        )
        committed, _ = restore_continuation(committed_bundle, device="cpu")
        self._sync_local(state.local_tensors, committed)
        state.description = description
        state.local_digest = _state_digest(state.local_tensors)
        sync_ns = time.perf_counter_ns() - read_started
        output_started = time.perf_counter_ns()
        result = self._reconstruct_outputs(
            state=state, output_bundle=self.client.output_bundle(receipt),
        )
        output_ns = time.perf_counter_ns() - output_started
        state.last_metrics_ns = {
            "execute": execute_ns, "sync": sync_ns,
            "output_reconstruct": output_ns,
            "total_boundary": execute_ns + sync_ns + output_ns,
        }
        if decisions is not None:
            state.last_metrics_ns["admission_required_unique"] = int(
                decisions["storage_guard"].required_bytes or 0)
        return result

    def run_resident(
        self, program: CompiledStorageProgram, state: BoundStorageState,
        *, scalars: Mapping[str, Any] | None = None,
        enforce_admission: bool = True,
    ) -> ResidentResult:
        """Execute while leaving authoritative Data resident on the worker.

        Stack outputs are returned. Outputs aliasing authoritative Data become
        typed resident view descriptors and carry no tensor payload.
        """
        request, decisions = self._prepare_request(
            program, state, scalars, enforce_admission,
            output_mode="resident", require_synchronized_local=False,
        )
        started = time.perf_counter_ns()
        receipt = self.client.execute(request)
        state.last_receipt = dict(receipt)
        execute_ns = time.perf_counter_ns() - started
        state.description["physical_versions"] = dict(receipt["versions"])
        state.description["logical_versions"] = dict(receipt["logical_versions_after"])
        state.description["continuation_digest"] = str(receipt["continuation_digest"])
        state.local_synchronized = False

        payload_outputs: dict[str, torch.Tensor] = {}
        if receipt["output_manifest"] or receipt["output_payload"]:
            bundle = self.client.output_bundle(receipt)
            payload_outputs, _ = restore_continuation(bundle, device="cpu")
        authoritative = set(state.description["logical_versions"])
        rebuilt: list[Any] = []
        for index, view in enumerate(receipt["output_views"]):
            logical = str(view["storage_id"])
            if logical in authoritative:
                rebuilt.append(ResidentTensorView(
                    storage_id=logical, dtype=str(view["dtype"]),
                    shape=tuple(int(v) for v in view["shape"]),
                    stride=tuple(int(v) for v in view["stride"]),
                    storage_offset=int(view["storage_offset"]),
                ))
            else:
                rebuilt.append(payload_outputs[f"output.{index}"])
        values = rebuilt[0] if len(rebuilt) == 1 else tuple(rebuilt)
        state.last_metrics_ns = {
            "execute_resident": execute_ns,
            "total_boundary": execute_ns,
        }
        for field in (
            "staged_unique_bytes", "hashed_unique_bytes",
            "native_authority_ns", "native_clone_ns", "native_execution_ns",
            "native_digest_ns", "native_output_ns", "state_staging_ns",
            "state_publication_ns",
        ):
            if field in receipt:
                state.last_metrics_ns[field] = int(receipt[field])
        if decisions is not None:
            state.last_metrics_ns["admission_required_unique"] = int(
                decisions["storage_guard"].required_bytes or 0)
        return ResidentResult(
            values=values, continuation_digest=state.description["continuation_digest"],
            logical_versions=dict(state.description["logical_versions"]),
        )


__all__ = [
    "AdmissionRefused", "BoundStorageState", "CompiledStorageProgram",
    "LocalMirrorChanged", "ResidentResult", "ResidentTensorView",
    "StorageGraphCompiledSession",
]
