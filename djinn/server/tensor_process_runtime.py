"""Production Tensor Process composition adapter owned by DjinnServer.

This is not a second server. It injects production SessionManager / store /
generation into StorageGraph and executes unbound CompilerSelectiveCapsule
graphs against StorageGraph-staged tensors.
"""

from __future__ import annotations

import hashlib
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch
from torch.utils import _pytree as pytree

from djinn.core.tensor_process_wire import (
    ADOPT_OPTIONAL_ABSENT,
    ALLOWED_REQUEST_KEYS,
    IDENTITY_ENVELOPE_FIELDS,
    TENSOR_PROCESS_PROTOCOL_VERSION,
    canonical_digest,
    tensor_process_request_digest,
)
from djinn.server.compiler_selective_capsule import (
    CompilerSelectiveCapsule,
    FunctionalCrossEntropy,
    FunctionalSGD,
    SelectiveCertificationError,
    _clone_unique_storages,
    _copy_storage_groups,
    _r_bytes_match,
    _restore_r_bytes,
    _snapshot_r_bytes,
    _r_representative_names,
    _storage_bytes,
    _storage_token,
)
from djinn.server.guarded_semantic_capsule import CapsuleGuardMismatch
from djinn.server.persistent_state_store import PersistentStateStore
from djinn.server.session_manager import SessionManager
from djinn.server.storage_graph_m0 import StorageGraphM0Worker


class TensorProcessError(RuntimeError):
    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class _SharedText:
    digest: str
    tensors: dict[str, torch.Tensor]
    tokens: dict[str, int]
    generation: int = 0
    sessions: set[str] = field(default_factory=set)


@dataclass
class _DeployedProgram:
    capsule: CompilerSelectiveCapsule
    r_seed: dict[str, torch.Tensor]
    d_seed: dict[str, torch.Tensor]
    text_digest: str
    r_bytes: int
    d_bytes: int


@dataclass
class _CapturedSlot:
    graph: Any
    inputs: tuple[torch.Tensor, ...]
    target: torch.Tensor
    loss: torch.Tensor


@dataclass
class _SessionBinding:
    session_id: str
    graph_id: str
    continuation_id: str
    certificate_digest: str
    text_digest: str
    inactive_d: dict[str, torch.Tensor]
    replay_bytes: int = 0
    replay_entries: int = 0
    construction_peak_bytes: int = 0
    # Per inactive-D address set: captured graph, or None after fail-closed reject.
    cuda_graphs: dict[frozenset[tuple[str, int]], _CapturedSlot | None] = field(
        default_factory=dict,
    )


def _unique_token_map(tensors: Mapping[str, torch.Tensor]) -> dict[tuple[str, int], int]:
    result: dict[tuple[str, int], int] = {}
    for tensor in tensors.values():
        result[(str(tensor.device), _storage_token(tensor))] = int(
            tensor.untyped_storage().nbytes()
        )
    return result


def _text_artifact_digest(
    r_state: Mapping[str, torch.Tensor], capsule: CompilerSelectiveCapsule,
) -> str:
    representatives: dict[int, str] = {}
    for name in capsule._r_names:
        representatives.setdefault(capsule._name_to_group[name], name)
    records = []
    for group, name in sorted(representatives.items()):
        tensor = r_state[name]
        payload = _storage_bytes(tensor).detach().to("cpu").contiguous()
        records.append({
            "group": int(group),
            "name": name,
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "storage_offset": int(tensor.storage_offset()),
            "nbytes": int(tensor.untyped_storage().nbytes()),
            "sha256": hashlib.sha256(payload.numpy().tobytes()).hexdigest(),
        })
    return canonical_digest(records)


def _require_identity(value: Any, *, field: str, kind: type) -> Any:
    if value is None or (kind is str and (type(value) is not str or not value)):
        raise TensorProcessError(f"unknown identity field {field}", code="UNKNOWN_IDENTITY")
    if kind is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TensorProcessError(f"unknown identity field {field}", code="UNKNOWN_IDENTITY")
    elif type(value) is not kind:
        raise TensorProcessError(f"unknown identity field {field}", code="UNKNOWN_IDENTITY")
    return value


class TensorProcessRuntime:
    """One worker-generation Tensor Process authority."""

    def __init__(
        self,
        *,
        device: torch.device | str = "cpu",
        sessions: SessionManager,
        store: PersistentStateStore,
        worker_generation: int,
        worker_process_epoch: str,
        worker_id: str,
        max_replay_entries: int = 1024,
        max_replay_output_bytes: int = 256 * 1024 * 1024,
        max_guard_snapshot_bytes: int = 1024 * 1024 * 1024,
    ) -> None:
        if type(worker_process_epoch) is not str or not worker_process_epoch:
            raise ValueError("worker_process_epoch must be a nonempty exact str")
        if type(worker_id) is not str or not worker_id:
            raise ValueError("worker_id must be a nonempty exact str")
        self.device = torch.device(device)
        self.sessions = sessions
        self.store = store
        self.worker_generation = int(worker_generation)
        self.worker_process_epoch = worker_process_epoch
        self.worker_id = worker_id
        self.max_replay_entries = int(max_replay_entries)
        self.max_replay_output_bytes = int(max_replay_output_bytes)
        if type(max_guard_snapshot_bytes) is not int or max_guard_snapshot_bytes < 0:
            raise ValueError("guard snapshot byte limit must be a non-negative integer")
        self.max_guard_snapshot_bytes = max_guard_snapshot_bytes
        self.graph = StorageGraphM0Worker(
            device=self.device,
            worker_generation=self.worker_generation,
            sessions=sessions,
            store=store,
            worker_process_epoch=worker_process_epoch,
            worker_id=worker_id,
        )
        self._programs: dict[str, _DeployedProgram] = {}
        self._text: dict[str, _SharedText] = {}
        self._bindings: dict[str, _SessionBinding] = {}
        self._lock = threading.RLock()
        self._injected_crash_cut: str | None = None
        self._copy_stream = (
            torch.cuda.Stream(device=self.device)
            if self.device.type == "cuda" and torch.cuda.is_available()
            else None
        )
        self.sessions.register_cleanup_callback(self._release_session)

    def close(self) -> None:
        self.sessions.unregister_cleanup_callback(self._release_session)
        self.graph.close()
        self._programs.clear()
        self._text.clear()
        self._bindings.clear()

    def deploy_capsule(self, capsule: CompilerSelectiveCapsule) -> dict[str, Any]:
        r_state, d_state = capsule.detach_authoritative_images()
        digest = capsule.certificate.identity_digest
        text_digest = _text_artifact_digest(r_state, capsule)
        r_bytes = sum(_unique_token_map(r_state).values())
        d_bytes = sum(_unique_token_map(d_state).values())
        with self._lock:
            if digest in self._programs:
                raise TensorProcessError(
                    "certificate is already deployed on this worker generation",
                    code="DUPLICATE_CERTIFICATE",
                )
            self._programs[digest] = _DeployedProgram(
                capsule=capsule, r_seed=r_state, d_seed=d_state,
                text_digest=text_digest, r_bytes=r_bytes, d_bytes=d_bytes,
            )
        return {
            "certificate_identity_digest": digest,
            "text_artifact_digest": text_digest,
            "r_bytes": r_bytes,
            "d_bytes": d_bytes,
            "r_groups": list(capsule.certificate.r_groups),
            "d_groups": list(capsule.certificate.d_groups),
            "mutation_targets": list(capsule.certificate.mutation_targets),
            "mutation_witness": capsule.certificate.mutation_witness,
            "trainable_targets": list(capsule.certificate.trainable_targets),
        }

    def deploy_module(
        self,
        module: torch.nn.Module,
        example_inputs: Sequence[torch.Tensor],
        example_target: torch.Tensor,
        *,
        loss_fn: FunctionalCrossEntropy | None = None,
        optimizer: FunctionalSGD | None = None,
    ) -> dict[str, Any]:
        capsule = CompilerSelectiveCapsule(
            module=module,
            example_inputs=tuple(example_inputs),
            example_target=example_target,
            loss_fn=loss_fn or FunctionalCrossEntropy(),
            optimizer=optimizer or FunctionalSGD(0.01),
            certified_no_external_effects=True,
            certified_worker_owned_inputs=True,
        )
        return self.deploy_capsule(capsule)

    def _release_session(self, session_id: str) -> None:
        with self._lock:
            binding = self._bindings.pop(session_id, None)
            if binding is None:
                return
            shared = self._text.get(binding.text_digest)
            if shared is not None:
                shared.sessions.discard(session_id)
            binding.inactive_d = {}

    def _program(self, digest: str) -> _DeployedProgram:
        program = self._programs.get(digest)
        if program is None:
            raise TensorProcessError("unknown certificate", code="UNKNOWN_CERTIFICATE")
        return program

    def _bind_envelope(self, request: Mapping[str, Any], *, adopt: bool) -> dict[str, Any]:
        unknown = set(request) - ALLOWED_REQUEST_KEYS
        if unknown:
            raise TensorProcessError(
                f"unknown identity fields {sorted(unknown)}",
                code="UNKNOWN_IDENTITY",
            )
        envelope: dict[str, Any] = {}
        required = IDENTITY_ENVELOPE_FIELDS
        if adopt:
            required = tuple(
                field for field in IDENTITY_ENVELOPE_FIELDS
                if field not in ADOPT_OPTIONAL_ABSENT
            )
        for field in required:
            value = request.get(field)
            if field == "worker_generation" or field == "session_epoch" or field == "expected_text_generation":
                envelope[field] = _require_identity(value, field=field, kind=int)
            elif field == "expected_logical_data_versions":
                if not isinstance(value, Mapping):
                    raise TensorProcessError(
                        "unknown identity field expected_logical_data_versions",
                        code="UNKNOWN_IDENTITY",
                    )
                envelope[field] = {
                    str(key): _require_identity(item, field="expected_logical_data_versions", kind=int)
                    for key, item in value.items()
                }
            elif field == "output_mode":
                mode = _require_identity(value, field=field, kind=str)
                if mode not in {"resident", "materialize", "audit"}:
                    raise TensorProcessError("unknown output_mode", code="UNKNOWN_IDENTITY")
                envelope[field] = mode
            else:
                envelope[field] = _require_identity(value, field=field, kind=str)
        if adopt:
            envelope["graph_id"] = request.get("graph_id")
            envelope["continuation_id"] = request.get("continuation_id")
            versions = request.get("expected_logical_data_versions")
            envelope["expected_logical_data_versions"] = (
                None if versions is None else {
                    str(key): _require_identity(item, field="expected_logical_data_versions", kind=int)
                    for key, item in versions.items()
                }
            )
        if envelope["worker_id"] != self.worker_id:
            raise TensorProcessError("worker_id mismatch", code="UNKNOWN_IDENTITY")
        if envelope["worker_generation"] != self.worker_generation:
            raise TensorProcessError("stale worker generation", code="STALE_GENERATION")
        if envelope["worker_process_epoch"] != self.worker_process_epoch:
            raise TensorProcessError("stale worker generation", code="STALE_GENERATION")
        return envelope

    def _require_live_epoch(self, session_id: str, epoch: int) -> None:
        with self.sessions.publication_guard(session_id, epoch):
            pass

    def _to_device(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.device.type != "cuda" or tensor.device.type == "cuda":
            return tensor.to(self.device)
        pinned = tensor if tensor.is_pinned() else tensor.pin_memory()
        return pinned.to(self.device, non_blocking=True)

    def _fill_captured_io(
        self,
        captured: _CapturedSlot,
        host_inputs: Sequence[torch.Tensor],
        host_target: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        for static, incoming in zip(captured.inputs, host_inputs):
            src = incoming
            if src.device != static.device:
                src = src if src.is_pinned() else src.pin_memory()
            if static.data_ptr() != src.data_ptr():
                static.copy_(src, non_blocking=True)
        src_target = host_target
        if src_target.device != captured.target.device:
            src_target = src_target if src_target.is_pinned() else src_target.pin_memory()
        if captured.target.data_ptr() != src_target.data_ptr():
            captured.target.copy_(src_target, non_blocking=True)
        return captured.inputs, captured.target

    def _slot_key(
        self, inactive_d: Mapping[str, torch.Tensor],
    ) -> frozenset[tuple[str, int]]:
        return frozenset(
            (str(tensor.device), _storage_token(tensor))
            for tensor in inactive_d.values()
        )

    def _run_compute(
        self,
        program: _DeployedProgram,
        staged: Mapping[str, torch.Tensor],
        inputs: Sequence[torch.Tensor],
        target: torch.Tensor,
    ) -> torch.Tensor:
        loss, _mutations, _updates, _output = program.capsule.compute_on_staged(
            staged, inputs, target,
        )
        return loss

    def _run_or_capture_compute(
        self,
        program: _DeployedProgram,
        binding: _SessionBinding,
        staged: Mapping[str, torch.Tensor],
        inputs: Sequence[torch.Tensor],
        target: torch.Tensor,
        *,
        restore_inactive,
    ) -> tuple[torch.Tensor, str]:
        """Two-phase CUDA-graph capture keyed by inactive D storage tokens.

        Returns ``(loss, executor)`` where executor is one of
        ``cuda_graph_replay``, ``cuda_graph_capture``, or ``eager``.
        CPU sessions and rejected slots stay on certified FX eager compute.
        """
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return self._run_compute(program, staged, inputs, target), "eager"

        slot_key = self._slot_key(binding.inactive_d)
        if slot_key in binding.cuda_graphs:
            captured = binding.cuda_graphs[slot_key]
            if captured is None:
                return self._run_compute(program, staged, inputs, target), "eager"
            non_blocking = True
            for static, incoming in zip(captured.inputs, inputs):
                if static.data_ptr() != incoming.data_ptr():
                    static.copy_(incoming, non_blocking=non_blocking)
            if captured.target.data_ptr() != target.data_ptr():
                captured.target.copy_(target, non_blocking=non_blocking)
            captured.graph.replay()
            return captured.loss, "cuda_graph_replay"

        capsule = program.capsule
        static_inputs = tuple(tensor.clone() for tensor in inputs)
        static_target = target.clone()
        static_loss = torch.empty((), device=self.device, dtype=torch.float32)
        for static, incoming in zip(static_inputs, inputs):
            static.copy_(incoming)
        static_target.copy_(target)
        capsule.ensure_trainable_grads(staged)

        try:
            # Phase 1: barrier-eager capturable warmup (same path that capture records).
            capsule.compute_capturable_on_staged(
                staged, static_inputs, static_target, static_loss=static_loss,
            )
            torch.cuda.current_stream(self.device).synchronize()
            loss_eager = static_loss.detach().to("cpu").clone()
            restore_inactive()
            for static, incoming in zip(static_inputs, inputs):
                static.copy_(incoming)
            static_target.copy_(target)
            capsule.ensure_trainable_grads(staged)
            # Phase 2: capture. Capture-context side effects on D are not
            # authoritative for this FX+backward path; restore and replay once
            # so the published step matches the warmup.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                capsule.compute_capturable_on_staged(
                    staged, static_inputs, static_target, static_loss=static_loss,
                )
            torch.cuda.current_stream(self.device).synchronize()
            restore_inactive()
            for static, incoming in zip(static_inputs, inputs):
                static.copy_(incoming)
            static_target.copy_(target)
            graph.replay()
            torch.cuda.current_stream(self.device).synchronize()
            loss_capture = static_loss.detach().to("cpu").clone()
            torch.testing.assert_close(
                loss_capture, loss_eager, rtol=1e-7, atol=1e-8,
            )
        except (RuntimeError, AssertionError):
            restore_inactive()
            binding.cuda_graphs[slot_key] = None
            return self._run_compute(program, staged, inputs, target), "eager"

        binding.cuda_graphs[slot_key] = _CapturedSlot(
            graph=graph,
            inputs=static_inputs,
            target=static_target,
            loss=static_loss,
        )
        return static_loss, "cuda_graph_capture"

    def _coerce_inputs(self, inputs: Any) -> tuple[torch.Tensor, ...]:
        if isinstance(inputs, Mapping):
            return tuple(
                inputs[str(index)] if str(index) in inputs else inputs[index]
                for index in range(len(inputs))
            )
        if isinstance(inputs, (list, tuple)):
            return tuple(inputs)
        raise TensorProcessError("inputs must be a tensor list", code="UNKNOWN_IDENTITY")

    def _recompute_digest(
        self, envelope: Mapping[str, Any], request: Mapping[str, Any], *, adopt: bool,
    ) -> str:
        inputs = None if adopt else request.get("inputs")
        target = None if adopt else request.get("target")
        if not adopt:
            inputs = self._coerce_inputs(inputs)
            if not torch.is_tensor(target):
                raise TensorProcessError("target must be a tensor", code="UNKNOWN_IDENTITY")
        computed = tensor_process_request_digest(
            worker_id=envelope["worker_id"],
            worker_generation=envelope["worker_generation"],
            worker_process_epoch=envelope["worker_process_epoch"],
            session_id=envelope["session_id"],
            session_epoch=envelope["session_epoch"],
            certificate_identity_digest=envelope["certificate_identity_digest"],
            text_artifact_digest=envelope["text_artifact_digest"],
            graph_id=envelope.get("graph_id"),
            continuation_id=envelope.get("continuation_id"),
            request_id=envelope["request_id"],
            expected_logical_data_versions=envelope.get("expected_logical_data_versions"),
            expected_text_generation=envelope["expected_text_generation"],
            output_mode=envelope["output_mode"],
            inputs=None if adopt else tuple(inputs),
            target=None if adopt else target,
        )
        if computed != envelope["request_digest"]:
            raise TensorProcessError("request_digest mismatch", code="REQUEST_DIGEST_MISMATCH")
        return computed

    def _execute_client_ack(
        self,
        *,
        receipt: Mapping[str, Any],
        envelope: Mapping[str, Any],
        published: Any,
        executor: str | None,
        logical_data_versions: Mapping[str, int],
        text_tokens: Mapping[str, int] | None,
    ) -> dict[str, Any]:
        """Wire ack for 0x1F. Full receipt stays in the authority store.

        ``materialize`` / ``resident`` are slim (loss + versions + receipt_id).
        ``audit`` returns views and Text tokens for plants and debugging.
        """
        mode = envelope["output_mode"]
        ack = {
            "status": "success",
            "replayed": bool(receipt.get("replayed")),
            "loss": published if mode in {"materialize", "audit"} else None,
            "executor": executor if executor is not None else receipt.get("executor"),
            "logical_data_versions": dict(logical_data_versions),
            "receipt_id": receipt.get("transition_id"),
            "W_bytes": receipt.get("W_bytes"),
            "R_guard_snapshot_bytes": receipt.get("R_guard_snapshot_bytes"),
            "external_effects_covered": receipt.get("external_effects_covered", False),
        }
        if mode == "audit":
            ack["views"] = dict(receipt.get("views") or {})
            ack["text_storage_tokens"] = dict(text_tokens or {})
            ack["logical_versions_before"] = receipt.get("logical_versions_before")
            ack["logical_versions_after"] = receipt.get("logical_versions_after")
            ack["certificate_identity_digest"] = receipt.get("certificate_identity_digest")
            ack["graph_id"] = receipt.get("graph_id")
            ack["continuation_id"] = receipt.get("continuation_id")
            ack["request_digest"] = receipt.get("request_digest")
            ack["transition_digest"] = receipt.get("transition_digest")
        return ack

    def adopt(self, request: Mapping[str, Any]) -> dict[str, Any]:
        envelope = self._bind_envelope(request, adopt=True)
        self._recompute_digest(envelope, request, adopt=True)
        session_id = envelope["session_id"]
        epoch = envelope["session_epoch"]
        program = self._program(envelope["certificate_identity_digest"])
        if envelope["text_artifact_digest"] != program.text_digest:
            raise TensorProcessError("text artifact digest mismatch", code="TEXT_DIGEST_MISMATCH")
        if envelope["expected_text_generation"] != 0:
            raise TensorProcessError("stale Text generation", code="STALE_TEXT_GENERATION")
        with self._lock:
            if session_id in self._bindings:
                raise TensorProcessError(
                    "session already adopted a Tensor Process",
                    code="DUPLICATE_ADOPT",
                )
            shared = self._text.get(program.text_digest)
            if shared is None:
                shared = _SharedText(
                    digest=program.text_digest,
                    tensors=dict(program.r_seed),
                    tokens={
                        name: _storage_token(tensor)
                        for name, tensor in program.r_seed.items()
                    },
                )
                self._text[program.text_digest] = shared
            elif shared.tokens != {
                name: _storage_token(tensor) for name, tensor in shared.tensors.items()
            }:
                raise TensorProcessError("shared Text token map drifted", code="STOP_TEXT_NOT_PHYSICAL")
            r_state = {name: shared.tensors[name] for name in program.capsule._r_names}
            active_d = _clone_unique_storages(program.d_seed)
            inactive_d = _clone_unique_storages(program.d_seed)
            live = {**r_state, **active_d}
            continuation_id = f"tp-{uuid.uuid4().hex}"
            try:
                description = self.graph.seed_from_live(
                    session_id=session_id, epoch=epoch,
                    continuation_id=continuation_id, tensors=live,
                )
            except Exception:
                raise
            program.capsule.revalidate_and_pin_lineage()
            shared.sessions.add(session_id)
            binding = _SessionBinding(
                session_id=session_id,
                graph_id=description["graph_id"],
                continuation_id=continuation_id,
                certificate_digest=program.capsule.certificate.identity_digest,
                text_digest=program.text_digest,
                inactive_d=inactive_d,
            )
            self._bindings[session_id] = binding
        graph = self.graph._graph(binding.graph_id, session_id)
        logical_d = {
            logical: version
            for name, logical in graph.live_logical_by_name.items()
            if name in program.capsule._d_names
            for version in [graph.live_logical_versions[logical]]
        }
        return {
            "status": "success",
            "graph_id": binding.graph_id,
            "continuation_id": binding.continuation_id,
            "certificate_identity_digest": binding.certificate_digest,
            "text_artifact_digest": binding.text_digest,
            "text_generation": shared.generation,
            "logical_data_versions": logical_d,
            "logical_by_name": dict(graph.live_logical_by_name),
            "views": description["views"],
            "text_storage_tokens": dict(shared.tokens),
            "worker_generation": self.worker_generation,
            "worker_process_epoch": self.worker_process_epoch,
            "accounting": self.physical_inventory(),
        }

    def execute(self, request: Mapping[str, Any]) -> dict[str, Any]:
        envelope = self._bind_envelope(request, adopt=False)
        request_digest = self._recompute_digest(envelope, request, adopt=False)
        session_id = envelope["session_id"]
        epoch = envelope["session_epoch"]
        request_id = envelope["request_id"]
        with self._lock:
            binding = self._bindings.get(session_id)
        if binding is None:
            raise TensorProcessError("session has not adopted a certificate", code="UNKNOWN_SESSION")
        program = self._program(binding.certificate_digest)
        if envelope["certificate_identity_digest"] != binding.certificate_digest:
            raise TensorProcessError("certificate identity mismatch", code="UNKNOWN_CERTIFICATE")
        if envelope["text_artifact_digest"] != binding.text_digest:
            raise TensorProcessError("text artifact digest mismatch", code="TEXT_DIGEST_MISMATCH")
        if envelope["graph_id"] != binding.graph_id:
            raise TensorProcessError("graph_id mismatch", code="UNKNOWN_IDENTITY")
        if envelope["continuation_id"] != binding.continuation_id:
            raise TensorProcessError("continuation_id mismatch", code="UNKNOWN_IDENTITY")
        graph = self.graph._graph(binding.graph_id, session_id)
        with graph.lock:
            replay = self.graph.authority_store.replay_transition_receipt(
                session_id=session_id, transition_id=request_id,
                transition_digest=request_digest,
            )
            if replay is not None:
                shared = self._text.get(binding.text_digest)
                logical = replay.get("logical_versions_after") or replay.get("logical_data_versions") or {}
                return self._execute_client_ack(
                    receipt=dict(replay, replayed=True),
                    envelope=envelope,
                    published=replay.get("loss"),
                    executor=replay.get("executor"),
                    logical_data_versions=logical,
                    text_tokens=None if shared is None else shared.tokens,
                )
            if self._injected_crash_cut == "before_staging":
                raise TensorProcessError("injected crash cut before staging", code="CRASH_CUT")
            self._require_live_epoch(session_id, epoch)
            shared = self._text[binding.text_digest]
            if envelope["expected_text_generation"] != shared.generation:
                raise TensorProcessError("stale Text generation", code="STALE_TEXT_GENERATION")
            logical_d = {
                logical: graph.live_logical_versions[logical]
                for name, logical in graph.live_logical_by_name.items()
                if name in program.capsule._d_names
            }
            if dict(envelope["expected_logical_data_versions"]) != logical_d:
                raise TensorProcessError("stale Data version", code="STALE_DATA_VERSION")
            host_inputs = self._coerce_inputs(request["inputs"])
            host_target = request["target"]
            active_d = {
                name: graph.live_tensors[name] for name in program.capsule._d_names
            }
            d_groups = {
                name: program.capsule._name_to_group[name]
                for name in program.capsule._d_names
            }
            d_group_set = set(program.capsule.certificate.d_groups)
            slot_key = self._slot_key(binding.inactive_d)
            captured_slot = binding.cuda_graphs.get(slot_key)
            replay_ready = captured_slot is not None
            if self._copy_stream is not None:
                with torch.cuda.stream(self._copy_stream):
                    _copy_storage_groups(
                        active_d, binding.inactive_d, d_groups, d_group_set,
                    )
                    if replay_ready:
                        inputs, target = self._fill_captured_io(
                            captured_slot, host_inputs, host_target,
                        )
                    else:
                        inputs = tuple(self._to_device(tensor) for tensor in host_inputs)
                        target = self._to_device(host_target)
                torch.cuda.current_stream(self.device).wait_stream(self._copy_stream)
            else:
                _copy_storage_groups(
                    active_d, binding.inactive_d, d_groups, d_group_set,
                )
                if replay_ready:
                    inputs, target = self._fill_captured_io(
                        captured_slot, host_inputs, host_target,
                    )
                else:
                    inputs = tuple(self._to_device(tensor) for tensor in host_inputs)
                    target = self._to_device(host_target)
            staged = {
                **{name: graph.live_tensors[name] for name in program.capsule._r_names},
                **binding.inactive_d,
            }
            staged_bytes = sum(_unique_token_map(binding.inactive_d).values())
            destination_tokens = {
                name: (str(tensor.device), _storage_token(tensor))
                for name, tensor in staged.items()
            }
            r_snapshot, r_guard_bytes = self._guard_snapshot(staged, program.capsule)
            cpu_rng = torch.get_rng_state().clone()
            cuda_rng = None
            if self.device.type == "cuda":
                cuda_rng = torch.cuda.get_rng_state(self.device).clone()
            allocated_before = self._workspace_bytes()
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(self.device)

            def _restore_inactive() -> None:
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, self.device)
                _copy_storage_groups(
                    active_d, binding.inactive_d, d_groups, d_group_set,
                )

            try:
                program.capsule.admit_on_staged(inputs, target)
                loss, executor = self._run_or_capture_compute(
                    program, binding, staged, inputs, target,
                    restore_inactive=_restore_inactive,
                )
                program.capsule.check_on_staged(staged, destination_tokens)
                if self._injected_crash_cut == "before_publication":
                    raise TensorProcessError(
                        "injected crash cut before publication", code="CRASH_CUT",
                    )
                if self.device.type == "cuda":
                    torch.cuda.current_stream(self.device).synchronize()
                if not _r_bytes_match(
                    staged, r_snapshot,
                    program.capsule._r_names, program.capsule._name_to_group,
                ):
                    _restore_r_bytes(
                        staged, r_snapshot,
                        program.capsule._r_names, program.capsule._name_to_group,
                    )
                    raise SelectiveCertificationError(
                        "raw execution changed uncertified R storage"
                    )
            except BaseException:
                _restore_inactive()
                _restore_r_bytes(
                    staged, r_snapshot,
                    program.capsule._r_names, program.capsule._name_to_group,
                )
                raise
            w_bytes = max(0, self._workspace_peak_bytes() - allocated_before)
            published = pytree.tree_map_only(
                torch.Tensor, lambda value: value.detach().to("cpu").contiguous(),
                loss.detach(),
            )
            output_bytes = int(published.untyped_storage().nbytes()) if torch.is_tensor(published) else 0
            if (
                binding.replay_entries + 1 > self.max_replay_entries
                or binding.replay_bytes + output_bytes > self.max_replay_output_bytes
            ):
                _restore_inactive()
                raise TensorProcessError("replay quota exceeded before publication", code="REPLAY_QUOTA")
            next_versions = dict(graph.live_logical_versions)
            for name in program.capsule._d_names:
                next_versions[graph.live_logical_by_name[name]] += 1
            next_commit = canonical_digest({
                "schema": "djinn.tensor-process-commit/v1",
                "prior": graph.live_commit_digest,
                "request_digest": request_digest,
                "logical_versions": next_versions,
            })
            authority_id = graph.state_ids["__authority__"]
            current_physical = self.graph._validate_native_authority(graph)
            authority_value = torch.tensor(
                list(bytes.fromhex(next_commit)), dtype=torch.uint8, device="cpu",
            )
            prior_live = graph.live_tensors
            prior_versions = graph.live_logical_versions
            prior_commit = graph.live_commit_digest
            prior_inactive = binding.inactive_d
            self._require_live_epoch(session_id, epoch)
            graph.live_tensors = staged
            graph.live_logical_versions = next_versions
            graph.live_commit_digest = next_commit
            binding.inactive_d = active_d
            try:
                receipt = self.graph.authority_store.compare_and_swap_many(
                    session_id=session_id,
                    updates={authority_id: (current_physical[authority_id], authority_value)},
                    transition_id=request_id,
                    transition_digest=request_digest,
                    preconditions=dict(current_physical),
                    publication_guard=lambda: self.sessions.publication_guard(session_id, epoch),
                    receipt_metadata={
                        "request_digest": request_digest,
                        "certificate_identity_digest": binding.certificate_digest,
                        "graph_id": binding.graph_id,
                        "continuation_id": binding.continuation_id,
                        "logical_versions_before": logical_d,
                        "logical_versions_after": {
                            logical: next_versions[logical] for logical in logical_d
                        },
                        "output_mode": envelope["output_mode"],
                        "loss": published if envelope["output_mode"] in {"materialize", "audit"} else None,
                        "executor": executor,
                        "views": {
                            name: {
                                "storage_id": graph.live_logical_by_name[name],
                                "dtype": str(staged[name].dtype),
                                "shape": list(staged[name].shape),
                                "stride": list(staged[name].stride()),
                                "storage_offset": int(staged[name].storage_offset()),
                                "nbytes": int(staged[name].untyped_storage().nbytes()),
                            }
                            for name in sorted(program.capsule._d_names)
                        },
                        "W_bytes": int(w_bytes),
                        "R_guard_snapshot_bytes": int(r_guard_bytes),
                        "staged_unique_bytes": int(staged_bytes),
                        "external_effects_covered": False,
                    },
                )
            except BaseException:
                graph.live_tensors = prior_live
                graph.live_logical_versions = prior_versions
                graph.live_commit_digest = prior_commit
                binding.inactive_d = prior_inactive
                _restore_inactive()
                raise
            binding.replay_entries += 1
            binding.replay_bytes += output_bytes
            if self._injected_crash_cut == "after_publication":
                raise TensorProcessError(
                    "injected crash cut after publication", code="CRASH_CUT",
                )
            return self._execute_client_ack(
                receipt=receipt,
                envelope=envelope,
                published=published if envelope["output_mode"] in {"materialize", "audit"} else None,
                executor=executor,
                logical_data_versions={
                    logical: next_versions[logical] for logical in logical_d
                },
                text_tokens=shared.tokens,
            )

    def _guard_snapshot(self, staged, capsule):
        """Admit the full defensive R image without weakening certification."""
        names = _r_representative_names(capsule._r_names, capsule._name_to_group)
        nbytes = sum(int(staged[name].untyped_storage().nbytes()) for name in names)
        if nbytes > self.max_guard_snapshot_bytes:
            raise TensorProcessError(
                "full R guard snapshot exceeds its configured byte limit",
                code="GUARD_SNAPSHOT_QUOTA",
            )
        from .gpu_reservation import device_allocation_preflight
        with device_allocation_preflight(
            self.device, nbytes, phase="tensor_process_guard_snapshot",
        ):
            snapshot = _snapshot_r_bytes(staged, capsule._r_names, capsule._name_to_group)
        return snapshot, nbytes

    def _workspace_bytes(self) -> int:
        if self.device.type == "cuda" and torch.cuda.is_available():
            return int(torch.cuda.memory_allocated(self.device))
        return 0

    def _workspace_peak_bytes(self) -> int:
        if self.device.type == "cuda" and torch.cuda.is_available():
            return int(torch.cuda.max_memory_allocated(self.device))
        return 0

    def physical_inventory(self) -> dict[str, Any]:
        text_tokens: dict[tuple[str, int], int] = {}
        data_tokens: dict[tuple[str, int], int] = {}
        seed_tokens: dict[tuple[str, int], int] = {}
        n_sessions = 0
        with self._lock:
            for shared in self._text.values():
                text_tokens.update(_unique_token_map(shared.tensors))
            for binding in self._bindings.values():
                n_sessions += 1
                graph = self.graph._graphs.get(binding.graph_id)
                if graph is None or graph.live_tensors is None:
                    continue
                program = self._programs[binding.certificate_digest]
                data_tokens.update(_unique_token_map({
                    name: graph.live_tensors[name] for name in program.capsule._d_names
                    if name in graph.live_tensors
                }))
                data_tokens.update(_unique_token_map(binding.inactive_d))
            for program in self._programs.values():
                seed_tokens.update(_unique_token_map(program.d_seed))
            r_bytes = sum(
                program.r_bytes for program in self._programs.values()
            )
            d_bytes = sum(
                program.d_bytes for program in self._programs.values()
            ) if self._programs else 0
        slack = 0
        unexplained = 0
        if self.device.type == "cuda" and torch.cuda.is_available():
            reserved = int(torch.cuda.memory_reserved(self.device))
            allocated = int(torch.cuda.memory_allocated(self.device))
            slack = max(0, reserved - allocated)
            authoritative = sum(text_tokens.values()) + sum(data_tokens.values())
            unexplained = max(0, allocated - authoritative - sum(seed_tokens.values()))
        return {
            "R_bytes": int(r_bytes),
            "guard_snapshot_limit_bytes": self.max_guard_snapshot_bytes,
            "D_bytes": int(d_bytes),
            "N_sessions": n_sessions,
            "unique_text_tokens": len(text_tokens),
            "unique_data_tokens": len(data_tokens),
            "physical_state_bytes": sum(text_tokens.values()) + sum(data_tokens.values()),
            "expected_steady_bytes": int(r_bytes + 2 * n_sessions * d_bytes),
            "construction_seed_bytes": sum(seed_tokens.values()),
            "allocator_slack_bytes": slack,
            "unexplained_device_bytes": unexplained,
            "text_cdata": sorted(token for _device, token in text_tokens),
        }
