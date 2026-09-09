"""Guard-certified fast path for bounded read-only native PyTorch regions.

The implementation deliberately keeps Dynamo's captured graph unchanged.  A
second ``make_fx`` lowering can select different kernels, so it is not used as
the executable.  Instead, one full Dynamo graph is bound by content/runtime
identity and certified with an isolated exact-dispatch audit that proves it did
not write module state.  Warm receipts name that static certificate explicitly;
they never claim a freshly observed runtime trace.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import torch

from djinn.server.guarded_semantic_capsule import (
    CapsuleEffectMismatch,
    CapsuleGuardMismatch,
    ExternalEffectsNotCertified,
    GuardedCapsuleError,
    NativeEffectRecorder,
    NativeOperationEffect,
    _canonical_digest,
    _clone_output_tree,
    _effect_signature,
    _layout_descriptor,
    _logical_digests,
    _logical_tensors,
    _module_structure,
    _storage_token,
    _tensor_leaves,
    _tree_content_digest,
    _tree_guard,
    _unique_bytes,
    runtime_identity,
)


class StaticGraphCertificationError(GuardedCapsuleError):
    pass


@dataclass(frozen=True)
class StaticGraphCertificate:
    graph_digest: str
    target_digest: str
    targets: tuple[str, ...]
    source_audit_effect_signature: str
    source_audit_operations: tuple[NativeOperationEffect, ...]
    runtime_digest: str
    input_guard_digest: str
    module_content_digest: str
    effect_contract: str = "dynamo-fullgraph+cold-read-only-audit/v1"


@dataclass(frozen=True)
class StaticGraphReceipt:
    request_id: str
    request_digest: str
    program_digest: str
    graph_digest: str
    target_digest: str
    runtime_digest: str
    evidence_class: str
    source_audit_effect_signature: str
    validation_ns: int
    execution_ns: int
    output_snapshot_ns: int
    staged_module_bytes: int
    replayed: bool = False


def _target_identity(target: Any) -> str:
    if isinstance(target, str):
        return f"method:{target}"
    schema = getattr(target, "_schema", None)
    if schema is not None:
        return f"schema:{schema}"
    material = {
        "module": getattr(target, "__module__", None),
        "qualname": getattr(target, "__qualname__", None),
        "name": getattr(target, "__name__", None),
        "type": f"{type(target).__module__}.{type(target).__qualname__}",
    }
    if not any(material[key] for key in ("module", "qualname", "name")):
        raise StaticGraphCertificationError(
            f"graph target lacks a stable callable identity: {type(target)!r}"
        )
    try:
        material["source"] = inspect.getsource(target)
    except (OSError, TypeError):
        material["source"] = None
    return "opaque:" + hashlib.sha256(json.dumps(
        material, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode()).hexdigest()


def _module_content_digest(module: torch.nn.Module) -> str:
    return _canonical_digest(_logical_digests(_logical_tensors(module, {})))


def _runtime_policy(device: torch.device) -> tuple[Any, ...]:
    """Runtime flags that can change after deployment inside one process."""
    autocast = bool(torch.is_autocast_enabled(device.type))
    return (
        bool(torch.are_deterministic_algorithms_enabled()),
        bool(torch.backends.cuda.matmul.allow_tf32),
        bool(torch.backends.cudnn.allow_tf32),
        bool(torch.backends.cudnn.benchmark),
        bool(torch.backends.cudnn.deterministic),
        autocast,
        str(torch.get_autocast_dtype(device.type)) if autocast else None,
    )


class GuardedCompiledReadOnlyCapsule:
    """One full Dynamo graph certified as read-only by an exact cold audit."""

    def __init__(
        self, *, module: torch.nn.Module, example_inputs: Sequence[Any],
        certified_no_external_effects: bool = False,
        carry_rng: bool = False,
        max_replay_entries: int = 1024,
        max_replay_output_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        if certified_no_external_effects is not True:
            raise ExternalEffectsNotCertified(
                "compiled deployment requires explicit external-effect certification"
            )
        # Deployment takes a private snapshot so a failed cold certification
        # cannot mutate an object still owned by its caller.
        module = copy.deepcopy(module)
        first = next(module.parameters(), None)
        if first is None:
            first = next(module.buffers(), None)
        if first is None:
            raise ValueError("compiled capsule requires parameter or buffer state")
        self.module = module
        self.device = first.device
        self.carry_rng = bool(carry_rng)
        for label, value in (
            ("max_replay_entries", max_replay_entries),
            ("max_replay_output_bytes", max_replay_output_bytes),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{label} must be a non-negative integer")
        self.max_replay_entries = int(max_replay_entries)
        self.max_replay_output_bytes = int(max_replay_output_bytes)
        self.runtime = runtime_identity(self.device)
        self.runtime_digest = _canonical_digest(asdict(self.runtime))
        self._runtime_policy = _runtime_policy(self.device)
        self.input_guard = _tree_guard(tuple(example_inputs))
        self.input_guard_digest = _canonical_digest(self.input_guard)
        self._lock = threading.RLock()
        self._receipts: dict[str, tuple[str, StaticGraphReceipt, Any]] = {}
        self._replay_output_bytes = 0
        self._graphs: list[torch.fx.GraphModule] = []

        def backend(gm, _example_inputs):
            self._graphs.append(gm)
            return gm.forward

        import torch._dynamo

        torch._dynamo.reset()
        before_content = _module_content_digest(module)
        before_layout = _layout_descriptor(module)
        cpu_rng = torch.get_rng_state().clone()
        cuda_rng = (
            torch.cuda.get_rng_state(self.device).clone()
            if self.device.type == "cuda" else None
        )
        try:
            self._compiled = torch.compile(
                module, backend=backend, fullgraph=True, dynamic=False,
            )
            # Dynamo intentionally bypasses compilation under a Python dispatch
            # mode. Trigger the exact full graph once on this still-private
            # deployment object, then audit the already-compiled executable.
            with torch.no_grad():
                self._compiled(*example_inputs)
            if len(self._graphs) != 1:
                raise StaticGraphCertificationError(
                    f"expected one full graph, captured {len(self._graphs)}"
                )
            logical = _logical_tensors(module, {})
            recorder = NativeEffectRecorder(
                logical, carry_rng=self.carry_rng,
                forbidden_writes=set(logical),
            )
            with torch.no_grad(), recorder:
                self._compiled(*example_inputs)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        except BaseException as exc:
            raise StaticGraphCertificationError(
                f"full-graph cold certification failed: {exc}"
            ) from exc
        finally:
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, self.device)

        after_content = _module_content_digest(module)
        if after_content != before_content or _layout_descriptor(module) != before_layout:
            raise StaticGraphCertificationError(
                "compilation or cold execution modified authoritative module state"
            )
        graph = self._graphs[0]
        targets = tuple(
            _target_identity(node.target) for node in graph.graph.nodes
            if node.op in {"call_function", "call_method", "call_module"}
        )
        if not targets:
            raise StaticGraphCertificationError("full graph has no executable targets")
        graph_digest = _canonical_digest({"code": graph.code, "targets": targets})
        target_digest = _canonical_digest(list(targets))
        module_content_digest = before_content
        self.certificate = StaticGraphCertificate(
            graph_digest=graph_digest, target_digest=target_digest,
            targets=targets,
            source_audit_effect_signature=_effect_signature(recorder.operations),
            source_audit_operations=tuple(recorder.operations),
            runtime_digest=self.runtime_digest,
            input_guard_digest=self.input_guard_digest,
            module_content_digest=module_content_digest,
        )
        self.program_digest = _canonical_digest({
            "module": _module_structure(module),
            "module_content": module_content_digest,
            "graph": graph_digest, "targets": target_digest,
            "runtime": self.runtime_digest, "guard": self.input_guard_digest,
            "effect_contract": self.certificate.effect_contract,
        })
        self._logical_module_tensors = _logical_tensors(module, {})
        self._module_versions = {
            name: int(tensor._version)
            for name, tensor in self._logical_module_tensors.items()
        }
        self._authoritative_tokens = {
            (str(tensor.device), _storage_token(tensor))
            for tensor in self._logical_module_tensors.values()
        }

    @property
    def graph_count(self) -> int:
        return len(self._graphs)

    def execute(
        self, *inputs: Any, request_id: str | None = None,
    ) -> tuple[Any, StaticGraphReceipt]:
        validation_started = time.perf_counter_ns()
        request_id = request_id or f"compiled-{uuid.uuid4().hex}"
        guard = _tree_guard(tuple(inputs))
        if guard != self.input_guard:
            raise CapsuleGuardMismatch("request misses the certified static input guard")
        input_digest = _tree_content_digest(tuple(inputs))
        request_digest = _canonical_digest({
            "request_id": request_id, "program": self.program_digest,
            "input_content": input_digest,
        })
        with self._lock:
            replay = self._receipts.get(request_id)
            if replay is not None:
                prior_digest, receipt, output = replay
                if prior_digest != request_digest:
                    raise GuardedCapsuleError(
                        "compiled request identity reused with different content"
                    )
                return (
                    _clone_output_tree(output),
                    StaticGraphReceipt(**{**asdict(receipt), "replayed": True}),
                )
            # Torch/CUDA/cuDNN build and device identity cannot change within
            # this resident process; compare only the flags that can change at
            # request boundaries. The complete registration identity remains
            # bound in ``runtime_digest``.
            if _runtime_policy(self.device) != self._runtime_policy:
                raise CapsuleGuardMismatch("runtime identity misses static certificate")
            current_versions = {
                name: int(tensor._version)
                for name, tensor in self._logical_module_tensors.items()
            }
            if current_versions != self._module_versions:
                raise CapsuleGuardMismatch("module changed after static certification")
            validation_ns = time.perf_counter_ns() - validation_started
            cpu_rng = torch.get_rng_state().clone()
            cuda_rng = (
                torch.cuda.get_rng_state(self.device).clone()
                if self.device.type == "cuda" else None
            )
            started = time.perf_counter_ns()
            try:
                with torch.no_grad():
                    output = self._compiled(*inputs)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                execution_ns = time.perf_counter_ns() - started
                if len(self._graphs) != 1:
                    raise StaticGraphCertificationError(
                        "Dynamo compiled another graph after certification"
                    )
                after_versions = {
                    name: int(tensor._version)
                    for name, tensor in self._logical_module_tensors.items()
                }
                if after_versions != self._module_versions:
                    raise CapsuleEffectMismatch(
                        "static read-only graph modified module state"
                    )
                snapshot_started = time.perf_counter_ns()
                output_aliases_authority = any(
                    (str(tensor.device), _storage_token(tensor))
                    in self._authoritative_tokens
                    for tensor in _tensor_leaves(output)
                )
                if output_aliases_authority:
                    published = _clone_output_tree(output)
                    replay_output = _clone_output_tree(published)
                else:
                    # The graph output is already private ephemeral storage.
                    # Return it directly and retain one independent replay
                    # snapshot; this preserves isolation without two copies.
                    published = output
                    replay_output = _clone_output_tree(output)
                replay_output_bytes = _unique_bytes(_tensor_leaves(replay_output))
                if (
                    len(self._receipts) + 1 > self.max_replay_entries
                    or self._replay_output_bytes + replay_output_bytes
                    > self.max_replay_output_bytes
                ):
                    raise GuardedCapsuleError(
                        "replay cache capacity would be exceeded before publication"
                    )
                output_snapshot_ns = time.perf_counter_ns() - snapshot_started
            except BaseException:
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, self.device)
                raise
            receipt = StaticGraphReceipt(
                request_id=request_id, request_digest=request_digest,
                program_digest=self.program_digest,
                graph_digest=self.certificate.graph_digest,
                target_digest=self.certificate.target_digest,
                runtime_digest=self.runtime_digest,
                evidence_class="STATIC_GRAPH",
                source_audit_effect_signature=(
                    self.certificate.source_audit_effect_signature
                ),
                validation_ns=validation_ns, execution_ns=execution_ns,
                output_snapshot_ns=output_snapshot_ns, staged_module_bytes=0,
            )
            self._receipts[request_id] = (request_digest, receipt, replay_output)
            self._replay_output_bytes += replay_output_bytes
            return published, receipt


__all__ = [
    "GuardedCompiledReadOnlyCapsule", "StaticGraphCertificate",
    "StaticGraphCertificationError", "StaticGraphReceipt",
]
