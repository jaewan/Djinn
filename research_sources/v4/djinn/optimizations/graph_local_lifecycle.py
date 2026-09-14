"""Fail-closed research executor for a bounded exported-ATen subset.

This module is deliberately not wired into the Djinn server.  It exists to test
whether exact graph-local liveness can safely control PyTorch allocator ownership
for a prospectively frozen ASPLOS experiment.  A rejected program is run through
its original eager module before any managed graph node executes.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from torch.fx import GraphModule, Node
from torch.fx.node import map_arg
from torch.utils import _pytree as pytree


PROTOCOL_VERSION = "asplos-a40-bounded-auto-lifecycle-v1"

# Pure, single-tensor-return ATen overloads required by the frozen controlled
# graph and DistilGPT-2 MLP.  Alias-producing view operations are intentionally
# absent: v1 accounts for them and fails closed instead of managing them.
ALLOWED_ATEN_OVERLOADS = frozenset(
    {
        "aten.add.Tensor",
        "aten.addmm.default",
        "aten.cos.default",
        "aten.gelu.default",
        "aten.linear.default",
        "aten.mul.Tensor",
        "aten.sin.default",
        "aten.sum.dim_IntList",
    }
)


class LifecycleSafetyError(RuntimeError):
    """A supposedly proved invariant failed after managed execution began."""


@dataclass(frozen=True)
class InputBinding:
    shape: Tuple[int, ...]
    stride: Tuple[int, ...]
    dtype: str
    device: str
    requires_grad: bool


@dataclass(frozen=True)
class RootBinding:
    target: str
    shape: Tuple[int, ...]
    stride: Tuple[int, ...]
    dtype: str
    device: str
    requires_grad: bool
    storage_impl: int
    version: int


@dataclass(frozen=True)
class StaticNodeProof:
    name: str
    overload: str
    producer_users: Tuple[str, ...]
    last_consumer: str


@dataclass(frozen=True)
class LifecyclePlan:
    protocol_version: str
    program_digest: str
    torch_version: str
    input_bindings: Tuple[InputBinding, ...]
    input_tree_spec: str
    output_tree_spec: str
    root_bindings: Tuple[RootBinding, ...]
    output_roots: Tuple[str, ...]
    node_proofs: Tuple[StaticNodeProof, ...]
    graph_text: str


@dataclass
class StorageDecision:
    storage_id: str
    allocation_epoch: int
    implementation_token: int
    data_ptr: int
    device: str
    unique_bytes: int
    producer: str
    consumers: Tuple[str, ...]
    last_consumer: str
    storage_offset: int
    shape: Tuple[int, ...]
    stride: Tuple[int, ...]
    dtype: str
    layout: str
    escape_root: bool
    evidence_category: str = "proven_graph_local"
    predicted_reclaimable: bool = False
    reference_released: bool = False
    allocator_reclaimed_bytes: int = 0
    event_recorded: bool = False
    stream_id: Optional[int] = None
    reused_by: Optional[str] = None
    reused_bytes: int = 0


@dataclass
class LifecycleReceipt:
    protocol_version: str
    program_digest: Optional[str]
    managed: bool
    fallback_reason: Optional[str]
    fallback_counts: Dict[str, int]
    evidence_unique_bytes: Dict[str, int]
    bytes_proven_graph_local: int
    bytes_unknown: int
    bytes_predicted_reclaimable: int
    bytes_reference_released: int
    bytes_allocator_reclaimed: int
    bytes_allocator_reused: int
    decisions: List[StorageDecision] = field(default_factory=list)
    peak_allocated_bytes: int = 0
    peak_reserved_bytes: int = 0
    cleanup_allocated_bytes: int = 0
    cleanup_reserved_bytes: int = 0
    output_equal: Optional[bool] = None
    state_equal: Optional[bool] = None
    elapsed_ms: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def normalized_json(self) -> str:
        normalized = self.as_dict()
        normalized["elapsed_ms"] = 0.0
        for key in (
            "peak_allocated_bytes",
            "peak_reserved_bytes",
            "cleanup_allocated_bytes",
            "cleanup_reserved_bytes",
        ):
            normalized[key] = 0
        for decision in normalized["decisions"]:
            decision["implementation_token"] = 0
            decision["data_ptr"] = 0
            decision["stream_id"] = 0 if decision["stream_id"] is not None else None
        return json.dumps(normalized, sort_keys=True, separators=(",", ":"))


@dataclass
class LifecycleExecution:
    output: Any
    receipt: LifecycleReceipt


@dataclass
class _LiveStorage:
    decision: StorageDecision
    node_names: set


def _tensor_binding(tensor: torch.Tensor) -> InputBinding:
    return InputBinding(
        shape=tuple(tensor.shape),
        stride=tuple(tensor.stride()),
        dtype=str(tensor.dtype),
        device=str(tensor.device),
        requires_grad=bool(tensor.requires_grad),
    )


def _root_binding(target: str, tensor: torch.Tensor) -> RootBinding:
    return RootBinding(
        target=target,
        shape=tuple(tensor.shape),
        stride=tuple(tensor.stride()),
        dtype=str(tensor.dtype),
        device=str(tensor.device),
        requires_grad=bool(tensor.requires_grad),
        storage_impl=int(tensor.untyped_storage()._cdata),
        version=int(tensor._version),
    )


def _tensor_leaves(value: Any) -> List[torch.Tensor]:
    leaves, _ = pytree.tree_flatten(value)
    return [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]


def _node_names(value: Any) -> Tuple[str, ...]:
    names: List[str] = []

    def collect(item: Any) -> Any:
        if isinstance(item, Node):
            names.append(item.name)
        return item

    map_arg(value, collect)
    return tuple(names)


def _qualified_overload(target: Any) -> Optional[str]:
    if not isinstance(target, torch._ops.OpOverload):
        return None
    return str(target)


def _get_attr(module: GraphModule, target: str) -> Any:
    value: Any = module
    for atom in target.split("."):
        value = getattr(value, atom)
    return value


def _flatten_bound_inputs(
    exported_program: Any,
    args: Sequence[Any],
    kwargs: Mapping[str, Any],
) -> List[Any]:
    """Flatten in the exact order captured by torch.export, never caller order."""

    return list(
        exported_program.call_spec.in_spec.flatten_up_to((tuple(args), dict(kwargs)))
    )


def _signature_has_mutation(exported_program: Any) -> bool:
    for spec in exported_program.graph_signature.output_specs:
        kind = str(spec.kind)
        if "MUTATION" in kind:
            return True
    return False


def _program_digest(
    graph_module: GraphModule,
    input_bindings: Sequence[InputBinding],
    root_bindings: Sequence[RootBinding],
    output_roots: Sequence[str],
    node_proofs: Sequence[StaticNodeProof],
    input_tree_spec: str,
    output_tree_spec: str,
) -> str:
    payload = {
        "protocol": PROTOCOL_VERSION,
        "torch": torch.__version__,
        "graph": str(graph_module.graph),
        "code": graph_module.code,
        "inputs": [dataclasses.asdict(item) for item in input_bindings],
        "input_tree_spec": input_tree_spec,
        "output_tree_spec": output_tree_spec,
        "roots": [
            {
                "target": item.target,
                "shape": item.shape,
                "stride": item.stride,
                "dtype": item.dtype,
                "device": item.device,
                "requires_grad": item.requires_grad,
            }
            for item in root_bindings
        ],
        "outputs": list(output_roots),
        "nodes": [dataclasses.asdict(item) for item in node_proofs],
        "allowlist": sorted(ALLOWED_ATEN_OVERLOADS),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _reject(reason: str) -> Tuple[None, str]:
    return None, reason


def build_lifecycle_plan(
    exported_program: Any,
    example_args: Sequence[Any],
    example_kwargs: Optional[Mapping[str, Any]] = None,
    *,
    graph_module: Optional[GraphModule] = None,
) -> Tuple[Optional[LifecyclePlan], Optional[str]]:
    """Prove the static contract, returning a stable reason on rejection."""

    example_kwargs = dict(example_kwargs or {})
    if _signature_has_mutation(exported_program):
        return _reject("mutation_signature")
    if exported_program.range_constraints:
        return _reject("dynamic_shape_constraint")

    graph_module = graph_module if graph_module is not None else exported_program.module()
    try:
        flat_inputs = _flatten_bound_inputs(exported_program, example_args, example_kwargs)
    except (KeyError, RuntimeError, TypeError, ValueError):
        return _reject("input_tree_mismatch")
    tensor_inputs = [item for item in flat_inputs if isinstance(item, torch.Tensor)]
    if len(tensor_inputs) != len(flat_inputs):
        return _reject("non_tensor_input")
    if any(item.layout != torch.strided for item in tensor_inputs):
        return _reject("unsupported_input_layout")
    if any(item.requires_grad for item in tensor_inputs):
        return _reject("autograd_input")

    placeholders = [node for node in graph_module.graph.nodes if node.op == "placeholder"]
    if len(placeholders) != len(tensor_inputs):
        return _reject("input_signature_mismatch")

    output_nodes = [node for node in graph_module.graph.nodes if node.op == "output"]
    if len(output_nodes) != 1:
        return _reject("output_node_count")
    output_roots = _node_names(output_nodes[0].args)

    root_bindings: List[RootBinding] = []
    node_proofs: List[StaticNodeProof] = []
    all_nodes = list(graph_module.graph.nodes)
    execution_nodes = [node for node in all_nodes if node.op != "output"]
    order = {node.name: index for index, node in enumerate(all_nodes)}
    for node in execution_nodes:
        if node.op == "placeholder":
            continue
        if node.op == "get_attr":
            value = _get_attr(graph_module, str(node.target))
            if not isinstance(value, torch.Tensor):
                return _reject("non_tensor_root")
            if value.layout != torch.strided:
                return _reject("unsupported_root")
            root_bindings.append(_root_binding(str(node.target), value))
            continue
        if node.op != "call_function":
            return _reject("opaque_node_kind")
        overload = _qualified_overload(node.target)
        if overload is None:
            return _reject("custom_or_python_operation")
        if overload not in ALLOWED_ATEN_OVERLOADS:
            return _reject("operation_not_allowlisted:" + overload)
        schema = node.target._schema
        if schema.is_mutable:
            return _reject("mutable_operation:" + overload)
        alias_infos = [argument.alias_info for argument in schema.arguments]
        alias_infos.extend(result.alias_info for result in schema.returns)
        if any(alias_info is not None for alias_info in alias_infos):
            return _reject("alias_schema:" + overload)
        if len(schema.returns) != 1 or "Tensor" not in str(schema.returns[0].type):
            return _reject("non_single_tensor_return:" + overload)
        users = tuple(sorted((user.name for user in node.users), key=order.get))
        if not users:
            return _reject("unconsumed_node:" + node.name)
        node_proofs.append(
            StaticNodeProof(
                name=node.name,
                overload=overload,
                producer_users=users,
                last_consumer=max(users, key=order.get),
            )
        )

    input_bindings = tuple(_tensor_binding(item) for item in tensor_inputs)
    digest = _program_digest(
        graph_module,
        input_bindings,
        root_bindings,
        output_roots,
        node_proofs,
        repr(exported_program.call_spec.in_spec),
        repr(exported_program.call_spec.out_spec),
    )
    return (
        LifecyclePlan(
            protocol_version=PROTOCOL_VERSION,
            program_digest=digest,
            torch_version=torch.__version__,
            input_bindings=input_bindings,
            input_tree_spec=repr(exported_program.call_spec.in_spec),
            output_tree_spec=repr(exported_program.call_spec.out_spec),
            root_bindings=tuple(root_bindings),
            output_roots=tuple(output_roots),
            node_proofs=tuple(node_proofs),
            graph_text=str(graph_module.graph),
        ),
        None,
    )


def _static_candidate_unique_bytes(graph_module: GraphModule) -> int:
    """Observation-only size of rejected graph intermediates.

    Export metadata contains FakeTensors, so this value is a coverage denominator,
    never evidence of an allocation or reclamation.  Storage implementation tokens
    deduplicate views even in this conservative rejected-program accounting.
    """

    by_storage: Dict[Tuple[str, int], int] = {}
    for node in graph_module.graph.nodes:
        if node.op != "call_function":
            continue
        for tensor in _tensor_leaves(node.meta.get("val")):
            try:
                storage = tensor.untyped_storage()
                key = (str(tensor.device), int(storage._cdata))
                by_storage[key] = max(by_storage.get(key, 0), int(storage.nbytes()))
            except (AttributeError, RuntimeError, TypeError):
                continue
    return sum(by_storage.values())


class BoundedLifecycleExecutor:
    """Fail-closed public boundary for the bounded lifecycle study.

    Managed construction is deliberately unavailable.  Keeping the prototype
    interpreter below makes its allocation behavior inspectable, but neither a
    caller nor :meth:`prepare` may install a plan and activate reclamation.
    """

    def __init__(
        self,
        original_module: torch.nn.Module,
        exported_program: Any,
        graph_module: GraphModule,
        plan: Optional[LifecyclePlan],
        rejection_reason: Optional[str],
        keyword_order: Sequence[str],
    ) -> None:
        raise LifecycleSafetyError(
            "managed lifecycle construction is disabled: python effects are unprovable"
        )

    @classmethod
    def prepare(
        cls,
        module: torch.nn.Module,
        example_args: Sequence[Any],
        example_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> "BoundedLifecycleExecutor":
        # HARD FIREWALL (2026-08-13): strict torch.export captures tensor
        # operations, but it does not prove absence of Python effects.  A
        # forward can append an input/intermediate to a list or mutate a global
        # while exporting to the same pure-looking ATen graph.  Even attempting
        # export can perform that prohibited side effect.  The frozen protocol
        # requires rejection before it occurs, and proving arbitrary Python
        # purity would need broader machinery than this bounded study authorizes.
        # Keep the static planner and executor implementation as Inspector code,
        # but disable the public managed path until an audited functional program
        # boundary exists.
        return _UnexportedFallback(module, "python_effects_unprovable")

    def _current_plan(self, args: Sequence[Any], kwargs: Mapping[str, Any]):
        return build_lifecycle_plan(
            self.exported_program,
            args,
            kwargs,
            graph_module=self.graph_module,
        )

    def _current_original_program_plan(
        self, args: Sequence[Any], kwargs: Mapping[str, Any]
    ) -> Tuple[Optional[LifecyclePlan], Optional[str]]:
        try:
            canonical_kwargs = {name: kwargs[name] for name in self.keyword_order}
            exported = torch.export.export(
                self.original_module,
                tuple(args),
                kwargs=canonical_kwargs,
                strict=True,
            )
        except Exception:
            return _reject("original_program_reexport_failed")
        return build_lifecycle_plan(
            exported,
            args,
            kwargs,
            graph_module=exported.module(),
        )

    def _fallback(self, reason: str, args: Sequence[Any], kwargs: Mapping[str, Any]):
        start = time.perf_counter()
        with torch.no_grad():
            output = self.original_module(*args, **kwargs)
        receipt = LifecycleReceipt(
            protocol_version=PROTOCOL_VERSION,
            program_digest=self.plan.program_digest if self.plan else None,
            managed=False,
            fallback_reason=reason,
            fallback_counts={reason: 1},
            evidence_unique_bytes={"unknown": self.unknown_candidate_bytes},
            bytes_proven_graph_local=0,
            bytes_unknown=self.unknown_candidate_bytes,
            bytes_predicted_reclaimable=0,
            bytes_reference_released=0,
            bytes_allocator_reclaimed=0,
            bytes_allocator_reused=0,
            elapsed_ms=(time.perf_counter() - start) * 1000.0,
        )
        return LifecycleExecution(output=output, receipt=receipt)

    def run(self, *args: Any, **kwargs: Any) -> LifecycleExecution:
        if self.plan is None:
            return self._fallback(self.rejection_reason or "unknown_plan", args, kwargs)
        current, reason = self._current_plan(args, kwargs)
        if current is None or current.program_digest != self.plan.program_digest:
            return self._fallback(reason or "program_version_changed", args, kwargs)
        if current.root_bindings != self.plan.root_bindings:
            return self._fallback("root_binding_changed", args, kwargs)
        original_program, original_reason = self._current_original_program_plan(args, kwargs)
        if (
            original_program is None
            or original_program.program_digest != self.plan.program_digest
        ):
            return self._fallback(
                original_reason or "original_program_changed", args, kwargs
            )
        try:
            original_roots = tuple(
                _root_binding(binding.target, _get_attr(self.original_module, binding.target))
                for binding in self.plan.root_bindings
            )
        except (AttributeError, TypeError):
            return self._fallback("original_root_unresolvable", args, kwargs)
        if original_roots != self.plan.root_bindings:
            return self._fallback("original_root_binding_changed", args, kwargs)
        tensor_inputs = _tensor_leaves((args, kwargs))
        if not tensor_inputs or any(tensor.device.type != "cuda" for tensor in tensor_inputs):
            return self._fallback("non_cuda_invocation", args, kwargs)
        devices = {tensor.device for tensor in tensor_inputs}
        if len(devices) != 1:
            return self._fallback("cross_device_invocation", args, kwargs)
        if any(tensor.requires_grad for tensor in tensor_inputs):
            return self._fallback("autograd_input", args, kwargs)
        device = tensor_inputs[0].device
        current_stream = torch.cuda.current_stream(device)
        default_stream = torch.cuda.default_stream(device)
        if current_stream.cuda_stream != default_stream.cuda_stream:
            return self._fallback("non_default_stream", args, kwargs)
        # Establish a sound root boundary.  PyTorch does not expose which CUDA
        # stream last produced an arbitrary caller-owned tensor, so v1 pays this
        # synchronization cost instead of guessing about incoming work.
        torch.cuda.synchronize(device)
        return self._run_managed(tuple(args), dict(kwargs), device)

    def _run_managed(
        self, args: Tuple[Any, ...], kwargs: Dict[str, Any], device: torch.device
    ) -> LifecycleExecution:
        assert self.plan is not None
        graph = self.graph_module.graph
        try:
            flat_inputs = _flatten_bound_inputs(self.exported_program, args, kwargs)
        except (KeyError, RuntimeError, TypeError, ValueError) as exc:
            raise LifecycleSafetyError("validated input tree changed before execution") from exc
        env: Dict[Node, Any] = {}
        remaining = Counter()
        for node in graph.nodes:
            for dependency in node.all_input_nodes:
                remaining[dependency] += 1
        output_roots = set(self.plan.output_roots)
        proofs = {proof.name: proof for proof in self.plan.node_proofs}
        decisions: List[StorageDecision] = []
        live_by_impl: Dict[Tuple[str, int], _LiveStorage] = {}
        released_by_ptr: Dict[int, StorageDecision] = {}
        ptr_epochs: Counter = Counter()
        input_index = 0
        allocation_baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        stream = torch.cuda.current_stream(device)
        start = time.perf_counter()

        def resolve(value: Any) -> Any:
            return map_arg(value, lambda node: env[node])

        with torch.no_grad():
            for node in graph.nodes:
                if node.op == "placeholder":
                    env[node] = flat_inputs[input_index]
                    input_index += 1
                    continue
                if node.op == "get_attr":
                    env[node] = _get_attr(self.graph_module, str(node.target))
                    continue
                if node.op == "output":
                    flat_output = resolve(node.args[0])
                    output = pytree.tree_unflatten(list(flat_output), self.exported_program.call_spec.out_spec)
                    break
                if node.op != "call_function":
                    raise LifecycleSafetyError("proved graph changed node kind")

                call_args = resolve(node.args)
                call_kwargs = resolve(node.kwargs)
                result = node.target(*call_args, **call_kwargs)
                env[node] = result
                del call_args, call_kwargs, result

                tensors = _tensor_leaves(env[node])
                if len(tensors) != 1:
                    raise LifecycleSafetyError("proved single-tensor node returned another structure")
                tensor = tensors[0]
                if tensor.layout != torch.strided or tensor.device != device:
                    raise LifecycleSafetyError("proved node returned unsupported storage")
                storage = tensor.untyped_storage()
                impl_key = (str(tensor.device), int(storage._cdata))
                if impl_key in live_by_impl:
                    raise LifecycleSafetyError("non-alias schema unexpectedly returned live alias")
                data_ptr = int(storage.data_ptr())
                epoch = int(ptr_epochs[data_ptr])
                ptr_epochs[data_ptr] += 1
                proof = proofs[node.name]
                decision = StorageDecision(
                    storage_id="storage-%08d" % (len(decisions) + 1),
                    allocation_epoch=epoch,
                    implementation_token=impl_key[1],
                    data_ptr=data_ptr,
                    device=impl_key[0],
                    unique_bytes=int(storage.nbytes()),
                    producer=node.name,
                    consumers=proof.producer_users,
                    last_consumer=proof.last_consumer,
                    storage_offset=int(tensor.storage_offset()),
                    shape=tuple(tensor.shape),
                    stride=tuple(tensor.stride()),
                    dtype=str(tensor.dtype),
                    layout=str(tensor.layout),
                    escape_root=node.name in output_roots,
                    evidence_category=(
                        "graph_output" if node.name in output_roots else "proven_graph_local"
                    ),
                    stream_id=int(stream.cuda_stream),
                )
                decisions.append(decision)
                live_by_impl[impl_key] = _LiveStorage(decision=decision, node_names={node.name})
                reused = released_by_ptr.get(data_ptr)
                if reused is not None:
                    reused.reused_by = node.name
                    reused.reused_bytes = min(reused.unique_bytes, decision.unique_bytes)

                dependencies = list(node.all_input_nodes)
                for dependency in dependencies:
                    remaining[dependency] -= 1
                del dependencies, tensors, tensor, storage

                # All Python call arguments have been dropped.  Now reference
                # release is the only action that can change allocator ownership.
                for candidate in list(env):
                    if candidate.op not in ("call_function",) or remaining[candidate] != 0:
                        continue
                    candidate_value = env[candidate]
                    candidate_tensors = _tensor_leaves(candidate_value)
                    if len(candidate_tensors) != 1:
                        raise LifecycleSafetyError("candidate tensor structure changed")
                    candidate_tensor = candidate_tensors[0]
                    candidate_key = (
                        str(candidate_tensor.device),
                        int(candidate_tensor.untyped_storage()._cdata),
                    )
                    live = live_by_impl[candidate_key]
                    if live.decision.escape_root:
                        continue
                    if live.decision.last_consumer != node.name:
                        raise LifecycleSafetyError("last-consumer proof disagreed at runtime")
                    event = torch.cuda.Event(enable_timing=False, blocking=False)
                    candidate_tensor.record_stream(stream)
                    event.record(stream)
                    live.decision.event_recorded = True
                    live.decision.predicted_reclaimable = True
                    before = torch.cuda.memory_allocated(device)
                    del candidate_tensors, candidate_tensor, candidate_value
                    del env[candidate]
                    after = torch.cuda.memory_allocated(device)
                    live.decision.reference_released = True
                    live.decision.allocator_reclaimed_bytes = max(0, before - after)
                    released_by_ptr[live.decision.data_ptr] = live.decision
                    del live_by_impl[candidate_key]

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        evidence = Counter()
        input_storages: Dict[Tuple[str, int], int] = {}
        for tensor in _tensor_leaves((args, kwargs)):
            storage = tensor.untyped_storage()
            input_storages[(str(tensor.device), int(storage._cdata))] = int(storage.nbytes())
        root_storages: Dict[Tuple[str, int], int] = {}
        for binding in self.plan.root_bindings:
            value = _get_attr(self.graph_module, binding.target)
            storage = value.untyped_storage()
            root_storages[(str(value.device), int(storage._cdata))] = int(storage.nbytes())
        evidence["input_root"] = sum(input_storages.values())
        evidence["program_root"] = sum(root_storages.values())
        for decision in decisions:
            evidence[decision.evidence_category] += decision.unique_bytes
        receipt = LifecycleReceipt(
            protocol_version=PROTOCOL_VERSION,
            program_digest=self.plan.program_digest,
            managed=True,
            fallback_reason=None,
            fallback_counts={},
            evidence_unique_bytes=dict(sorted(evidence.items())),
            bytes_proven_graph_local=sum(
                decision.unique_bytes for decision in decisions if not decision.escape_root
            ),
            bytes_unknown=0,
            bytes_predicted_reclaimable=sum(
                decision.unique_bytes for decision in decisions if decision.predicted_reclaimable
            ),
            bytes_reference_released=sum(
                decision.unique_bytes for decision in decisions if decision.reference_released
            ),
            bytes_allocator_reclaimed=sum(
                decision.allocator_reclaimed_bytes for decision in decisions
            ),
            bytes_allocator_reused=sum(decision.reused_bytes for decision in decisions),
            decisions=decisions,
            peak_allocated_bytes=max(0, torch.cuda.max_memory_allocated(device) - allocation_baseline),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
            cleanup_allocated_bytes=torch.cuda.memory_allocated(device),
            cleanup_reserved_bytes=torch.cuda.memory_reserved(device),
            elapsed_ms=elapsed_ms,
        )
        return LifecycleExecution(output=output, receipt=receipt)


class _UnexportedFallback(BoundedLifecycleExecutor):
    def __init__(self, module: torch.nn.Module, reason: str) -> None:
        self.original_module = module
        self.exported_program = None
        self.graph_module = None
        self.plan = None
        self.rejection_reason = reason
        self.keyword_order = ()
        self.unknown_candidate_bytes = 0

    def _current_plan(self, args: Sequence[Any], kwargs: Mapping[str, Any]):
        return None, self.rejection_reason
