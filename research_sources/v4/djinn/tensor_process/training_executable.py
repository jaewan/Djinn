"""State-free deterministic training executable feasibility boundary.

This module deliberately stops before TensorHeap or ProcessAuthority
integration.  It extracts one functional joint forward/backward graph and one
registered functional-SGD graph, then destroys the stateful compiler/oracle.
The returned executable owns code and immutable metadata only; seed tensors are
returned separately to the caller.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import inspect
import json
import types
import weakref
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch._functorch.aot_autograd import aot_export_module

from djinn.server.compiler_selective_capsule import (
    CompilerSelectiveCapsule,
    FunctionalCrossEntropy,
    FunctionalSGD,
    SelectiveCertificate,
    SelectiveCertificationError,
    _canonical_digest,
    _graph_material,
)


class TrainingCompilerBoundaryError(RuntimeError):
    """The pinned functional compiler boundary cannot represent the program."""


@dataclass(frozen=True)
class TrainingTensorSpec:
    dtype: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]

    @classmethod
    def from_tensor(cls, tensor: torch.Tensor) -> "TrainingTensorSpec":
        return cls(
            dtype=str(tensor.dtype),
            shape=tuple(int(value) for value in tensor.shape),
            stride=tuple(int(value) for value in tensor.stride()),
        )

    def validate(self, tensor: torch.Tensor, *, name: str) -> None:
        if type(tensor) is not torch.Tensor:
            raise TrainingCompilerBoundaryError(f"{name} must be a plain Tensor")
        live = TrainingTensorSpec.from_tensor(tensor)
        if live != self:
            raise TrainingCompilerBoundaryError(
                f"{name} guard changed: expected {self}, got {live}"
            )


@dataclass(frozen=True)
class TrainingStepContract:
    identity_digest: str
    joint_graph_digest: str
    optimizer_graph_digest: str
    canonical_joint_graph_digest: str
    canonical_optimizer_graph_digest: str
    aot_adapter_digest: str
    selective_oracle_digest: str
    state_schema_digest: str
    loss_identity_digest: str
    optimizer_identity_digest: str
    capsule_guard_digest: str
    capsule_topology_digest: str
    capture_runtime_digest: str
    parameter_names: tuple[str, ...]
    buffer_names: tuple[str, ...]
    trainable_names: tuple[str, ...]
    mutation_names: tuple[str, ...]
    read_only_names: tuple[str, ...]
    data_names: tuple[str, ...]
    user_input_arity: int
    input_specs: tuple[TrainingTensorSpec, ...]
    target_spec: TrainingTensorSpec
    execution_form: str
    mode: str
    rng_policy: str
    external_effect_policy: str
    loss_kind: str
    loss_reduction: str
    optimizer_kind: str
    optimizer_learning_rate: float

    def descriptor(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingCompilation:
    """Compiler result whose tensors are explicitly caller-owned."""

    executable: "TrainingStepExecutable"
    read_only_state: dict[str, torch.Tensor]
    mutable_state: dict[str, torch.Tensor]
    _authoritative_images_detached: bool = False

    def complete_state(self) -> dict[str, torch.Tensor]:
        if self._authoritative_images_detached:
            raise TrainingCompilerBoundaryError(
                "training compilation released its authoritative images"
            )
        return {**self.read_only_state, **self.mutable_state}

    def detach_authoritative_images(
        self,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Linearly transfer compiler-owned Text/Data seed references.

        This does not claim to revoke aliases held by the caller's original
        module.  It guarantees only that the compiler result cannot remain a
        second runtime owner after placement/root adoption.
        """

        if self._authoritative_images_detached:
            raise TrainingCompilerBoundaryError(
                "training compilation already released its authoritative images"
            )
        read_only, mutable = self.read_only_state, self.mutable_state
        if (
            set(read_only) != set(self.executable.contract.read_only_names)
            or set(mutable) != set(self.executable.contract.data_names)
        ):
            raise TrainingCompilerBoundaryError(
                "training compilation seed images changed before transfer"
            )
        self.read_only_state = {}
        self.mutable_state = {}
        self._authoritative_images_detached = True
        return read_only, mutable


@dataclass(frozen=True)
class TrainingStepResult:
    loss: torch.Tensor
    mutable_successor: dict[str, torch.Tensor]


class _LossWrapper(torch.nn.Module):
    def __init__(self, module: torch.nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, *values: torch.Tensor) -> tuple[torch.Tensor]:
        if len(values) < 2:
            raise RuntimeError("training wrapper requires inputs and one target")
        *inputs, target = values
        output = self.module(*inputs)
        return (torch.nn.functional.cross_entropy(output, target, reduction="mean"),)


def _strip_wrapper(name: str) -> str:
    prefix = "module."
    if not name.startswith(prefix):
        raise TrainingCompilerBoundaryError(
            f"AOT state name is outside the loss wrapper: {name!r}"
        )
    return name[len(prefix):]


def _adapter_digest() -> str:
    payload = {
        "aot_export_module": inspect.getsource(aot_export_module),
        "torch": torch.__version__,
        "derivation": "aot_export_module(trace_joint=True, output_loss_index=0)",
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _signature_material(signature: Any) -> dict[str, Any]:
    backward = signature.backward_signature
    return {
        "parameters": list(signature.parameters),
        "buffers": list(signature.buffers),
        "user_inputs": list(signature.user_inputs),
        "user_outputs": list(signature.user_outputs),
        "inputs_to_parameters": dict(signature.inputs_to_parameters),
        "inputs_to_buffers": dict(signature.inputs_to_buffers),
        "buffers_to_mutate": dict(signature.buffers_to_mutate),
        "user_inputs_to_mutate": dict(signature.user_inputs_to_mutate),
        "backward": None if backward is None else {
            "gradients_to_parameters": dict(backward.gradients_to_parameters),
            "gradients_to_user_inputs": dict(backward.gradients_to_user_inputs),
            "loss_output": backward.loss_output,
        },
    }


def _selective_oracle_material(certificate: SelectiveCertificate) -> dict[str, Any]:
    """Portable results from the cold oracle, excluding runtime and seed state."""

    return {
        "program_digest": certificate.program_digest,
        "graph_digest": certificate.graph_digest,
        "signature_digest": certificate.signature_digest,
        "authority_graph_digest": certificate.authority_graph_digest,
        "authority_signature_digest": certificate.authority_signature_digest,
        "lineage_digest": certificate.lineage_digest,
        "loss_digest": certificate.loss_digest,
        "optimizer_digest": certificate.optimizer_digest,
        "loss_impl_digest": certificate.loss_impl_digest,
        "optimizer_impl_digest": certificate.optimizer_impl_digest,
        "mutation_targets": list(certificate.mutation_targets),
        "mutation_witness": certificate.mutation_witness,
        "trainable_targets": list(certificate.trainable_targets),
    }


def _portable_state_schema(
    state: Mapping[str, torch.Tensor],
    *,
    read_only: set[str],
    mutable: set[str],
) -> dict[str, Any]:
    storage_groups: dict[int, int] = {}
    rows = []
    for name in sorted(state):
        tensor = state[name]
        token = int(tensor.untyped_storage()._cdata)
        if token not in storage_groups:
            storage_groups[token] = len(storage_groups)
        rows.append({
            "name": name,
            "kind": "TEXT" if name in read_only else "DATA",
            "group": storage_groups[token],
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "storage_offset": int(tensor.storage_offset()),
            "storage_nbytes": int(tensor.untyped_storage().nbytes()),
        })
    if {row["name"] for row in rows} != read_only | mutable:
        raise TrainingCompilerBoundaryError("portable state schema is incomplete")
    return {"storages": rows}


def _clear_graph_metadata(graph_module: torch.fx.GraphModule) -> None:
    for node in graph_module.graph.nodes:
        node.meta.clear()
    graph_module.delete_all_unused_submodules()
    graph_module.recompile()


def _graph_output_names(graph_module: torch.fx.GraphModule) -> tuple[str, ...]:
    output = [node for node in graph_module.graph.nodes if node.op == "output"]
    if len(output) != 1:
        raise TrainingCompilerBoundaryError("functional graph has no unique output")
    values = output[0].args[0]
    if not isinstance(values, (tuple, list)):
        values = (values,)
    names = []
    for value in values:
        if not isinstance(value, torch.fx.Node):
            raise TrainingCompilerBoundaryError("functional graph output is not a node")
        names.append(value.name)
    return tuple(names)


def _reject_graph_tensor_state(graph_module: torch.fx.GraphModule) -> None:
    for node in graph_module.graph.nodes:
        if node.op == "get_attr":
            raise TrainingCompilerBoundaryError(
                f"functional graph retained get_attr state: {node.target!r}"
            )
        leaves = torch.utils._pytree.tree_leaves((node.args, node.kwargs))
        if any(torch.is_tensor(value) for value in leaves):
            raise TrainingCompilerBoundaryError(
                f"functional graph retained a tensor constant at {node.name!r}"
            )


def _direct_tensor_paths(root: Any) -> tuple[str, ...]:
    """Traverse owned object fields without following functions/modules/globals."""

    found: list[str] = []
    seen: set[int] = set()

    def visit(value: Any, path: str) -> None:
        if torch.is_tensor(value):
            found.append(path)
            return
        identifier = id(value)
        if identifier in seen:
            return
        seen.add(identifier)
        if value is None or isinstance(value, (str, bytes, int, float, bool)):
            return
        if isinstance(value, (types.FunctionType, types.MethodType, type, weakref.ReferenceType)):
            return
        if isinstance(value, Mapping):
            for key, item in value.items():
                visit(item, f"{path}[{key!r}]")
            return
        if isinstance(value, (tuple, list, set, frozenset)):
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]")
            return
        if isinstance(value, torch.nn.Module):
            for name, item in value.named_parameters(recurse=True, remove_duplicate=False):
                visit(item, f"{path}.parameter[{name!r}]")
            for name, item in value.named_buffers(recurse=True, remove_duplicate=False):
                visit(item, f"{path}.buffer[{name!r}]")
            # GraphModules may contain non-state bookkeeping, but parameters and
            # buffers are the only supported tensor ownership locations.
            return
        if hasattr(value, "__dict__"):
            for name, item in vars(value).items():
                visit(item, f"{path}.{name}")

    visit(root, type(root).__name__)
    return tuple(sorted(found))


class TrainingStepExecutable:
    """Functional joint training code with no authoritative tensor state."""

    def __init__(
        self,
        *,
        joint_graph: torch.fx.GraphModule,
        optimizer_graph: torch.fx.GraphModule,
        contract: TrainingStepContract,
        output_names: tuple[str, ...],
        mutation_output_to_name: Mapping[str, str],
        gradient_output_to_name: Mapping[str, str],
        loss_output_name: str,
    ) -> None:
        self._joint_graph = joint_graph
        self._optimizer_graph = optimizer_graph
        self.contract = contract
        self._output_names = output_names
        self._mutation_output_to_name = dict(mutation_output_to_name)
        self._gradient_output_to_name = dict(gradient_output_to_name)
        self._loss_output_name = loss_output_name
        owned = self.owned_tensor_paths()
        if owned:
            raise TrainingCompilerBoundaryError(
                f"deployed executable retained tensor state: {owned}"
            )

    def descriptor(self) -> dict[str, Any]:
        return self.contract.descriptor()

    def owned_tensor_paths(self) -> tuple[str, ...]:
        return _direct_tensor_paths(self)

    def execute(
        self,
        state: Mapping[str, torch.Tensor],
        inputs: Sequence[torch.Tensor],
        target: torch.Tensor,
    ) -> TrainingStepResult:
        required = set(self.contract.parameter_names) | set(self.contract.buffer_names)
        if set(state) != required:
            raise TrainingCompilerBoundaryError(
                f"state names changed: expected {sorted(required)}, got {sorted(state)}"
            )
        if len(inputs) != self.contract.user_input_arity:
            raise TrainingCompilerBoundaryError("user input arity changed")
        for index, (spec, value) in enumerate(zip(self.contract.input_specs, inputs)):
            spec.validate(value, name=f"input[{index}]")
        self.contract.target_spec.validate(target, name="target")
        devices = {value.device for value in state.values()}
        devices.update(value.device for value in inputs)
        devices.add(target.device)
        if len(devices) != 1:
            raise TrainingCompilerBoundaryError("state, inputs, and target span devices")
        if any(value.grad is not None for value in state.values() if value.is_floating_point()):
            raise TrainingCompilerBoundaryError("persistent .grad storage is forbidden")
        arguments = [
            *(state[name].detach() for name in self.contract.parameter_names),
            *(state[name].detach() for name in self.contract.buffer_names),
            *(value.detach() for value in inputs),
            target.detach(),
        ]
        with torch.no_grad():
            raw = self._joint_graph(*arguments)
        values = tuple(raw) if isinstance(raw, (tuple, list)) else (raw,)
        if len(values) != len(self._output_names):
            raise TrainingCompilerBoundaryError("functional output arity changed")
        by_name = dict(zip(self._output_names, values))
        mutations = {
            state_name: by_name[output_name].detach()
            for output_name, state_name in self._mutation_output_to_name.items()
        }
        gradients = {
            state_name: by_name[output_name].detach()
            for output_name, state_name in self._gradient_output_to_name.items()
        }
        if set(mutations) != set(self.contract.mutation_names):
            raise TrainingCompilerBoundaryError("buffer mutation outputs changed")
        if set(gradients) != set(self.contract.trainable_names):
            raise TrainingCompilerBoundaryError("parameter gradient outputs changed")
        successor: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name in self.contract.mutation_names:
                successor[name] = mutations[name]
            for name in self.contract.trainable_names:
                updated = self._optimizer_graph(state[name].detach(), gradients[name])
                if isinstance(updated, (tuple, list)):
                    if len(updated) != 1:
                        raise TrainingCompilerBoundaryError("optimizer output arity changed")
                    updated = updated[0]
                successor[name] = updated.detach()
        if set(successor) != set(self.contract.data_names):
            raise TrainingCompilerBoundaryError("functional successor is not complete")
        loss = by_name[self._loss_output_name].detach().clone()
        return TrainingStepResult(loss=loss, mutable_successor=successor)


def compile_training_step(
    *,
    module: torch.nn.Module,
    example_inputs: Sequence[torch.Tensor],
    example_target: torch.Tensor,
    learning_rate: float = 0.01,
) -> TrainingCompilation:
    """Compile the bounded deterministic training slice and release all oracle state."""

    if not module.training:
        raise TrainingCompilerBoundaryError("v1 admits training mode only")
    autocast_active = bool(torch.is_autocast_enabled())
    for device_type in ("cpu", "cuda"):
        try:
            autocast_active = autocast_active or bool(
                torch.is_autocast_enabled(device_type)
            )
        except (TypeError, RuntimeError):
            pass
    if autocast_active:
        raise TrainingCompilerBoundaryError("v1 refuses capture under autocast")
    module_ref = weakref.ref(module)
    try:
        capsule = CompilerSelectiveCapsule(
            module=module,
            example_inputs=tuple(example_inputs),
            example_target=example_target,
            loss_fn=FunctionalCrossEntropy(),
            optimizer=FunctionalSGD(learning_rate),
            certified_no_external_effects=True,
            certified_worker_owned_inputs=True,
        )
        selective: SelectiveCertificate = capsule.certificate
        read_only, mutable = capsule.detach_authoritative_images()

        wrapper = _LossWrapper(copy.deepcopy(module)).train(module.training)
        capsule_ref = weakref.ref(capsule)
        wrapper_ref = weakref.ref(wrapper)
        joint_graph, signature = aot_export_module(
            wrapper,
            (*tuple(example_inputs), example_target),
            trace_joint=True,
            output_loss_index=0,
            decompositions={},
            dynamic_shapes=False,
        )
        if signature.backward_signature is None:
            raise TrainingCompilerBoundaryError("AOT export omitted backward signature")
        if signature.user_inputs_to_mutate:
            raise TrainingCompilerBoundaryError("user-input mutation is not admitted")

        parameter_names = tuple(_strip_wrapper(name) for name in signature.parameters)
        buffer_names = tuple(_strip_wrapper(name) for name in signature.buffers)
        mutation_output_to_name = {
            output: _strip_wrapper(name)
            for output, name in signature.buffers_to_mutate.items()
        }
        gradient_output_to_name = {
            output: _strip_wrapper(name)
            for output, name in
            signature.backward_signature.gradients_to_parameters.items()
        }
        if len(signature.user_outputs) != 1:
            raise TrainingCompilerBoundaryError("training graph must expose one loss")
        loss_output_name = signature.user_outputs[0]
        trainable = tuple(selective.trainable_targets)
        mutations = tuple(selective.mutation_targets)
        data_names = tuple(sorted(set(trainable) | set(mutations)))
        if set(gradient_output_to_name.values()) != set(trainable):
            raise TrainingCompilerBoundaryError("AOT gradients disagree with certificate")
        if set(mutation_output_to_name.values()) != set(mutations):
            raise TrainingCompilerBoundaryError("AOT mutations disagree with certificate")
        if set(data_names) != set(capsule._d_names):
            raise TrainingCompilerBoundaryError(
                "mutable alias closure is not directly representable in v1"
            )

        example_parameter = mutable[trainable[0]].detach()
        optimizer_graph = make_fx(
            lambda parameter, gradient: parameter - learning_rate * gradient,
        )(example_parameter, torch.zeros_like(example_parameter))
        _reject_graph_tensor_state(joint_graph)
        _reject_graph_tensor_state(optimizer_graph)
        _clear_graph_metadata(joint_graph)
        _clear_graph_metadata(optimizer_graph)
        output_names = _graph_output_names(joint_graph)
        signature_digest = _canonical_digest(_signature_material(signature))
        joint_digest = _canonical_digest({
            "graph": _graph_material(joint_graph),
            "signature": signature_digest,
        })
        optimizer_digest = _canonical_digest(_graph_material(optimizer_graph))
        # Lazy import avoids making the cold compiler module own the T3 package
        # type while still binding compiler evidence to the exact durable IR.
        from djinn.tensor_process.offline_process_image import canonical_graph
        canonical_joint_digest = canonical_graph(joint_graph)["digest"]
        canonical_optimizer_digest = canonical_graph(optimizer_graph)["digest"]
        provisional = {
            "joint_graph_digest": joint_digest,
            "optimizer_graph_digest": optimizer_digest,
            "canonical_joint_graph_digest": canonical_joint_digest,
            "canonical_optimizer_graph_digest": canonical_optimizer_digest,
            "aot_adapter_digest": _adapter_digest(),
            "selective_oracle_digest": _canonical_digest(
                _selective_oracle_material(selective)
            ),
            "state_schema_digest": _canonical_digest(_portable_state_schema(
                {**read_only, **mutable},
                read_only=set(read_only),
                mutable=set(mutable),
            )),
            "loss_identity_digest": selective.loss_digest,
            "optimizer_identity_digest": selective.optimizer_digest,
            "capsule_guard_digest": selective.guard_digest,
            "capsule_topology_digest": selective.topology_digest,
            "capture_runtime_digest": selective.runtime_digest,
            "parameter_names": parameter_names,
            "buffer_names": buffer_names,
            "trainable_names": trainable,
            "mutation_names": mutations,
            "read_only_names": tuple(sorted(read_only)),
            "data_names": data_names,
            "user_input_arity": len(example_inputs),
            "input_specs": tuple(
                TrainingTensorSpec.from_tensor(value) for value in example_inputs
            ),
            "target_spec": TrainingTensorSpec.from_tensor(example_target),
            "execution_form": "AOT_JOINT_FORWARD_BACKWARD_PLUS_FUNCTIONAL_SGD_V1",
            "mode": "TRAINING_STEP",
            "rng_policy": "NONE",
            "external_effect_policy": "ADMIN_ATTESTED_NO_EXTERNAL_EFFECTS",
            "loss_kind": "FUNCTIONAL_CROSS_ENTROPY_V1",
            "loss_reduction": "mean",
            "optimizer_kind": "FUNCTIONAL_SGD_STATELESS_V1",
            "optimizer_learning_rate": float(learning_rate),
        }
        identity_material = dict(provisional)
        # Portable program semantics and receiver materialization identity are
        # deliberately distinct. The offline T3 executable-variant digest binds
        # runtime, guard, and topology capture evidence; CPU/A40 builds retain
        # one semantic identity.
        for receiver_evidence in (
            "capture_runtime_digest", "capsule_guard_digest",
            "capsule_topology_digest",
        ):
            identity_material.pop(receiver_evidence)
        identity_material["input_specs"] = [
            asdict(value) for value in provisional["input_specs"]
        ]
        identity_material["target_spec"] = asdict(provisional["target_spec"])
        contract = TrainingStepContract(
            identity_digest=_canonical_digest(identity_material), **provisional,
        )

        read_only = {name: value.detach() for name, value in read_only.items()}
        mutable = {name: value.detach() for name, value in mutable.items()}
        del wrapper
        del capsule
        gc.collect()
        if wrapper_ref() is not None or capsule_ref() is not None:
            raise TrainingCompilerBoundaryError(
                "cold compiler/oracle remained reachable after deployment"
            )
        executable = TrainingStepExecutable(
            joint_graph=joint_graph,
            optimizer_graph=optimizer_graph,
            contract=contract,
            output_names=output_names,
            mutation_output_to_name=mutation_output_to_name,
            gradient_output_to_name=gradient_output_to_name,
            loss_output_name=loss_output_name,
        )
        return TrainingCompilation(
            executable=executable,
            read_only_state=read_only,
            mutable_state=mutable,
        )
    except (SelectiveCertificationError, RuntimeError, AssertionError) as error:
        if isinstance(error, TrainingCompilerBoundaryError):
            raise
        raise TrainingCompilerBoundaryError(str(error)) from error
    finally:
        # The caller owns its source module. This assertion is intentionally not
        # about collecting it; it documents that no compiler-owned reference is
        # returned through the executable.
        assert module_ref() is module
