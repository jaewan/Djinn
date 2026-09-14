"""Parameter-free exported programs over placement-owned immutable Text.

An ArtifactExecutable contains code and schemas, never model tensors.  PyTorch
parameters and buffers are lifted into ordered inputs by ``torch.export``.  A
pipeline binds those local inputs to logical names in an ArtifactManifest and
borrows their physical views from one artifact execution lease.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import torch
from torch.export.graph_signature import InputKind, OutputKind

from djinn.tensor_process.artifact import ArtifactError, ArtifactManifest


@dataclass(frozen=True)
class ExecutableTensorSpec:
    name: str
    dtype: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]


@dataclass(frozen=True)
class RegionTensorSpec:
    """Identity-bearing fixed tensor port for an admitted region."""

    dtype: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    device_type: str
    requires_grad: bool


@dataclass(frozen=True)
class RegionContract:
    """Digest-bearing executable ABI enforced around graph execution."""

    schema: str
    graph_digest: str
    inputs: tuple[RegionTensorSpec, ...]
    outputs: tuple[RegionTensorSpec, ...]
    guards: tuple[str, ...]
    digest: str


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("utf-8")).hexdigest()


def _region_tensor_spec(tensor: torch.Tensor) -> RegionTensorSpec:
    return RegionTensorSpec(
        dtype=str(tensor.dtype),
        shape=tuple(int(value) for value in tensor.shape),
        stride=tuple(int(value) for value in tensor.stride()),
        device_type=tensor.device.type,
        requires_grad=bool(tensor.requires_grad),
    )


def _require_region_tensor(
    spec: RegionTensorSpec, tensor: torch.Tensor, label: str,
) -> None:
    if not torch.is_tensor(tensor):
        raise ArtifactError(f"artifact executable {label} is not a tensor")
    if (
        str(tensor.dtype) != spec.dtype
        or tuple(tensor.shape) != spec.shape
        or tuple(tensor.stride()) != spec.stride
        or tensor.device.type != spec.device_type
        or bool(tensor.requires_grad) != spec.requires_grad
    ):
        raise ArtifactError(f"artifact executable {label} violates its region contract")


def _byte_span(tensor: torch.Tensor):
    if tensor.numel() == 0:
        return None
    if any(int(stride) < 0 for stride in tensor.stride()):
        raise ArtifactError("artifact executable refuses negative-stride alias analysis")
    first = int(tensor.storage_offset()) * int(tensor.element_size())
    last_element = int(tensor.storage_offset()) + sum(
        (int(size) - 1) * int(stride)
        for size, stride in zip(tensor.shape, tensor.stride())
        if int(size) > 0
    )
    last = (last_element + 1) * int(tensor.element_size())
    return (
        str(tensor.device), int(tensor.untyped_storage()._cdata), first, last,
    )


def _overlaps(left: torch.Tensor, right: torch.Tensor) -> bool:
    left_span = _byte_span(left)
    right_span = _byte_span(right)
    if left_span is None or right_span is None or left_span[:2] != right_span[:2]:
        return False
    return left_span[2] < right_span[3] and right_span[2] < left_span[3]


class ExportedArtifactExecutable:
    """One exported ATen region with all tensor state lifted into inputs."""

    schema = "djinn.exported-artifact-executable/v2"

    def __init__(
        self, *, graph_module: torch.fx.GraphModule,
        weight_specs: Sequence[ExecutableTensorSpec], contract: RegionContract,
        compile_graph: bool,
    ) -> None:
        if list(graph_module.named_parameters()) or list(graph_module.named_buffers()):
            raise ArtifactError("artifact executable graph retained tensor state")
        self._graph_module = graph_module
        self.weight_specs = tuple(weight_specs)
        self.contract = contract
        self.user_input_count = len(contract.inputs)
        self.user_output_count = len(contract.outputs)
        self.program_digest = contract.digest
        self._callable = (
            torch.compile(graph_module, fullgraph=True, dynamic=False)
            if compile_graph else graph_module
        )
        self.compiled = bool(compile_graph)

    @classmethod
    def capture(
        cls, module: torch.nn.Module, example_args: Sequence[torch.Tensor], *,
        compile_graph: bool = False,
    ) -> "ExportedArtifactExecutable":
        if not isinstance(module, torch.nn.Module):
            raise TypeError("artifact executable capture requires an nn.Module")
        args = tuple(example_args)
        if not args or any(not torch.is_tensor(value) for value in args):
            raise ArtifactError("artifact executable admits positional tensor inputs only")
        exported = torch.export.export(module.eval(), args, strict=True)
        signature = exported.graph_signature
        weight_specs: list[ExecutableTensorSpec] = []
        user_inputs = 0
        saw_user_input = False
        input_layout: list[dict[str, Any]] = []
        for spec in signature.input_specs:
            if spec.kind in (InputKind.PARAMETER, InputKind.BUFFER):
                if saw_user_input:
                    raise ArtifactError("export interleaved state and user inputs")
                if type(spec.target) is not str:
                    raise ArtifactError("exported tensor input lacks named state")
                tensor = exported.state_dict.get(spec.target)
                if tensor is None:
                    tensor = exported.constants.get(spec.target)
                if not torch.is_tensor(tensor):
                    raise ArtifactError("exported tensor input lacks named state")
                weight_specs.append(ExecutableTensorSpec(
                    spec.target, str(tensor.dtype),
                    tuple(int(v) for v in tensor.shape),
                    tuple(int(v) for v in tensor.stride()),
                ))
                input_layout.append({"kind": spec.kind.name, "target": spec.target})
            elif spec.kind is InputKind.USER_INPUT:
                saw_user_input = True
                user_inputs += 1
                input_layout.append({"kind": spec.kind.name})
            else:
                raise ArtifactError(
                    f"artifact executable refuses hidden input kind {spec.kind.name}"
                )
        if user_inputs != len(args):
            raise ArtifactError("export changed the admitted tensor input arity")
        output_layout: list[str] = []
        for spec in signature.output_specs:
            if spec.kind is not OutputKind.USER_OUTPUT:
                raise ArtifactError(
                    f"artifact executable refuses effectful output kind {spec.kind.name}"
                )
            output_layout.append(spec.kind.name)
        if not output_layout:
            raise ArtifactError("artifact executable requires a user output")
        graph_module = exported.graph_module
        if list(graph_module.named_parameters()) or list(graph_module.named_buffers()):
            raise ArtifactError("torch.export did not lift all tensor state")
        for node in graph_module.graph.nodes:
            if node.op != "call_function":
                continue
            schema = getattr(node.target, "_schema", None)
            if schema is not None and bool(schema.is_mutable):
                raise ArtifactError(
                    f"artifact executable refuses mutable operator {node.target}"
                )
            tags = set(getattr(node.target, "tags", ()))
            seeded = torch.Tag.nondeterministic_seeded in tags
            # ATen conservatively tags SDPA because nonzero dropout consumes
            # RNG. In the admitted inference form dropout_p is the constant 0.
            deterministic_sdpa = (
                node.target is torch.ops.aten.scaled_dot_product_attention.default
                and (len(node.args) < 5 or node.args[4] == 0.0)
            )
            deterministic_dropout = (
                node.target is torch.ops.aten.dropout.default
                and len(node.args) >= 3 and node.args[2] is False
            )
            if seeded and not (deterministic_sdpa or deterministic_dropout):
                raise ArtifactError(
                    f"artifact executable refuses implicit nondeterminism {node.target}"
                )
        input_specs = tuple(_region_tensor_spec(value) for value in args)
        ordered_state = tuple(
            exported.state_dict.get(spec.name, exported.constants.get(spec.name)).detach()
            for spec in weight_specs
        )
        with torch.inference_mode():
            example_result = graph_module(*ordered_state, *args)
        if not isinstance(example_result, tuple) or any(
            not torch.is_tensor(value) for value in example_result
        ):
            raise ArtifactError("artifact executable example returned invalid outputs")
        output_specs = tuple(_region_tensor_spec(value) for value in example_result)
        if len(output_specs) != len(output_layout):
            raise ArtifactError("artifact executable output schema disagrees with export")
        guards = tuple(sorted(
            f"{symbol!s}:{constraint!s}"
            for symbol, constraint in exported.range_constraints.items()
        ))
        graph_digest = _digest({
            "torch_version": torch.__version__,
            "graph": str(graph_module.graph),
        })
        body = {
            "schema": cls.schema,
            "torch_version": torch.__version__,
            "graph_digest": graph_digest,
            "inputs": input_layout,
            "outputs": output_layout,
            "weights": [item.__dict__ for item in weight_specs],
            "user_input_specs": [item.__dict__ for item in input_specs],
            "user_output_specs": [item.__dict__ for item in output_specs],
            "guards": list(guards),
        }
        contract = RegionContract(
            schema=cls.schema, graph_digest=graph_digest,
            inputs=input_specs, outputs=output_specs, guards=guards,
            digest=_digest(body),
        )
        return cls(
            graph_module=graph_module, weight_specs=weight_specs,
            contract=contract, compile_graph=compile_graph,
        )

    def run_ordered(
        self, weights: Sequence[torch.Tensor], *inputs: torch.Tensor,
    ) -> Any:
        return self._run(
            weights, *inputs, defer_text_alias_check=False,
            trusted_bound_inputs=False,
        )

    def _run_bound(
        self, weights: Sequence[torch.Tensor], *inputs: torch.Tensor,
    ) -> Any:
        """Run after ArtifactPipelineExecutable validates the bound contract."""

        return self._run(
            weights, *inputs, defer_text_alias_check=bool(weights),
            trusted_bound_inputs=True,
        )

    def _run(
        self, weights: Sequence[torch.Tensor], *inputs: torch.Tensor,
        defer_text_alias_check: bool, trusted_bound_inputs: bool,
    ) -> Any:
        ordered = tuple(weights)
        if len(ordered) != len(self.weight_specs):
            raise ArtifactError("artifact executable weight arity changed")
        if len(inputs) != self.user_input_count:
            raise ArtifactError("artifact executable input arity changed")
        if not trusted_bound_inputs:
            for index, (spec, tensor) in enumerate(zip(self.contract.inputs, inputs)):
                _require_region_tensor(spec, tensor, f"input {index}")
            for spec, tensor in zip(self.weight_specs, ordered):
                if (
                    not torch.is_tensor(tensor)
                    or str(tensor.dtype) != spec.dtype
                    or tuple(tensor.shape) != spec.shape
                    or tuple(tensor.stride()) != spec.stride
                ):
                    raise ArtifactError(
                        f"artifact executable weight {spec.name!r} violates its schema"
                    )
        result = self._callable(*ordered, *inputs)
        if (
            not isinstance(result, tuple)
            or len(result) != self.user_output_count
            or any(not torch.is_tensor(value) for value in result)
        ):
            raise ArtifactError("artifact executable returned an invalid output arity")
        if not defer_text_alias_check:
            for output in result:
                if any(_overlaps(output, weight) for weight in ordered):
                    raise ArtifactError("artifact executable output aliases borrowed Text")
        if not trusted_bound_inputs:
            for index, (spec, tensor) in enumerate(zip(self.contract.outputs, result)):
                _require_region_tensor(spec, tensor, f"output {index}")
        return result[0] if len(result) == 1 else result

    def inventory(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "program_digest": self.program_digest,
            "contract_schema": self.contract.schema,
            "weights": len(self.weight_specs),
            "user_inputs": self.user_input_count,
            "user_outputs": self.user_output_count,
            "compiled": self.compiled,
            "owns_tensor_state": False,
        }


@dataclass(frozen=True)
class ArtifactPipelineStage:
    block_idx: int
    executable: ExportedArtifactExecutable
    # Ordered (local exported name, global manifest name) pairs.
    weight_bindings: tuple[tuple[str, str], ...]


class ArtifactPipelineExecutable:
    """A sequential explicit-weight region pipeline over one artifact lease."""

    schema = "djinn.artifact-pipeline/v1"

    def __init__(
        self, *, manifest: ArtifactManifest,
        stages: Sequence[ArtifactPipelineStage],
    ) -> None:
        if not stages:
            raise ArtifactError("artifact pipeline requires at least one stage")
        tensor_specs = {tensor.name: tensor for tensor in manifest.tensors}
        normalized: list[ArtifactPipelineStage] = []
        prior_block = -1
        for stage in stages:
            if type(stage.block_idx) is not int or stage.block_idx <= prior_block:
                raise ArtifactError("artifact pipeline blocks must be strictly ordered")
            prior_block = stage.block_idx
            local_names = tuple(spec.name for spec in stage.executable.weight_specs)
            bindings = tuple(stage.weight_bindings)
            if tuple(local for local, _ in bindings) != local_names:
                raise ArtifactError("artifact pipeline binding order differs from export")
            for spec, (_, global_name) in zip(stage.executable.weight_specs, bindings):
                manifest_spec = tensor_specs.get(global_name)
                if manifest_spec is None:
                    raise ArtifactError(f"artifact pipeline lacks Text {global_name!r}")
                if (
                    manifest_spec.dtype != spec.dtype
                    or manifest_spec.shape != spec.shape
                    or manifest_spec.stride != spec.stride
                ):
                    raise ArtifactError(
                        f"artifact pipeline Text {global_name!r} violates export schema"
                    )
            normalized.append(stage)
        for current, following in zip(normalized, normalized[1:]):
            if current.executable.contract.outputs != following.executable.contract.inputs:
                raise ArtifactError("artifact pipeline adjacent region contracts differ")
        self.manifest_digest = manifest.digest
        self.text_bytes = sum(storage.nbytes for storage in manifest.storages)
        self.stages = tuple(normalized)
        self._region_names = tuple(
            tuple(global_name for _, global_name in stage.weight_bindings)
            for stage in self.stages
        )
        self.program_digest = _digest({
            "schema": self.schema,
            "manifest": manifest.digest,
            "stages": [{
                "block": stage.block_idx,
                "program": stage.executable.program_digest,
                "bindings": list(stage.weight_bindings),
            } for stage in self.stages],
        })

    def __call__(
        self, placement_lease: Any,
        state: torch.Tensor | Sequence[torch.Tensor],
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        values = (state,) if torch.is_tensor(state) else tuple(state)
        if not values or any(not torch.is_tensor(value) for value in values):
            raise ArtifactError("artifact pipeline state must contain tensors only")
        if getattr(placement_lease, "manifest_digest", None) != self.manifest_digest:
            raise ArtifactError("artifact pipeline placement manifest differs")
        for index, (spec, tensor) in enumerate(
            zip(self.stages[0].executable.contract.inputs, values)
        ):
            _require_region_tensor(spec, tensor, f"pipeline input {index}")
        placement_pipeline = getattr(placement_lease, "pipeline_digest", None)
        indexed_borrow = (
            getattr(placement_lease, "borrow_region", None)
            if placement_pipeline is not None else None
        )
        if placement_pipeline is not None and placement_pipeline != self.program_digest:
            raise ArtifactError("artifact pipeline placement plan differs")
        pipeline_borrow = (
            getattr(placement_lease, "borrow_pipeline_text", None)
            if placement_pipeline is not None else None
        )
        pipeline_token = pipeline_borrow() if callable(pipeline_borrow) else None
        for ordinal, stage in enumerate(self.stages):
            # The executable ABI names logical Text. Placement alone decides
            # whether those names map to resident storage, a streamed block,
            # or a canonical storage shared by several stages. This keeps
            # program ordering independent of the ring's physical block ids.
            requested = self._region_names[ordinal]
            token = None
            if requested and pipeline_token is not None:
                ordered = pipeline_token.views_for(ordinal)
                if len(ordered) != len(stage.weight_bindings):
                    pipeline_token.close()
                    raise ArtifactError("placement omitted executable Text")
            elif requested and indexed_borrow is not None:
                token = indexed_borrow(ordinal)
                ordered = token.views
                if len(ordered) != len(stage.weight_bindings):
                    token.close()
                    raise ArtifactError("placement omitted executable Text")
            elif requested:
                global_weights = placement_lease.borrow_weights(requested)
                try:
                    ordered = tuple(
                        global_weights[global_name]
                        for _, global_name in stage.weight_bindings
                    )
                except KeyError as exc:
                    raise ArtifactError("placement omitted executable Text") from exc
            else:
                ordered = ()
            try:
                result = stage.executable._run_bound(ordered, *values)
            except BaseException:
                if pipeline_token is not None:
                    pipeline_token.close()
                elif token is not None:
                    token.close()
                elif requested:
                    # Compatibility leases own their exception cleanup at lease
                    # close; do not invent a second completion transition here.
                    pass
                raise
            values = (result,) if torch.is_tensor(result) else tuple(result)
            if not values or any(not torch.is_tensor(value) for value in values):
                if pipeline_token is not None:
                    pipeline_token.close()
                elif token is not None:
                    token.close()
                raise ArtifactError("artifact pipeline stage returned invalid tensor state")
            if pipeline_token is not None:
                try:
                    pipeline_token.validate_outputs(values)
                except BaseException:
                    pipeline_token.close()
                    raise
            elif token is not None:
                token.complete(outputs=values)
            elif requested:
                placement_lease.complete_weights(outputs=values)
        if pipeline_token is not None:
            pipeline_token.complete()
        for index, (spec, tensor) in enumerate(
            zip(self.stages[-1].executable.contract.outputs, values)
        ):
            _require_region_tensor(spec, tensor, f"pipeline output {index}")
        return values[0] if len(values) == 1 else values

    def inventory(self) -> Mapping[str, Any]:
        return MappingProxyType({
            "schema": self.schema,
            "program_digest": self.program_digest,
            "manifest_digest": self.manifest_digest,
            "stages": len(self.stages),
            "owns_tensor_state": False,
        })


class ArtifactTransactionExecutable(ArtifactPipelineExecutable):
    """One semantic transaction captured and compiled as one exported graph.

    Transformer layers or other placement phases may still exist inside the
    captured module, but they are not Python-visible execution boundaries.
    The transaction borrows its complete immutable Text working set once and
    executes exactly one :class:`ExportedArtifactExecutable`.
    """

    schema = "djinn.artifact-transaction/v1"

    def __init__(
        self, *, manifest: ArtifactManifest,
        executable: ExportedArtifactExecutable,
        weight_bindings: Sequence[tuple[str, str]],
    ) -> None:
        super().__init__(
            manifest=manifest,
            stages=(ArtifactPipelineStage(0, executable, tuple(weight_bindings)),),
        )

    @classmethod
    def capture(
        cls, module: torch.nn.Module, example_args: Sequence[torch.Tensor], *,
        manifest: ArtifactManifest,
        weight_bindings: Mapping[str, str] | None = None,
        compile_graph: bool = False,
    ) -> "ArtifactTransactionExecutable":
        """Capture a complete admitted transition without retaining its Text.

        By default exported parameter/buffer names bind to equal manifest
        names. ``weight_bindings`` is an explicit logical renaming map; extra
        or missing entries fail closed in the normal pipeline validation.
        """

        executable = ExportedArtifactExecutable.capture(
            module, example_args, compile_graph=compile_graph,
        )
        mapping = dict(weight_bindings or {})
        if any(
            type(local) is not str or not local
            or type(global_name) is not str or not global_name
            for local, global_name in mapping.items()
        ):
            raise ArtifactError(
                "artifact transaction bindings require non-empty string names"
            )
        if mapping:
            unknown = set(mapping).difference(
                spec.name for spec in executable.weight_specs
            )
            if unknown:
                raise ArtifactError(
                    "artifact transaction binding names unknown exported state "
                    f"{sorted(unknown)[0]!r}"
                )
        bindings = tuple(
            (spec.name, mapping.get(spec.name, spec.name))
            for spec in executable.weight_specs
        )
        return cls(
            manifest=manifest, executable=executable,
            weight_bindings=bindings,
        )

    @property
    def executable(self) -> ExportedArtifactExecutable:
        return self.stages[0].executable

    def inventory(self) -> Mapping[str, Any]:
        return MappingProxyType({
            "schema": self.schema,
            "program_digest": self.program_digest,
            "manifest_digest": self.manifest_digest,
            "semantic_regions": 1,
            "physical_phases": "placement-owned",
            "compiled": self.executable.compiled,
            "owns_tensor_state": False,
        })


__all__ = [
    "ArtifactPipelineExecutable", "ArtifactPipelineStage",
    "ArtifactTransactionExecutable",
    "ExecutableTensorSpec", "ExportedArtifactExecutable", "RegionContract",
    "RegionTensorSpec",
]
