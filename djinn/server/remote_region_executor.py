"""Tensor-free FX executables for cold-certified functional regions.

This module only combines admitted operators into one generated Python/ATen
call boundary. Session custody, restoration, admission, completion, snapshots,
and publication remain in ``RemoteTensorRuntime``.
"""

from dataclasses import dataclass
import operator
import json

import torch

from djinn.core.remote_tensor_region import rewrite_references
from djinn.core.remote_tensor_contract import (
    REMOTE_CALL_POLICY, normalize_remote_group_nodes, resolve_remote_operator,
)


@dataclass(frozen=True)
class RegionExecutable:
    module: torch.fx.GraphModule
    exports: tuple[str, ...]
    allocation_upper_bound_bytes: int
    retained_output_backing_bytes: int
    observation_bytes: int
    handle_upper_bound: int
    graph_nodes: int
    operation_count: int
    input_count: int
    guards_json: str
    call_policy: str = REMOTE_CALL_POLICY

    def __post_init__(self):
        if (type(self.retained_output_backing_bytes) is not int
                or not 0 <= self.retained_output_backing_bytes <= self.allocation_upper_bound_bytes
                or type(self.observation_bytes) is not int or self.observation_bytes < 0):
            raise ValueError("invalid certified region output bounds")
        # A cached block may own code and immutable scalar constants only.
        if any(True for _ in self.module.parameters(recurse=True)):
            raise ValueError("region executable cannot own parameters")
        if any(True for _ in self.module.buffers(recurse=True)):
            raise ValueError("region executable cannot own buffers")
        for value in vars(self.module).values():
            if torch.is_tensor(value):
                raise ValueError("region executable cannot own tensors")

    def __call__(self, inputs):
        if self.call_policy != REMOTE_CALL_POLICY:
            raise ValueError("region executable call policy mismatch")
        result = self.module(*inputs)
        if type(result) is not tuple or len(result) != len(self.exports):
            raise RuntimeError("region executable returned an invalid output tuple")
        if any(not torch.is_tensor(value) for value in result):
            raise RuntimeError("region executable returned a non-tensor output")
        return result


def _normalized(nodes, region):
    names = {}
    for index, handle in enumerate(region["inputs"]):
        names.setdefault(handle, f"input:{index}")
    normalized = []
    for index, node in enumerate(nodes):
        args = rewrite_references(node["args"], names.__getitem__)
        kwargs = rewrite_references(node["kwargs"], names.__getitem__)
        outputs = []
        for output_index, handle in enumerate(node["outputs"]):
            name = f"node:{index}:{output_index}"
            names[handle] = name
            outputs.append(name)
        normalized.append((args, kwargs, outputs))
    return normalized, tuple(names[handle] for handle in region["exports"])


def _decode_graph_value(value, environment, *, device):
    if type(value) is dict:
        if len(value) != 1:
            raise ValueError("invalid compiled-region argument")
        kind, payload = next(iter(value.items()))
        if kind == "tensor":
            return environment[payload]
        if kind in ("list", "tuple"):
            values = [
                _decode_graph_value(item, environment, device=device)
                for item in payload
            ]
            return tuple(values) if kind == "tuple" else values
        if kind == "dict":
            return {key: _decode_graph_value(item, environment, device=device)
                    for key, item in payload.items()}
        if kind == "dtype" and payload == "float32":
            return torch.float32
        if kind == "dtype" and payload in ("int64", "bool"):
            return getattr(torch, payload)
        if kind == "device" and payload == "execution":
            return torch.device(device)
        if kind == "memory_format" and payload == "contiguous_format":
            return torch.contiguous_format
        raise ValueError("unsupported compiled-region argument")
    return value


def validate_region_read_only(functions):
    """Use the same schema-effect admission for cold budgets and FX lowering."""
    for function in functions:
        if any(argument.alias_info is not None and argument.alias_info.is_write
               for argument in function._schema.arguments):
            raise ValueError("compiled region does not admit mutating operators")


def build_region_executable(
        nodes, region, metadata, *, retained_output_backing_bytes,
        observation_bytes, allocation_upper_bound_bytes=None):
    """Build a reviewed FX block without executing or retaining live tensors.

    The first version deliberately accepts only single-tensor, read-only nodes.
    Unsupported regions keep their cold-certified metadata and use the existing
    interpreter. This narrow rule prevents FX from changing mutation or pytree
    publication semantics.
    """
    nodes = normalize_remote_group_nodes(nodes)
    if len(nodes) != len(metadata):
        raise ValueError("region metadata length mismatch")
    if any(resolve_remote_operator(node["operator"]) is not static.function
           for node, static in zip(nodes, metadata)):
        raise ValueError("region metadata operator mismatch")
    validate_region_read_only(item.function for item in metadata)
    normalized, exports = _normalized(nodes, region)
    graph = torch.fx.Graph()
    environment = {
        f"input:{index}": graph.placeholder(f"input_{index}")
        for index in range(len(region["inputs"]))
    }
    for (args, kwargs, outputs), static in zip(normalized, metadata):
        if not outputs or static.output_handles != len(outputs):
            raise ValueError("compiled region requires explicit tensor outputs")
        # Functional regions already reject writes to original input backing.
        # The executable is stricter: no schema write is admitted anywhere, so
        # compiler scheduling cannot hide a temporary mutation from Djinn.
        call = graph.call_function(
            static.function,
            args=_decode_graph_value(args, environment, device=region["device"]),
            kwargs=_decode_graph_value(kwargs, environment, device=region["device"]),
        )
        if len(outputs) == 1:
            environment[outputs[0]] = call
        else:
            for index, output in enumerate(outputs):
                environment[output] = graph.call_function(
                    operator.getitem, args=(call, index)
                )
    graph.output(tuple(environment[name] for name in exports))
    module = torch.fx.GraphModule({}, graph)
    module.graph.lint()
    if allocation_upper_bound_bytes is None:
        allocation_upper_bound_bytes = sum(item.output_bytes for item in metadata)
    if type(allocation_upper_bound_bytes) is not int or allocation_upper_bound_bytes < 0:
        raise ValueError("invalid certified region allocation bound")
    return RegionExecutable(
        module=module,
        exports=exports,
        allocation_upper_bound_bytes=allocation_upper_bound_bytes,
        retained_output_backing_bytes=retained_output_backing_bytes,
        observation_bytes=observation_bytes,
        # Internal FX values never enter the public handle table. Only declared
        # exports can add descriptors at the existing publication boundary.
        handle_upper_bound=len(exports),
        graph_nodes=len(tuple(module.graph.nodes)),
        operation_count=len(nodes),
        input_count=len(region["inputs"]),
        guards_json=json.dumps(region["guards"], sort_keys=True, separators=(",", ":")),
    )
