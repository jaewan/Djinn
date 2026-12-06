"""Tensor-free FX executables for cold-certified functional regions.

This module only combines admitted operators into one generated Python/ATen
call boundary. Session custody, restoration, admission, completion, snapshots,
and publication remain in ``RemoteTensorRuntime``.
"""

from dataclasses import dataclass, field
import math
import operator
import json

import torch

from djinn.core.remote_tensor_region import input_signature, rewrite_references
from djinn.core.remote_tensor_contract import (
    REMOTE_CALL_POLICY, SUPPORTED_DTYPES, normalize_remote_group_nodes, resolve_remote_operator,
)


def _compile_input_guards(encoded):
    """Preserve canonical guard equality, including JSON numeric types."""
    try:
        rows = json.loads(encoded)
    except (TypeError, ValueError):
        return None
    if type(rows) is not list or json.dumps(rows, sort_keys=True, separators=(",", ":")) != encoded:
        return None
    integers = ("backing", "object", "storage_offset", "storage_bytes")
    dimensions = ("shape", "stride")
    fields = {*integers, *dimensions, "dtype"}
    result = []
    for row in rows:
        if (type(row) is not dict or set(row) != fields or type(row["dtype"]) is not str
                or any(type(row[key]) is not int for key in integers)
                or any(type(row[key]) is not list or any(type(n) is not int for n in row[key])
                       for key in dimensions)):
            return None
        result.append((row["backing"], row["object"], tuple(row["shape"]), tuple(row["stride"]),
                       row["storage_offset"], row["storage_bytes"], row["dtype"]))
    return tuple(result)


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
    observation_geometry: tuple[tuple[tuple[int, ...], str], ...] | None = None
    _input_guards: tuple | None = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "_input_guards", _compile_input_guards(self.guards_json))
        if (type(self.retained_output_backing_bytes) is not int
                or not 0 <= self.retained_output_backing_bytes <= self.allocation_upper_bound_bytes
                or type(self.observation_bytes) is not int or self.observation_bytes < 0):
            raise ValueError("invalid certified region output bounds")
        if self.observation_geometry is not None:
            if (len(self.observation_geometry) != len(self.exports)
                    or any(dtype not in SUPPORTED_DTYPES for _, dtype in self.observation_geometry)):
                raise ValueError("invalid certified region observation geometry")
            size = sum(math.prod(shape) * SUPPORTED_DTYPES[dtype].itemsize
                       for shape, dtype in self.observation_geometry)
            if size != self.observation_bytes:
                raise ValueError("invalid certified region observation size")
        # A cached block may own code and immutable scalar constants only.
        if any(True for _ in self.module.parameters(recurse=True)):
            raise ValueError("region executable cannot own parameters")
        if any(True for _ in self.module.buffers(recurse=True)):
            raise ValueError("region executable cannot own buffers")
        for value in vars(self.module).values():
            if torch.is_tensor(value):
                raise ValueError("region executable cannot own tensors")

    def matches_input_guards(self, handles, descriptors):
        if self._input_guards is None:
            signature = input_signature(descriptors[handle] for handle in handles)
            return json.dumps(signature, sort_keys=True, separators=(",", ":")) == self.guards_json
        if len(handles) != len(self._input_guards):
            return False
        backing, objects = {}, {}
        for handle, expected in zip(handles, self._input_guards):
            info = descriptors[handle]
            actual = (backing.setdefault(info["storage_id"], len(backing)),
                      objects.setdefault(handle, len(objects)), info["shape"], info["stride"],
                      info["storage_offset"], info["storage_bytes"], info["dtype"])
            if actual != expected:
                return False
        return True

    @property
    def input_guard_charge_bytes(self):
        return len(self.guards_json.encode()) if self._input_guards is not None else 0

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
        observation_bytes, allocation_upper_bound_bytes=None, observation_geometry=None):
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
    # Cold group preparation checks every operator on meta tensors. Reuse its
    # observed layout only for operators with input-independent output shapes
    # and dtypes under the guarded metadata and literal arguments.
    dynamic = {torch.Tag.dynamic_output_shape, torch.Tag.data_dependent_output}
    if any(dynamic.intersection(item.function.tags) for item in metadata):
        observation_geometry = None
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
        observation_geometry=observation_geometry,
    )
