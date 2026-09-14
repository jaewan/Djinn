"""Canonical, state-free, deliberately non-routable T3 ProcessImage packages."""

from __future__ import annotations

import hashlib
import json
import math
import operator
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

import torch

from djinn.tensor_process.artifact import ArtifactManifest
from djinn.tensor_process.storage_identity import (
    backing_storage_keys, storage_key,
)
from djinn.tensor_process.training_executable import (
    TrainingCompilation, TrainingStepExecutable,
)


OFFLINE_PROCESS_IMAGE_SCHEMA = "djinn.offline-process-image/v1"
OFFLINE_GRAPH_SCHEMA = "djinn.canonical-fx-aten/v1"
OFFLINE_TERMINAL_STATE = "VALIDATED_NONROUTABLE"
MAX_PACKAGE_BYTES = 64 * 1024 * 1024
MAX_JSON_DEPTH = 64
MAX_JSON_ITEMS = 1_000_000
MAX_TENSOR_RANK = 16
MAX_TENSOR_DIMENSION = 2**31 - 1
MAX_TENSOR_BYTES = 2**63 - 1


class OfflineProcessImageError(RuntimeError):
    pass


class OfflineProgramKind(str, Enum):
    INFERENCE_TRANSACTION = "INFERENCE_TRANSACTION"
    DETERMINISTIC_TRAINING_STEP = "DETERMINISTIC_TRAINING_STEP"


@dataclass(frozen=True)
class OfflineResourceEnvelope:
    compile_bytes: int = 0
    retiring_bytes: int = 0
    workspace_bound_bytes: int | None = None
    workspace_evidence_digest: str | None = None
    receipt_max_bytes: int = 4096
    receipt_max_entries: int = 1

    def __post_init__(self) -> None:
        for name in (
            "compile_bytes", "retiring_bytes", "receipt_max_bytes",
            "receipt_max_entries",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise OfflineProcessImageError(f"resource {name} is invalid")
        if self.receipt_max_entries <= 0:
            raise OfflineProcessImageError("receipt policy must retain an entry")
        if self.workspace_bound_bytes is not None and (
            type(self.workspace_bound_bytes) is not int
            or self.workspace_bound_bytes < 0
        ):
            raise OfflineProcessImageError("workspace bound is invalid")
        if self.workspace_bound_bytes is None:
            if self.workspace_evidence_digest is not None:
                raise OfflineProcessImageError(
                    "unresolved workspace cannot carry bound evidence"
                )
        else:
            _require_digest(self.workspace_evidence_digest, "workspace evidence")


@dataclass(frozen=True)
class OfflineAdmissionAttestation:
    issuer: str
    evidence_digest: str
    policy_digest: str
    verification_status: str = "UNVERIFIED_REFERENCE"

    def __post_init__(self) -> None:
        if type(self.issuer) is not str or not self.issuer:
            raise OfflineProcessImageError("attestation issuer is required")
        _require_digest(self.evidence_digest, "attestation evidence")
        _require_digest(self.policy_digest, "attestation policy")
        if self.verification_status != "UNVERIFIED_REFERENCE":
            raise OfflineProcessImageError(
                "T3 cannot claim that an attestation reference was verified"
            )


@dataclass(frozen=True)
class OfflineProcessImagePackage:
    """Immutable bytes are the only package authority retained by T3."""

    canonical_bytes: bytes
    package_digest: str
    semantic_program_digest: str
    executable_variant_digest: str
    manifest_digest: str
    state: str = OFFLINE_TERMINAL_STATE

    @property
    def execution_eligible(self) -> bool:
        return bool(self.body()["program"]["variant"]["execution_eligible"])

    def body(self) -> dict[str, Any]:
        return _strict_load(self.canonical_bytes)


class OfflineProcessImageCatalog:
    """Immutable catalog with intentionally no execution/acquire interface."""

    execution_routing_allowed = False

    def __init__(self) -> None:
        self._packages: dict[str, OfflineProcessImagePackage] = {}

    def install(
        self, package: OfflineProcessImagePackage, *, expected_package_digest: str,
    ) -> None:
        _require_digest(expected_package_digest, "expected package")
        checked = load_offline_process_image_package(
            package.canonical_bytes,
            expected_package_digest=expected_package_digest,
        )
        if checked.package_digest != expected_package_digest:
            raise OfflineProcessImageError(
                "package is not the image selected by the admission record"
            )
        if checked.package_digest != package.package_digest:
            raise OfflineProcessImageError("package object digest was forged")
        prior = self._packages.get(checked.package_digest)
        if prior is not None and prior.canonical_bytes != checked.canonical_bytes:
            raise OfflineProcessImageError("package digest collision")
        self._packages[checked.package_digest] = checked

    def resolve(self, package_digest: str) -> OfflineProcessImagePackage:
        try:
            return self._packages[package_digest]
        except KeyError as exc:
            raise OfflineProcessImageError("offline package is unknown") from exc

    def inventory(self) -> dict[str, Any]:
        return {
            "schema": "djinn.offline-process-image-catalog/v1",
            "packages": len(self._packages),
            "execution_routing_allowed": False,
            "digests": tuple(sorted(self._packages)),
        }


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(
            _plain(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise OfflineProcessImageError("package contains noncanonical data") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _require_digest(value: Any, field: str) -> str:
    if (
        type(value) is not str or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise OfflineProcessImageError(f"{field} must be SHA-256 hex")
    return value


def _strict_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise OfflineProcessImageError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _strict_load(payload: bytes) -> dict[str, Any]:
    if type(payload) is not bytes:
        raise OfflineProcessImageError("package payload must be exact bytes")
    if len(payload) > MAX_PACKAGE_BYTES:
        raise OfflineProcessImageError("package exceeds the v1 byte bound")
    try:
        value = json.loads(payload.decode("utf-8"), object_pairs_hook=_strict_pairs)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise OfflineProcessImageError("package is not strict UTF-8 JSON") from exc
    if type(value) is not dict:
        raise OfflineProcessImageError("package root must be an object")
    pending = [(value, 0)]
    items = 0
    while pending:
        current, depth = pending.pop()
        items += 1
        if items > MAX_JSON_ITEMS or depth > MAX_JSON_DEPTH:
            raise OfflineProcessImageError("package JSON exceeds structural bounds")
        if isinstance(current, dict):
            pending.extend((item, depth + 1) for item in current.values())
        elif isinstance(current, list):
            pending.extend((item, depth + 1) for item in current)
        elif isinstance(current, str) and len(current) > 1024 * 1024:
            raise OfflineProcessImageError("package string exceeds the v1 bound")
    if _canonical(value) != payload:
        raise OfflineProcessImageError("package bytes are not canonical")
    return value


def _exact_fields(value: Any, fields: set[str], name: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != fields:
        raise OfflineProcessImageError(f"{name} fields differ from schema")
    return value


def _target_record(target: Any) -> dict[str, str]:
    if target is operator.getitem:
        return {"kind": "STRUCTURAL_GETITEM", "name": "operator.getitem", "schema": "v1"}
    if not isinstance(target, torch._ops.OpOverload):
        raise OfflineProcessImageError("graph contains an arbitrary Python target")
    name = str(target)
    if not name.startswith("aten."):
        raise OfflineProcessImageError("graph contains a non-ATen operator")
    if getattr(target._schema, "is_mutable", False):
        raise OfflineProcessImageError("functional training IR contains mutation")
    tags = set(getattr(target, "tags", ()))
    if torch.Tag.nondeterministic_seeded in tags:
        raise OfflineProcessImageError("RNG operator is not admitted")
    return {"kind": "ATEN_OVERLOAD", "name": name, "schema": str(target._schema)}


def _resolve_target(record: Any) -> Any:
    record = _exact_fields(record, {"kind", "name", "schema"}, "target")
    if record == {
        "kind": "STRUCTURAL_GETITEM", "name": "operator.getitem", "schema": "v1",
    }:
        return operator.getitem
    if record["kind"] != "ATEN_OVERLOAD" or type(record["name"]) is not str:
        raise OfflineProcessImageError("target tag is not admitted")
    parts = record["name"].split(".")
    if len(parts) != 3 or parts[0] != "aten":
        raise OfflineProcessImageError("ATen overload name is invalid")
    try:
        target = getattr(getattr(torch.ops.aten, parts[1]), parts[2])
    except AttributeError as exc:
        raise OfflineProcessImageError("ATen overload is unavailable") from exc
    if not isinstance(target, torch._ops.OpOverload):
        raise OfflineProcessImageError("resolved target is not an OpOverload")
    if _target_record(target) != record:
        raise OfflineProcessImageError("operator schema changed")
    return target


def _encode_value(value: Any, node_indexes: Mapping[torch.fx.Node, int]) -> Any:
    if isinstance(value, torch.fx.Node):
        try:
            index = node_indexes[value]
        except KeyError as exc:
            raise OfflineProcessImageError("IR references a future/unknown node") from exc
        return {"$": "node", "index": index}
    if isinstance(value, tuple) or isinstance(value, torch.Size):
        return {"$": "tuple", "items": [_encode_value(item, node_indexes) for item in value]}
    if isinstance(value, list):
        return {"$": "list", "items": [_encode_value(item, node_indexes) for item in value]}
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise OfflineProcessImageError("IR dictionary keys must be strings")
        return {
            "$": "dict",
            "items": [[key, _encode_value(value[key], node_indexes)] for key in sorted(value)],
        }
    if isinstance(value, slice):
        return {
            "$": "slice", "start": _encode_value(value.start, node_indexes),
            "stop": _encode_value(value.stop, node_indexes),
            "step": _encode_value(value.step, node_indexes),
        }
    if isinstance(value, torch.dtype):
        return {"$": "dtype", "name": str(value)}
    if isinstance(value, torch.device):
        return {"$": "device", "name": str(value)}
    if isinstance(value, torch.memory_format):
        return {"$": "memory_format", "name": str(value)}
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise OfflineProcessImageError(
        f"IR literal type {type(value).__name__} is not admitted"
    )


def _decode_value(value: Any, nodes: Mapping[int, torch.fx.Node]) -> Any:
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise OfflineProcessImageError("non-finite IR scalar")
        return value
    if type(value) is not dict or type(value.get("$")) is not str:
        raise OfflineProcessImageError("IR value tag is invalid")
    tag = value["$"]
    if tag == "node":
        _exact_fields(value, {"$", "index"}, "node reference")
        if type(value["index"]) is not int or value["index"] < 0:
            raise OfflineProcessImageError("IR node index is invalid")
        try:
            return nodes[value["index"]]
        except KeyError as exc:
            raise OfflineProcessImageError("IR references a future/unknown node") from exc
    if tag in {"tuple", "list"}:
        _exact_fields(value, {"$", "items"}, f"{tag} literal")
        if type(value["items"]) is not list:
            raise OfflineProcessImageError("IR sequence items are invalid")
        items = [_decode_value(item, nodes) for item in value["items"]]
        return tuple(items) if tag == "tuple" else items
    if tag == "dict":
        _exact_fields(value, {"$", "items"}, "dict literal")
        if type(value["items"]) is not list:
            raise OfflineProcessImageError("IR dictionary items are invalid")
        result = {}
        for pair in value["items"]:
            if type(pair) is not list or len(pair) != 2 or type(pair[0]) is not str:
                raise OfflineProcessImageError("IR dictionary entry is invalid")
            if pair[0] in result:
                raise OfflineProcessImageError("IR dictionary repeats a key")
            result[pair[0]] = _decode_value(pair[1], nodes)
        return result
    if tag == "slice":
        _exact_fields(value, {"$", "start", "stop", "step"}, "slice literal")
        return slice(
            _decode_value(value["start"], nodes),
            _decode_value(value["stop"], nodes),
            _decode_value(value["step"], nodes),
        )
    if tag == "dtype":
        _exact_fields(value, {"$", "name"}, "dtype literal")
        if type(value["name"]) is not str or not value["name"].startswith("torch."):
            raise OfflineProcessImageError("dtype name is invalid")
        dtype = getattr(torch, value["name"][len("torch."):], None)
        if not isinstance(dtype, torch.dtype):
            raise OfflineProcessImageError("dtype is unavailable")
        return dtype
    if tag == "device":
        _exact_fields(value, {"$", "name"}, "device literal")
        try:
            return torch.device(value["name"])
        except (TypeError, RuntimeError) as exc:
            raise OfflineProcessImageError("device literal is invalid") from exc
    if tag == "memory_format":
        _exact_fields(value, {"$", "name"}, "memory-format literal")
        formats = {
            str(candidate): candidate for candidate in (
                torch.contiguous_format, torch.preserve_format,
                torch.channels_last, torch.channels_last_3d,
            )
        }
        try:
            return formats[value["name"]]
        except (KeyError, TypeError) as exc:
            raise OfflineProcessImageError("memory format is unavailable") from exc
    raise OfflineProcessImageError("unknown IR value tag")


def canonical_graph(graph_module: torch.fx.GraphModule) -> dict[str, Any]:
    if not isinstance(graph_module, torch.fx.GraphModule):
        raise OfflineProcessImageError("training graph is not an FX GraphModule")
    rows = []
    node_indexes: dict[torch.fx.Node, int] = {}
    nodes = list(graph_module.graph.nodes)
    if len(nodes) > 100_000:
        raise OfflineProcessImageError("FX graph exceeds the v1 node bound")
    for index, node in enumerate(nodes):
        if node.op not in {"placeholder", "call_function", "output"}:
            raise OfflineProcessImageError(f"FX node kind {node.op!r} is not admitted")
        if node.op == "placeholder":
            target: Any = {"kind": "PLACEHOLDER"}
        elif node.op == "output":
            target = {"kind": "OUTPUT"}
        else:
            target = _target_record(node.target)
        rows.append({
            "op": node.op, "target": target,
            "args": _encode_value(node.args, node_indexes),
            "kwargs": _encode_value(node.kwargs, node_indexes),
        })
        node_indexes[node] = index
    body = {"schema": OFFLINE_GRAPH_SCHEMA, "nodes": rows}
    return {"body": body, "digest": _digest(body)}


def reconstruct_graph(record: Any) -> torch.fx.GraphModule:
    record = _exact_fields(record, {"body", "digest"}, "graph record")
    _require_digest(record["digest"], "graph digest")
    body = _exact_fields(record["body"], {"schema", "nodes"}, "graph body")
    if body["schema"] != OFFLINE_GRAPH_SCHEMA or type(body["nodes"]) is not list:
        raise OfflineProcessImageError("graph schema is unsupported")
    if len(body["nodes"]) > 100_000:
        raise OfflineProcessImageError("FX graph exceeds the v1 node bound")
    if _digest(body) != record["digest"]:
        raise OfflineProcessImageError("graph digest changed")
    graph = torch.fx.Graph()
    nodes: dict[int, torch.fx.Node] = {}
    output_seen = False
    placeholder_count = 0
    for index, row in enumerate(body["nodes"]):
        if output_seen:
            raise OfflineProcessImageError("FX graph has nodes after output")
        row = _exact_fields(row, {"op", "target", "args", "kwargs"}, "FX node")
        args = _decode_value(row["args"], nodes)
        kwargs = _decode_value(row["kwargs"], nodes)
        if type(args) is not tuple or type(kwargs) is not dict:
            raise OfflineProcessImageError("FX node arguments are not canonical")
        if row["op"] == "placeholder":
            target_record = _exact_fields(row["target"], {"kind"}, "placeholder")
            if target_record["kind"] != "PLACEHOLDER" or args or kwargs:
                raise OfflineProcessImageError("placeholder record is invalid")
            if any(node.op != "placeholder" for node in nodes.values()):
                raise OfflineProcessImageError("placeholder appears after computation")
            target = f"arg{placeholder_count}"
            placeholder_count += 1
        elif row["op"] == "call_function":
            target = _resolve_target(row["target"])
        elif row["op"] == "output":
            if output_seen or row["target"] != {"kind": "OUTPUT"} or kwargs:
                raise OfflineProcessImageError("output record is invalid")
            output_seen = True
            target = "output"
        else:
            raise OfflineProcessImageError("FX node operation is unsupported")
        node = graph.create_node(row["op"], target, args, kwargs, name=f"n{index}")
        nodes[index] = node
    if not output_seen:
        raise OfflineProcessImageError("FX graph lacks an output")
    module = torch.fx.GraphModule({}, graph)
    module.graph.lint()
    if canonical_graph(module) != record:
        raise OfflineProcessImageError("FX graph did not round-trip canonically")
    return module


def _tensor_schema(
    *, name: str, role: str, tensor: torch.Tensor, group: int,
    trainable: bool = False,
) -> dict[str, Any]:
    if type(tensor) is not torch.Tensor:
        raise OfflineProcessImageError(f"{name!r} is not a plain Tensor")
    logical_bytes = int(tensor.numel() * tensor.element_size())
    return {
        "name": name, "role": role, "group": group,
        "dtype": str(tensor.dtype), "layout": str(tensor.layout),
        "shape": list(tensor.shape), "stride": list(tensor.stride()),
        "storage_offset": int(tensor.storage_offset()),
        "storage_bytes": int(tensor.untyped_storage().nbytes()),
        "logical_bytes": logical_bytes,
        "requires_grad_schema": bool(trainable),
        "runtime_requires_grad": bool(tensor.requires_grad),
        "conjugate": bool(tensor.is_conj()), "negative": bool(tensor.is_neg()),
    }


def _artifact_manifest_body(manifest: ArtifactManifest) -> dict[str, Any]:
    metadata = json.loads(_canonical(manifest.metadata).decode("utf-8"))
    return {
        "schema": manifest.schema,
        "storages": [asdict(storage) for storage in manifest.storages],
        "tensors": [asdict(tensor) for tensor in manifest.tensors],
        "metadata": metadata,
    }


def _state_schemas(compilation: TrainingCompilation) -> list[dict[str, Any]]:
    complete = compilation.complete_state()
    groups: dict[tuple[str, int], int] = {}
    rows = []
    text_groups: set[int] = set()
    data_groups: set[int] = set()
    trainable = set(compilation.executable.contract.trainable_names)
    for name in sorted(complete):
        tensor = complete[name]
        key = storage_key(tensor)
        if key not in groups:
            groups[key] = len(groups)
        role = "TEXT" if name in compilation.read_only_state else "DATA"
        row = _tensor_schema(
            name=name, role=role, tensor=tensor, group=groups[key],
            trainable=name in trainable,
        )
        rows.append(row)
        (text_groups if role == "TEXT" else data_groups).add(groups[key])
    if text_groups & data_groups:
        raise OfflineProcessImageError("one storage crosses Text and Data roles")
    if len(data_groups) != len(compilation.mutable_state):
        raise OfflineProcessImageError("T3 v1 refuses aliased mutable Data")
    for row in rows:
        if row["role"] == "DATA" and not (
            row["layout"] == "torch.strided"
            and row["storage_offset"] == 0
            and row["logical_bytes"] == row["storage_bytes"]
            and row["stride"] == _contiguous_stride(row["shape"])
        ):
            raise OfflineProcessImageError("T3 v1 Data lacks complete dense coverage")
    projected = {"storages": [{
        "name": row["name"], "kind": row["role"], "group": row["group"],
        "dtype": row["dtype"], "shape": row["shape"],
        "stride": row["stride"], "storage_offset": row["storage_offset"],
        "storage_nbytes": row["storage_bytes"],
    } for row in rows]}
    if _digest(projected) != compilation.executable.contract.state_schema_digest:
        raise OfflineProcessImageError("state schema differs from compiler evidence")
    return rows


def _input_schemas(
    examples: Sequence[torch.Tensor], target: torch.Tensor,
    compilation: TrainingCompilation,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    values = list(examples) + [target]
    state_keys = backing_storage_keys(compilation.complete_state())
    input_keys: set[tuple[str, int]] = set()
    rows = []
    for index, tensor in enumerate(values):
        if type(tensor) is not torch.Tensor:
            raise OfflineProcessImageError("T3 v1 input is not a plain Tensor")
        key_set = backing_storage_keys(tensor)
        if key_set & (state_keys | input_keys):
            raise OfflineProcessImageError("input aliases another admitted storage")
        input_keys.update(key_set)
        if (
            tensor.layout is not torch.strided or tensor.requires_grad
            or tensor.storage_offset() != 0
            or not tensor.is_contiguous()
            or int(tensor.untyped_storage().nbytes())
            != int(tensor.numel() * tensor.element_size())
        ):
            raise OfflineProcessImageError("T3 v1 input is not canonical dense ingress")
        if tensor.is_conj() or tensor.is_neg():
            raise OfflineProcessImageError(
                "T3 v1 input has conjugate/negative metadata"
            )
        rows.append(_tensor_schema(
            name=(f"input[{index}]" if index < len(examples) else "target"),
            role=("EPHEMERAL" if index < len(examples) else "TARGET"),
            tensor=tensor, group=index,
        ))
    return rows[:-1], rows[-1]


def _operator_inventory(*graphs: torch.fx.GraphModule) -> list[dict[str, str]]:
    records = {}
    for graph in graphs:
        for node in graph.graph.nodes:
            if node.op == "call_function":
                record = _target_record(node.target)
                records[(record["kind"], record["name"], record["schema"])] = record
            elif node.op not in {"placeholder", "output"}:
                raise OfflineProcessImageError("graph contains unsupported node effects")
    return [records[key] for key in sorted(records)]


def build_offline_training_process_image(
    *, compilation: TrainingCompilation,
    text_manifest: ArtifactManifest,
    example_inputs: Sequence[torch.Tensor], example_target: torch.Tensor,
    attestation: OfflineAdmissionAttestation,
    resources: OfflineResourceEnvelope,
    placement_plan_digest: str,
    required_placement_capabilities: Sequence[str] = (
        "full_resident", "stable_storage",
    ),
) -> OfflineProcessImagePackage:
    if not isinstance(compilation, TrainingCompilation):
        raise OfflineProcessImageError("training compilation is invalid")
    executable = compilation.executable
    if not isinstance(executable, TrainingStepExecutable):
        raise OfflineProcessImageError("training executable type is invalid")
    if executable.contract.mode != "TRAINING_STEP":
        raise OfflineProcessImageError("program mode is not training")
    if executable.contract.rng_policy != "NONE":
        raise OfflineProcessImageError("RNG policy is not admitted")
    if set(required_placement_capabilities) != {"full_resident", "stable_storage"}:
        raise OfflineProcessImageError("T3 v1 requires full-resident stable storage")
    _require_digest(placement_plan_digest, "placement plan")
    offered = ArtifactManifest.build(
        compilation.read_only_state, metadata=text_manifest.metadata,
    )
    if offered.digest != text_manifest.digest:
        raise OfflineProcessImageError("Text state differs from its manifest")
    if set(compilation.read_only_state) != set(executable.contract.read_only_names):
        raise OfflineProcessImageError("Text names differ from compiler evidence")
    if set(compilation.mutable_state) != set(executable.contract.data_names):
        raise OfflineProcessImageError("Data names differ from compiler evidence")
    trainable_dtypes = {
        compilation.mutable_state[name].dtype
        for name in executable.contract.trainable_names
    }
    if len(trainable_dtypes) != 1:
        raise OfflineProcessImageError(
            "T3 v1 requires one optimizer dtype specialization"
        )
    state_rows = _state_schemas(compilation)
    input_rows, target_row = _input_schemas(
        tuple(example_inputs), example_target, compilation,
    )
    joint = canonical_graph(executable._joint_graph)
    optimizer_graph = canonical_graph(executable._optimizer_graph)
    operator_inventory = _operator_inventory(
        executable._joint_graph, executable._optimizer_graph,
    )
    graph_arguments = [
        *(compilation.complete_state()[name].detach()
          for name in executable.contract.parameter_names),
        *(compilation.complete_state()[name].detach()
          for name in executable.contract.buffer_names),
        *(value.detach() for value in example_inputs),
        example_target.detach(),
    ]
    with torch.no_grad():
        raw_outputs = executable._joint_graph(*graph_arguments)
    output_values = tuple(raw_outputs) if isinstance(raw_outputs, (tuple, list)) else (raw_outputs,)
    if len(output_values) != len(executable._output_names):
        raise OfflineProcessImageError("joint output signature changed during packaging")
    output_by_name = dict(zip(executable._output_names, output_values))
    loss_value = output_by_name[executable._loss_output_name]
    output_ids = {
        name: f"o{index}" for index, name in enumerate(executable._output_names)
    }
    placeholder_abi = [
        *({"role": "PARAMETER", "binding": name}
          for name in executable.contract.parameter_names),
        *({"role": "BUFFER", "binding": name}
          for name in executable.contract.buffer_names),
        *({"role": "INPUT", "binding": f"input[{index}]"}
          for index in range(len(example_inputs))),
        {"role": "TARGET", "binding": "target"},
    ]
    output_abi = []
    for original_name, output_id in output_ids.items():
        if original_name == executable._loss_output_name:
            semantic_role, state_binding = "LOSS", "loss"
        elif original_name in executable._mutation_output_to_name:
            semantic_role = "MUTATION"
            state_binding = executable._mutation_output_to_name[original_name]
        elif original_name in executable._gradient_output_to_name:
            semantic_role = "GRADIENT"
            state_binding = executable._gradient_output_to_name[original_name]
        else:
            raise OfflineProcessImageError("joint output lacks a semantic role")
        output_abi.append({
            "id": output_id, "semantic_role": semantic_role,
            "binding": state_binding,
            "tensor": _tensor_schema(
                name=output_id, role="OUTPUT",
                tensor=output_by_name[original_name].detach(), group=len(output_abi),
            ),
        })
    compiler_evidence = asdict(executable.contract)
    compiler_evidence["input_specs"] = [
        asdict(value) for value in executable.contract.input_specs
    ]
    compiler_evidence["target_spec"] = asdict(executable.contract.target_spec)
    contract = dict(compiler_evidence)
    # Receiver/runtime compatibility is variant identity, not portable program
    # meaning. Keeping it out of the semantic body makes CPU and CUDA captures
    # share a semantic identity while still refusing the wrong executable form.
    for derivation_evidence in (
        "identity_digest", "joint_graph_digest", "optimizer_graph_digest",
        "canonical_joint_graph_digest", "canonical_optimizer_graph_digest",
        "aot_adapter_digest", "selective_oracle_digest",
        "capture_runtime_digest", "capsule_guard_digest", "capsule_topology_digest",
    ):
        del contract[derivation_evidence]
    semantic = {
        "kind": OfflineProgramKind.DETERMINISTIC_TRAINING_STEP.value,
        "training_contract": contract,
        "graphs": {"joint": joint, "optimizer": optimizer_graph},
        "state_schema": state_rows,
        "inputs": input_rows, "target": target_row,
        "operator_inventory": operator_inventory,
        "placeholder_abi": placeholder_abi,
        "output_abi": output_abi,
        "execution_binding": {
            "output_names": [output_ids[name] for name in executable._output_names],
            "mutation_output_to_name": {
                output_ids[key]: value
                for key, value in executable._mutation_output_to_name.items()
            },
            "gradient_output_to_name": {
                output_ids[key]: value
                for key, value in executable._gradient_output_to_name.items()
            },
            "loss_output_name": output_ids[executable._loss_output_name],
        },
        "public_outputs": [
            _tensor_schema(
                name="loss", role="OUTPUT", tensor=loss_value.detach(), group=0,
            )
        ],
        "text_bindings": sorted(compilation.read_only_state),
        "data_bindings": sorted(compilation.mutable_state),
        "policies": {
            "mode": "TRAINING_STEP", "rng": "NONE", "amp": "DISABLED",
            "stream": "CURRENT_STREAM_ONLY_NO_SIDE_STREAMS",
            "effects": "ATEN_GRAPH_ONLY_ADMIN_ATTESTED_NO_EXTERNAL_EFFECTS",
            "numerical": "NATIVE_ALLOWED_REDUCTION_ORDER_WITH_DECLARED_TOLERANCE",
            "receipt": "CPU_MATERIALIZED_BOUNDED_NO_STORAGE_ALIAS",
        },
        "attestation": asdict(attestation),
    }
    semantic_digest = _digest(semantic)
    known = {
        "text_bytes": sum(storage.nbytes for storage in text_manifest.storages),
        "committed_data_bytes": sum(
            row["storage_bytes"] for row in state_rows if row["role"] == "DATA"
        ),
        "candidate_data_bytes": sum(
            row["storage_bytes"] for row in state_rows if row["role"] == "DATA"
        ),
        "ingress_bytes": sum(row["storage_bytes"] for row in input_rows)
        + target_row["storage_bytes"],
        "public_output_bytes": int(loss_value.untyped_storage().nbytes()),
        **asdict(resources),
    }
    variant = {
        "semantic_program_digest": semantic_digest,
        "compatibility": {
            "torch_version": str(torch.__version__),
            "torch_git_version": str(torch.version.git_version or "UNKNOWN"),
            "compiler_evidence": compiler_evidence,
            "compiler_evidence_digest": _digest(compiler_evidence),
            "compiler_evidence_status": "UNVERIFIED_DERIVATION_CLAIM",
            "decompositions": "EMPTY_V1",
        },
        "placement": {
            "manifest_digest": text_manifest.digest,
            "plan_digest": placement_plan_digest,
            "required_capabilities": sorted(set(required_placement_capabilities)),
        },
        "resources": known,
        "workspace_status": (
            "UNRESOLVED" if resources.workspace_bound_bytes is None else "BOUNDED_EVIDENCE"
        ),
        # T3 is non-routable even when every static bound is supplied.
        "execution_eligible": False,
    }
    variant_digest = _digest(variant)
    unsigned = {
        "schema": OFFLINE_PROCESS_IMAGE_SCHEMA,
        "state": OFFLINE_TERMINAL_STATE,
        "manifest_digest": text_manifest.digest,
        "text_manifest": _artifact_manifest_body(text_manifest),
        "placement_plan_digest": placement_plan_digest,
        "program": {
            "kind": OfflineProgramKind.DETERMINISTIC_TRAINING_STEP.value,
            "semantic": semantic, "semantic_digest": semantic_digest,
            "variant": variant, "variant_digest": variant_digest,
        },
    }
    root = dict(unsigned)
    root["package_digest"] = _digest(unsigned)
    return load_offline_process_image_package(
        _canonical(root), expected_package_digest=root["package_digest"],
    )


def load_offline_process_image_package(
    payload: bytes, *, expected_package_digest: str,
) -> OfflineProcessImagePackage:
    _require_digest(expected_package_digest, "expected package")
    root = _strict_load(payload)
    _exact_fields(root, {
        "schema", "state", "manifest_digest", "placement_plan_digest",
        "text_manifest", "program", "package_digest",
    }, "package")
    if root["schema"] != OFFLINE_PROCESS_IMAGE_SCHEMA:
        raise OfflineProcessImageError("offline package schema is unsupported")
    if root["state"] != OFFLINE_TERMINAL_STATE:
        raise OfflineProcessImageError("offline package became routable")
    _require_digest(root["manifest_digest"], "manifest")
    manifest = _validate_artifact_manifest(
        root["text_manifest"], root["manifest_digest"],
    )
    _require_digest(root["placement_plan_digest"], "placement plan")
    _require_digest(root["package_digest"], "package")
    if root["package_digest"] != expected_package_digest:
        raise OfflineProcessImageError(
            "package is not the image selected by the admission record"
        )
    program = _exact_fields(root["program"], {
        "kind", "semantic", "semantic_digest", "variant", "variant_digest",
    }, "program")
    if program["kind"] != OfflineProgramKind.DETERMINISTIC_TRAINING_STEP.value:
        raise OfflineProcessImageError("program kind is not implemented in T3 v1")
    _require_digest(program["semantic_digest"], "semantic program")
    _require_digest(program["variant_digest"], "executable variant")
    if _digest(program["semantic"]) != program["semantic_digest"]:
        raise OfflineProcessImageError("semantic program digest changed")
    if _digest(program["variant"]) != program["variant_digest"]:
        raise OfflineProcessImageError("executable variant digest changed")
    if program["variant"].get("semantic_program_digest") != program["semantic_digest"]:
        raise OfflineProcessImageError("variant belongs to another semantic program")
    if program["variant"].get("execution_eligible") is not False:
        raise OfflineProcessImageError("T3 package illegally enables execution")
    _validate_training_semantic(
        program["semantic"], root["manifest_digest"], manifest,
    )
    _validate_variant(
        program["variant"], program["semantic_digest"], program["semantic"],
        root["manifest_digest"], root["placement_plan_digest"], manifest,
    )
    graphs = program["semantic"].get("graphs")
    if type(graphs) is not dict or set(graphs) != {"joint", "optimizer"}:
        raise OfflineProcessImageError("training graphs differ from schema")
    reconstruct_graph(graphs["joint"])
    reconstruct_graph(graphs["optimizer"])
    unsigned = dict(root)
    del unsigned["package_digest"]
    if _digest(unsigned) != root["package_digest"]:
        raise OfflineProcessImageError("outer package digest changed")
    return OfflineProcessImagePackage(
        canonical_bytes=payload, package_digest=root["package_digest"],
        semantic_program_digest=program["semantic_digest"],
        executable_variant_digest=program["variant_digest"],
        manifest_digest=root["manifest_digest"], state=root["state"],
    )


def _expect_string_list(value: Any, field: str) -> list[str]:
    if type(value) is not list or any(type(item) is not str or not item for item in value):
        raise OfflineProcessImageError(f"{field} must be a string list")
    return value


def _contiguous_stride(shape: Sequence[int]) -> list[int]:
    stride = 1
    result = [0] * len(shape)
    for index in range(len(shape) - 1, -1, -1):
        result[index] = stride
        stride *= max(int(shape[index]), 1)
        if stride > MAX_TENSOR_BYTES:
            raise OfflineProcessImageError("tensor shape product exceeds the v1 bound")
    return result


def _validate_view_bounds(row: Mapping[str, Any], element_size: int) -> None:
    if row["storage_bytes"] % element_size:
        raise OfflineProcessImageError("storage bytes are not dtype-aligned")
    elements = row["storage_bytes"] // element_size
    if any(item < 0 for item in row["stride"]):
        raise OfflineProcessImageError("negative tensor strides are unsupported")
    if row["logical_bytes"] == 0:
        if row["storage_offset"] > elements:
            raise OfflineProcessImageError("empty tensor offset exceeds backing storage")
        return
    maximum = row["storage_offset"]
    for dimension, stride in zip(row["shape"], row["stride"]):
        maximum += (dimension - 1) * stride
        if maximum >= elements:
            raise OfflineProcessImageError("tensor view exceeds backing storage")


def _validate_artifact_manifest(value: Any, expected_digest: str) -> dict[str, Any]:
    manifest = _exact_fields(
        value, {"schema", "storages", "tensors", "metadata"}, "Text manifest",
    )
    if manifest["schema"] != "djinn.artifact-manifest/v1":
        raise OfflineProcessImageError("Text manifest schema is unsupported")
    if _digest(manifest) != expected_digest:
        raise OfflineProcessImageError("Text manifest digest changed")
    if type(manifest["storages"]) is not list or not manifest["storages"]:
        raise OfflineProcessImageError("Text manifest storage table is invalid")
    storage_bytes: dict[str, int] = {}
    for index, value in enumerate(manifest["storages"]):
        storage = _exact_fields(
            value, {"storage_id", "nbytes", "payload_sha256"}, "Text storage",
        )
        if storage["storage_id"] != f"s{index}":
            raise OfflineProcessImageError("Text storage IDs are not canonical")
        if type(storage["nbytes"]) is not int or not 0 <= storage["nbytes"] <= MAX_TENSOR_BYTES:
            raise OfflineProcessImageError("Text storage size is invalid")
        _require_digest(storage["payload_sha256"], "Text storage payload")
        storage_bytes[storage["storage_id"]] = storage["nbytes"]
    if type(manifest["tensors"]) is not list or not manifest["tensors"]:
        raise OfflineProcessImageError("Text manifest tensor table is invalid")
    names = []
    for value in manifest["tensors"]:
        tensor = _exact_fields(value, {
            "name", "storage_id", "dtype", "shape", "stride", "storage_offset",
            "requires_grad",
        }, "Text manifest tensor")
        if tensor["storage_id"] not in storage_bytes:
            raise OfflineProcessImageError("Text tensor names unknown storage")
        row = {
            "name": tensor["name"], "role": "TEXT", "group": 0,
            "dtype": tensor["dtype"], "layout": "torch.strided",
            "shape": tensor["shape"], "stride": tensor["stride"],
            "storage_offset": tensor["storage_offset"],
            "storage_bytes": storage_bytes[tensor["storage_id"]],
            "logical_bytes": 0, "requires_grad_schema": tensor["requires_grad"],
            "runtime_requires_grad": False, "conjugate": False, "negative": False,
        }
        dtype = getattr(torch, str(tensor["dtype"])[len("torch."):], None)
        if (
            not isinstance(dtype, torch.dtype) or type(tensor["shape"]) is not list
            or any(type(item) is not int for item in tensor["shape"])
            or len(tensor["shape"]) > MAX_TENSOR_RANK
            or any(item < 0 or item > MAX_TENSOR_DIMENSION for item in tensor["shape"])
        ):
            raise OfflineProcessImageError("Text tensor dtype/shape is invalid")
        row["logical_bytes"] = math.prod(tensor["shape"]) * torch.empty(
            (), dtype=dtype,
        ).element_size()
        _validate_tensor_row(row, "TEXT")
        names.append(tensor["name"])
    if names != sorted(names) or len(names) != len(set(names)):
        raise OfflineProcessImageError("Text manifest names are not canonical")
    first_used_storages: list[str] = []
    for tensor in manifest["tensors"]:
        storage_id = tensor["storage_id"]
        if storage_id not in first_used_storages:
            if storage_id != f"s{len(first_used_storages)}":
                raise OfflineProcessImageError(
                    "Text storage first-use order is not canonical"
                )
            first_used_storages.append(storage_id)
    if set(first_used_storages) != set(storage_bytes):
        raise OfflineProcessImageError("Text manifest contains an unreferenced storage")
    if type(manifest["metadata"]) is not dict:
        raise OfflineProcessImageError("Text manifest metadata is invalid")
    return manifest


def _validate_tensor_row(value: Any, role: str | None = None) -> dict[str, Any]:
    row = _exact_fields(value, {
        "name", "role", "group", "dtype", "layout", "shape", "stride",
        "storage_offset", "storage_bytes", "logical_bytes",
        "requires_grad_schema", "runtime_requires_grad", "conjugate", "negative",
    }, "tensor schema")
    if role is not None and row["role"] != role:
        raise OfflineProcessImageError("tensor role differs from schema")
    if type(row["name"]) is not str or not row["name"]:
        raise OfflineProcessImageError("tensor schema name is invalid")
    if row["role"] not in {"TEXT", "DATA", "EPHEMERAL", "TARGET", "OUTPUT"}:
        raise OfflineProcessImageError("tensor role is unsupported")
    if type(row["group"]) is not int or row["group"] < 0:
        raise OfflineProcessImageError("tensor role/group is invalid")
    if type(row["dtype"]) is not str or not row["dtype"].startswith("torch."):
        raise OfflineProcessImageError("tensor dtype is invalid")
    dtype = getattr(torch, row["dtype"][len("torch."):], None)
    if not isinstance(dtype, torch.dtype):
        raise OfflineProcessImageError("tensor dtype is unavailable")
    if row["layout"] != "torch.strided":
        raise OfflineProcessImageError("only strided tensor schemas are admitted")
    for name in ("shape", "stride"):
        if type(row[name]) is not list or any(type(item) is not int for item in row[name]):
            raise OfflineProcessImageError(f"tensor {name} is invalid")
    if (
        len(row["shape"]) != len(row["stride"])
        or len(row["shape"]) > MAX_TENSOR_RANK
        or any(item < 0 or item > MAX_TENSOR_DIMENSION for item in row["shape"])
    ):
        raise OfflineProcessImageError("tensor rank or dimension is invalid")
    for name in ("storage_offset", "storage_bytes", "logical_bytes"):
        if type(row[name]) is not int or row[name] < 0:
            raise OfflineProcessImageError(f"tensor {name} is invalid")
    for name in ("requires_grad_schema", "runtime_requires_grad", "conjugate", "negative"):
        if type(row[name]) is not bool:
            raise OfflineProcessImageError(f"tensor {name} is invalid")
    element_size = torch.empty((), dtype=dtype).element_size()
    logical = math.prod(row["shape"]) * element_size
    if logical > MAX_TENSOR_BYTES:
        raise OfflineProcessImageError("tensor logical bytes exceed the v1 bound")
    if row["logical_bytes"] != logical or row["runtime_requires_grad"]:
        raise OfflineProcessImageError("tensor physical/runtime schema is inconsistent")
    if row["conjugate"] or row["negative"]:
        raise OfflineProcessImageError("conjugate/negative tensors are not admitted")
    _validate_view_bounds(row, element_size)
    if row["role"] in {"DATA", "EPHEMERAL", "TARGET", "OUTPUT"}:
        expected_stride = _contiguous_stride(row["shape"])
        if (
            row["storage_offset"] != 0 or row["storage_bytes"] != logical
            or row["stride"] != expected_stride
        ):
            raise OfflineProcessImageError("dense tensor coverage is inconsistent")
    return row


def _validate_training_semantic(
    value: Any, manifest_digest: str, manifest: Mapping[str, Any],
) -> None:
    semantic = _exact_fields(value, {
        "kind", "training_contract", "graphs", "state_schema", "inputs",
        "target", "operator_inventory", "text_bindings", "data_bindings",
        "placeholder_abi", "execution_binding", "public_outputs", "policies",
        "output_abi", "attestation",
    }, "training semantic program")
    if semantic["kind"] != OfflineProgramKind.DETERMINISTIC_TRAINING_STEP.value:
        raise OfflineProcessImageError("semantic program kind changed")
    contract = _exact_fields(semantic["training_contract"], {
        "state_schema_digest",
        "loss_identity_digest", "optimizer_identity_digest", "parameter_names", "buffer_names",
        "trainable_names", "mutation_names", "read_only_names", "data_names",
        "user_input_arity", "input_specs", "target_spec", "execution_form",
        "mode", "rng_policy", "external_effect_policy", "loss_kind",
        "loss_reduction", "optimizer_kind", "optimizer_learning_rate",
    }, "training compiler contract")
    for name in (
        "state_schema_digest", "loss_identity_digest", "optimizer_identity_digest",
    ):
        _require_digest(contract[name], f"contract {name}")
    for name in (
        "parameter_names", "buffer_names", "trainable_names", "mutation_names",
        "read_only_names", "data_names",
    ):
        values = _expect_string_list(contract[name], f"contract {name}")
        if len(values) != len(set(values)):
            raise OfflineProcessImageError(f"contract {name} repeats a name")
    if (
        contract["mode"] != "TRAINING_STEP" or contract["rng_policy"] != "NONE"
        or contract["external_effect_policy"]
        != "ADMIN_ATTESTED_NO_EXTERNAL_EFFECTS"
    ):
        raise OfflineProcessImageError("compiler semantic policy is unsupported")
    if (
        contract["loss_kind"] != "FUNCTIONAL_CROSS_ENTROPY_V1"
        or contract["loss_reduction"] != "mean"
        or contract["optimizer_kind"] != "FUNCTIONAL_SGD_STATELESS_V1"
        or type(contract["optimizer_learning_rate"]) is not float
        or not math.isfinite(contract["optimizer_learning_rate"])
        or contract["optimizer_learning_rate"] <= 0
    ):
        raise OfflineProcessImageError("registered training semantics changed")
    if contract["loss_identity_digest"] != _digest({
        "kind": "functional_cross_entropy/v1", "reduction": "mean",
    }):
        raise OfflineProcessImageError("registered loss identity changed")
    if contract["optimizer_identity_digest"] != _digest({
        "kind": "functional_sgd/v1",
        "learning_rate": contract["optimizer_learning_rate"],
        "optimizer_state": "empty",
    }):
        raise OfflineProcessImageError("registered optimizer identity changed")
    graphs = _exact_fields(semantic["graphs"], {"joint", "optimizer"}, "graphs")
    reconstruct_graph(graphs["joint"])
    optimizer_module = reconstruct_graph(graphs["optimizer"])
    optimizer_nodes = list(optimizer_module.graph.nodes)
    if (
        len(optimizer_nodes) != 5
        or [node.op for node in optimizer_nodes]
        != ["placeholder", "placeholder", "call_function", "call_function", "output"]
        or optimizer_nodes[2].target is not torch.ops.aten.mul.Tensor
        or optimizer_nodes[3].target is not torch.ops.aten.sub.Tensor
        or optimizer_nodes[2].args != (
            optimizer_nodes[1], contract["optimizer_learning_rate"],
        )
        or optimizer_nodes[3].args != (optimizer_nodes[0], optimizer_nodes[2])
        or optimizer_nodes[4].args != (optimizer_nodes[3],)
    ):
        raise OfflineProcessImageError("optimizer IR differs from registered SGD semantics")
    rows = semantic["state_schema"]
    if type(rows) is not list or not rows:
        raise OfflineProcessImageError("state schema is empty or invalid")
    checked_rows = [_validate_tensor_row(row) for row in rows]
    names = [row["name"] for row in checked_rows]
    if names != sorted(names) or len(names) != len(set(names)):
        raise OfflineProcessImageError("state names are not canonical")
    first_seen_groups: list[int] = []
    for row in checked_rows:
        if row["group"] not in first_seen_groups:
            if row["group"] != len(first_seen_groups):
                raise OfflineProcessImageError("state alias groups are not canonical")
            first_seen_groups.append(row["group"])
    text = _expect_string_list(semantic["text_bindings"], "Text bindings")
    data = _expect_string_list(semantic["data_bindings"], "Data bindings")
    if text != sorted(text) or data != sorted(data) or set(text) & set(data):
        raise OfflineProcessImageError("state bindings are not canonical")
    role_names = {
        "TEXT": {row["name"] for row in checked_rows if row["role"] == "TEXT"},
        "DATA": {row["name"] for row in checked_rows if row["role"] == "DATA"},
    }
    if set(text) != role_names["TEXT"] or set(data) != role_names["DATA"]:
        raise OfflineProcessImageError("state role incidence changed")
    if role_names["TEXT"] | role_names["DATA"] != set(names):
        raise OfflineProcessImageError("state roles do not cover every tensor")
    if set(contract["read_only_names"]) != set(text) or set(contract["data_names"]) != set(data):
        raise OfflineProcessImageError("contract/state bindings differ")
    parameters = set(contract["parameter_names"])
    buffers = set(contract["buffer_names"])
    if parameters & buffers or parameters | buffers != set(names):
        raise OfflineProcessImageError("parameter/buffer coverage differs from state")
    if (
        set(contract["trainable_names"]) | set(contract["mutation_names"]) != set(data)
        or set(contract["trainable_names"]) & set(contract["mutation_names"])
    ):
        raise OfflineProcessImageError("mutable successor partition is inconsistent")
    if not set(contract["trainable_names"]).issubset(parameters):
        raise OfflineProcessImageError("trainable state is not a parameter")
    if not set(contract["mutation_names"]).issubset(buffers):
        raise OfflineProcessImageError("mutated state is not a buffer")
    for row in checked_rows:
        if row["requires_grad_schema"] != (row["name"] in contract["trainable_names"]):
            raise OfflineProcessImageError("state trainability differs from contract")
    groups_by_role = {
        role: {row["group"] for row in checked_rows if row["role"] == role}
        for role in ("TEXT", "DATA")
    }
    if groups_by_role["TEXT"] & groups_by_role["DATA"]:
        raise OfflineProcessImageError("a state alias group crosses Text/Data")
    if len(groups_by_role["DATA"]) != len(data):
        raise OfflineProcessImageError("mutable Data aliases in T3 v1")
    projected = {"storages": [{
        "name": row["name"], "kind": row["role"], "group": row["group"],
        "dtype": row["dtype"], "shape": row["shape"], "stride": row["stride"],
        "storage_offset": row["storage_offset"],
        "storage_nbytes": row["storage_bytes"],
    } for row in checked_rows]}
    if _digest(projected) != contract["state_schema_digest"]:
        raise OfflineProcessImageError("state schema evidence changed")
    manifest_tensors = {row["name"]: row for row in manifest["tensors"]}
    manifest_storage = {
        row["storage_id"]: row for row in manifest["storages"]
    }
    text_group_to_storage: dict[int, str] = {}
    text_storage_to_group: dict[str, int] = {}
    for row in checked_rows:
        if row["role"] != "TEXT":
            continue
        try:
            descriptor = manifest_tensors[row["name"]]
            storage = manifest_storage[descriptor["storage_id"]]
        except KeyError as exc:
            raise OfflineProcessImageError("Text state is absent from manifest") from exc
        expected = {
            "dtype": descriptor["dtype"], "shape": descriptor["shape"],
            "stride": descriptor["stride"],
            "storage_offset": descriptor["storage_offset"],
            "storage_bytes": storage["nbytes"],
            "requires_grad_schema": descriptor["requires_grad"],
        }
        if any(row[key] != item for key, item in expected.items()):
            raise OfflineProcessImageError("Text state differs from manifest descriptor")
        prior = text_group_to_storage.setdefault(row["group"], descriptor["storage_id"])
        if prior != descriptor["storage_id"]:
            raise OfflineProcessImageError("Text alias group merges manifest storages")
        prior_group = text_storage_to_group.setdefault(
            descriptor["storage_id"], row["group"],
        )
        if prior_group != row["group"]:
            raise OfflineProcessImageError("one Text storage was split into alias groups")
    if set(manifest_tensors) != set(text):
        raise OfflineProcessImageError("Text manifest incidence differs from program")
    inputs = semantic["inputs"]
    if type(inputs) is not list or len(inputs) != contract["user_input_arity"]:
        raise OfflineProcessImageError("input arity differs from contract")
    for index, row in enumerate(inputs):
        checked_input = _validate_tensor_row(row, "EPHEMERAL")
        if checked_input["group"] != index or checked_input["name"] != f"input[{index}]":
            raise OfflineProcessImageError("input alias identity is not canonical")
    target = _validate_tensor_row(semantic["target"], "TARGET")
    if target["group"] != len(inputs) or target["name"] != "target":
        raise OfflineProcessImageError("target alias identity is not canonical")
    if type(contract["input_specs"]) is not list or len(contract["input_specs"]) != len(inputs):
        raise OfflineProcessImageError("compiler input specs are invalid")
    for spec, row in zip(contract["input_specs"], inputs):
        spec = _exact_fields(spec, {"dtype", "shape", "stride"}, "input spec")
        if spec != {key: row[key] for key in ("dtype", "shape", "stride")}:
            raise OfflineProcessImageError("input schema differs from compiler guard")
    target_spec = _exact_fields(
        contract["target_spec"], {"dtype", "shape", "stride"}, "target spec",
    )
    if target_spec != {key: target[key] for key in ("dtype", "shape", "stride")}:
        raise OfflineProcessImageError("target schema differs from compiler guard")
    inventory = semantic["operator_inventory"]
    if type(inventory) is not list:
        raise OfflineProcessImageError("operator inventory is invalid")
    resolved = [_resolve_target(row) for row in inventory]
    if [_target_record(item) for item in resolved] != inventory:
        raise OfflineProcessImageError("operator inventory is not canonical")
    graph_inventory = _operator_inventory(
        reconstruct_graph(graphs["joint"]), reconstruct_graph(graphs["optimizer"]),
    )
    if graph_inventory != inventory:
        raise OfflineProcessImageError("operator inventory differs from graphs")
    placeholder_abi = semantic["placeholder_abi"]
    if type(placeholder_abi) is not list:
        raise OfflineProcessImageError("placeholder ABI is invalid")
    expected_abi = [
        *({"role": "PARAMETER", "binding": name} for name in contract["parameter_names"]),
        *({"role": "BUFFER", "binding": name} for name in contract["buffer_names"]),
        *({"role": "INPUT", "binding": f"input[{index}]"}
          for index in range(contract["user_input_arity"])),
        {"role": "TARGET", "binding": "target"},
    ]
    if placeholder_abi != expected_abi:
        raise OfflineProcessImageError("placeholder ABI differs from compiler contract")
    joint_module = reconstruct_graph(graphs["joint"])
    placeholder_count = sum(
        node.op == "placeholder" for node in joint_module.graph.nodes
    )
    if placeholder_count != len(placeholder_abi):
        raise OfflineProcessImageError("joint placeholder arity differs from ABI")
    binding = _exact_fields(semantic["execution_binding"], {
        "output_names", "mutation_output_to_name", "gradient_output_to_name",
        "loss_output_name",
    }, "execution binding")
    output_names = _expect_string_list(binding["output_names"], "joint output names")
    if len(output_names) != len(set(output_names)):
        raise OfflineProcessImageError("joint output names repeat")
    expected_output_ids = [f"o{index}" for index in range(len(output_names))]
    if output_names != expected_output_ids:
        raise OfflineProcessImageError("joint output identifiers are not canonical")
    joint_output = next(
        node for node in joint_module.graph.nodes if node.op == "output"
    )
    graph_outputs = joint_output.args[0]
    if not isinstance(graph_outputs, (tuple, list)):
        graph_outputs = (graph_outputs,)
    if len(graph_outputs) != len(output_names) or any(
        not isinstance(item, torch.fx.Node) for item in graph_outputs
    ):
        raise OfflineProcessImageError("joint output arity differs from binding")
    for map_name in ("mutation_output_to_name", "gradient_output_to_name"):
        mapping = binding[map_name]
        if type(mapping) is not dict or any(
            type(key) is not str or type(item) is not str
            for key, item in mapping.items()
        ):
            raise OfflineProcessImageError(f"{map_name} is invalid")
        if not set(mapping).issubset(output_names):
            raise OfflineProcessImageError(f"{map_name} names unknown outputs")
    if binding["loss_output_name"] not in output_names:
        raise OfflineProcessImageError("loss output is unknown")
    output_partitions = [
        set(binding["mutation_output_to_name"]),
        set(binding["gradient_output_to_name"]),
        {binding["loss_output_name"]},
    ]
    if (
        any(output_partitions[i] & output_partitions[j]
            for i in range(3) for j in range(i + 1, 3))
        or set().union(*output_partitions) != set(output_names)
    ):
        raise OfflineProcessImageError("joint output partition is incomplete or overlapping")
    output_abi = semantic["output_abi"]
    if type(output_abi) is not list or len(output_abi) != len(output_names):
        raise OfflineProcessImageError("joint output ABI is invalid")
    state_by_name = {row["name"]: row for row in checked_rows}
    derived_mutations = {}
    derived_gradients = {}
    derived_loss = None
    loss_abi_tensor = None
    for index, value in enumerate(output_abi):
        row = _exact_fields(
            value, {"id", "semantic_role", "binding", "tensor"}, "output ABI row",
        )
        if row["id"] != f"o{index}" or type(row["binding"]) is not str:
            raise OfflineProcessImageError("output ABI identity is not canonical")
        tensor = _validate_tensor_row(row["tensor"], "OUTPUT")
        if tensor["name"] != row["id"] or tensor["group"] != index:
            raise OfflineProcessImageError("output tensor ABI is not canonical")
        if row["semantic_role"] == "LOSS":
            if derived_loss is not None or row["binding"] != "loss":
                raise OfflineProcessImageError("loss output ABI is invalid")
            derived_loss = row["id"]
            loss_abi_tensor = tensor
        elif row["semantic_role"] in {"MUTATION", "GRADIENT"}:
            if row["binding"] not in state_by_name:
                raise OfflineProcessImageError("output ABI names unknown state")
            state_row = state_by_name[row["binding"]]
            for field in ("dtype", "shape", "logical_bytes"):
                if tensor[field] != state_row[field]:
                    raise OfflineProcessImageError("output ABI differs from state schema")
            destination = (
                derived_mutations if row["semantic_role"] == "MUTATION"
                else derived_gradients
            )
            destination[row["id"]] = row["binding"]
        else:
            raise OfflineProcessImageError("output semantic role is unsupported")
    if (
        derived_mutations != binding["mutation_output_to_name"]
        or derived_gradients != binding["gradient_output_to_name"]
        or derived_loss != binding["loss_output_name"]
    ):
        raise OfflineProcessImageError("execution binding differs from output ABI")
    mutation_values = list(binding["mutation_output_to_name"].values())
    gradient_values = list(binding["gradient_output_to_name"].values())
    if (
        len(mutation_values) != len(contract["mutation_names"])
        or len(set(mutation_values)) != len(mutation_values)
        or set(mutation_values) != set(contract["mutation_names"])
    ):
        raise OfflineProcessImageError("mutation binding differs from contract")
    if (
        len(gradient_values) != len(contract["trainable_names"])
        or len(set(gradient_values)) != len(gradient_values)
        or set(gradient_values) != set(contract["trainable_names"])
    ):
        raise OfflineProcessImageError("gradient binding differs from contract")
    public_outputs = semantic["public_outputs"]
    if type(public_outputs) is not list or len(public_outputs) != 1:
        raise OfflineProcessImageError("public output schema is invalid")
    public = _validate_tensor_row(public_outputs[0], "OUTPUT")
    if public["name"] != "loss" or public["requires_grad_schema"]:
        raise OfflineProcessImageError("public loss schema is invalid")
    if loss_abi_tensor is None or any(
        public[field] != loss_abi_tensor[field]
        for field in (
            "dtype", "layout", "shape", "stride", "storage_offset",
            "storage_bytes", "logical_bytes", "requires_grad_schema",
            "runtime_requires_grad", "conjugate", "negative",
        )
    ):
        raise OfflineProcessImageError("public loss differs from joint loss ABI")
    loss_dtype = getattr(torch, public["dtype"][len("torch."):])
    if public["shape"] != [] or not loss_dtype.is_floating_point:
        raise OfflineProcessImageError("registered mean loss must be a floating scalar")
    policies = _exact_fields(semantic["policies"], {
        "mode", "rng", "amp", "stream", "effects", "numerical", "receipt",
    }, "semantic policies")
    if policies != {
        "mode": "TRAINING_STEP", "rng": "NONE", "amp": "DISABLED",
        "stream": "CURRENT_STREAM_ONLY_NO_SIDE_STREAMS",
        "effects": "ATEN_GRAPH_ONLY_ADMIN_ATTESTED_NO_EXTERNAL_EFFECTS",
        "numerical": "NATIVE_ALLOWED_REDUCTION_ORDER_WITH_DECLARED_TOLERANCE",
        "receipt": "CPU_MATERIALIZED_BOUNDED_NO_STORAGE_ALIAS",
    }:
        raise OfflineProcessImageError("semantic policy is unsupported")
    attestation = _exact_fields(
        semantic["attestation"], {
            "issuer", "evidence_digest", "policy_digest", "verification_status",
        },
        "attestation",
    )
    OfflineAdmissionAttestation(**attestation)
    del manifest_digest  # Bound by variant and outer package; manifest checked above.


def _validate_variant(
    value: Any, semantic_digest: str, semantic: Mapping[str, Any], manifest_digest: str,
    placement_plan_digest: str, manifest: Mapping[str, Any],
) -> None:
    variant = _exact_fields(value, {
        "semantic_program_digest", "compatibility", "placement", "resources",
        "workspace_status", "execution_eligible",
    }, "executable variant")
    if variant["semantic_program_digest"] != semantic_digest:
        raise OfflineProcessImageError("variant semantic identity changed")
    compatibility = _exact_fields(variant["compatibility"], {
        "torch_version", "torch_git_version", "compiler_evidence",
        "compiler_evidence_digest", "compiler_evidence_status", "decompositions",
    }, "variant compatibility")
    if (
        type(compatibility["torch_version"]) is not str
        or not compatibility["torch_version"]
        or type(compatibility["torch_git_version"]) is not str
        or not compatibility["torch_git_version"]
    ):
        raise OfflineProcessImageError("PyTorch compatibility is invalid")
    _require_digest(compatibility["compiler_evidence_digest"], "compiler evidence")
    if compatibility["compiler_evidence_status"] != "UNVERIFIED_DERIVATION_CLAIM":
        raise OfflineProcessImageError("T3 cannot verify compiler derivation authority")
    evidence = _exact_fields(compatibility["compiler_evidence"], {
        "identity_digest", "joint_graph_digest", "optimizer_graph_digest",
        "canonical_joint_graph_digest", "canonical_optimizer_graph_digest",
        "aot_adapter_digest", "selective_oracle_digest", "state_schema_digest",
        "loss_identity_digest", "optimizer_identity_digest", "capsule_guard_digest",
        "capsule_topology_digest", "capture_runtime_digest", "parameter_names",
        "buffer_names", "trainable_names", "mutation_names", "read_only_names",
        "data_names", "user_input_arity", "input_specs", "target_spec",
        "execution_form", "mode", "rng_policy", "external_effect_policy",
        "loss_kind", "loss_reduction", "optimizer_kind", "optimizer_learning_rate",
    }, "compiler derivation evidence")
    if _digest(evidence) != compatibility["compiler_evidence_digest"]:
        raise OfflineProcessImageError("compiler evidence digest changed")
    for name in (
        "identity_digest", "joint_graph_digest", "optimizer_graph_digest",
        "canonical_joint_graph_digest", "canonical_optimizer_graph_digest",
        "aot_adapter_digest", "selective_oracle_digest", "capsule_guard_digest",
        "capsule_topology_digest", "capture_runtime_digest",
    ):
        _require_digest(evidence[name], f"compiler evidence {name}")
    identity = dict(evidence)
    identity.pop("identity_digest")
    for receiver_field in (
        "capture_runtime_digest", "capsule_guard_digest", "capsule_topology_digest",
    ):
        identity.pop(receiver_field)
    if _digest(identity) != evidence["identity_digest"]:
        raise OfflineProcessImageError("compiler evidence identity changed")
    semantic_contract = semantic["training_contract"]
    if any(evidence[name] != item for name, item in semantic_contract.items()):
        raise OfflineProcessImageError("compiler evidence differs from semantic contract")
    graphs = semantic["graphs"]
    if (
        graphs["joint"]["digest"] != evidence["canonical_joint_graph_digest"]
        or graphs["optimizer"]["digest"]
        != evidence["canonical_optimizer_graph_digest"]
    ):
        raise OfflineProcessImageError("canonical graph differs from compiler evidence")
    if evidence["execution_form"] != "AOT_JOINT_FORWARD_BACKWARD_PLUS_FUNCTIONAL_SGD_V1":
        raise OfflineProcessImageError("compiler execution form is unsupported")
    from djinn.tensor_process.training_executable import _adapter_digest
    if evidence["aot_adapter_digest"] != _adapter_digest():
        raise OfflineProcessImageError("AOT adapter is incompatible with this receiver")
    if compatibility["decompositions"] != "EMPTY_V1":
        raise OfflineProcessImageError("decomposition policy is unsupported")
    placement = _exact_fields(variant["placement"], {
        "manifest_digest", "plan_digest", "required_capabilities",
    }, "variant placement")
    if placement["manifest_digest"] != manifest_digest or placement["plan_digest"] != placement_plan_digest:
        raise OfflineProcessImageError("variant placement identity changed")
    capabilities = _expect_string_list(
        placement["required_capabilities"], "placement capabilities"
    )
    if capabilities != sorted(set(capabilities)):
        raise OfflineProcessImageError("placement capabilities are not canonical")
    if set(capabilities) != {"full_resident", "stable_storage"}:
        raise OfflineProcessImageError("placement capabilities are unsupported")
    resources = _exact_fields(variant["resources"], {
        "text_bytes", "committed_data_bytes", "candidate_data_bytes",
        "ingress_bytes", "public_output_bytes", "compile_bytes", "retiring_bytes",
        "workspace_bound_bytes", "workspace_evidence_digest", "receipt_max_bytes",
        "receipt_max_entries",
    }, "variant resources")
    for name, item in resources.items():
        if name == "workspace_evidence_digest":
            continue
        if item is not None and (type(item) is not int or item < 0):
            raise OfflineProcessImageError(f"resource {name} is invalid")
    OfflineResourceEnvelope(
        compile_bytes=resources["compile_bytes"],
        retiring_bytes=resources["retiring_bytes"],
        workspace_bound_bytes=resources["workspace_bound_bytes"],
        workspace_evidence_digest=resources["workspace_evidence_digest"],
        receipt_max_bytes=resources["receipt_max_bytes"],
        receipt_max_entries=resources["receipt_max_entries"],
    )
    state_rows = semantic["state_schema"]
    input_rows = semantic["inputs"]
    target_row = semantic["target"]
    public_rows = semantic["public_outputs"]
    derived = {
        "text_bytes": sum(row["nbytes"] for row in manifest["storages"]),
        "committed_data_bytes": sum(
            row["storage_bytes"] for row in state_rows if row["role"] == "DATA"
        ),
        "candidate_data_bytes": sum(
            row["storage_bytes"] for row in state_rows if row["role"] == "DATA"
        ),
        "ingress_bytes": sum(row["storage_bytes"] for row in input_rows)
        + target_row["storage_bytes"],
        "public_output_bytes": sum(row["storage_bytes"] for row in public_rows),
    }
    if any(resources[name] != amount for name, amount in derived.items()):
        raise OfflineProcessImageError("derived resource accounting changed")
    if resources["receipt_max_bytes"] < resources["public_output_bytes"]:
        raise OfflineProcessImageError("receipt bound cannot hold public output")
    expected_workspace = (
        "UNRESOLVED" if resources["workspace_bound_bytes"] is None
        else "BOUNDED_EVIDENCE"
    )
    if variant["workspace_status"] != expected_workspace or variant["execution_eligible"] is not False:
        raise OfflineProcessImageError("variant routing/workspace state is invalid")


def reconstruct_training_graphs(
    package: OfflineProcessImagePackage,
) -> tuple[torch.fx.GraphModule, torch.fx.GraphModule]:
    checked = load_offline_process_image_package(
        package.canonical_bytes, expected_package_digest=package.package_digest,
    )
    graphs = checked.body()["program"]["semantic"]["graphs"]
    return reconstruct_graph(graphs["joint"]), reconstruct_graph(graphs["optimizer"])


__all__ = [
    "OFFLINE_PROCESS_IMAGE_SCHEMA", "OFFLINE_TERMINAL_STATE",
    "OfflineAdmissionAttestation", "OfflineProcessImageCatalog",
    "OfflineProcessImageError", "OfflineProcessImagePackage",
    "OfflineProgramKind", "OfflineResourceEnvelope",
    "build_offline_training_process_image", "canonical_graph",
    "load_offline_process_image_package", "reconstruct_graph",
    "reconstruct_training_graphs",
]
