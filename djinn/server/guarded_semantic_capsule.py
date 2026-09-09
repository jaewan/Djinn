"""Guarded native PyTorch execution with transactional capsule publication.

The capsule deliberately executes the real resident ``nn.Module`` rather than
an all-ATen/AOT replacement.  Two stable module instances form private and
committed slots.  A transaction synchronizes the standby slot, executes native
PyTorch under an exact dispatcher effect monitor, validates effects and layout,
then publishes by switching the authoritative slot and logical versions.

This is an in-process feasibility mechanism.  It is actor-serialized and
failure-atomic for Djinn-owned tensor state; it does not claim crash durability,
external-effect rollback, or arbitrary Python isolation.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import inspect
import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Sequence

import torch
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode

from djinn.core.continuation_bundle import build_continuation, materialize_continuation
from djinn.frontend.core.operator_identity import identity_from_callable


class GuardedCapsuleError(RuntimeError):
    """The requested execution violates a guarded capsule contract."""


class CapsuleGuardMismatch(GuardedCapsuleError):
    pass


class CapsuleEffectMismatch(GuardedCapsuleError):
    pass


class ExternalEffectsNotCertified(GuardedCapsuleError):
    pass


@dataclass(frozen=True)
class RuntimeIdentity:
    torch_version: str
    cuda_runtime: str | None
    cudnn_version: int | None
    device: str
    device_name: str | None
    device_capability: tuple[int, int] | None
    deterministic_algorithms: bool
    matmul_allow_tf32: bool
    cudnn_allow_tf32: bool
    cudnn_benchmark: bool
    cudnn_deterministic: bool
    autocast_enabled: bool
    autocast_dtype: str | None


@dataclass(frozen=True)
class NativeOperationEffect:
    operator: str
    schema_digest: str
    authoritative_reads: tuple[str, ...]
    authoritative_writes: tuple[str, ...]
    nondeterministic_seeded: bool


@dataclass(frozen=True)
class CapsuleReceipt:
    request_id: str
    request_digest: str
    program_digest: str
    guard_digest: str
    effect_guard_digest: str
    runtime_digest: str
    committed_slot: int
    versions_before: Mapping[str, int]
    versions_after: Mapping[str, int]
    changed: tuple[str, ...]
    operations: tuple[NativeOperationEffect, ...]
    effect_signature: str
    derived_layout_digest: str
    rng_carried: bool
    synchronization_ns: int
    execution_ns: int
    staged_module_bytes: int
    staged_persistent_bytes: int
    evidence_class: str = "OBSERVED_RUNTIME"
    source_audit_effect_signature: str | None = None
    replayed: bool = False


@dataclass(frozen=True)
class DynamoRegionReport:
    graph: str
    targets: tuple[str, ...]
    graph_digest: str
    runtime_digest: str
    observed_operators: tuple[str, ...]


def _canonical_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _storage_token(tensor: torch.Tensor) -> int:
    return int(tensor.untyped_storage()._cdata)


def _byte_region(tensor: torch.Tensor) -> tuple[int, int]:
    """Conservative byte interval occupied by one ordinary strided view."""
    if tensor.layout is not torch.strided or any(stride < 0 for stride in tensor.stride()):
        raise CapsuleEffectMismatch("effect regions require non-negative strided views")
    itemsize = int(tensor.element_size())
    start = int(tensor.storage_offset()) * itemsize
    if tensor.numel() == 0:
        return start, start
    last = int(tensor.storage_offset())
    for size, stride in zip(tensor.shape, tensor.stride()):
        if size:
            last += (int(size) - 1) * int(stride)
    return start, (last + 1) * itemsize


def _view_key(tensor: torch.Tensor) -> tuple[Any, ...]:
    return (
        _storage_token(tensor), str(tensor.dtype), tuple(tensor.shape),
        tuple(tensor.stride()), int(tensor.storage_offset()),
    )


def _tensor_leaves(value: Any) -> list[torch.Tensor]:
    leaves, _ = pytree.tree_flatten(value)
    return [leaf for leaf in leaves if torch.is_tensor(leaf)]


def runtime_identity(device: torch.device | str) -> RuntimeIdentity:
    device = torch.device(device)
    name = capability = None
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        name = torch.cuda.get_device_name(index)
        capability = tuple(torch.cuda.get_device_capability(index))
    autocast_enabled = bool(torch.is_autocast_enabled(device.type))
    autocast_dtype = None
    if autocast_enabled:
        autocast_dtype = str(torch.get_autocast_dtype(device.type))
    return RuntimeIdentity(
        torch_version=str(torch.__version__),
        cuda_runtime=str(torch.version.cuda) if torch.version.cuda else None,
        cudnn_version=torch.backends.cudnn.version(),
        device=str(device), device_name=name, device_capability=capability,
        deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
        matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
        autocast_enabled=autocast_enabled, autocast_dtype=autocast_dtype,
    )


def _tree_guard(value: Any, state: dict[str, Any] | None = None) -> Any:
    if state is None:
        state = {"groups": {}, "next": 0}
    if torch.is_tensor(value):
        if value.layout is not torch.strided:
            raise CapsuleGuardMismatch("only strided tensor inputs are admitted")
        token = _storage_token(value)
        group = state["groups"].setdefault(token, state["next"])
        if group == state["next"]:
            state["next"] += 1
        return {
            "kind": "tensor", "dtype": str(value.dtype),
            "shape": list(value.shape), "stride": list(value.stride()),
            "storage_offset": int(value.storage_offset()),
            "storage_nbytes": int(value.untyped_storage().nbytes()),
            "device": str(value.device), "layout": str(value.layout),
            "requires_grad": bool(value.requires_grad),
            "is_conj": bool(value.is_conj()), "is_neg": bool(value.is_neg()),
            "alias_group": group,
        }
    if isinstance(value, tuple):
        return {"kind": "tuple", "items": [_tree_guard(v, state) for v in value]}
    if isinstance(value, list):
        return {"kind": "list", "items": [_tree_guard(v, state) for v in value]}
    if isinstance(value, Mapping):
        return {"kind": "mapping", "items": {
            str(key): _tree_guard(item, state)
            for key, item in sorted(value.items())
        }}
    if value is None or isinstance(value, (bool, int, float, str)):
        return {"kind": "scalar", "type": type(value).__name__, "value": value}
    raise CapsuleGuardMismatch(f"unsupported guarded input {type(value)!r}")


def _effect_guard(guard: Any) -> Any:
    """Project a full request guard onto effect-compatible structure.

    Storage offset and backing extent remain in request identity, but neither
    changes an admitted ATen schema's read/write contract.  The exact runtime
    effect signature and tensor version deltas are still checked on every run.
    """
    if isinstance(guard, list):
        return [_effect_guard(item) for item in guard]
    if isinstance(guard, dict):
        return {
            key: _effect_guard(value) for key, value in guard.items()
            if key not in {"storage_offset", "storage_nbytes"}
        }
    return guard


def _code_digest(callable_: Callable[..., Any]) -> str:
    code = getattr(callable_, "__code__", None)
    material = {
        "module": getattr(callable_, "__module__", None),
        "qualname": getattr(callable_, "__qualname__", repr(callable_)),
        "bytecode": code.co_code.hex() if code is not None else None,
        "constants": repr(code.co_consts) if code is not None else None,
        "defaults": repr(getattr(callable_, "__defaults__", None)),
        "kwdefaults": repr(getattr(callable_, "__kwdefaults__", None)),
    }
    try:
        material["source"] = inspect.getsource(callable_)
    except (OSError, TypeError):
        material["source"] = None
    return _canonical_digest(material)


def _module_structure(module: torch.nn.Module) -> Any:
    return {
        "type": f"{type(module).__module__}.{type(module).__qualname__}",
        "training": bool(module.training),
        "parameters": [
            (name, list(value.shape), str(value.dtype), bool(value.requires_grad))
            for name, value in module.named_parameters(remove_duplicate=False)
        ],
        "buffers": [
            (name, list(value.shape), str(value.dtype))
            for name, value in module.named_buffers()
        ],
        "children": [
            (name, f"{type(value).__module__}.{type(value).__qualname__}",
             bool(value.training))
            for name, value in module.named_modules()
        ],
    }


def _logical_tensors(
    module: torch.nn.Module, persistent: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    result = {
        f"parameter:{name}": value
        for name, value in module.named_parameters(remove_duplicate=False)
    }
    result.update({f"buffer:{name}": value for name, value in module.named_buffers()})
    for name, value in persistent.items():
        if not torch.is_tensor(value):
            raise TypeError("persistent capsule state must contain tensors")
        result[f"state:{name}"] = value
    return result


def _tensor_digest(tensor: torch.Tensor) -> str:
    concrete = tensor.detach().to("cpu").contiguous()
    payload = concrete.reshape(-1).view(torch.uint8).numpy().tobytes()
    return _canonical_digest({
        "dtype": str(concrete.dtype), "shape": list(concrete.shape),
        "stride": list(tensor.stride()), "offset": int(tensor.storage_offset()),
        "bytes": hashlib.sha256(payload).hexdigest(),
    })


def _logical_digests(values: Mapping[str, torch.Tensor]) -> dict[str, str]:
    return {name: _tensor_digest(tensor) for name, tensor in sorted(values.items())}


def _layout_descriptor(module: torch.nn.Module) -> Any:
    groups: dict[int, int] = {}
    rows = []
    for name, tensor in (
        list(module.named_parameters(remove_duplicate=False))
        + list(module.named_buffers())
    ):
        token = _storage_token(tensor)
        group = groups.setdefault(token, len(groups))
        rows.append({
            "name": name, "group": group, "storage_nbytes": tensor.untyped_storage().nbytes(),
            "dtype": str(tensor.dtype), "shape": list(tensor.shape),
            "stride": list(tensor.stride()), "offset": int(tensor.storage_offset()),
        })
    return rows


def _persistent_topology_descriptor(
    values: Mapping[str, torch.Tensor],
) -> tuple[tuple[Any, ...], ...]:
    """Exact logical topology of capsule-owned persistent tensor state.

    Physical storage addresses are deliberately normalized into alias-group
    numbers: a private standby clone must have different addresses while still
    preserving the same logical topology.  Everything observable about the
    named views is retained, including the complete backing-storage extent.
    """
    if any(not isinstance(name, str) or not name for name in values):
        raise GuardedCapsuleError(
            "persistent capsule state keys must be non-empty strings"
        )
    groups: dict[tuple[str, int], int] = {}
    rows: list[tuple[Any, ...]] = []
    for name in sorted(values):
        tensor = values[name]
        if not torch.is_tensor(tensor):
            raise TypeError("persistent capsule state must contain tensors")
        storage = (str(tensor.device), _storage_token(tensor))
        group = groups.setdefault(storage, len(groups))
        rows.append((
            name,
            group,
            str(tensor.dtype),
            tuple(int(value) for value in tensor.shape),
            tuple(int(value) for value in tensor.stride()),
            int(tensor.storage_offset()),
            int(tensor.untyped_storage().nbytes()),
            str(tensor.device),
            bool(tensor.requires_grad),
            str(tensor.layout),
            bool(tensor.is_conj()),
            bool(tensor.is_neg()),
        ))
    return tuple(rows)


def _persistent_storage_descriptor(
    values: Mapping[str, torch.Tensor],
) -> tuple[tuple[str, str, int], ...]:
    """Physical storage authority for one private capsule slot."""
    return tuple(
        (name, str(values[name].device), _storage_token(values[name]))
        for name in sorted(values)
    )


def _copy_module_state(source: torch.nn.Module, target: torch.nn.Module) -> None:
    if source is target:
        return
    source_state, target_state = source.state_dict(), target.state_dict()
    if source_state.keys() != target_state.keys():
        raise GuardedCapsuleError("capsule slots have different module state")
    with torch.no_grad():
        for name in source_state:
            target_state[name].copy_(source_state[name])
    for target_parameter in target.parameters():
        target_parameter.grad = None


def _clone_persistent(values: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not values:
        return {}
    device = next(iter(values.values())).device
    if any(value.device != device for value in values.values()):
        raise GuardedCapsuleError("persistent capsule state must occupy one device")
    bundle = build_continuation(
        session_id="guarded-capsule", continuation_id="persistent-clone",
        tensors=values,
    )
    cloned, _ = materialize_continuation(bundle, device=device)
    return cloned


def _unique_bytes(values: Sequence[torch.Tensor]) -> int:
    storages = {
        _storage_token(value): int(value.untyped_storage().nbytes())
        for value in values
    }
    return sum(storages.values())


def _tree_content_digest(value: Any) -> str:
    leaves, spec = pytree.tree_flatten(value)
    storage_groups: dict[int, int] = {}
    tensor_records = []
    scalar_leaves = []
    for index, leaf in enumerate(leaves):
        if torch.is_tensor(leaf):
            token = _storage_token(leaf)
            group = storage_groups.setdefault(token, len(storage_groups))
            logical = leaf.detach().contiguous().to("cpu")
            tensor_records.append({
                "index": index, "alias_group": group,
                "dtype": str(leaf.dtype), "shape": list(leaf.shape),
                "stride": list(leaf.stride()),
                "storage_offset": int(leaf.storage_offset()),
                "storage_nbytes": int(leaf.untyped_storage().nbytes()),
                "values_sha256": hashlib.sha256(
                    logical.reshape(-1).view(torch.uint8).numpy().tobytes()
                ).hexdigest(),
            })
            scalar_leaves.append((index, "tensor", f"leaf.{index}"))
        elif leaf is None or isinstance(leaf, (bool, int, float, str)):
            scalar_leaves.append((index, type(leaf).__name__, leaf))
        else:
            raise GuardedCapsuleError(
                f"request contains unsupported identity leaf {type(leaf)!r}"
            )
    return _canonical_digest({
        "tree_spec": repr(spec), "leaves": scalar_leaves,
        "tensor_views": tensor_records,
    })


def _clone_output_tree(value: Any) -> Any:
    leaves, spec = pytree.tree_flatten(value)
    tensors = [leaf for leaf in leaves if torch.is_tensor(leaf)]
    if not tensors:
        return value
    for tensor in tensors:
        if tensor.layout is not torch.strided or tensor.is_conj() or tensor.is_neg():
            raise GuardedCapsuleError(
                "local output snapshots require ordinary strided tensors"
            )
    backing_by_storage: dict[tuple[str, int], torch.Tensor] = {}
    for tensor in tensors:
        key = (str(tensor.device), _storage_token(tensor))
        if key in backing_by_storage:
            continue
        nbytes = int(tensor.untyped_storage().nbytes())
        byte_view = torch.empty(
            0, dtype=torch.uint8, device=tensor.device,
        ).set_(tensor.untyped_storage(), 0, (nbytes,), (1,))
        backing_by_storage[key] = byte_view.clone()

    cloned: dict[int, torch.Tensor] = {}
    for index, leaf in enumerate(leaves):
        if not torch.is_tensor(leaf):
            continue
        backing = backing_by_storage[(str(leaf.device), _storage_token(leaf))]
        rebuilt = torch.empty(0, dtype=leaf.dtype, device=leaf.device).set_(
            backing.untyped_storage(), int(leaf.storage_offset()),
            tuple(leaf.shape), tuple(leaf.stride()),
        )
        rebuilt.requires_grad_(leaf.requires_grad)
        cloned[index] = rebuilt
    rebuilt = [
        cloned[index] if torch.is_tensor(leaf) else leaf
        for index, leaf in enumerate(leaves)
    ]
    return pytree.tree_unflatten(rebuilt, spec)


def _schema_argument_values(schema: Any, args: Any, kwargs: Mapping[str, Any]):
    positional = iter(args)
    for argument in schema.arguments:
        if argument.name in kwargs:
            value = kwargs[argument.name]
        elif not argument.kwarg_only:
            try:
                value = next(positional)
            except StopIteration:
                continue
        else:
            continue
        yield argument, value


@functools.lru_cache(maxsize=4096)
def _cached_effect_identity(func: Any) -> tuple[Any, bool]:
    identity = identity_from_callable(func)
    seeded = (
        torch.Tag.nondeterministic_seeded in getattr(func, "tags", ())
        or "Generator" in str(func._schema)
    ) if hasattr(func, "_schema") else False
    return identity, seeded


class NativeEffectRecorder(TorchDispatchMode):
    def __init__(
        self, logical_tensors: Mapping[str, torch.Tensor], *, carry_rng: bool,
        refuse_authoritative_rebind: bool = True,
        forbidden_writes: set[str] | None = None,
    ) -> None:
        super().__init__()
        self.exact: dict[tuple[Any, ...], set[str]] = {}
        self.regions: dict[int, list[tuple[int, int, str]]] = {}
        for logical, tensor in logical_tensors.items():
            self.exact.setdefault(_view_key(tensor), set()).add(logical)
            start, end = _byte_region(tensor)
            self.regions.setdefault(_storage_token(tensor), []).append(
                (start, end, logical)
            )
        self.carry_rng = carry_rng
        self.refuse_authoritative_rebind = refuse_authoritative_rebind
        self.forbidden_writes = set(forbidden_writes or ())
        self.operations: list[NativeOperationEffect] = []

    def logicals(self, tensor: torch.Tensor) -> set[str]:
        token = _storage_token(tensor)
        candidates = self.regions.get(token)
        if candidates is None:
            return set()
        result = set(self.exact.get(_view_key(tensor), ()))
        start, end = _byte_region(tensor)
        result.update({
            logical for candidate_start, candidate_end, logical
            in candidates
            if start < candidate_end and candidate_start < end
        })
        return result

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        del types
        kwargs = kwargs or {}
        identity, seeded = _cached_effect_identity(func)
        if identity is None or not identity.schema_digest or not hasattr(func, "_schema"):
            raise CapsuleEffectMismatch(f"non-exact runtime operator {func!r}")
        reads = {
            logical for tensor in _tensor_leaves((args, kwargs))
            for logical in self.logicals(tensor)
        }
        writes: set[str] = set()
        for argument, value in _schema_argument_values(func._schema, args, kwargs):
            alias = argument.alias_info
            if alias is not None and bool(alias.is_write):
                writes.update(
                    logical for tensor in _tensor_leaves(value)
                    for logical in self.logicals(tensor)
                )
        if seeded and not self.carry_rng:
            raise CapsuleEffectMismatch(
                f"{identity.qualified_name} requires a bound RNG policy"
            )
        forbidden = writes & self.forbidden_writes
        if forbidden:
            raise CapsuleEffectMismatch(
                f"operator {identity.qualified_name} attempted a write to "
                f"read-only shared module state {sorted(forbidden)}"
            )
        if (
            self.refuse_authoritative_rebind
            and identity.namespace == "aten" and identity.name == "set_" and writes
        ):
            raise CapsuleEffectMismatch(
                f"authoritative storage rebinding by {identity.qualified_name} is not admitted"
            )
        result = func(*args, **kwargs)
        self.operations.append(NativeOperationEffect(
            operator=identity.qualified_name,
            schema_digest=identity.schema_digest,
            authoritative_reads=tuple(sorted(reads)),
            authoritative_writes=tuple(sorted(writes)),
            nondeterministic_seeded=seeded,
        ))
        return result


def _effect_signature(operations: Sequence[NativeOperationEffect]) -> str:
    return _canonical_digest([
        {
            "operator": item.operator, "schema_digest": item.schema_digest,
            "reads": list(item.authoritative_reads),
            "writes": list(item.authoritative_writes),
            "nondeterministic_seeded": item.nondeterministic_seeded,
        }
        for item in operations
    ])


class GuardedSemanticCapsule:
    """Double-buffered native module transaction with exact effect receipts."""

    def __init__(
        self, *, module: torch.nn.Module,
        persistent_state: Mapping[str, torch.Tensor],
        body: Callable[..., Any], example_inputs: Sequence[Any],
        certified_no_external_effects: bool = False,
        carry_rng: bool = False,
        allow_guard_variants: bool = True,
        expect_read_only_module: bool = False,
        enable_cached_write_fast_path: bool = False,
        certified_static_tensor_control_flow: bool = False,
        max_replay_entries: int = 1024,
        max_replay_output_bytes: int = 256 * 1024 * 1024,
        retain_inactive_gradients_for_ablation: bool = False,
    ) -> None:
        if certified_no_external_effects is not True:
            raise ExternalEffectsNotCertified(
                "deployment must explicitly certify bounded synchronous Python execution"
            )
        self._slots = [module, copy.deepcopy(module)]
        self._persistent = [
            _clone_persistent(persistent_state), _clone_persistent(persistent_state),
        ]
        for slot in self._slots:
            flatten = getattr(slot, "flatten_parameters", None)
            if callable(flatten):
                flatten()
            for child in slot.modules():
                child_flatten = getattr(child, "flatten_parameters", None)
                if callable(child_flatten):
                    child_flatten()
        self._active = 0
        self.body = body
        self.carry_rng = bool(carry_rng)
        self.allow_guard_variants = bool(allow_guard_variants)
        self.expect_read_only_module = bool(expect_read_only_module)
        self.enable_cached_write_fast_path = bool(enable_cached_write_fast_path)
        self.certified_static_tensor_control_flow = bool(
            certified_static_tensor_control_flow
        )
        if self.enable_cached_write_fast_path and not self.certified_static_tensor_control_flow:
            raise ExternalEffectsNotCertified(
                "cached-write execution requires explicit static tensor-control-flow certification"
            )
        if self.enable_cached_write_fast_path and self.expect_read_only_module:
            raise GuardedCapsuleError(
                "read-only fast execution requires a certified full graph"
            )
        for label, value in (
            ("max_replay_entries", max_replay_entries),
            ("max_replay_output_bytes", max_replay_output_bytes),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{label} must be a non-negative integer")
        self.max_replay_entries = int(max_replay_entries)
        self.max_replay_output_bytes = int(max_replay_output_bytes)
        if type(retain_inactive_gradients_for_ablation) is not bool:
            raise ValueError(
                "retain_inactive_gradients_for_ablation must be a bool"
            )
        # Measurement-only switch from mutable-memory protocol v1.1. It may
        # retain execution scratch but must not alter logical publication.
        self.retain_inactive_gradients_for_ablation = (
            retain_inactive_gradients_for_ablation
        )
        self._module_read_only_certified = False
        self.guard = _tree_guard(tuple(example_inputs))
        self.guard_digest = _canonical_digest(self.guard)
        first_parameter = next(module.parameters(), None)
        first_persistent = next(iter(persistent_state.values()), None)
        first_tensor = first_parameter if first_parameter is not None else first_persistent
        if first_tensor is None:
            raise ValueError("a capsule requires module or persistent tensor state")
        device = first_tensor.device
        self.runtime = runtime_identity(device)
        self.runtime_digest = _canonical_digest(asdict(self.runtime))
        self.program_digest = _canonical_digest({
            "body": _code_digest(body), "module": _module_structure(module),
            "initial_module_content": _logical_digests(
                _logical_tensors(module, {})
            ),
            "guard": self.guard, "runtime": asdict(self.runtime),
            "effect_contract": "native-dispatch-validated/v1",
        })
        names = _logical_tensors(self._slots[0], self._persistent[0])
        self._persistent_topology = _persistent_topology_descriptor(
            self._persistent[0]
        )
        if (
            _persistent_topology_descriptor(self._persistent[1])
            != self._persistent_topology
        ):
            raise GuardedCapsuleError(
                "private persistent-state clone changed logical topology"
            )
        self._persistent_storage_tokens = [
            _persistent_storage_descriptor(self._persistent[0]),
            _persistent_storage_descriptor(self._persistent[1]),
        ]
        # Keep the authoritative tensor objects alive as well as their tokens.
        # Otherwise a body can replace the final reference and the allocator may
        # immediately recycle the same storage token for the replacement.
        self._persistent_storage_refs = [
            tuple(self._persistent[index][name] for name in sorted(self._persistent[index]))
            for index in range(2)
        ]
        self._versions = {name: 0 for name in names}
        self._effect_signatures: dict[str, set[str]] = {}
        self._effect_traces: dict[
            tuple[str, str], tuple[NativeOperationEffect, ...]
        ] = {}
        self._receipts: dict[str, tuple[str, CapsuleReceipt, Any]] = {}
        self._replay_output_bytes = 0
        self._lock = threading.RLock()

    @property
    def module(self) -> torch.nn.Module:
        return self._slots[self._active]

    @property
    def persistent_state(self) -> Mapping[str, torch.Tensor]:
        return self._persistent[self._active]

    @property
    def versions(self) -> Mapping[str, int]:
        return dict(self._versions)

    @property
    def module_slots_shared(self) -> bool:
        """Whether validation removed the duplicate read-only module slot."""
        return self._slots[0] is self._slots[1]

    def execute(
        self, *inputs: Any, request_id: str | None = None,
        expected_versions: Mapping[str, int] | None = None,
    ) -> tuple[Any, CapsuleReceipt]:
        request_id = request_id or f"capsule-{uuid.uuid4().hex}"
        guard = _tree_guard(tuple(inputs))
        request_guard_digest = _canonical_digest(guard)
        effect_guard_digest = _canonical_digest(_effect_guard(guard))
        if not self.allow_guard_variants and guard != self.guard:
            raise CapsuleGuardMismatch("request violates the captured input guard")
        input_content_digest = _tree_content_digest(tuple(inputs))
        with self._lock:
            replay = self._receipts.get(request_id)
            bound_versions = dict(
                expected_versions
                if expected_versions is not None
                else (replay[1].versions_before if replay is not None else self._versions)
            )
            request_digest = _canonical_digest({
                "request_id": request_id, "program_digest": self.program_digest,
                "guard_digest": request_guard_digest,
                "expected_versions": bound_versions,
                "input_content_digest": input_content_digest,
            })
            if replay is not None:
                prior_digest, receipt, output = replay
                if prior_digest != request_digest:
                    raise GuardedCapsuleError("request identity reused with different content")
                return (
                    _clone_output_tree(output),
                    CapsuleReceipt(**{**asdict(receipt), "replayed": True}),
                )
            if expected_versions is not None and dict(expected_versions) != self._versions:
                raise GuardedCapsuleError("stale logical versions")
            if runtime_identity(self.runtime.device) != self.runtime:
                raise GuardedCapsuleError("runtime configuration changed after registration")

            source, target = self._active, 1 - self._active
            if (
                _persistent_topology_descriptor(self._persistent[source])
                != self._persistent_topology
                or _persistent_storage_descriptor(self._persistent[source])
                != self._persistent_storage_tokens[source]
            ):
                raise CapsuleEffectMismatch(
                    "committed persistent state topology changed or storage changed outside a transaction"
                )
            sync_started = time.perf_counter_ns()
            module_shared = self._slots[source] is self._slots[target]
            _copy_module_state(self._slots[source], self._slots[target])
            self._persistent[target] = _clone_persistent(self._persistent[source])
            self._persistent_storage_refs[target] = tuple(
                self._persistent[target][name]
                for name in sorted(self._persistent[target])
            )
            self._persistent_storage_tokens[target] = (
                _persistent_storage_descriptor(self._persistent[target])
            )
            if (
                _persistent_topology_descriptor(self._persistent[target])
                != self._persistent_topology
                or _persistent_storage_descriptor(self._persistent[target])
                != self._persistent_storage_tokens[target]
            ):
                raise CapsuleEffectMismatch(
                    "persistent-state staging changed logical topology"
                )
            synchronization_ns = time.perf_counter_ns() - sync_started
            before = _logical_tensors(self._slots[source], self._persistent[source])
            staged = _logical_tensors(self._slots[target], self._persistent[target])
            # Once both slots share a dispatch-protected read-only module,
            # scanning all weight bytes would be model-sized work on every
            # request.  Writes to those tensors refuse before invocation, so
            # only independently mutable persistent state still needs the
            # before/after byte oracle.
            digest_names = {
                name for name in before
                if not module_shared or name.startswith("state:")
            }
            prior_signatures = self._effect_signatures.get(effect_guard_digest, set())
            before_versions = {
                name: int(staged[name]._version) for name in digest_names
            }
            before_digests = (
                _logical_digests({name: before[name] for name in digest_names})
                if not prior_signatures else None
            )
            layout_before = _layout_descriptor(self._slots[target])
            cpu_rng = torch.get_rng_state().clone()
            cuda_rng = None
            if self.runtime.device.startswith("cuda"):
                cuda_rng = torch.cuda.get_rng_state(torch.device(self.runtime.device)).clone()
            use_cached_write = bool(
                self.enable_cached_write_fast_path and prior_signatures
            )
            if use_cached_write:
                source_signature = sorted(prior_signatures)[0]
                operations = self._effect_traces[
                    (effect_guard_digest, source_signature)
                ]
                cached_writes = {
                    name for operation in operations
                    for name in operation.authoritative_writes
                }
                if not cached_writes <= set(staged):
                    raise CapsuleEffectMismatch(
                        "cached write target disappeared from staged authority"
                    )
                recorder = None
            else:
                recorder = NativeEffectRecorder(
                    staged, carry_rng=self.carry_rng,
                    refuse_authoritative_rebind=True,
                    forbidden_writes=(
                        {name for name in staged if name.startswith(("parameter:", "buffer:"))}
                        if module_shared else set()
                    ),
                )
            started = time.perf_counter_ns()
            try:
                if recorder is None:
                    output = self.body(
                        self._slots[target], self._persistent[target], *inputs,
                    )
                else:
                    with recorder:
                        output = self.body(
                            self._slots[target], self._persistent[target], *inputs,
                        )
                if self.runtime.device.startswith("cuda"):
                    torch.cuda.synchronize(torch.device(self.runtime.device))
            except BaseException:
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, torch.device(self.runtime.device))
                raise
            execution_ns = time.perf_counter_ns() - started
            if _layout_descriptor(self._slots[target]) != layout_before:
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, torch.device(self.runtime.device))
                raise CapsuleEffectMismatch("authoritative module layout changed during execution")
            after = _logical_tensors(self._slots[target], self._persistent[target])
            if (
                _persistent_topology_descriptor(self._persistent[target])
                != self._persistent_topology
                or _persistent_storage_descriptor(self._persistent[target])
                != self._persistent_storage_tokens[target]
            ):
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, torch.device(self.runtime.device))
                raise CapsuleEffectMismatch(
                    "persistent state topology changed or storage changed during execution"
                )
            if before_digests is not None:
                after_digests = _logical_digests({
                    name: after[name] for name in digest_names
                })
                changed = tuple(sorted(
                    name for name in before_digests
                    if before_digests[name] != after_digests[name]
                ))
            else:
                changed = tuple(sorted(
                    name for name in before_versions
                    if int(after[name]._version) != before_versions[name]
                ))
            if recorder is not None:
                operations = tuple(recorder.operations)
            observed_writes = {
                name for operation in operations
                for name in operation.authoritative_writes
            }
            module_writes = {
                name for name in observed_writes
                if name.startswith(("parameter:", "buffer:"))
            }
            if self.expect_read_only_module and module_writes:
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, torch.device(self.runtime.device))
                raise CapsuleEffectMismatch(
                    f"module declared read-only but wrote {sorted(module_writes)}"
                )
            missing = sorted(set(changed) - observed_writes)
            if missing:
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, torch.device(self.runtime.device))
                raise CapsuleEffectMismatch(
                    f"changed logical state lacks a schema write: {missing}"
                )
            signature = _effect_signature(operations)
            new_variant = signature not in prior_signatures
            read_only_variant = (
                new_variant and bool(prior_signatures)
                and self.expect_read_only_module and module_shared
                and not observed_writes and not changed
                and len(prior_signatures) < 4
            )
            if new_variant and prior_signatures and not read_only_variant:
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, torch.device(self.runtime.device))
                reference_signature = sorted(prior_signatures)[0]
                prior_trace = self._effect_traces[
                    (effect_guard_digest, reference_signature)
                ]
                current_trace = tuple(operations)
                difference = next((
                    (index, prior, current)
                    for index, (prior, current) in enumerate(
                        zip(prior_trace, current_trace)
                    ) if prior != current
                ), None)
                detail = (
                    f"first_difference={difference!r}"
                    if difference is not None
                    else f"trace_lengths={len(prior_trace)}/{len(current_trace)}"
                )
                raise CapsuleEffectMismatch(
                    f"runtime nested-effect signature changed: {detail}"
                )

            # Output construction belongs to the transaction.  Complete it
            # before authority, versions, or learned certificates change.
            # Returning a detached clone also prevents output aliases from
            # becoming capabilities to mutate committed capsule state.
            try:
                published_output = _clone_output_tree(output)
                receipt_output = _clone_output_tree(published_output)
            except BaseException:
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, torch.device(self.runtime.device))
                raise

            replay_output_bytes = _unique_bytes(_tensor_leaves(receipt_output))
            if (
                len(self._receipts) + 1 > self.max_replay_entries
                or self._replay_output_bytes + replay_output_bytes
                > self.max_replay_output_bytes
            ):
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, torch.device(self.runtime.device))
                raise GuardedCapsuleError(
                    "replay cache capacity would be exceeded before publication"
                )

            versions_before = dict(self._versions)
            if new_variant:
                # A first guard executes through the conservative full double
                # buffer.  A read-only shared component may additionally learn
                # up to four exact backend execution variants because writes
                # are refused before invocation and no persistent state changed.
                # Publish the certificate with the successful transition.
                self._effect_signatures.setdefault(effect_guard_digest, set()).add(signature)
                self._effect_traces[(effect_guard_digest, signature)] = tuple(
                    operations
                )
            for name in sorted(observed_writes):
                self._versions[name] += 1
            if any(item.nondeterministic_seeded for item in operations):
                self._versions.setdefault("rng:default", 0)
                self._versions["rng:default"] += 1
            self._active = target
            if self.expect_read_only_module and not self._module_read_only_certified:
                # The first execution ran on an isolated module slot.  Once its
                # exact runtime trace and before/after digests establish no
                # module writes, both slots can share the immutable component.
                self._slots[source] = self._slots[target]
                self._module_read_only_certified = True
            layout_digest = _canonical_digest({
                "layout": _layout_descriptor(self._slots[target]),
                "versions": self._versions, "runtime": self.runtime_digest,
            })
            receipt = CapsuleReceipt(
                request_id=request_id, request_digest=request_digest,
                program_digest=self.program_digest, guard_digest=request_guard_digest,
                effect_guard_digest=effect_guard_digest,
                runtime_digest=self.runtime_digest, committed_slot=target,
                versions_before=versions_before, versions_after=dict(self._versions),
                changed=changed, operations=tuple(operations),
                effect_signature=signature, derived_layout_digest=layout_digest,
                rng_carried=self.carry_rng,
                synchronization_ns=synchronization_ns,
                execution_ns=execution_ns,
                staged_module_bytes=(
                    0 if module_shared else _unique_bytes([
                        value for name, value in staged.items()
                        if name.startswith(("parameter:", "buffer:"))
                    ])
                ),
                staged_persistent_bytes=_unique_bytes(list(self._persistent[target].values())),
                evidence_class=(
                    "CACHED_WRITE_CLOSURE" if use_cached_write
                    else "OBSERVED_RUNTIME"
                ),
                source_audit_effect_signature=(
                    signature if use_cached_write else None
                ),
            )
            self._receipts[request_id] = (
                request_digest, receipt, receipt_output,
            )
            self._replay_output_bytes += replay_output_bytes
            # Gradients are execution scratch, not part of `_logical_tensors` or
            # the capsule's publication contract.  Once `target` is committed,
            # releasing gradients retained by the now-inactive source avoids
            # permanently double-buffering a second model-sized gradient set.
            if (
                self._slots[source] is not self._slots[target]
                and not self.retain_inactive_gradients_for_ablation
            ):
                for parameter in self._slots[source].parameters():
                    parameter.grad = None
            return published_output, receipt


def capture_dynamo_region(
    module: torch.nn.Module, example_args: Sequence[Any], *, allow_rnn: bool,
) -> tuple[Callable[..., Any], DynamoRegionReport]:
    """Capture one full guarded region while retaining opaque native operators."""
    graphs: list[torch.fx.GraphModule] = []

    def backend(gm, _example_inputs):
        graphs.append(gm)
        return gm.forward

    device = next(module.parameters(), example_args[0]).device
    observed: list[str] = []

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            del types
            identity = identity_from_callable(func)
            if identity is not None:
                observed.append(identity.qualified_name)
            return func(*args, **(kwargs or {}))

    import torch._dynamo

    # A prior compilation of the same module/code object may otherwise satisfy
    # Dynamo's cache without invoking this recording backend, producing a
    # dangerously empty capture report.
    torch._dynamo.reset()
    with torch._dynamo.config.patch(allow_rnn=allow_rnn):
        compiled = torch.compile(module, backend=backend, fullgraph=True, dynamic=False)
        # Trigger Dynamo without an active Python dispatch mode.  Dynamo treats
        # such a mode as an external interception context and may intentionally
        # bypass compilation; observation belongs around the resulting worker
        # executable, not around graph formation.
        compiled(*example_args)
        with Observe():
            compiled(*example_args)
    if len(graphs) != 1:
        raise GuardedCapsuleError(f"expected one full graph, captured {len(graphs)}")
    gm = graphs[0]
    targets = tuple(
        str(node.target) for node in gm.graph.nodes
        if node.op in {"call_function", "call_method", "call_module"}
    )
    runtime = runtime_identity(device)
    report = DynamoRegionReport(
        graph=str(gm.graph), targets=targets,
        graph_digest=_canonical_digest({"graph": str(gm.graph), "targets": targets}),
        runtime_digest=_canonical_digest(asdict(runtime)),
        observed_operators=tuple(observed),
    )
    return compiled, report


__all__ = [
    "CapsuleEffectMismatch", "CapsuleGuardMismatch", "CapsuleReceipt",
    "DynamoRegionReport", "ExternalEffectsNotCertified", "GuardedCapsuleError",
    "GuardedSemanticCapsule", "NativeOperationEffect", "RuntimeIdentity",
    "capture_dynamo_region", "runtime_identity",
]
