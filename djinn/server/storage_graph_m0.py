"""Bounded worker-authoritative StorageGraph execution.

This implements ``asplos_storage_graph_m0_protocol_v1_1``.  It is a registered
captured-program path, not a LazyTensor adapter: a guarded ATen graph executes on
a private reconstruction of committed unique storage, then the existing
persistent store publishes the next manifest and payload atomically.
"""

from __future__ import annotations

import hashlib
import json
import math
import operator
import threading
import time
import uuid
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode

from djinn.core.continuation_bundle import (
    ContinuationBundle,
    build_continuation,
    digest_tensor_storages,
    materialize_continuation,
    validate_continuation,
)
from djinn.core.transition_registry import TransitionRegistry
from djinn.frontend.core.operator_identity import identity_from_callable
from djinn.server.persistent_state_store import PersistentStateStore
from djinn.server.registered_transition import (
    continuation_state_values,
    join_continuation,
    read_continuation,
    seed_continuation,
    split_continuation,
)
from djinn.server.session_manager import AUTO_VMU, SessionManager


M0_SCHEMA = "djinn.storage-graph-m0/v1"
EFFECT_POLICY = "aten_only_no_external_effects"


class StorageGraphM0Error(RuntimeError):
    """A request is outside M0 or contradicts authoritative state."""


class UnknownStorageEffect(StorageGraphM0Error):
    """Execution produced an effect M0 cannot publish exactly."""


@dataclass(frozen=True)
class TensorView:
    name: str
    storage_id: str
    dtype: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    storage_offset: int


@dataclass(frozen=True)
class OperationEffect:
    operator: str
    schema_digest: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    returned_views: tuple[TensorView, ...]


@dataclass
class _Graph:
    graph_id: str
    session_id: str
    continuation_id: str
    state_ids: dict[str, str]
    publication_mode: str = "canonical"
    native_transaction_engine: str = "optimized"
    live_tensors: dict[str, torch.Tensor] | None = None
    live_logical_by_name: dict[str, str] | None = None
    live_logical_versions: dict[str, int] | None = None
    live_storage_digests: dict[str, str] | None = None
    live_user_metadata: Any = None
    live_commit_digest: str | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)


@dataclass(frozen=True)
class _Program:
    spec: Any
    executable: Callable[..., Any]
    guards: Any
    write_alias_groups: tuple[int, ...]


def _guard_token_groups(value: Any, guard: Any, result: dict[int, int]) -> None:
    kind = guard["kind"]
    if kind == "tensor":
        result[_storage_token(value)] = int(guard["alias_group"])
        return
    if kind in {"list", "tuple"}:
        for item, item_guard in zip(value, guard["items"]):
            _guard_token_groups(item, item_guard, result)
        return
    if kind == "record":
        for key, item_guard in guard["items"].items():
            _guard_token_groups(value[key], item_guard, result)


def _derive_write_alias_groups(
    executable: Callable[..., Any], example_args: Sequence[Any], guards: Any,
) -> tuple[int, ...]:
    cloned = _clone_example_tree(tuple(example_args))
    token_groups: dict[int, int] = {}
    _guard_token_groups(cloned, guards, token_groups)
    recorder = _EffectRecorder({token: f"guard:{group}" for token, group in token_groups.items()})
    with recorder:
        executable(*cloned)
    if recorder.unknown:
        raise StorageGraphM0Error(
            "static write derivation encountered unknown effects: "
            + ";".join(sorted(set(recorder.unknown)))
        )
    groups = {
        int(logical.split(":", 1)[1])
        for operation in recorder.operations for logical in operation.writes
        if logical.startswith("guard:")
    }
    return tuple(sorted(groups))


def _clone_selected_storage_graph(
    tensors: Mapping[str, torch.Tensor], logical_by_name: Mapping[str, str],
    writable: set[str],
) -> tuple[dict[str, torch.Tensor], int]:
    """Clone each selected untyped storage once and rebuild all of its views."""
    cloned_storage: dict[str, torch.Tensor] = {}
    staged: dict[str, torch.Tensor] = {}
    staged_bytes = 0
    for name, tensor in sorted(tensors.items()):
        logical = logical_by_name[name]
        if logical not in writable:
            staged[name] = tensor
            continue
        if tensor.layout is not torch.strided or tensor.is_conj() or tensor.is_neg():
            raise UnknownStorageEffect(
                "storage-native staging admits ordinary strided non-conjugate views only"
            )
        raw = cloned_storage.get(logical)
        if raw is None:
            nbytes = int(tensor.untyped_storage().nbytes())
            source = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
                tensor.untyped_storage(), 0, (nbytes,), (1,),
            )
            raw = source.clone()
            cloned_storage[logical] = raw
            staged_bytes += nbytes
        rebuilt = torch.empty(0, dtype=tensor.dtype, device=tensor.device).set_(
            raw.untyped_storage(), int(tensor.storage_offset()),
            tuple(tensor.shape), tuple(tensor.stride()),
        )
        rebuilt.requires_grad_(tensor.requires_grad)
        staged[name] = rebuilt
    return staged, staged_bytes


def _storage_token(tensor: torch.Tensor) -> int:
    return int(tensor.untyped_storage()._cdata)


def _tensor_leaves(value: Any) -> list[torch.Tensor]:
    leaves, _ = pytree.tree_flatten(value)
    return [leaf for leaf in leaves if torch.is_tensor(leaf)]


def _schema_argument_values(schema: Any, args: Sequence[Any], kwargs: Mapping[str, Any]):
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


class _EffectRecorder(TorchDispatchMode):
    def __init__(
        self, token_to_logical: Mapping[int, str], *,
        authoritative: set[str] | None = None,
        allowed_writes: set[str] | None = None,
        refuse_unstaged_writes: bool = False,
    ):
        super().__init__()
        self.token_to_logical = dict(token_to_logical)
        self.next_stack = 0
        self.operations: list[OperationEffect] = []
        self.unknown: list[str] = []
        self.authoritative = set(authoritative or ())
        self.allowed_writes = set(allowed_writes or ())
        self.refuse_unstaged_writes = bool(refuse_unstaged_writes)

    def logical(self, tensor: torch.Tensor) -> str:
        token = _storage_token(tensor)
        logical = self.token_to_logical.get(token)
        if logical is None:
            logical = f"stack:{self.next_stack}"
            self.next_stack += 1
            self.token_to_logical[token] = logical
        return logical

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        del types
        kwargs = kwargs or {}
        identity = identity_from_callable(func)
        if (
            identity is None
            or not identity.schema_digest
            or not hasattr(func, "_schema")
        ):
            self.unknown.append(f"non_exact_operator:{func!r}")
            return func(*args, **kwargs)
        schema = func._schema
        reads = {self.logical(t) for t in _tensor_leaves((args, kwargs))}
        writes: set[str] = set()
        for argument, value in _schema_argument_values(schema, args, kwargs):
            alias = argument.alias_info
            if alias is not None and bool(alias.is_write):
                writes.update(self.logical(t) for t in _tensor_leaves(value))

        unstaged = (writes & self.authoritative) - self.allowed_writes
        if self.refuse_unstaged_writes and unstaged:
            raise UnknownStorageEffect(
                f"operator {identity.qualified_name} attempted unstaged writes "
                f"to {sorted(unstaged)}"
            )

        name = identity.qualified_name
        if (
            torch.Tag.nondeterministic_seeded in getattr(func, "tags", ())
            or "Generator" in str(schema)
        ):
            self.unknown.append(f"rng_not_carried:{name}")

        result = func(*args, **kwargs)
        returned = tuple(
            TensorView(
                name=f"return.{index}",
                storage_id=self.logical(tensor),
                dtype=str(tensor.dtype),
                shape=tuple(int(v) for v in tensor.shape),
                stride=tuple(int(v) for v in tensor.stride()),
                storage_offset=int(tensor.storage_offset()),
            )
            for index, tensor in enumerate(_tensor_leaves(result))
        )
        self.operations.append(OperationEffect(
            operator=name,
            schema_digest=str(identity.schema_digest),
            reads=tuple(sorted(reads)),
            writes=tuple(sorted(writes)),
            returned_views=returned,
        ))
        return result


def _plain_view(view: TensorView) -> dict[str, Any]:
    return {
        "name": view.name,
        "storage_id": view.storage_id,
        "dtype": view.dtype,
        "shape": list(view.shape),
        "stride": list(view.stride),
        "storage_offset": view.storage_offset,
    }


def _canonical_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _storage_digests(bundle: ContinuationBundle, logical_by_name: Mapping[str, str]) -> dict[str, str]:
    storage_digest = {str(v["storage_id"]): str(v["sha256"]) for v in bundle.storages}
    result: dict[str, str] = {}
    for view in bundle.tensors:
        name = str(view["name"])
        logical = logical_by_name[name]
        digest = storage_digest[str(view["storage_id"])]
        prior = result.setdefault(logical, digest)
        if prior != digest:
            raise StorageGraphM0Error(f"logical storage {logical} has inconsistent bytes")
    return result


def _logical_metadata(
    *, graph_id: str, session_id: str, worker_generation: int,
    logical_versions: Mapping[str, int], logical_by_name: Mapping[str, str],
    tensors: Mapping[str, torch.Tensor], user_metadata: Any,
) -> dict[str, Any]:
    views = {}
    for name, tensor in sorted(tensors.items()):
        views[name] = {
            "storage_id": logical_by_name[name],
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "storage_offset": int(tensor.storage_offset()),
        }
    return {
        "storage_graph_m0": {
            "schema": M0_SCHEMA,
            "graph_id": graph_id,
            "owner_session": session_id,
            "worker_generation": int(worker_generation),
            "logical_versions": {k: int(v) for k, v in sorted(logical_versions.items())},
            "views": views,
        },
        "user_metadata": user_metadata,
    }


def _validate_graph_metadata(
    metadata: Any, tensors: Mapping[str, torch.Tensor], *,
    graph_id: str, session_id: str, worker_generation: int,
) -> tuple[dict[str, str], dict[str, int], Any]:
    if not isinstance(metadata, Mapping) or not isinstance(metadata.get("storage_graph_m0"), Mapping):
        raise StorageGraphM0Error("continuation lacks StorageGraph M0 metadata")
    graph = metadata["storage_graph_m0"]
    expected = {
        "schema": M0_SCHEMA,
        "graph_id": graph_id,
        "owner_session": session_id,
        "worker_generation": worker_generation,
    }
    for key, value in expected.items():
        if graph.get(key) != value:
            raise StorageGraphM0Error(
                f"authoritative graph metadata {key} is {graph.get(key)!r}, expected {value!r}"
            )
    views = graph.get("views")
    versions = graph.get("logical_versions")
    if not isinstance(views, Mapping) or set(views) != set(tensors):
        raise StorageGraphM0Error("graph view table does not exactly name restored tensors")
    if not isinstance(versions, Mapping):
        raise StorageGraphM0Error("graph logical version table is malformed")

    logical_by_name: dict[str, str] = {}
    token_to_logical: dict[int, str] = {}
    logical_to_token: dict[str, int] = {}
    for name, tensor in tensors.items():
        declared = views[name]
        if not isinstance(declared, Mapping):
            raise StorageGraphM0Error(f"view {name!r} is malformed")
        logical = declared.get("storage_id")
        if not isinstance(logical, str) or not logical:
            raise StorageGraphM0Error(f"view {name!r} lacks logical storage identity")
        actual = {
            "dtype": str(tensor.dtype), "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "storage_offset": int(tensor.storage_offset()),
        }
        if any(declared.get(key) != value for key, value in actual.items()):
            raise StorageGraphM0Error(f"view {name!r} descriptor contradicts restored tensor")
        token = _storage_token(tensor)
        prior = token_to_logical.setdefault(token, logical)
        if prior != logical:
            raise StorageGraphM0Error("one restored storage declares multiple logical IDs")
        reverse = logical_to_token.setdefault(logical, token)
        if reverse != token:
            raise StorageGraphM0Error(
                "multiple restored storages declare one logical storage ID"
            )
        logical_by_name[name] = logical
    if set(versions) != set(logical_by_name.values()):
        raise StorageGraphM0Error("logical versions do not exactly cover unique storages")
    clean_versions: dict[str, int] = {}
    for key, value in versions.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise StorageGraphM0Error(f"logical version for {key!r} is invalid")
        clean_versions[str(key)] = value
    return logical_by_name, clean_versions, metadata.get("user_metadata")


def _resolve_args(value: Any, tensors: Mapping[str, torch.Tensor]) -> Any:
    if isinstance(value, Mapping):
        if set(value) == {"tensor"}:
            name = value["tensor"]
            if not isinstance(name, str) or name not in tensors:
                raise StorageGraphM0Error(f"unknown tensor argument {name!r}")
            return tensors[name]
        return {str(k): _resolve_args(v, tensors) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_args(v, tensors) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise StorageGraphM0Error("NaN and infinity are outside canonical M0 arguments")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise StorageGraphM0Error(f"argument type {type(value)!r} is outside the closed M0 tree")


def _guard(value: Any, state: dict[str, Any] | None = None) -> Any:
    if state is None:
        state = {"token_groups": {}, "next_group": 0}
    if torch.is_tensor(value):
        if value.layout is not torch.strided:
            raise StorageGraphM0Error("M0 admits only strided tensor layouts")
        token = _storage_token(value)
        if token not in state["token_groups"]:
            state["token_groups"][token] = state["next_group"]
            state["next_group"] += 1
        return {
            "kind": "tensor", "dtype": str(value.dtype),
            "shape": [int(v) for v in value.shape],
            "stride": [int(v) for v in value.stride()],
            "storage_offset": int(value.storage_offset()),
            "storage_nbytes": int(value.untyped_storage().nbytes()),
            "device": str(value.device),
            "layout": str(value.layout),
            "requires_grad": bool(value.requires_grad),
            "is_conj": bool(value.is_conj()),
            "is_neg": bool(value.is_neg()),
            "alias_group": state["token_groups"][token],
        }
    if isinstance(value, list):
        return {"kind": "list", "items": [_guard(v, state) for v in value]}
    if isinstance(value, tuple):
        return {"kind": "tuple", "items": [_guard(v, state) for v in value]}
    if isinstance(value, Mapping):
        return {"kind": "record", "items": {
            str(k): _guard(v, state) for k, v in sorted(value.items())
        }}
    if isinstance(value, float) and not math.isfinite(value):
        raise StorageGraphM0Error("non-finite registration guard")
    if value is None or isinstance(value, (bool, int, float, str)):
        return {"kind": "scalar", "type": type(value).__name__, "value": value}
    raise StorageGraphM0Error(f"registration example type {type(value)!r} is unsupported")


def _check_guard(
    value: Any, guard: Any, path: str = "args", state: dict[str, Any] | None = None,
) -> None:
    if state is None:
        state = {"token_to_group": {}, "group_to_token": {}}
    kind = guard["kind"]
    if kind == "tensor":
        if not torch.is_tensor(value):
            raise StorageGraphM0Error(f"{path} is not a tensor")
        if value.layout is not torch.strided:
            raise StorageGraphM0Error(f"{path} uses a non-strided tensor layout")
        actual = {
            "dtype": str(value.dtype), "shape": list(value.shape),
            "stride": list(value.stride()),
            "storage_offset": int(value.storage_offset()),
            "storage_nbytes": int(value.untyped_storage().nbytes()),
            "device": str(value.device),
            "layout": str(value.layout),
            "requires_grad": bool(value.requires_grad),
            "is_conj": bool(value.is_conj()),
            "is_neg": bool(value.is_neg()),
        }
        if any(actual[key] != guard[key] for key in actual):
            raise StorageGraphM0Error(f"{path} violates the captured tensor guard")
        token, group = _storage_token(value), guard["alias_group"]
        if state["token_to_group"].setdefault(token, group) != group:
            raise StorageGraphM0Error(f"{path} violates the captured alias partition")
        if state["group_to_token"].setdefault(group, token) != token:
            raise StorageGraphM0Error(f"{path} violates the captured alias partition")
        return
    if kind in ("list", "tuple"):
        expected_type = list if kind == "list" else tuple
        if not isinstance(value, expected_type) or len(value) != len(guard["items"]):
            raise StorageGraphM0Error(f"{path} violates the captured sequence guard")
        for index, (item, item_guard) in enumerate(zip(value, guard["items"])):
            _check_guard(item, item_guard, f"{path}[{index}]", state)
        return
    if kind == "record":
        if not isinstance(value, Mapping) or set(value) != set(guard["items"]):
            raise StorageGraphM0Error(f"{path} violates the captured record guard")
        for key, item_guard in guard["items"].items():
            _check_guard(value[key], item_guard, f"{path}.{key}", state)
        return
    if type(value).__name__ != guard["type"] or value != guard["value"]:
        raise StorageGraphM0Error(f"{path} violates the captured scalar guard")


def _clone_example_tree(value: Any) -> Any:
    leaves, spec = pytree.tree_flatten(value)
    tensor_names = {}
    tensors = {}
    for index, leaf in enumerate(leaves):
        if torch.is_tensor(leaf):
            name = f"leaf.{index}"
            tensor_names[index] = name
            tensors[name] = leaf
    if tensors:
        bundle = build_continuation(
            session_id="m0-register", continuation_id="examples", tensors=tensors,
        )
        target_device = next(iter(tensors.values())).device
        if any(tensor.device != target_device for tensor in tensors.values()):
            raise StorageGraphM0Error(
                "registration examples must occupy one exact device"
            )
        cloned, _ = materialize_continuation(bundle, device=target_device)
    else:
        cloned = {}
    replaced = [cloned[tensor_names[i]] if i in tensor_names else leaf
                for i, leaf in enumerate(leaves)]
    return pytree.tree_unflatten(replaced, spec)


def _tree_tensor_digest(value: Any) -> str:
    leaves, _ = pytree.tree_flatten(value)
    tensors = {f"leaf.{i}": leaf for i, leaf in enumerate(leaves) if torch.is_tensor(leaf)}
    if not tensors:
        return _canonical_digest({"tensors": []})
    bundle = build_continuation(
        session_id="m0-register", continuation_id="digest", tensors=tensors,
    )
    manifest, payload = split_continuation(bundle)
    return hashlib.sha256(manifest + payload).hexdigest()


def _compile_aten_only(
    implementation: Callable[..., Any], example_args: Sequence[Any],
) -> tuple[Callable[..., Any], str, Any]:
    guarded = _guard(tuple(example_args))
    cloned_args = _clone_example_tree(tuple(example_args))
    before_digest = _tree_tensor_digest(cloned_args)
    gm = make_fx(implementation)(*cloned_args)
    after_digest = _tree_tensor_digest(cloned_args)
    graph_material = []
    graph_has_write = False
    for node in gm.graph.nodes:
        if node.op == "call_function":
            target = node.target
            if target is operator.getitem:
                graph_material.append(("python::getitem", "pure_structural_projection"))
                continue
            if not isinstance(target, torch._ops.OpOverload):
                raise StorageGraphM0Error(
                    f"captured graph contains non-ATen target {target!r}"
                )
            schema = target._schema
            graph_has_write = graph_has_write or any(
                argument.alias_info is not None and bool(argument.alias_info.is_write)
                for argument in schema.arguments
            )
            if (
                torch.Tag.nondeterministic_seeded in getattr(target, "tags", ())
                or "Generator" in str(schema)
            ):
                raise StorageGraphM0Error(f"captured graph consumes uncarried RNG: {target}")
            graph_material.append((str(target), str(schema)))
        elif node.op not in {"placeholder", "output", "get_attr"}:
            raise StorageGraphM0Error(f"captured graph node {node.op!r} is outside ATen-only M0")
    if before_digest != after_digest and not graph_has_write:
        raise StorageGraphM0Error(
            "registration examples changed without a captured ATen schema write"
        )
    constants = []
    for name, tensor in sorted(gm.state_dict().items()):
        concrete = tensor.detach().cpu().contiguous()
        constants.append((name, str(concrete.dtype), list(concrete.shape),
                          hashlib.sha256(concrete.numpy().tobytes()).hexdigest()))
    digest = _canonical_digest({
        "graph": str(gm.graph), "operators": graph_material,
        "constants": constants, "guards": guarded,
    })
    return gm, digest, guarded


class StorageGraphM0Worker:
    """One bounded StorageGraph worker suitable for a TCP endpoint."""

    def __init__(
        self, *, device: torch.device | str = "cpu", worker_generation: int = 0,
        heartbeat_timeout_secs: float = 300,
        monitor_interval_secs: float = 60,
        sessions: SessionManager | None = None,
        store: PersistentStateStore | None = None,
        authority_store: PersistentStateStore | None = None,
        worker_process_epoch: str | None = None,
        worker_id: str | None = None,
    ):
        if isinstance(worker_generation, bool) or not isinstance(worker_generation, int) or worker_generation < 0:
            raise ValueError("worker_generation must be a non-negative integer")
        if worker_process_epoch is not None and (
            type(worker_process_epoch) is not str or not worker_process_epoch
        ):
            raise ValueError("worker_process_epoch must be a nonempty str when supplied")
        if worker_id is not None and (type(worker_id) is not str or not worker_id):
            raise ValueError("worker_id must be a nonempty str when supplied")
        self.device = torch.device(device)
        self.worker_generation = worker_generation
        self.worker_process_epoch = worker_process_epoch or ""
        self.worker_id = worker_id or ""
        self._owns_sessions = sessions is None
        self.sessions = sessions or SessionManager(
            # AUTO_VMU preserves the historical behaviour of this call site:
            # attach a global VMU if one exists. It previously read vmu=None,
            # which meant the same thing only by accident.
            vmu=AUTO_VMU, heartbeat_timeout_secs=heartbeat_timeout_secs,
            monitor_interval_secs=monitor_interval_secs,
        )
        self.store = store or PersistentStateStore(
            device=self.device, host_capacity_bytes=512 * 1024 * 1024,
            session_manager=self.sessions,
        )
        # Storage-native graphs keep tensor Data on ``self.device``. Their
        # content digest, CAS version and retry receipt are control metadata,
        # so placing them in a CPU store avoids turning a 32-byte authority
        # check into GPU work or a synchronization point.
        self.authority_store = authority_store or PersistentStateStore(
            device=torch.device("cpu"), host_capacity_bytes=64 * 1024 * 1024,
            session_manager=self.sessions,
        )
        self.registry = TransitionRegistry()
        self._programs: dict[str, _Program] = {}
        self._program_execution_counts: dict[str, int] = {}
        self._graphs: dict[str, _Graph] = {}
        self._lock = threading.RLock()
        # Storage-native Data lives in ``_Graph`` rather than in
        # PersistentStateStore.  The store's cleanup callback therefore cannot
        # reclaim it on its own: bind the second half of cleanup to the same
        # session lease.  Without this callback an expired client leaves its
        # live CUDA storage reachable from ``_graphs`` indefinitely.
        self.sessions.register_cleanup_callback(self._release_session_graphs)

    def close(self) -> None:
        # Stopping only the monitor leaves active sessions and storage-native
        # graphs live when a worker is shut down explicitly.  Run the normal
        # callback-backed cleanup path first so shutdown and lease expiry have
        # identical reclamation semantics. Injected production sessions are not
        # closed here; only this worker's graphs are released.
        if self._owns_sessions:
            self.sessions.cleanup_all()
            self.sessions.close()
        else:
            with self._lock:
                session_ids = {graph.session_id for graph in self._graphs.values()}
            for session_id in session_ids:
                self._release_session_graphs(session_id)
            self.sessions.unregister_cleanup_callback(self._release_session_graphs)

    def _release_session_graphs(self, session_id: str) -> None:
        """Remove every graph owned by ``session_id`` and drop live Data.

        SessionManager marks the lease DEAD before invoking callbacks.  We first
        make the graphs unreachable to new lookups, then acquire each graph lock
        so an already-started operation either finishes or observes the dead
        publication fence before its tensors are released.
        """
        with self._lock:
            graphs = [
                graph for graph in self._graphs.values()
                if graph.session_id == session_id
            ]
            for graph in graphs:
                self._graphs.pop(graph.graph_id, None)
        for graph in graphs:
            with graph.lock:
                graph.live_tensors = None
                graph.live_logical_by_name = None
                graph.live_logical_versions = None
                graph.live_storage_digests = None
                graph.live_user_metadata = None
                graph.live_commit_digest = None

    def register_program(
        self, *, name: str, implementation: Callable[..., Any],
        example_args: Sequence[Any], certified_no_external_effects: bool,
    ):
        if certified_no_external_effects is not True:
            raise StorageGraphM0Error(
                "deployment must explicitly certify no external/Python effects"
            )
        executable, graph_digest, guards = _compile_aten_only(
            implementation, example_args,
        )
        write_alias_groups = _derive_write_alias_groups(
            executable, example_args, guards,
        )
        spec = self.registry.register(
            name=name, implementation=implementation, input_schema={}, output_schema={},
            binds={
                "effect_policy": EFFECT_POLICY, "torch_version": str(torch.__version__),
                "captured_graph_digest": graph_digest,
                "captured_guards_digest": _canonical_digest(guards),
                "write_alias_groups": list(write_alias_groups),
            },
        )
        self._programs[spec.digest] = _Program(
            spec, executable, guards, write_alias_groups,
        )
        self._program_execution_counts[spec.digest] = 0
        return spec

    def program_execution_count(self, digest: str) -> int:
        return int(self._program_execution_counts.get(digest, 0))

    def open_session(self, *, session_id: str, epoch: int) -> dict[str, Any]:
        self.sessions.create_session(session_id=session_id)
        accepted = self.sessions.accept_epoch(session_id, epoch)
        return {"session_id": session_id, "session_epoch": accepted,
                "worker_generation": self.worker_generation}

    def heartbeat(self, *, session_id: str, epoch: int) -> dict[str, Any]:
        alive = self.sessions.heartbeat(session_id, expected_epoch=epoch)
        if not alive:
            raise StorageGraphM0Error("session is not alive")
        return {"session_id": session_id, "session_epoch": epoch, "alive": True}

    def close_session(self, *, session_id: str, epoch: int) -> dict[str, Any]:
        released = self.sessions.kill_session(
            session_id, expected_epoch=epoch,
        )
        return {
            "session_id": session_id, "session_epoch": epoch,
            "released_refs": released, "closed": True,
        }

    def seed(
        self, *, session_id: str, epoch: int, continuation_id: str,
        bundle: ContinuationBundle, publication_mode: str = "canonical",
        native_transaction_engine: str = "optimized",
    ) -> dict[str, Any]:
        if publication_mode not in {"canonical", "storage_native"}:
            raise StorageGraphM0Error("unknown publication mode")
        if native_transaction_engine not in {"optimized", "legacy_control"}:
            raise StorageGraphM0Error("unknown storage-native transaction engine")
        if publication_mode != "storage_native" and native_transaction_engine != "optimized":
            raise StorageGraphM0Error("legacy transaction control requires storage-native mode")
        validate_continuation(bundle)
        if bundle.session_id != session_id or bundle.continuation_id != continuation_id:
            raise StorageGraphM0Error("seed bundle identity disagrees with request")
        # The graph is not addressable until it is inserted into ``_graphs``.
        # Validate the fence first; holding SessionManager's (non-reentrant)
        # publication lock while ``persist`` registers lease refs would deadlock.
        # The final map insertion is the seed publication point.
        if self.sessions.accept_epoch(session_id, epoch) != epoch:
            raise StorageGraphM0Error("seed session epoch is not authoritative")
        with nullcontext():
            tensors, user_metadata = materialize_continuation(bundle, device=self.device)
            graph_id = f"sg-{uuid.uuid4().hex}"
            bundle_storage_to_logical: dict[str, str] = {}
            logical_by_name: dict[str, str] = {}
            for entry in bundle.tensors:
                local = str(entry["storage_id"])
                logical = bundle_storage_to_logical.setdefault(
                    local, f"{graph_id}:storage:{len(bundle_storage_to_logical)}",
                )
                logical_by_name[str(entry["name"])] = logical
            logical_versions = {value: 0 for value in logical_by_name.values()}
            metadata = _logical_metadata(
                graph_id=graph_id, session_id=session_id,
                worker_generation=self.worker_generation,
                logical_versions=logical_versions, logical_by_name=logical_by_name,
                tensors=tensors, user_metadata=user_metadata,
            )
            authoritative = build_continuation(
                session_id=session_id, continuation_id=continuation_id,
                tensors=tensors, metadata=metadata,
            )
            if publication_mode == "canonical":
                state_ids, _ = seed_continuation(
                    self.store, session_id=session_id, bundle=authoritative,
                    prefix=graph_id,
                )
                graph = _Graph(
                    graph_id, session_id, continuation_id, dict(state_ids),
                )
            else:
                authority_id = f"{graph_id}:authority"
                authority = torch.tensor(
                    list(bytes.fromhex(authoritative.digest)),
                    dtype=torch.uint8, device="cpu",
                )
                self.authority_store.persist(
                    state_id=authority_id, session_id=session_id,
                    tensor=authority, name="storage-graph-authority",
                )
                graph = _Graph(
                    graph_id, session_id, continuation_id,
                    {"__authority__": authority_id},
                    publication_mode="storage_native",
                    native_transaction_engine=native_transaction_engine,
                    live_tensors=dict(tensors),
                    live_logical_by_name=dict(logical_by_name),
                    live_logical_versions=dict(logical_versions),
                    live_storage_digests=_storage_digests(
                        authoritative, logical_by_name),
                    live_user_metadata=user_metadata,
                    live_commit_digest=authoritative.digest,
                )
            try:
                # Revalidate after all staging. Hidden state IDs are not
                # addressable through M0 until this guarded map insertion.
                with self.sessions.publication_guard(session_id, epoch):
                    with self._lock:
                        self._graphs[graph_id] = graph
            except Exception:
                for state_id in graph.state_ids.values():
                    state_store = (
                        self.authority_store
                        if graph.publication_mode == "storage_native"
                        else self.store
                    )
                    state_store.release(state_id=state_id, session_id=session_id)
                raise
        return self.describe(graph_id=graph_id, session_id=session_id)

    def seed_from_live(
        self, *, session_id: str, epoch: int, continuation_id: str,
        tensors: Mapping[str, torch.Tensor],
    ) -> dict[str, Any]:
        """Install caller-owned live tensors as a storage-native graph.

        Text may be aliased from an already-installed unique storage. This path
        does not materialize a continuation and does not clone the provided
        tensors.
        """
        if type(continuation_id) is not str or not continuation_id:
            raise StorageGraphM0Error("continuation_id must be a nonempty exact str")
        if not tensors:
            raise StorageGraphM0Error("seed_from_live requires at least one tensor")
        if self.sessions.accept_epoch(session_id, epoch) != epoch:
            raise StorageGraphM0Error("seed session epoch is not authoritative")
        graph_id = f"sg-{uuid.uuid4().hex}"
        token_to_logical: dict[int, str] = {}
        logical_by_name: dict[str, str] = {}
        for name, tensor in tensors.items():
            if not torch.is_tensor(tensor):
                raise StorageGraphM0Error(f"live value {name!r} is not a tensor")
            token = _storage_token(tensor)
            logical = token_to_logical.setdefault(
                token, f"{graph_id}:storage:{len(token_to_logical)}",
            )
            logical_by_name[str(name)] = logical
        logical_versions = {value: 0 for value in logical_by_name.values()}
        metadata = _logical_metadata(
            graph_id=graph_id, session_id=session_id,
            worker_generation=self.worker_generation,
            logical_versions=logical_versions, logical_by_name=logical_by_name,
            tensors=tensors, user_metadata=None,
        )
        authoritative = build_continuation(
            session_id=session_id, continuation_id=continuation_id,
            tensors=tensors, metadata=metadata,
        )
        authority_id = f"{graph_id}:authority"
        authority = torch.tensor(
            list(bytes.fromhex(authoritative.digest)),
            dtype=torch.uint8, device="cpu",
        )
        self.authority_store.persist(
            state_id=authority_id, session_id=session_id,
            tensor=authority, name="storage-graph-authority",
        )
        graph = _Graph(
            graph_id, session_id, continuation_id,
            {"__authority__": authority_id},
            publication_mode="storage_native",
            live_tensors=dict(tensors),
            live_logical_by_name=dict(logical_by_name),
            live_logical_versions=dict(logical_versions),
            live_storage_digests=_storage_digests(authoritative, logical_by_name),
            live_user_metadata=None,
            live_commit_digest=authoritative.digest,
        )
        try:
            with self.sessions.publication_guard(session_id, epoch):
                with self._lock:
                    self._graphs[graph_id] = graph
        except Exception:
            self.authority_store.release(state_id=authority_id, session_id=session_id)
            raise
        return self.describe(graph_id=graph_id, session_id=session_id)

    def _graph(self, graph_id: str, session_id: str) -> _Graph:
        with self._lock:
            graph = self._graphs.get(graph_id)
        if graph is None:
            raise StorageGraphM0Error(f"unknown graph {graph_id!r}")
        if graph.session_id != session_id:
            raise StorageGraphM0Error("graph belongs to another session")
        return graph

    def _physical_versions(self, graph: _Graph) -> dict[str, int]:
        # The store is authoritative. ``_Graph`` never becomes a second version
        # ledger.
        return {
            state_id: int(self.store.read_versioned(
                state_id=state_id, session_id=graph.session_id,
            )[1])
            for state_id in graph.state_ids.values()
        }

    def _validate_native_authority(self, graph: _Graph) -> dict[str, int]:
        if graph.publication_mode != "storage_native":
            raise StorageGraphM0Error("native authority requested for a canonical graph")
        if graph.live_commit_digest is None:
            raise StorageGraphM0Error("storage-native graph lacks commit identity")
        authority_id = graph.state_ids.get("__authority__")
        if authority_id is None:
            raise StorageGraphM0Error("storage-native graph lacks authority state")
        value, _version = self.authority_store.read_versioned(
            state_id=authority_id, session_id=graph.session_id,
        )
        observed = bytes(value.to(torch.uint8).tolist()).hex()
        if observed != graph.live_commit_digest:
            raise StorageGraphM0Error(
                "storage-native authority does not match the installed live graph"
            )
        return {authority_id: int(_version)}

    def _native_description(
        self, graph: _Graph, physical_versions: Mapping[str, int],
    ) -> dict[str, Any]:
        if any(value is None for value in (
            graph.live_tensors, graph.live_logical_by_name,
            graph.live_logical_versions, graph.live_commit_digest,
        )):
            raise StorageGraphM0Error("storage-native graph is incomplete")
        metadata = _logical_metadata(
            graph_id=graph.graph_id, session_id=graph.session_id,
            worker_generation=self.worker_generation,
            logical_versions=graph.live_logical_versions,
            logical_by_name=graph.live_logical_by_name,
            tensors=graph.live_tensors,
            user_metadata=graph.live_user_metadata,
        )
        return {
            "graph_id": graph.graph_id, "session_id": graph.session_id,
            "continuation_id": graph.continuation_id,
            "worker_generation": self.worker_generation,
            "physical_versions": dict(physical_versions),
            "logical_versions": dict(graph.live_logical_versions),
            "logical_by_name": dict(graph.live_logical_by_name),
            "views": metadata["storage_graph_m0"]["views"],
            "continuation_digest": graph.live_commit_digest,
            "publication_mode": "storage_native",
            "authority_device": "cpu",
            "authority_ledger": "cpu_persistent_state_store",
        }

    def describe(self, *, graph_id: str, session_id: str) -> dict[str, Any]:
        graph = self._graph(graph_id, session_id)
        with graph.lock:
            if graph.publication_mode == "storage_native":
                physical_versions = self._validate_native_authority(graph)
                return self._native_description(graph, physical_versions)
            physical_versions = self._physical_versions(graph)
            bundle = read_continuation(self.store, session_id=session_id, state_ids=graph.state_ids)
            tensors, metadata = materialize_continuation(bundle, device=self.device)
            logical, versions, _ = _validate_graph_metadata(
                metadata, tensors, graph_id=graph_id, session_id=session_id,
                worker_generation=self.worker_generation,
            )
            views = metadata["storage_graph_m0"]["views"]
            return {
                "graph_id": graph_id, "session_id": session_id,
                "continuation_id": graph.continuation_id,
                "worker_generation": self.worker_generation,
                "physical_versions": physical_versions,
                "logical_versions": versions, "logical_by_name": logical,
                "views": views, "continuation_digest": bundle.digest,
                "publication_mode": "canonical",
            }

    def read(self, *, graph_id: str, session_id: str) -> tuple[ContinuationBundle, dict[str, Any]]:
        graph = self._graph(graph_id, session_id)
        with graph.lock:
            if graph.publication_mode == "storage_native":
                physical_versions = self._validate_native_authority(graph)
                assert graph.live_tensors is not None
                assert graph.live_logical_by_name is not None
                assert graph.live_logical_versions is not None
                metadata = _logical_metadata(
                    graph_id=graph_id, session_id=session_id,
                    worker_generation=self.worker_generation,
                    logical_versions=graph.live_logical_versions,
                    logical_by_name=graph.live_logical_by_name,
                    tensors=graph.live_tensors,
                    user_metadata=graph.live_user_metadata,
                )
                bundle = build_continuation(
                    session_id=session_id,
                    continuation_id=graph.continuation_id,
                    tensors=graph.live_tensors, metadata=metadata,
                    version=max(graph.live_logical_versions.values(), default=0),
                )
                actual_digests = _storage_digests(
                    bundle, graph.live_logical_by_name,
                )
                if actual_digests != graph.live_storage_digests:
                    raise StorageGraphM0Error(
                        "live storage content disagrees with committed storage digests"
                    )
                return bundle, self._native_description(graph, physical_versions)
            bundle = read_continuation(self.store, session_id=session_id, state_ids=graph.state_ids)
            description = self.describe(graph_id=graph_id, session_id=session_id)
            return bundle, description

    def _execute_storage_native(
        self, *, graph: _Graph, program: _Program, spec: Any,
        request: Mapping[str, Any], request_digest: str,
        requested_physical: Mapping[str, int],
        requested_logical: Mapping[str, int], output_mode: str,
        epoch: int,
    ) -> dict[str, Any]:
        session_id = graph.session_id
        request_id = str(request["request_id"])
        with graph.lock:
            replay = self.authority_store.replay_transition_receipt(
                session_id=session_id, transition_id=request_id,
                transition_digest=request_digest,
            )
            if replay is not None:
                return replay
            if any(value is None for value in (
                graph.live_tensors, graph.live_logical_by_name,
                graph.live_logical_versions, graph.live_storage_digests,
                graph.live_commit_digest,
            )):
                raise StorageGraphM0Error("storage-native graph is incomplete")
            committed = graph.live_tensors
            logical_by_name = graph.live_logical_by_name
            logical_versions = graph.live_logical_versions
            storage_digests = graph.live_storage_digests
            phase_started = time.perf_counter_ns()
            authority_validations = 1
            if graph.native_transaction_engine == "legacy_control":
                # Prospective causal control: reconstruct v1's redundant
                # authority lookup inside the current, otherwise identical,
                # transaction and measurement path.
                self._validate_native_authority(graph)
                authority_validations = 2
            current_physical = self._validate_native_authority(graph)
            authority_ns = time.perf_counter_ns() - phase_started
            if dict(requested_physical) != current_physical:
                raise StorageGraphM0Error("stale physical graph version")
            if dict(requested_logical) != logical_versions:
                raise StorageGraphM0Error("stale logical storage version")
            if request.get("expected_continuation_digest") != graph.live_commit_digest:
                raise StorageGraphM0Error("continuation digest mismatch")
            with self.sessions.publication_guard(session_id, epoch):
                pass

            committed_args = _resolve_args(request.get("args", []), committed)
            if not isinstance(committed_args, list):
                raise StorageGraphM0Error("top-level args must be a list")
            _check_guard(tuple(committed_args), program.guards)
            token_groups: dict[int, int] = {}
            _guard_token_groups(tuple(committed_args), program.guards, token_groups)
            token_to_logical = {
                _storage_token(tensor): logical_by_name[name]
                for name, tensor in committed.items()
            }
            writable = {
                token_to_logical[token]
                for token, group in token_groups.items()
                if group in program.write_alias_groups and token in token_to_logical
            }
            phase_started = time.perf_counter_ns()
            staged, staged_bytes = _clone_selected_storage_graph(
                committed, logical_by_name, writable,
            )
            clone_ns = time.perf_counter_ns() - phase_started
            args = _resolve_args(request.get("args", []), staged)
            initial_tokens = {
                name: _storage_token(tensor) for name, tensor in staged.items()
            }
            authoritative = set(logical_versions)
            recorder = _EffectRecorder(
                {_storage_token(tensor): logical_by_name[name]
                 for name, tensor in staged.items()},
                authoritative=authoritative, allowed_writes=writable,
                refuse_unstaged_writes=True,
            )
            phase_started = time.perf_counter_ns()
            with recorder:
                self._program_execution_counts[spec.digest] += 1
                output = program.executable(*args)
            if self.device.type == "cuda":
                torch.cuda.current_stream(self.device).synchronize()
            execution_ns = time.perf_counter_ns() - phase_started
            unknown = list(recorder.unknown)
            rebound = sorted(
                name for name, tensor in staged.items()
                if _storage_token(tensor) != initial_tokens[name]
            )
            if rebound:
                unknown.append(f"authoritative_storage_topology_changed:{rebound}")
            runtime_writes = {
                item for operation in recorder.operations for item in operation.writes
                if item in authoritative
            }
            if runtime_writes != writable:
                unknown.append(
                    "static_runtime_write_set_disagreement:"
                    f"static={sorted(writable)},runtime={sorted(runtime_writes)}"
                )
            if unknown:
                raise UnknownStorageEffect(";".join(sorted(set(unknown))))

            next_digests = dict(storage_digests)
            hashed_bytes = 0
            phase_started = time.perf_counter_ns()
            if writable:
                representatives: dict[str, torch.Tensor] = {}
                representative_logical: dict[str, str] = {}
                for name, logical in sorted(logical_by_name.items()):
                    if logical in writable and logical not in representatives:
                        representatives[logical] = staged[name]
                        representative_logical[logical] = logical
                if graph.native_transaction_engine == "legacy_control":
                    digest_bundle = build_continuation(
                        session_id=session_id,
                        continuation_id=f"{request_id}:written-storages",
                        tensors=representatives,
                    )
                    next_digests.update(_storage_digests(
                        digest_bundle, representative_logical,
                    ))
                    hashed_bytes = digest_bundle.charged_bytes
                    digest_primitive = "full_continuation_bundle"
                else:
                    digest_by_name, storage_by_name, hashed_bytes = (
                        digest_tensor_storages(representatives)
                    )
                    if len(set(storage_by_name.values())) != len(representatives):
                        raise StorageGraphM0Error(
                            "distinct logical writable storages collapsed during hashing"
                        )
                    next_digests.update({
                        representative_logical[name]: digest
                        for name, digest in digest_by_name.items()
                    })
                    digest_primitive = "digest_tensor_storages"
            else:
                digest_primitive = (
                    "full_continuation_bundle"
                    if graph.native_transaction_engine == "legacy_control"
                    else "digest_tensor_storages"
                )
            digest_ns = time.perf_counter_ns() - phase_started
            changed = sorted(
                logical for logical in writable
                if next_digests[logical] != storage_digests[logical]
            )
            next_versions = dict(logical_versions)
            for logical in runtime_writes:
                next_versions[logical] += 1
            next_metadata = _logical_metadata(
                graph_id=graph.graph_id, session_id=session_id,
                worker_generation=self.worker_generation,
                logical_versions=next_versions,
                logical_by_name=logical_by_name,
                tensors=staged, user_metadata=graph.live_user_metadata,
            )
            views = next_metadata["storage_graph_m0"]["views"]
            next_commit_digest = _canonical_digest({
                "schema": "djinn.storage-native-commit/v1",
                "prior_commit_digest": graph.live_commit_digest,
                "request_digest": request_digest,
                "logical_versions": next_versions,
                "storage_digests": next_digests,
                "views": views,
            })

            phase_started = time.perf_counter_ns()
            output_tensors = {
                f"output.{index}": tensor
                for index, tensor in enumerate(_tensor_leaves(output))
            }
            if not output_tensors:
                raise StorageGraphM0Error("M0 requires at least one tensor output")
            output_views = [
                _plain_view(TensorView(
                    name=name, storage_id=recorder.logical(tensor),
                    dtype=str(tensor.dtype), shape=tuple(tensor.shape),
                    stride=tuple(tensor.stride()),
                    storage_offset=int(tensor.storage_offset()),
                ))
                for name, tensor in output_tensors.items()
            ]
            payload_tensors = output_tensors
            if output_mode == "resident":
                payload_tensors = {
                    name: tensor for name, tensor in output_tensors.items()
                    if recorder.logical(tensor) not in authoritative
                }
            if payload_tensors:
                output_bundle = build_continuation(
                    session_id=session_id,
                    continuation_id=f"{request_id}:outputs",
                    tensors=payload_tensors,
                    metadata={"logical_views": output_views,
                              "payload_names": sorted(payload_tensors)},
                    produced_by=spec.digest,
                )
                output_manifest, output_payload = split_continuation(output_bundle)
                output_digest = output_bundle.digest
            else:
                output_manifest, output_payload = b"", b""
                output_digest = _canonical_digest({
                    "request_id": request_id, "output_views": output_views,
                    "payload_names": [],
                })
            effects = [{
                "operator": operation.operator,
                "schema_digest": operation.schema_digest,
                "reads": list(operation.reads), "writes": list(operation.writes),
                "returned_views": [_plain_view(view)
                                   for view in operation.returned_views],
            } for operation in recorder.operations]
            output_ns = time.perf_counter_ns() - phase_started

            authority_id = graph.state_ids["__authority__"]
            authority_value = torch.tensor(
                list(bytes.fromhex(next_commit_digest)),
                dtype=torch.uint8, device="cpu",
            )
            receipt = self.authority_store.compare_and_swap_many(
                session_id=session_id,
                updates={authority_id: (current_physical[authority_id], authority_value)},
                transition_id=request_id, transition_digest=request_digest,
                preconditions=dict(current_physical),
                publication_guard=lambda: self.sessions.publication_guard(session_id, epoch),
                receipt_metadata={
                    "request_digest": request_digest, "program_digest": spec.digest,
                    "graph_id": graph.graph_id,
                    "worker_generation": self.worker_generation,
                    "session_epoch": epoch,
                    "logical_versions_before": dict(logical_versions),
                    "logical_versions_after": next_versions,
                    "writes": sorted(runtime_writes), "changed_storages": changed,
                    "operation_effects": effects, "output_mode": output_mode,
                    "output_views": output_views,
                    "output_payload_names": sorted(payload_tensors),
                    "output_manifest": output_manifest,
                    "output_payload": output_payload,
                    "output_digest": output_digest,
                    "continuation_digest": next_commit_digest,
                    "publication_engine": "storage_native",
                    "native_transaction_engine": graph.native_transaction_engine,
                    "native_digest_primitive": digest_primitive,
                    "native_authority_validations": authority_validations,
                    "authority_device": "cpu",
                    "authority_ledger": "cpu_persistent_state_store",
                    "staged_unique_bytes": staged_bytes,
                    "hashed_unique_bytes": hashed_bytes,
                    "native_authority_ns": authority_ns,
                    "native_clone_ns": clone_ns,
                    "native_execution_ns": execution_ns,
                    "native_digest_ns": digest_ns,
                    "native_output_ns": output_ns,
                    "external_effects_covered": False,
                },
            )
            # The graph lock prevents a reader or replay from observing the
            # authority receipt before the matching live graph is installed.
            graph.live_tensors = staged
            graph.live_logical_versions = next_versions
            graph.live_storage_digests = next_digests
            graph.live_commit_digest = next_commit_digest
            return receipt

    def execute(self, request: Mapping[str, Any]) -> dict[str, Any]:
        session_id = request.get("session_id")
        graph_id = request.get("graph_id")
        request_id = request.get("request_id")
        if not all(isinstance(v, str) and v for v in (session_id, graph_id, request_id)):
            raise StorageGraphM0Error("session_id, graph_id and request_id are required")
        graph = self._graph(graph_id, session_id)
        spec = self.registry.resolve(request.get("program_digest"))
        program = self._programs.get(spec.digest)
        if program is None:
            raise StorageGraphM0Error("registered program lacks an admitted ATen graph")
        if request.get("schema_version") != spec.schema_version:
            raise StorageGraphM0Error("program schema version mismatch")
        if request.get("worker_generation") != self.worker_generation:
            raise StorageGraphM0Error("stale worker generation")
        epoch = request.get("session_epoch")
        expected_physical = request.get("expected_physical_versions")
        expected_logical = request.get("expected_logical_versions")
        if not isinstance(expected_physical, Mapping) or not isinstance(expected_logical, Mapping):
            raise StorageGraphM0Error("complete expected physical and logical versions are required")
        expected_digest = request.get("expected_continuation_digest")
        output_mode = request.get("output_mode", "materialize")
        if output_mode not in {"materialize", "resident"}:
            raise StorageGraphM0Error("output_mode must be materialize or resident")
        material = {
            "session_id": session_id, "graph_id": graph_id,
            "continuation_id": request.get("continuation_id"), "request_id": request_id,
            "program_digest": spec.digest, "schema_version": spec.schema_version,
            "worker_generation": self.worker_generation, "session_epoch": epoch,
            "expected_physical_versions": dict(expected_physical),
            "expected_logical_versions": dict(expected_logical),
            "expected_continuation_digest": expected_digest,
            "output_mode": output_mode,
            "args": request.get("args", []),
        }
        request_digest = _canonical_digest(material)
        if request.get("continuation_id") != graph.continuation_id:
            raise StorageGraphM0Error("continuation identity mismatch")

        def exact_versions(value: Mapping[str, Any], label: str) -> dict[str, int]:
            result: dict[str, int] = {}
            for key, version in value.items():
                if (
                    not isinstance(key, str) or not key
                    or isinstance(version, bool) or not isinstance(version, int)
                    or version < 0
                ):
                    raise StorageGraphM0Error(f"{label} contains an invalid version")
                result[key] = version
            return result

        requested_physical = exact_versions(expected_physical, "physical versions")
        requested_logical = exact_versions(expected_logical, "logical versions")

        if graph.publication_mode == "storage_native":
            return self._execute_storage_native(
                graph=graph, program=program, spec=spec, request=request,
                request_digest=request_digest,
                requested_physical=requested_physical,
                requested_logical=requested_logical,
                output_mode=output_mode, epoch=epoch,
            )

        replay = self.store.replay_transition_receipt(
            session_id=session_id, transition_id=request_id,
            transition_digest=request_digest,
        )
        if replay is not None:
            return replay

        # Refuse a stale incarnation before native execution. The guard is
        # reacquired at CAS, so an epoch advance in between also fences publish.
        with self.sessions.publication_guard(session_id, epoch):
            pass

        with graph.lock:
            current_physical = self._physical_versions(graph)
            if requested_physical != current_physical:
                raise StorageGraphM0Error("stale physical graph version")
            with self.store.borrow_many_for_execution(
                session_id=session_id, expected_versions=dict(current_physical),
            ) as borrowed:
                manifest = bytes(borrowed[graph.state_ids["__manifest__"]].cpu().numpy())
                payload = bytes(borrowed[graph.state_ids["__payload__"]].cpu().numpy())
                bundle = join_continuation(manifest, payload)
                if bundle.digest != expected_digest:
                    raise StorageGraphM0Error("continuation digest mismatch")
                tensors, restored_metadata = materialize_continuation(bundle, device=self.device)
                logical_by_name, logical_versions, user_metadata = _validate_graph_metadata(
                    restored_metadata, tensors, graph_id=graph_id, session_id=session_id,
                    worker_generation=self.worker_generation,
                )
                if requested_logical != logical_versions:
                    raise StorageGraphM0Error("stale logical storage version")
                token_to_logical = {
                    _storage_token(tensor): logical_by_name[name]
                    for name, tensor in tensors.items()
                }
                before = build_continuation(
                    session_id=session_id, continuation_id="m0-before",
                    tensors=tensors,
                )
                before_digests = _storage_digests(before, logical_by_name)
                args = _resolve_args(request.get("args", []), tensors)
                if not isinstance(args, list):
                    raise StorageGraphM0Error("top-level args must be a list")
                _check_guard(tuple(args), program.guards)
                initial_tokens = {name: _storage_token(tensor) for name, tensor in tensors.items()}
                recorder = _EffectRecorder(token_to_logical)
                with recorder:
                    self._program_execution_counts[spec.digest] += 1
                    output = program.executable(*args)
                if self.device.type == "cuda":
                    torch.cuda.current_stream(self.device).synchronize()
                after = build_continuation(
                    session_id=session_id, continuation_id="m0-after",
                    tensors=tensors,
                )
                after_digests = _storage_digests(after, logical_by_name)

            authoritative = set(logical_versions)
            writes = sorted({item for op in recorder.operations for item in op.writes
                             if item in authoritative})
            changed = sorted(key for key in authoritative
                             if before_digests[key] != after_digests[key])
            unknown = list(recorder.unknown)
            rebound = sorted(
                name for name, tensor in tensors.items()
                if _storage_token(tensor) != initial_tokens[name]
            )
            if rebound:
                unknown.append(f"authoritative_storage_topology_changed:{rebound}")
            missing = sorted(set(changed) - set(writes))
            if missing:
                unknown.append(f"runtime_changed_storage_missing_schema_write:{missing}")
            if unknown:
                raise UnknownStorageEffect(";".join(sorted(set(unknown))))

            next_versions = dict(logical_versions)
            for storage_id in writes:
                next_versions[storage_id] += 1
            next_metadata = _logical_metadata(
                graph_id=graph_id, session_id=session_id,
                worker_generation=self.worker_generation,
                logical_versions=next_versions, logical_by_name=logical_by_name,
                tensors=tensors, user_metadata=user_metadata,
            )
            next_bundle = build_continuation(
                session_id=session_id, continuation_id=graph.continuation_id,
                tensors=tensors, metadata=next_metadata, version=bundle.version + 1,
                produced_by=spec.digest,
            )
            next_values = continuation_state_values(next_bundle, device=self.device)
            updates = {
                graph.state_ids[key]: (current_physical[graph.state_ids[key]], value)
                for key, value in next_values.items()
            }

            output_tensors = {
                f"output.{index}": tensor
                for index, tensor in enumerate(_tensor_leaves(output))
            }
            if not output_tensors:
                raise StorageGraphM0Error("M0 requires at least one tensor output")
            output_views = []
            for name, tensor in output_tensors.items():
                output_views.append(_plain_view(TensorView(
                    name=name, storage_id=recorder.logical(tensor),
                    dtype=str(tensor.dtype), shape=tuple(tensor.shape),
                    stride=tuple(tensor.stride()),
                    storage_offset=int(tensor.storage_offset()),
                )))
            payload_tensors = output_tensors
            if output_mode == "resident":
                payload_tensors = {
                    name: tensor for name, tensor in output_tensors.items()
                    if recorder.logical(tensor) not in authoritative
                }
            if payload_tensors:
                output_bundle = build_continuation(
                    session_id=session_id, continuation_id=f"{request_id}:outputs",
                    tensors=payload_tensors,
                    metadata={
                        "logical_views": output_views,
                        "payload_names": sorted(payload_tensors),
                    },
                    produced_by=spec.digest,
                )
                output_manifest, output_payload = split_continuation(output_bundle)
                output_digest = output_bundle.digest
            else:
                output_manifest, output_payload = b"", b""
                output_digest = _canonical_digest({
                    "request_id": request_id, "output_views": output_views,
                    "payload_names": [],
                })
            effects = [{
                "operator": op.operator, "schema_digest": op.schema_digest,
                "reads": list(op.reads), "writes": list(op.writes),
                "returned_views": [_plain_view(v) for v in op.returned_views],
            } for op in recorder.operations]

            receipt = self.store.compare_and_swap_many(
                session_id=session_id, updates=updates,
                transition_id=request_id, transition_digest=request_digest,
                preconditions=dict(current_physical),
                publication_guard=lambda: self.sessions.publication_guard(session_id, epoch),
                receipt_metadata={
                    "request_digest": request_digest, "program_digest": spec.digest,
                    "graph_id": graph_id, "worker_generation": self.worker_generation,
                    "session_epoch": epoch, "logical_versions_before": logical_versions,
                    "logical_versions_after": next_versions, "writes": writes,
                    "changed_storages": changed, "operation_effects": effects,
                    "output_mode": output_mode, "output_views": output_views,
                    "output_payload_names": sorted(payload_tensors),
                    "output_manifest": output_manifest, "output_payload": output_payload,
                    "output_digest": output_digest,
                    "continuation_digest": next_bundle.digest,
                    "external_effects_covered": False,
                },
            )
            return receipt


__all__ = [
    "EFFECT_POLICY", "M0_SCHEMA", "StorageGraphM0Error",
    "StorageGraphM0Worker", "UnknownStorageEffect",
]
