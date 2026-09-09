"""Djinn-independent core for the equal-information Ray/PyTorch baseline.

The Ray actor in :mod:`ray_tensor_service` owns this object.  Keeping policy and
identity logic in a Ray-free core lets every CPU-verifiable acceptance plant run
before a Ray cluster or comparative measurement exists.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import time
import traceback
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import torch
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode


class OwnershipError(RuntimeError):
    pass


class StaleGenerationError(RuntimeError):
    pass


class HandleNotFound(RuntimeError):
    pass


class RequestIdentityConflict(RuntimeError):
    pass


class CapacityExceeded(RuntimeError):
    pass


class ComponentIdentityError(RuntimeError):
    pass


class RemoteProgramError(RuntimeError):
    """The operation's own exception identity and diagnostic."""

    def __init__(self, exc_type: str, message: str, tb: str):
        self.exc_type = exc_type
        self.remote_message = message
        self.remote_traceback = tb
        super().__init__(f"{exc_type}: {message}")


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _profile(value: Mapping[str, Any]) -> dict[str, Any]:
    """Round-trip through strict JSON to freeze a complete portable profile."""
    if not isinstance(value, Mapping):
        raise ComponentIdentityError("component profile must be a mapping")
    try:
        normalized = json.loads(_canonical_json(dict(value)))
    except (TypeError, ValueError) as exc:
        raise ComponentIdentityError(f"component profile is not strict JSON: {exc}") from exc
    if not isinstance(normalized, dict):
        raise ComponentIdentityError("component profile must normalize to an object")
    return normalized


@dataclass(frozen=True)
class ComponentSpec:
    component_id: str
    revision: str
    content_sha256: str
    declared_size_bytes: int
    profile: Mapping[str, Any]

    def canonical(self) -> dict[str, Any]:
        if not self.component_id or not self.revision:
            raise ComponentIdentityError("component id and revision must be non-empty")
        digest = self.content_sha256.lower()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ComponentIdentityError("content_sha256 must be 64 lowercase hex digits")
        if self.declared_size_bytes <= 0:
            raise ComponentIdentityError("declared_size_bytes must be positive")
        return {
            "component_id": self.component_id,
            "revision": self.revision,
            "content_sha256": digest,
            "declared_size_bytes": int(self.declared_size_bytes),
            "profile": _profile(self.profile),
        }

    @property
    def identity(self) -> str:
        h = hashlib.sha256(b"ray-pytorch-component-v1\0")
        h.update(_canonical_json(self.canonical()))
        return h.hexdigest()


@dataclass
class _CacheEntry:
    spec: ComponentSpec
    value: Any
    pins: int
    loaded_ns: int
    last_access_ns: int
    observed_tensor_bytes: int
    loaded_state_sha256: str


def _tensor_bytes(value: torch.Tensor) -> bytes:
    cpu = value.detach().cpu().contiguous()
    return cpu.view(torch.uint8).numpy().tobytes()


def _tensor_leaves(value: Any, path: str = "") -> list[tuple[str, torch.Tensor]]:
    if torch.is_tensor(value):
        return [(path or "$", value)]
    if isinstance(value, torch.nn.Module):
        return [(f"{path}.state.{name}", tensor) for name, tensor in
                value.state_dict(keep_vars=True).items() if torch.is_tensor(tensor)]
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("tensor graphs require string mapping keys")
        result = []
        for key in sorted(value):
            result.extend(_tensor_leaves(value[key], f"{path}.{key}"))
        return result
    if isinstance(value, (list, tuple)):
        result = []
        for index, item in enumerate(value):
            result.extend(_tensor_leaves(item, f"{path}.{index}"))
        return result
    return []


def tensor_graph_signature(value: Any) -> dict[str, Any]:
    """Content, layout, and cross-tensor storage partition."""
    leaves = _tensor_leaves(value)
    storage_groups: dict[tuple[str, int, int], int] = {}
    group_records: list[dict[str, Any]] = []
    tensors = []
    for path, tensor in leaves:
        storage = tensor.untyped_storage()
        storage_key = (str(tensor.device), int(storage.data_ptr()), int(storage.nbytes()))
        group = storage_groups.get(storage_key)
        if group is None:
            group = len(storage_groups)
            storage_groups[storage_key] = group
            byte_view = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
                storage, 0, (int(storage.nbytes()),), (1,))
            group_records.append({
                "group": group, "nbytes": int(storage.nbytes()),
                "content_sha256": hashlib.sha256(_tensor_bytes(byte_view)).hexdigest(),
            })
        tensors.append({
            "path": path, "group": group, "dtype": str(tensor.dtype),
            "shape": list(tensor.shape), "stride": list(tensor.stride()),
            "storage_offset": int(tensor.storage_offset()),
            "content_sha256": hashlib.sha256(_tensor_bytes(tensor)).hexdigest(),
        })
    return {"tensors": tensors, "storages": group_records,
            "storage_groups": len(storage_groups)}


def tensor_graph_topology(value: Any) -> dict[str, Any]:
    """Alias/layout signature without synchronizing tensor content to the CPU."""
    leaves = _tensor_leaves(value)
    storage_groups: dict[tuple[str, int, int], int] = {}
    tensors = []
    for path, tensor in leaves:
        storage = tensor.untyped_storage()
        key = (str(tensor.device), int(storage.data_ptr()), int(storage.nbytes()))
        group = storage_groups.setdefault(key, len(storage_groups))
        tensors.append({
            "path": path, "group": group, "storage_nbytes": int(storage.nbytes()),
            "dtype": str(tensor.dtype), "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "storage_offset": int(tensor.storage_offset()),
        })
    return {"tensors": tensors, "storage_groups": len(storage_groups)}


def _storage_token(tensor: torch.Tensor) -> int:
    return int(tensor.untyped_storage()._cdata)


class _DeclaredWriteFence(TorchDispatchMode):
    """Reject schema-declared writes into authoritative read-only storage."""

    def __init__(self, forbidden_tokens: set[int]):
        super().__init__()
        self.forbidden_tokens = forbidden_tokens

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        schema = getattr(func, "_schema", None)
        if schema is None:
            raise RuntimeError(f"unclassified tensor operation {func}")
        positional = list(args)
        for index, argument in enumerate(schema.arguments):
            value = positional[index] if index < len(positional) else kwargs.get(argument.name)
            alias = argument.alias_info
            if alias is None or not alias.is_write:
                continue
            leaves, _ = pytree.tree_flatten(value)
            for leaf in leaves:
                if torch.is_tensor(leaf) and _storage_token(leaf) in self.forbidden_tokens:
                    raise RuntimeError(
                        f"write to undeclared authoritative storage through {func}"
                    )
        return func(*args, **kwargs)


def component_behavior_signature(value: Any) -> dict[str, Any]:
    result = {"tensor_graph": tensor_graph_signature(value)}
    if isinstance(value, torch.nn.Module):
        result["modules"] = [
            {"name": name, "training": bool(module.training),
             "forward_hooks": sorted(str(key) for key in module._forward_hooks),
             "pre_hooks": sorted(str(key) for key in module._forward_pre_hooks),
             "backward_hooks": sorted(str(key) for key in module._backward_hooks)}
            for name, module in value.named_modules()
        ]
        config = getattr(value, "config", None)
        result["config"] = repr(config.to_dict() if hasattr(config, "to_dict") else config)
    return result


def _safe_tensor_graph_copy(value: Any) -> Any:
    buffer = io.BytesIO()
    torch.save(value, buffer)
    buffer.seek(0)
    return torch.load(buffer, map_location=None, weights_only=True)


def _clone_declared_storage_graph(
    tensors: Mapping[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], int, int]:
    """Clone each resident backing storage once and reconstruct every view."""
    raw_by_token: dict[int, torch.Tensor] = {}
    rebuilt: dict[str, torch.Tensor] = {}
    cloned_bytes = 0
    for name, tensor in tensors.items():
        if tensor.layout is not torch.strided or tensor.is_conj() or tensor.is_neg():
            raise RuntimeError("direct staging admits ordinary strided views only")
        token = _storage_token(tensor)
        raw = raw_by_token.get(token)
        if raw is None:
            nbytes = int(tensor.untyped_storage().nbytes())
            source = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
                tensor.untyped_storage(), 0, (nbytes,), (1,),
            )
            raw = source.clone()
            raw_by_token[token] = raw
            cloned_bytes += nbytes
        view = torch.empty(0, dtype=tensor.dtype, device=tensor.device).set_(
            raw.untyped_storage(), int(tensor.storage_offset()),
            tuple(tensor.shape), tuple(tensor.stride()),
        )
        view.requires_grad_(tensor.requires_grad)
        rebuilt[name] = view
    return rebuilt, cloned_bytes, len(raw_by_token)


def _cpu_tree(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, Mapping):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


def _update_value_digest(h: Any, value: Any) -> None:
    """Hash exact admitted values with unambiguous type and length framing."""
    if torch.is_tensor(value):
        meta = _canonical_json({
            "kind": "tensor", "dtype": str(value.dtype),
            "shape": list(value.shape), "stride": list(value.stride()),
            "storage_offset": int(value.storage_offset()),
        })
        payload = _tensor_bytes(value)
        h.update(b"T" + len(meta).to_bytes(8, "big") + meta)
        h.update(len(payload).to_bytes(8, "big") + payload)
        return
    if isinstance(value, Mapping):
        h.update(b"M" + len(value).to_bytes(8, "big"))
        if any(not isinstance(key, str) for key in value):
            raise TypeError("request mappings require string keys")
        for key in sorted(value):
            _update_value_digest(h, key)
            _update_value_digest(h, value[key])
        return
    if isinstance(value, (list, tuple)):
        h.update((b"L" if isinstance(value, list) else b"U") + len(value).to_bytes(8, "big"))
        for item in value:
            _update_value_digest(h, item)
        return
    if isinstance(value, bytes):
        h.update(b"B" + len(value).to_bytes(8, "big") + value)
        return
    if isinstance(value, str):
        encoded = value.encode("utf-8")
        h.update(b"S" + len(encoded).to_bytes(8, "big") + encoded)
        return
    if value is None:
        h.update(b"N")
        return
    if isinstance(value, bool):
        h.update(b"Z1" if value else b"Z0")
        return
    if isinstance(value, int):
        encoded = str(value).encode("ascii")
        h.update(b"I" + len(encoded).to_bytes(8, "big") + encoded)
        return
    if isinstance(value, float):
        encoded = value.hex().encode("ascii")
        h.update(b"F" + len(encoded).to_bytes(8, "big") + encoded)
        return
    raise TypeError(f"unsupported request value type: {type(value).__name__}")


def request_digest(*, program: bytes, handle_ids: list[str] | None,
                   expected_handle_versions: Mapping[str, int] | None,
                   inputs: Mapping[str, Any] | None, component_identity: str | None,
                   keep: bool, handle_ttl_s: float, receipt_ttl_s: float,
                   session_ttl_s: float,
                   writable_handle_ids: list[str] | None = None) -> str:
    h = hashlib.sha256(b"ray-pytorch-request-v1\0")
    _update_value_digest(h, program)
    _update_value_digest(h, list(handle_ids or []))
    _update_value_digest(h, dict(expected_handle_versions or {}))
    _update_value_digest(
        h,
        "__all_submitted__" if writable_handle_ids is None
        else list(writable_handle_ids),
    )
    _update_value_digest(h, dict(inputs or {}))
    _update_value_digest(h, _canonical_json(tensor_graph_signature(dict(inputs or {}))))
    _update_value_digest(h, component_identity)
    _update_value_digest(h, bool(keep))
    _update_value_digest(h, float(handle_ttl_s))
    _update_value_digest(h, float(receipt_ttl_s))
    _update_value_digest(h, float(session_ttl_s))
    return h.hexdigest()


def logical_value_bytes(value: Any) -> int:
    """A deterministic application-payload count, explicitly not wire bytes."""
    if torch.is_tensor(value):
        return len(_tensor_bytes(value)) + len(_canonical_json({
            "dtype": str(value.dtype), "shape": list(value.shape),
            "stride": list(value.stride()), "storage_offset": int(value.storage_offset()),
        }))
    if isinstance(value, Mapping):
        return sum(len(str(k).encode("utf-8")) + logical_value_bytes(v)
                   for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return sum(logical_value_bytes(v) for v in value)
    if isinstance(value, bytes):
        return len(value)
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    if value is None:
        return 1
    if isinstance(value, (bool, int, float)):
        return len(repr(value).encode("ascii"))
    return len(repr(value).encode("utf-8"))


class ProgrammableServiceCore:
    """Single-owner programmable service state; called serially by a Ray actor."""

    def __init__(self, *, device: str | torch.device, dtype: torch.dtype,
                 component_capacity_bytes: int, clock: Callable[[], float] = time.monotonic,
                 component_loader: Callable[[ComponentSpec, torch.device, torch.dtype], Any],
                 program_loader: Callable[[bytes], Callable[[dict[str, Any]], Any]],
                 component_guard_mode: str = "validation"):
        if component_capacity_bytes <= 0:
            raise ValueError("component_capacity_bytes must be positive")
        self.device = torch.device(device)
        self.dtype = dtype
        self.component_capacity_bytes = int(component_capacity_bytes)
        self._clock = clock
        self._loader = component_loader
        self._program_loader = program_loader
        if component_guard_mode not in {"validation", "trusted_sync"}:
            raise ValueError("component_guard_mode must be validation or trusted_sync")
        self.component_guard_mode = component_guard_mode
        self._components: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._handles: dict[str, dict[str, Any]] = {}
        self._generation: dict[str, int] = {}
        self._high_water: dict[str, int] = {}
        self._sessions_expires: dict[str, float] = {}
        self._adoption_tokens: dict[str, str] = {}
        self._receipts: dict[tuple[str, int, str], dict[str, Any]] = {}
        self._events: list[dict[str, Any]] = []
        self._stats = {
            "programs": 0, "replays": 0, "component_loads": 0,
            "component_hits": 0, "component_evictions": 0,
            "expired_handles": 0, "expired_sessions": 0, "expired_receipts": 0,
            "logical_request_bytes": 0, "logical_reply_bytes": 0,
            "transport_wire_request_bytes": None,
            "transport_wire_reply_bytes": None,
        }

    def _event(self, kind: str, **fields: Any) -> None:
        self._events.append({"kind": kind, "monotonic_s": self._clock(), **fields})

    def open_session(self, session_id: str, ttl_s: float = 300.0,
                     adoption_token: str | None = None) -> dict[str, Any]:
        if not session_id or not math.isfinite(ttl_s) or ttl_s <= 0:
            raise ValueError("session id and positive finite ttl are required")
        self.sweep_expired()
        live_token = self._adoption_tokens.get(session_id)
        if live_token is not None and adoption_token != live_token:
            raise OwnershipError(
                "reopening a live session requires its actor-issued adoption token")
        if live_token is None:
            live_token = uuid.uuid4().hex
            self._adoption_tokens[session_id] = live_token
        generation = self._high_water.get(session_id, 0) + 1
        self._high_water[session_id] = generation
        self._generation[session_id] = generation
        self._sessions_expires[session_id] = self._clock() + ttl_s
        self._event("session_open", session_id=session_id, generation=generation)
        return {"generation": generation, "adoption_token": live_token}

    def _check(self, session_id: str, generation: int, *, touch_ttl_s: float | None = None) -> None:
        self.sweep_expired()
        current = self._generation.get(session_id)
        if current is None:
            raise OwnershipError(f"unknown or expired session {session_id!r}")
        if generation != current:
            raise StaleGenerationError(f"generation {generation} stale; at {current}")
        if touch_ttl_s is not None:
            if not math.isfinite(touch_ttl_s) or touch_ttl_s <= 0:
                raise ValueError("session ttl must be positive and finite")
            self._sessions_expires[session_id] = self._clock() + touch_ttl_s

    @property
    def cache_bytes(self) -> int:
        return sum(e.spec.declared_size_bytes for e in self._components.values())

    def ensure_component(self, spec: ComponentSpec) -> dict[str, Any]:
        canonical = spec.canonical()
        identity = spec.identity
        if identity in self._components:
            entry = self._components.pop(identity)
            entry.last_access_ns = time.perf_counter_ns()
            self._components[identity] = entry
            self._stats["component_hits"] += 1
            self._event("component_hit", component_identity=identity)
            return {"identity": identity, "loaded": False, "evicted": []}
        size = int(canonical["declared_size_bytes"])
        if size > self.component_capacity_bytes:
            raise CapacityExceeded(
                f"component requires {size} bytes; capacity is {self.component_capacity_bytes}")
        evicted: list[str] = []
        while self.cache_bytes + size > self.component_capacity_bytes:
            victim = next((key for key, entry in self._components.items() if entry.pins == 0), None)
            if victim is None:
                raise CapacityExceeded("all resident components are in use")
            old = self._components.pop(victim)
            evicted.append(victim)
            self._stats["component_evictions"] += 1
            self._event("component_evict", component_identity=victim,
                        declared_size_bytes=old.spec.declared_size_bytes,
                        reason="capacity_lru")
        start = time.perf_counter_ns()
        value = self._loader(spec, self.device, self.dtype)
        if not _tensor_leaves(value):
            raise ComponentIdentityError("component loader returned no accountable tensors")
        loaded_signature = tensor_graph_signature(value)
        observed_tensor_bytes = sum(item["nbytes"] for item in loaded_signature["storages"])
        loaded_state_sha256 = hashlib.sha256(_canonical_json(loaded_signature)).hexdigest()
        load_ns = time.perf_counter_ns() - start
        self._components[identity] = _CacheEntry(
            spec=spec, value=value, pins=0, loaded_ns=load_ns,
            last_access_ns=time.perf_counter_ns(),
            observed_tensor_bytes=observed_tensor_bytes,
            loaded_state_sha256=loaded_state_sha256)
        self._stats["component_loads"] += 1
        self._event("component_load", component_identity=identity,
                    component_id=spec.component_id, revision=spec.revision,
                    declared_size_bytes=size, load_ns=load_ns, profile=canonical["profile"])
        self._events[-1].update(observed_tensor_bytes=observed_tensor_bytes,
                                loaded_state_sha256=loaded_state_sha256,
                                content_digest_scope="caller-pinned-artifact")
        return {"identity": identity, "loaded": True, "evicted": evicted,
                "load_ns": load_ns, "observed_tensor_bytes": observed_tensor_bytes,
                "loaded_state_sha256": loaded_state_sha256,
                "content_digest_scope": "caller-pinned-artifact"}

    def _resolve(self, session_id: str, handle_id: str, expected_version: int) -> torch.Tensor:
        record = self._handles.get(handle_id)
        if record is None:
            raise HandleNotFound(f"no such handle {handle_id!r}")
        if record["owner"] != session_id:
            raise OwnershipError(f"handle {handle_id!r} not owned by {session_id!r}")
        if record["version"] != expected_version:
            raise StaleGenerationError(
                f"handle {handle_id!r} version {expected_version} stale; "
                f"at {record['version']}")
        return record["tensor"]

    @staticmethod
    def _content_digest(value: torch.Tensor) -> str:
        h = hashlib.sha256()
        _update_value_digest(h, value)
        return h.hexdigest()

    @staticmethod
    def _isolated_keep_copy(result: Any) -> Any:
        """Break aliases to inputs/components while preserving result aliases.

        The safe tensor codec round trip retains the alias partition within the
        returned graph.  It also prevents a retained handle from becoming a
        mutable reference into a cached component or caller input.
        """
        return _safe_tensor_graph_copy(result)

    def _restore_component(self, identity: str, entry: _CacheEntry) -> None:
        """Restore an immutable component from its pinned loader before refusal."""
        try:
            entry.value = self._loader(entry.spec, self.device, self.dtype)
            entry.loaded_ns = 0
            signature = tensor_graph_signature(entry.value)
            entry.observed_tensor_bytes = sum(item["nbytes"] for item in signature["storages"])
            entry.loaded_state_sha256 = hashlib.sha256(_canonical_json(signature)).hexdigest()
            self._event("component_restore", component_identity=identity,
                        reason="mutation_refused")
        except Exception:
            self._components.pop(identity, None)
            self._event("component_drop", component_identity=identity,
                        reason="mutation_restore_failed")
            raise

    def execute(self, *, session_id: str, generation: int, request_id: str,
                program_bytes: bytes, handle_ids: list[str] | None = None,
                expected_handle_versions: Mapping[str, int] | None = None,
                inputs: Mapping[str, Any] | None = None,
                component_identity: str | None = None, keep: bool = False,
                handle_ttl_s: float = 300.0, receipt_ttl_s: float = 300.0,
                session_ttl_s: float = 300.0,
                writable_handle_ids: list[str] | None = None) -> dict[str, Any]:

        self._check(session_id, generation, touch_ttl_s=session_ttl_s)
        for ttl in (handle_ttl_s, receipt_ttl_s):
            if not math.isfinite(ttl) or ttl <= 0:
                raise ValueError("handle and receipt TTLs must be positive and finite")
        if keep and receipt_ttl_s > handle_ttl_s:
            raise ValueError(
                "a retained-handle receipt may not outlive the handles it replays")
        digest = request_digest(
            program=program_bytes, handle_ids=handle_ids,
            expected_handle_versions=expected_handle_versions, inputs=inputs,
            component_identity=component_identity, keep=keep,
            handle_ttl_s=handle_ttl_s, receipt_ttl_s=receipt_ttl_s,
            session_ttl_s=session_ttl_s,
            writable_handle_ids=writable_handle_ids)
        key = (session_id, generation, request_id)
        old = self._receipts.get(key)
        if old is not None:
            if old["digest"] != digest:
                raise RequestIdentityConflict(
                    f"request id {request_id!r} was reused with different content")
            self._stats["replays"] += 1
            self._event("request_replay", session_id=session_id, generation=generation,
                        request_id=request_id, request_digest=digest)
            return old["payload"]

        handle_ids = list(handle_ids or [])
        # Backward-compatible explicit-service default: submitted mutable
        # handles are writable unless the caller supplies a narrower effect set.
        writable_handle_ids = (
            list(handle_ids) if writable_handle_ids is None
            else list(writable_handle_ids)
        )
        expected_handle_versions = dict(expected_handle_versions or {})
        if set(handle_ids) != set(expected_handle_versions):
            raise StaleGenerationError(
                "expected_handle_versions must cover exactly the submitted handles")
        if len(set(writable_handle_ids)) != len(writable_handle_ids) or not \
                set(writable_handle_ids).issubset(handle_ids):
            raise StaleGenerationError(
                "writable_handle_ids must be a unique subset of submitted handles")

        component = None
        component_entry = None
        if component_identity is not None:
            component_entry = self._components.get(component_identity)
            if component_entry is None:
                raise ComponentIdentityError(f"component {component_identity!r} is not resident")
            self._components.move_to_end(component_identity)
            component = component_entry.value
        for hid in handle_ids:
            self._resolve(session_id, hid, expected_handle_versions[hid])
        # Stage only the declared writable storage closure. Every sibling view
        # sharing that storage is included, while a dispatch fence protects the
        # remaining authoritative tensors from undeclared writes. This is the
        # strongest equal-information use of the explicit effect set.
        authoritative = {
            hid: record["tensor"] for hid, record in self._handles.items()
            if record["owner"] == session_id
        }
        authoritative_versions = {
            hid: self._handles[hid]["version"] for hid in authoritative
        }
        token_by_handle = {
            hid: _storage_token(tensor) for hid, tensor in authoritative.items()
        }
        writable_tokens = {
            token_by_handle[hid] for hid in writable_handle_ids
            if hid in token_by_handle
        }
        selected = {
            hid: tensor for hid, tensor in authoritative.items()
            if token_by_handle[hid] in writable_tokens
        }
        staged = dict(authoritative)
        staging_started = time.perf_counter_ns()
        staged_unique_bytes = 0
        staged_unique_storages = 0
        if selected:
            cloned, staged_unique_bytes, staged_unique_storages = (
                _clone_declared_storage_graph(selected)
            )
            staged.update(cloned)
        staging_ns = time.perf_counter_ns() - staging_started
        before_writable_topology = tensor_graph_topology(selected)
        forbidden_tokens = set(token_by_handle.values()) - writable_tokens
        resolved = {hid: staged[hid] for hid in handle_ids}
        # One graph transfer preserves nested tensors and cross-input aliases.
        input_buffer = io.BytesIO()
        torch.save(dict(inputs or {}), input_buffer)
        input_buffer.seek(0)
        device_inputs = torch.load(
            input_buffer, map_location=self.device, weights_only=True)
        request_bytes = len(program_bytes) + logical_value_bytes(inputs or {}) + \
            logical_value_bytes(handle_ids or []) + logical_value_bytes(component_identity)
        before = self.resource_snapshot(include_events=False)
        component_before = component_behavior_signature(component) if component is not None else None
        if component_entry is not None:
            component_entry.pins += 1
        program_exc = None
        result = None
        try:
            # One authority: the exact bytes covered by the request digest are
            # deserialized here and are the callable that executes.
            fn = self._program_loader(program_bytes)
            with _DeclaredWriteFence(forbidden_tokens):
                result = fn({"handles": resolved, "inputs": device_inputs,
                             "component": component, "model": component,
                             "torch": torch, "dtype": self.dtype})
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        except Exception as exc:
            program_exc = (type(exc).__name__, str(exc), traceback.format_exc())
        finally:
            if component_entry is not None:
                component_entry.pins -= 1
        component_mutated = (
            self.component_guard_mode == "validation" and component is not None
            and component_behavior_signature(component) != component_before)
        if component_mutated and component_entry is not None and component_identity is not None:
            self._restore_component(component_identity, component_entry)
        if program_exc is not None:
            raise RemoteProgramError(*program_exc) from None
        if component_mutated:
            raise RemoteProgramError(
                "ComponentMutationRefused",
                "program attempted to mutate an immutable cached component; restored",
                "")

        # Prepare every fallible output/copy/accounting operation before publish.
        after_selected = {hid: staged[hid] for hid in selected}
        topology_changed = before_writable_topology != tensor_graph_topology(after_selected)
        if topology_changed:
            raise RemoteProgramError(
                "AuthoritativeTopologyChangeRefused",
                "declared writable storage changed its alias/layout topology", "",
            )
        resulting_versions = dict(authoritative_versions)
        for hid in selected:
            resulting_versions[hid] += 1

        pending_handles: dict[str, dict[str, Any]] = {}
        try:
            if keep:
                isolated_result = self._isolated_keep_copy(result)
                output_versions: dict[str, int] = {}
                def retain(value: Any) -> Any:
                    if torch.is_tensor(value):
                        handle_id = f"h-{uuid.uuid4().hex}"
                        pending_handles[handle_id] = {
                            "tensor": value.detach(), "owner": session_id,
                            "expires_at": self._clock() + handle_ttl_s, "version": 0,
                        }
                        output_versions[handle_id] = 0
                        return handle_id
                    if isinstance(value, Mapping):
                        if any(not isinstance(key, str) for key in value):
                            raise TypeError("retained result mappings require string keys")
                        return {key: retain(item) for key, item in value.items()}
                    if isinstance(value, list):
                        return [retain(item) for item in value]
                    if isinstance(value, tuple):
                        return tuple(retain(item) for item in value)
                    return value
                values = isolated_result if isinstance(isolated_result, dict) else {"result": isolated_result}
                output = retain(values)
                payload = {"handles": output, "handle_versions": output_versions}
            else:
                payload = {"value": _cpu_tree(result)}
            reply_bytes = logical_value_bytes(payload)
        except Exception as exc:
            raise RemoteProgramError(
                "OutputPreparationError", str(exc), traceback.format_exc()) from None

        # Atomic publication point under the actor's single-threaded mailbox.
        for hid, tensor in after_selected.items():
            self._handles[hid]["tensor"] = tensor
            self._handles[hid]["version"] = resulting_versions[hid]
        self._handles.update(pending_handles)
        self._stats["programs"] += 1
        self._stats["logical_request_bytes"] += request_bytes
        self._stats["logical_reply_bytes"] += reply_bytes
        after = self.resource_snapshot(include_events=False)
        receipt = {
            "session_id": session_id, "generation": generation,
            "request_id": request_id, "request_digest": digest,
            "component_identity": component_identity,
            "logical_request_bytes": request_bytes,
            "logical_reply_bytes": reply_bytes,
            "transport_wire_request_bytes": None,
            "transport_wire_reply_bytes": None,
            "resulting_handle_versions": {
                hid: resulting_versions[hid] for hid in handle_ids
            },
            "declared_writable_handles": list(writable_handle_ids),
            "staging_primitive": "direct_unique_storage_clone",
            "staged_unique_bytes": staged_unique_bytes,
            "staged_unique_storages": staged_unique_storages,
            "staging_ns": staging_ns,
            "resource_before": before, "resource_after": after,
        }
        payload = {**payload, "receipt": receipt}
        self._receipts[key] = {"digest": digest, "payload": payload,
                               "expires_at": self._clock() + receipt_ttl_s}
        self._event("request_complete", **{k: receipt[k] for k in
                    ("session_id", "generation", "request_id", "request_digest",
                     "component_identity", "logical_request_bytes", "logical_reply_bytes")})
        return payload

    def release(self, session_id: str, generation: int, handle_id: str) -> bool:
        self._check(session_id, generation)
        record = self._handles.get(handle_id)
        if record is None:
            return False
        if record["owner"] != session_id:
            raise OwnershipError(f"handle {handle_id!r} not owned by {session_id!r}")
        del self._handles[handle_id]
        self._event("handle_release", session_id=session_id, handle_id=handle_id)
        return True

    def close_session(self, session_id: str, generation: int) -> int:
        self._check(session_id, generation)
        removed = self._remove_session(session_id)
        self._event("session_close", session_id=session_id, generation=generation,
                    handles_removed=removed)
        return removed

    def _remove_session(self, session_id: str) -> int:
        handles = [key for key, value in self._handles.items() if value["owner"] == session_id]
        for key in handles:
            del self._handles[key]
        for key in [key for key in self._receipts if key[0] == session_id]:
            del self._receipts[key]
        self._generation.pop(session_id, None)
        self._sessions_expires.pop(session_id, None)
        self._adoption_tokens.pop(session_id, None)
        return len(handles)

    def sweep_expired(self) -> dict[str, int]:
        now = self._clock()
        expired_sessions = [sid for sid, deadline in self._sessions_expires.items()
                            if deadline <= now]
        for sid in expired_sessions:
            self._remove_session(sid)
            self._stats["expired_sessions"] += 1
            self._event("session_expire", session_id=sid)
        expired_handles = [hid for hid, record in self._handles.items()
                           if record["expires_at"] <= now]
        for hid in expired_handles:
            del self._handles[hid]
            self._stats["expired_handles"] += 1
            self._event("handle_expire", handle_id=hid)
        expired_receipts = [key for key, record in self._receipts.items()
                            if record["expires_at"] <= now]
        for key in expired_receipts:
            del self._receipts[key]
            self._stats["expired_receipts"] += 1
            self._event("receipt_expire", session_id=key[0], generation=key[1],
                        request_id=key[2])
        return {"sessions": len(expired_sessions), "handles": len(expired_handles),
                "receipts": len(expired_receipts)}

    def resource_snapshot(self, *, include_events: bool = True) -> dict[str, Any]:
        allocated = reserved = total = peak_allocated = peak_reserved = 0
        if self.device.type == "cuda":
            allocated = int(torch.cuda.memory_allocated(self.device))
            reserved = int(torch.cuda.memory_reserved(self.device))
            total = int(torch.cuda.get_device_properties(self.device).total_memory)
            peak_allocated = int(torch.cuda.max_memory_allocated(self.device))
            peak_reserved = int(torch.cuda.max_memory_reserved(self.device))
        result = {
            "device": str(self.device),
            "component_capacity_bytes": self.component_capacity_bytes,
            "component_cache_bytes": self.cache_bytes,
            "components": [entry.spec.canonical() | {
                "identity": identity, "pins": entry.pins, "load_ns": entry.loaded_ns,
                "observed_tensor_bytes": entry.observed_tensor_bytes,
                "loaded_state_sha256": entry.loaded_state_sha256,
                "content_digest_scope": "caller-pinned-artifact"}
                for identity, entry in self._components.items()],
            "handles": len(self._handles), "sessions": len(self._generation),
            "receipts": len(self._receipts),
            "hbm": {"allocated_bytes": allocated, "reserved_bytes": reserved,
                    "device_total_bytes": total, "peak_allocated_bytes": peak_allocated,
                    "peak_reserved_bytes": peak_reserved},
            "stats": dict(self._stats),
        }
        if include_events:
            result["events"] = list(self._events)
        return result
