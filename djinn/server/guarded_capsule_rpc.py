"""Bounded non-pickle TCP transport for pre-registered guarded capsules."""

from __future__ import annotations

import socketserver
import threading
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from typing import Any, Mapping, Sequence

import torch

from djinn.core.continuation_bundle import build_continuation, materialize_continuation
from djinn.core.dtype_registry import resolve_torch_dtype
from djinn.server.registered_transition import join_continuation, split_continuation
from djinn.server.storage_graph_m0_rpc import (
    StorageGraphM0Client,
    StorageGraphRPCError,
    _encode,
    _recv,
)


class GuardedCapsuleRPCError(StorageGraphRPCError):
    pass


DEFAULT_MAX_ACTIVE_CONNECTIONS = 64
DEFAULT_MAX_INFLIGHT_RAW_BYTES = 256 * 1024 * 1024
DEFAULT_SOCKET_TIMEOUT_SECS = 30.0


def _complete_contiguous_storage_keys(
    tensors: Mapping[str, torch.Tensor],
) -> tuple[set[tuple[str, int]], set[tuple[str, int]]]:
    """Return all storage keys and those covered by one complete base tensor.

    Continuations deliberately serialize complete backing storages to retain
    alias topology.  A narrow view can therefore disclose bytes the caller did
    not name.  A storage is safe by default only when at least one supplied
    tensor is a contiguous, offset-zero view covering its complete allocation.
    """
    all_keys: set[tuple[str, int]] = set()
    complete: set[tuple[str, int]] = set()
    for tensor in tensors.values():
        storage = tensor.untyped_storage()
        key = (str(tensor.device), int(storage.data_ptr()))
        all_keys.add(key)
        if (
            int(tensor.storage_offset()) == 0
            and tensor.is_contiguous()
            and int(tensor.numel()) * int(tensor.element_size()) == int(storage.nbytes())
        ):
            complete.add(key)
    return all_keys, complete


def _descriptor_is_contiguous(shape: Sequence[int], stride: Sequence[int]) -> bool:
    if any(int(size) == 0 for size in shape):
        return True
    expected = 1
    for size, step in zip(reversed(shape), reversed(stride)):
        size = int(size)
        step = int(step)
        if size != 1 and step != expected:
            return False
        expected *= size
    return True


def _require_manifest_storage_upload_consent(bundle, *, authorized: bool) -> None:
    """Refuse implicit upload of bytes outside every complete input base."""
    complete: set[str] = set()
    storages = {str(entry["storage_id"]): entry for entry in bundle.storages}
    for tensor in bundle.tensors:
        storage_id = str(tensor["storage_id"])
        storage = storages[storage_id]
        dtype = resolve_torch_dtype(str(tensor["dtype"]))
        if dtype is None:
            continue  # join_continuation will issue the typed refusal.
        shape = tuple(int(value) for value in tensor["shape"])
        stride = tuple(int(value) for value in tensor["stride"])
        numel = 1
        for size in shape:
            numel *= size
        if (
            int(tensor["storage_offset"]) == 0
            and _descriptor_is_contiguous(shape, stride)
            and numel * int(torch.empty(0, dtype=dtype).element_size())
            == int(storage["nbytes"])
        ):
            complete.add(storage_id)
    incomplete = sorted(set(storages) - complete)
    if incomplete and authorized is not True:
        raise GuardedCapsuleRPCError(
            "input contains backing storages without a complete contiguous base; "
            "set allow_whole_storage_upload=True to authorize transmission of "
            f"all backing bytes ({incomplete})"
        )


def _flatten_tree(value: Any, tensors: dict[str, torch.Tensor]) -> Any:
    if torch.is_tensor(value):
        name = f"tensor.{len(tensors)}"
        tensors[name] = value
        return {"kind": "tensor", "name": name}
    if isinstance(value, tuple):
        return {"kind": "tuple", "items": [_flatten_tree(v, tensors) for v in value]}
    if isinstance(value, list):
        return {"kind": "list", "items": [_flatten_tree(v, tensors) for v in value]}
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("capsule RPC mappings require string keys")
        return {
            "kind": "mapping",
            "items": {key: _flatten_tree(item, tensors) for key, item in value.items()},
        }
    if value is None or isinstance(value, (bool, int, float, str)):
        return {"kind": "scalar", "value": value}
    raise TypeError(f"capsule RPC cannot encode tree leaf {type(value)!r}")


def _rebuild_tree(node: Mapping[str, Any], tensors: Mapping[str, torch.Tensor]) -> Any:
    kind = node.get("kind")
    if kind == "tensor":
        name = node.get("name")
        if not isinstance(name, str) or name not in tensors:
            raise GuardedCapsuleRPCError("tree references an absent tensor")
        return tensors[name]
    if kind == "tuple":
        return tuple(_rebuild_tree(item, tensors) for item in node.get("items", ()))
    if kind == "list":
        return [_rebuild_tree(item, tensors) for item in node.get("items", ())]
    if kind == "mapping":
        items = node.get("items")
        if not isinstance(items, Mapping):
            raise GuardedCapsuleRPCError("mapping tree node is malformed")
        return {str(key): _rebuild_tree(item, tensors) for key, item in items.items()}
    if kind == "scalar":
        value = node.get("value")
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
    raise GuardedCapsuleRPCError(f"unknown or malformed tree node {kind!r}")


def _bundle_tree(
    value: Any, *, continuation_id: str,
    allow_whole_storage_upload: bool = True,
):
    tensors: dict[str, torch.Tensor] = {}
    tree = _flatten_tree(value, tensors)
    if not tensors:
        return tree, None, None
    all_storages, complete_storages = _complete_contiguous_storage_keys(tensors)
    if all_storages - complete_storages and allow_whole_storage_upload is not True:
        raise GuardedCapsuleRPCError(
            "input contains a backing storage without a complete contiguous base; "
            "set allow_whole_storage_upload=True to authorize transmission of "
            "all backing bytes"
        )
    bundle = build_continuation(
        session_id="guarded-capsule-rpc",
        continuation_id=continuation_id,
        tensors=tensors,
    )
    manifest, payload = split_continuation(bundle)
    return tree, manifest, payload


def _unbundle_tree(
    tree: Mapping[str, Any], manifest: Mapping[str, Any] | None,
    payload: bytes | None, *, device: torch.device,
) -> Any:
    if manifest is None:
        tensors: Mapping[str, torch.Tensor] = {}
    else:
        bundle = join_continuation(manifest, payload)
        tensors, _ = materialize_continuation(bundle, device=device)
    return _rebuild_tree(tree, tensors)


class _Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self, address, capsules: Mapping[str, Any], *,
        max_active_connections: int,
        max_inflight_raw_bytes: int,
        socket_timeout_secs: float,
    ):
        self.capsules = dict(capsules)
        if not self.capsules:
            raise ValueError("capsule server requires at least one registered capsule")
        if max_active_connections <= 0:
            raise ValueError("max_active_connections must be positive")
        if max_inflight_raw_bytes < 0:
            raise ValueError("max_inflight_raw_bytes must be non-negative")
        if socket_timeout_secs <= 0:
            raise ValueError("socket_timeout_secs must be positive")
        self.max_active_connections = int(max_active_connections)
        self.max_inflight_raw_bytes = int(max_inflight_raw_bytes)
        self.socket_timeout_secs = float(socket_timeout_secs)
        self._connection_slots = threading.BoundedSemaphore(
            self.max_active_connections,
        )
        self._active_connections = 0
        self._connection_lock = threading.Lock()
        self._inflight_raw_bytes = 0
        self._inflight_lock = threading.Lock()
        super().__init__(address, _Handler)

    @property
    def active_connections(self) -> int:
        with self._connection_lock:
            return self._active_connections

    @property
    def inflight_raw_bytes(self) -> int:
        with self._inflight_lock:
            return self._inflight_raw_bytes

    def process_request(self, request, client_address) -> None:
        if not self._connection_slots.acquire(blocking=False):
            try:
                request.settimeout(self.socket_timeout_secs)
                request.sendall(_encode({
                    "ok": False,
                    "error_type": "ResourceExhausted",
                    "error": "guarded capsule connection limit reached",
                }))
            finally:
                self.shutdown_request(request)
            return
        with self._connection_lock:
            self._active_connections += 1
        try:
            super().process_request(request, client_address)
        except BaseException:
            with self._connection_lock:
                self._active_connections -= 1
            self._connection_slots.release()
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._connection_lock:
                self._active_connections -= 1
            self._connection_slots.release()

    @contextmanager
    def reserve_raw_bytes(self, amount: int):
        if amount < 0:
            raise GuardedCapsuleRPCError("declared raw-byte size is negative")
        with self._inflight_lock:
            if self._inflight_raw_bytes + amount > self.max_inflight_raw_bytes:
                raise GuardedCapsuleRPCError(
                    "guarded capsule in-flight raw-byte quota exceeded"
                )
            self._inflight_raw_bytes += amount
        try:
            yield
        finally:
            with self._inflight_lock:
                self._inflight_raw_bytes -= amount

    def dispatch(self, request: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(request, Mapping):
            raise GuardedCapsuleRPCError("request must be a mapping")
        operation = request.get("op")
        if operation == "describe":
            return {
                "capsules": {
                    name: {
                        "program_digest": capsule.program_digest,
                        "runtime_digest": capsule.runtime_digest,
                        "device": str(capsule.device if hasattr(capsule, "device") else capsule.runtime.device),
                    }
                    for name, capsule in self.capsules.items()
                }
            }
        if operation != "execute":
            raise GuardedCapsuleRPCError(f"unknown capsule RPC operation {operation!r}")
        name = request.get("capsule")
        if not isinstance(name, str) or name not in self.capsules:
            raise GuardedCapsuleRPCError("unknown registered capsule")
        request_id = request.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise GuardedCapsuleRPCError("non-empty request_id is required")
        capsule = self.capsules[name]
        device = torch.device(
            capsule.device if hasattr(capsule, "device") else capsule.runtime.device
        )
        tree = request.get("input_tree")
        if not isinstance(tree, Mapping):
            raise GuardedCapsuleRPCError("input tree is missing")
        manifest = request.get("input_manifest")
        payload = request.get("input_payload")
        bundle = None
        declared_raw_bytes = 0
        if manifest is not None:
            if not isinstance(payload, bytes):
                raise GuardedCapsuleRPCError("tensor input payload must be bytes")
            bundle = join_continuation(manifest, payload)
            declared_raw_bytes = sum(
                int(entry["nbytes"]) for entry in bundle.storages
            )
            if declared_raw_bytes != len(payload):
                raise GuardedCapsuleRPCError(
                    "manifest-declared raw bytes disagree with input payload"
                )
            _require_manifest_storage_upload_consent(
                bundle,
                authorized=request.get("whole_storage_upload_authorized") is True,
            )
        elif payload is not None:
            raise GuardedCapsuleRPCError("input payload lacks a manifest")
        with self.reserve_raw_bytes(declared_raw_bytes):
            if bundle is None:
                inputs = _rebuild_tree(tree, {})
            else:
                tensors, _ = materialize_continuation(bundle, device=device)
                inputs = _rebuild_tree(tree, tensors)
            if not isinstance(inputs, tuple):
                raise GuardedCapsuleRPCError("capsule input root must be a tuple")
            output, receipt = capsule.execute(
                *inputs, request_id=request_id,
            )
            output_tree, output_manifest, output_payload = _bundle_tree(
                output, continuation_id=f"rpc-output-{receipt.request_id}",
            )
        receipt_value = asdict(receipt) if is_dataclass(receipt) else dict(receipt)
        return {
            "output_tree": output_tree,
            "output_manifest": output_manifest,
            "output_payload": output_payload,
            "receipt": receipt_value,
        }


class _Handler(socketserver.BaseRequestHandler):
    def setup(self) -> None:
        super().setup()
        self.request.settimeout(self.server.socket_timeout_secs)  # type: ignore[attr-defined]

    def handle(self) -> None:
        while True:
            try:
                request = _recv(self.request)
            except EOFError:
                return
            except Exception as exc:
                self.request.sendall(_encode({
                    "ok": False, "error_type": type(exc).__name__,
                    "error": str(exc),
                }))
                return
            try:
                result = self.server.dispatch(request)  # type: ignore[attr-defined]
                response = {"ok": True, "result": result}
            except Exception as exc:
                response = {
                    "ok": False, "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            self.request.sendall(_encode(response))


class GuardedCapsuleRPCServer:
    def __init__(
        self, capsules: Mapping[str, Any], *, host: str = "127.0.0.1", port: int = 0,
        max_active_connections: int = DEFAULT_MAX_ACTIVE_CONNECTIONS,
        max_inflight_raw_bytes: int = DEFAULT_MAX_INFLIGHT_RAW_BYTES,
        socket_timeout_secs: float = DEFAULT_SOCKET_TIMEOUT_SECS,
    ) -> None:
        self._server = _Server(
            (host, port), capsules,
            max_active_connections=max_active_connections,
            max_inflight_raw_bytes=max_inflight_raw_bytes,
            socket_timeout_secs=socket_timeout_secs,
        )
        self._thread: threading.Thread | None = None

    @property
    def address(self) -> tuple[str, int]:
        host, port = self._server.server_address[:2]
        return str(host), int(port)

    @property
    def active_connections(self) -> int:
        return self._server.active_connections

    @property
    def inflight_raw_bytes(self) -> int:
        return self._server.inflight_raw_bytes

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("capsule RPC server already started")
        self._thread = threading.Thread(
            target=self._server.serve_forever, daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None


class GuardedCapsuleRPCClient(StorageGraphM0Client):
    def describe(self) -> dict[str, Any]:
        return self._call({"op": "describe"})

    def execute(
        self, capsule: str, inputs: Sequence[Any], *, request_id: str,
        output_device: torch.device | str = "cpu",
        allow_whole_storage_upload: bool = False,
    ) -> tuple[Any, Mapping[str, Any]]:
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("non-empty request_id is required")
        input_tree, manifest, payload = _bundle_tree(
            tuple(inputs), continuation_id=f"rpc-input-{request_id}",
            allow_whole_storage_upload=allow_whole_storage_upload,
        )
        envelope = {
            "op": "execute", "capsule": capsule, "request_id": request_id,
            "input_tree": input_tree, "input_manifest": manifest,
            "input_payload": payload,
            "whole_storage_upload_authorized": bool(allow_whole_storage_upload),
        }
        try:
            result = self._call(envelope)
        except (EOFError, OSError, TimeoutError):
            result = self._call(envelope)
        output = _unbundle_tree(
            result["output_tree"], result.get("output_manifest"),
            result.get("output_payload"), device=torch.device(output_device),
        )
        return output, result["receipt"]


__all__ = [
    "DEFAULT_MAX_ACTIVE_CONNECTIONS", "DEFAULT_MAX_INFLIGHT_RAW_BYTES",
    "DEFAULT_SOCKET_TIMEOUT_SECS",
    "GuardedCapsuleRPCClient", "GuardedCapsuleRPCError",
    "GuardedCapsuleRPCServer",
]
