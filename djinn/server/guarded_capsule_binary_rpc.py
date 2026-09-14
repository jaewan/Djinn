"""Two-plane binary TCP transport for pre-registered guarded capsules.

The control plane is bounded canonical JSON.  Continuation storage bytes travel
unchanged in a following raw plane, so they are neither base64-expanded nor
parsed as JSON.  This is deliberately a separate transport from
``guarded_capsule_rpc``: that implementation remains the JSON/base64 ablation.
"""

from __future__ import annotations

import json
import socket
import socketserver
import struct
import threading
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import torch

from djinn.core.continuation_bundle import MAX_PAYLOAD_BYTES, materialize_continuation
from djinn.server.guarded_capsule_rpc import (
    DEFAULT_MAX_ACTIVE_CONNECTIONS,
    DEFAULT_MAX_INFLIGHT_RAW_BYTES,
    DEFAULT_SOCKET_TIMEOUT_SECS,
    GuardedCapsuleRPCError,
    _bundle_tree,
    _rebuild_tree,
    _require_manifest_storage_upload_consent,
    _unbundle_tree,
)
from djinn.server.registered_transition import (
    MAX_MANIFEST_BYTES,
    check_manifest_bounds,
    join_continuation,
)


class GuardedCapsuleBinaryRPCError(GuardedCapsuleRPCError):
    """The binary guarded-capsule protocol refused a frame or operation."""


MAGIC = b"DJINNBIN"
VERSION = 1
# magic, version, three reserved zero bytes, JSON header bytes, raw bytes
PREFIX_STRUCT = struct.Struct("!8sB3xIQ")
PREFIX_BYTES = PREFIX_STRUCT.size
MAX_CONTROL_HEADER_BYTES = MAX_MANIFEST_BYTES + 1024 * 1024
MAX_RAW_PAYLOAD_BYTES = MAX_PAYLOAD_BYTES


def _canonical_json(value: Mapping[str, Any]) -> bytes:
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise GuardedCapsuleBinaryRPCError(
            f"control header is not canonical-JSON encodable: {exc}"
        ) from exc


def _manifest_object(manifest: bytes | None) -> Mapping[str, Any] | None:
    if manifest is None:
        return None
    check_manifest_bounds(manifest)
    try:
        value = json.loads(manifest.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GuardedCapsuleBinaryRPCError("continuation manifest is malformed") from exc
    if not isinstance(value, Mapping):
        raise GuardedCapsuleBinaryRPCError("continuation manifest must be an object")
    # split_continuation emits canonical JSON.  Preserve that identity instead
    # of silently normalising a different representation on the wire.
    if _canonical_json(value) != manifest:
        raise GuardedCapsuleBinaryRPCError("continuation manifest is not canonical JSON")
    return value


def _manifest_bytes_and_prevalidate(
    value: Any, *, raw_length: int, whole_storage_authorized: bool,
) -> bytes | None:
    if value is None:
        if raw_length != 0:
            raise GuardedCapsuleBinaryRPCError("raw payload lacks a manifest")
        return None
    if not isinstance(value, Mapping):
        raise GuardedCapsuleBinaryRPCError("continuation manifest must be an object")
    manifest = _canonical_json(value)
    check_manifest_bounds(manifest)
    storages = value.get("storages")
    tensors = value.get("tensors")
    if not isinstance(storages, list) or not isinstance(tensors, list):
        raise GuardedCapsuleBinaryRPCError(
            "continuation manifest lacks storage or tensor tables"
        )
    declared = 0
    for entry in storages:
        if not isinstance(entry, Mapping):
            raise GuardedCapsuleBinaryRPCError("storage descriptor must be an object")
        nbytes = entry.get("nbytes")
        if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes < 0:
            raise GuardedCapsuleBinaryRPCError("storage descriptor has invalid nbytes")
        declared += nbytes
        if declared > MAX_RAW_PAYLOAD_BYTES:
            raise GuardedCapsuleBinaryRPCError("manifest raw payload exceeds hard bound")
    if declared != raw_length:
        raise GuardedCapsuleBinaryRPCError(
            "manifest-declared raw bytes disagree with frame payload length"
        )
    _require_manifest_storage_upload_consent(
        SimpleNamespace(storages=storages, tensors=tensors),
        authorized=whole_storage_authorized,
    )
    return manifest


def _prefix(header_length: int, raw_length: int) -> bytes:
    if not 0 <= header_length <= MAX_CONTROL_HEADER_BYTES:
        raise GuardedCapsuleBinaryRPCError("binary control header exceeds bound")
    if not 0 <= raw_length <= MAX_RAW_PAYLOAD_BYTES:
        raise GuardedCapsuleBinaryRPCError("binary raw payload exceeds hard bound")
    return PREFIX_STRUCT.pack(MAGIC, VERSION, header_length, raw_length)


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    data = bytearray(size)
    view = memoryview(data)
    cursor = 0
    while cursor < size:
        count = sock.recv_into(view[cursor:])
        if count == 0:
            raise EOFError("connection closed during binary frame")
        cursor += count
    return bytes(data)


def _recv_control(
    sock: socket.socket, *, max_raw_payload_bytes: int,
) -> tuple[Mapping[str, Any], int, int]:
    prefix = _recv_exact(sock, PREFIX_BYTES)
    if prefix[9:12] != b"\0\0\0":
        raise GuardedCapsuleBinaryRPCError(
            "binary transport reserved prefix bytes must be zero"
        )
    magic, version, header_length, raw_length = PREFIX_STRUCT.unpack(prefix)
    if magic != MAGIC:
        raise GuardedCapsuleBinaryRPCError("bad binary transport magic")
    if version != VERSION:
        raise GuardedCapsuleBinaryRPCError("unsupported binary transport version")
    if header_length > MAX_CONTROL_HEADER_BYTES:
        raise GuardedCapsuleBinaryRPCError("binary control header exceeds bound")
    if raw_length > MAX_RAW_PAYLOAD_BYTES or raw_length > max_raw_payload_bytes:
        raise GuardedCapsuleBinaryRPCError("binary raw payload exceeds bound")
    encoded = _recv_exact(sock, header_length)
    try:
        header = json.loads(encoded.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GuardedCapsuleBinaryRPCError("malformed binary control JSON") from exc
    if not isinstance(header, Mapping):
        raise GuardedCapsuleBinaryRPCError("binary control header must be an object")
    if _canonical_json(header) != encoded:
        raise GuardedCapsuleBinaryRPCError("binary control header is not canonical JSON")
    return header, int(raw_length), PREFIX_BYTES + header_length


def _send_frame(
    sock: socket.socket, header: Mapping[str, Any], payload: bytes = b"",
) -> int:
    if not isinstance(payload, bytes):
        raise GuardedCapsuleBinaryRPCError("binary payload must be owned bytes")
    sent = _send_control(sock, header, raw_length=len(payload))
    return sent + _send_raw(sock, payload)


def _send_control(
    sock: socket.socket, header: Mapping[str, Any], *, raw_length: int,
) -> int:
    encoded = _canonical_json(header)
    prefix = _prefix(len(encoded), raw_length)
    sock.sendall(prefix)
    sock.sendall(encoded)
    return len(prefix) + len(encoded)


def _send_raw(sock: socket.socket, payload: bytes) -> int:
    if not isinstance(payload, bytes):
        raise GuardedCapsuleBinaryRPCError("binary payload must be owned bytes")
    if payload:
        sock.sendall(payload)
    return len(payload)


class _BinaryServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self, address, capsules: Mapping[str, Any], *,
        max_active_connections: int,
        max_inflight_raw_bytes: int,
        socket_timeout_secs: float,
    ) -> None:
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
        self._slots = threading.BoundedSemaphore(self.max_active_connections)
        self._connection_lock = threading.Lock()
        self._active_connections = 0
        self._inflight_lock = threading.Lock()
        self._inflight_raw_bytes = 0
        super().__init__(address, _BinaryHandler)

    @property
    def active_connections(self) -> int:
        with self._connection_lock:
            return self._active_connections

    @property
    def inflight_raw_bytes(self) -> int:
        with self._inflight_lock:
            return self._inflight_raw_bytes

    def process_request(self, request, client_address) -> None:
        if not self._slots.acquire(blocking=False):
            try:
                request.settimeout(self.socket_timeout_secs)
                _send_frame(request, {
                    "close": True,
                    "error": "guarded capsule connection limit reached",
                    "error_type": "ResourceExhausted",
                    "ok": False,
                })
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
            self._slots.release()
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._connection_lock:
                self._active_connections -= 1
            self._slots.release()

    @contextmanager
    def reserve_raw_bytes(self, amount: int):
        with self._inflight_lock:
            if self._inflight_raw_bytes + amount > self.max_inflight_raw_bytes:
                raise GuardedCapsuleBinaryRPCError(
                    "guarded capsule in-flight raw-byte quota exceeded"
                )
            self._inflight_raw_bytes += amount
        try:
            yield
        finally:
            with self._inflight_lock:
                self._inflight_raw_bytes -= amount

    def describe(self) -> dict[str, Any]:
        return {
            "capsules": {
                name: {
                    "device": str(
                        capsule.device
                        if hasattr(capsule, "device") else capsule.runtime.device
                    ),
                    "program_digest": capsule.program_digest,
                    "runtime_digest": capsule.runtime_digest,
                }
                for name, capsule in self.capsules.items()
            }
        }

    def execute_from_socket(
        self, header: Mapping[str, Any], raw_length: int, sock: socket.socket,
    ) -> tuple[dict[str, Any], bytes]:
        name = header.get("capsule")
        if not isinstance(name, str) or name not in self.capsules:
            raise GuardedCapsuleBinaryRPCError("unknown registered capsule")
        request_id = header.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise GuardedCapsuleBinaryRPCError("non-empty request_id is required")
        tree = header.get("input_tree")
        if not isinstance(tree, Mapping):
            raise GuardedCapsuleBinaryRPCError("input tree is missing")
        manifest = _manifest_bytes_and_prevalidate(
            header.get("input_manifest"), raw_length=raw_length,
            whole_storage_authorized=(
                header.get("whole_storage_upload_authorized") is True
            ),
        )
        capsule = self.capsules[name]
        device = torch.device(
            capsule.device if hasattr(capsule, "device") else capsule.runtime.device
        )
        # Reservation precedes the first recv of tensor bytes.  It remains held
        # through digest validation, materialization, execution and snapshot.
        with self.reserve_raw_bytes(raw_length):
            # The READY phase is what makes pre-admission operational rather
            # than merely a server-side ordering fact: a conforming client has
            # not sent any tensor byte when it receives this frame.
            _send_frame(sock, {"ok": True, "phase": "ready"})
            payload = _recv_exact(sock, raw_length)
            if manifest is None:
                inputs = _rebuild_tree(tree, {})
            else:
                bundle = join_continuation(manifest, payload)
                tensors, _ = materialize_continuation(bundle, device=device)
                inputs = _rebuild_tree(tree, tensors)
            if not isinstance(inputs, tuple):
                raise GuardedCapsuleBinaryRPCError("capsule input root must be a tuple")
            output, receipt = capsule.execute(*inputs, request_id=request_id)
            output_tree, output_manifest, output_payload = _bundle_tree(
                output, continuation_id=f"binary-output-{receipt.request_id}",
            )
        receipt_value = asdict(receipt) if is_dataclass(receipt) else dict(receipt)
        return {
            "ok": True,
            "result": {
                "output_manifest": _manifest_object(output_manifest),
                "output_tree": output_tree,
                "receipt": receipt_value,
            },
        }, output_payload or b""


class _BinaryHandler(socketserver.BaseRequestHandler):
    def setup(self) -> None:
        super().setup()
        self.request.settimeout(self.server.socket_timeout_secs)  # type: ignore[attr-defined]

    def handle(self) -> None:
        while True:
            try:
                header, raw_length, _ = _recv_control(
                    self.request, max_raw_payload_bytes=MAX_RAW_PAYLOAD_BYTES,
                )
            except EOFError as exc:
                # A clean peer close and a truncated fixed prefix both surface
                # as EOF. Sending is harmless in the former case (and may fail
                # with EPIPE); in the latter it provides the typed refusal.
                self._send_error(exc)
                return
            except Exception as exc:
                self._send_error(exc)
                return
            try:
                operation = header.get("op")
                if operation == "describe":
                    if raw_length != 0:
                        raise GuardedCapsuleBinaryRPCError(
                            "describe frame cannot carry a raw payload"
                        )
                    response = {"ok": True, "result": self.server.describe()}
                    payload = b""
                elif operation == "execute":
                    response, payload = self.server.execute_from_socket(  # type: ignore[attr-defined]
                        header, raw_length, self.request,
                    )
                else:
                    raise GuardedCapsuleBinaryRPCError(
                        f"unknown capsule RPC operation {operation!r}"
                    )
                self._send_response(response, payload)
            except Exception as exc:
                # Validation may reject before consuming the declared body.
                # Close after the error because the stream cannot be resynchronised.
                self._send_error(exc)
                return

    def _send_response(self, header: Mapping[str, Any], payload: bytes) -> None:
        _send_frame(self.request, header, payload)

    def _send_error(self, exc: BaseException) -> None:
        try:
            self._send_response({
                "close": True,
                "error": str(exc),
                "error_type": type(exc).__name__,
                "ok": False,
            }, b"")
        except (EOFError, OSError, TimeoutError):
            pass


class GuardedCapsuleBinaryRPCServer:
    def __init__(
        self, capsules: Mapping[str, Any], *, host: str = "127.0.0.1", port: int = 0,
        max_active_connections: int = DEFAULT_MAX_ACTIVE_CONNECTIONS,
        max_inflight_raw_bytes: int = DEFAULT_MAX_INFLIGHT_RAW_BYTES,
        socket_timeout_secs: float = DEFAULT_SOCKET_TIMEOUT_SECS,
    ) -> None:
        self._server = _BinaryServer(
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
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None


class GuardedCapsuleBinaryRPCClient:
    def __init__(
        self, host: str, port: int, *, timeout: float = DEFAULT_SOCKET_TIMEOUT_SECS,
        persistent: bool = False,
        max_receive_raw_bytes: int = DEFAULT_MAX_INFLIGHT_RAW_BYTES,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if max_receive_raw_bytes < 0:
            raise ValueError("max_receive_raw_bytes must be non-negative")
        self.address = (host, port)
        self.timeout = float(timeout)
        self.persistent = bool(persistent)
        self.max_receive_raw_bytes = int(max_receive_raw_bytes)
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self.connection_count = 0
        self.wire_request_bytes = 0
        self.wire_request_raw_bytes = 0
        self.wire_reply_bytes = 0

    def _connect(self) -> socket.socket:
        sock = socket.create_connection(self.address, timeout=self.timeout)
        self.connection_count += 1
        return sock

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()

    def _close_unlocked(self) -> None:
        if self._sock is not None:
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self._sock.close()
            self._sock = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _exchange(
        self, header: Mapping[str, Any], payload: bytes,
    ) -> tuple[Mapping[str, Any], bytes]:
        with self._lock:
            if self.persistent:
                if self._sock is None:
                    self._sock = self._connect()
                sock = self._sock
                try:
                    self.wire_request_bytes += _send_frame(sock, header, payload)
                    response, raw_length, control_bytes = _recv_control(
                        sock, max_raw_payload_bytes=self.max_receive_raw_bytes,
                    )
                    response_payload = _recv_exact(sock, raw_length)
                    self.wire_reply_bytes += control_bytes + raw_length
                except BaseException:
                    self._close_unlocked()
                    raise
            else:
                with self._connect() as sock:
                    self.wire_request_bytes += _send_frame(sock, header, payload)
                    response, raw_length, control_bytes = _recv_control(
                        sock, max_raw_payload_bytes=self.max_receive_raw_bytes,
                    )
                    response_payload = _recv_exact(sock, raw_length)
                    self.wire_reply_bytes += control_bytes + raw_length
            if response.get("close") is True:
                self._close_unlocked()
            if response.get("ok") is not True:
                raise GuardedCapsuleBinaryRPCError(
                    f"{response.get('error_type', 'RemoteError')}: "
                    f"{response.get('error', '')}"
                )
            return response, response_payload

    def _execute_exchange(
        self, header: Mapping[str, Any], payload: bytes,
    ) -> tuple[Mapping[str, Any], bytes]:
        """Execute the control/READY/raw/result handshake exactly once."""
        with self._lock:
            if self.persistent:
                if self._sock is None:
                    self._sock = self._connect()
                sock = self._sock
                try:
                    result = self._execute_on_socket(sock, header, payload)
                except BaseException:
                    self._close_unlocked()
                    raise
            else:
                with self._connect() as sock:
                    result = self._execute_on_socket(sock, header, payload)
            return result

    def _execute_on_socket(
        self, sock: socket.socket, header: Mapping[str, Any], payload: bytes,
    ) -> tuple[Mapping[str, Any], bytes]:
        self.wire_request_bytes += _send_control(
            sock, header, raw_length=len(payload),
        )
        ready, ready_raw_length, ready_control_bytes = _recv_control(
            sock, max_raw_payload_bytes=0,
        )
        ready_payload = _recv_exact(sock, ready_raw_length)
        self.wire_reply_bytes += ready_control_bytes + ready_raw_length
        if ready.get("close") is True:
            self._close_unlocked()
        if ready.get("ok") is not True:
            raise GuardedCapsuleBinaryRPCError(
                f"{ready.get('error_type', 'RemoteError')}: "
                f"{ready.get('error', '')}"
            )
        if ready.get("phase") != "ready" or ready_payload:
            raise GuardedCapsuleBinaryRPCError("server sent a malformed READY frame")
        raw_sent = _send_raw(sock, payload)
        self.wire_request_bytes += raw_sent
        self.wire_request_raw_bytes += raw_sent
        response, raw_length, control_bytes = _recv_control(
            sock, max_raw_payload_bytes=self.max_receive_raw_bytes,
        )
        response_payload = _recv_exact(sock, raw_length)
        self.wire_reply_bytes += control_bytes + raw_length
        if response.get("close") is True:
            self._close_unlocked()
        if response.get("ok") is not True:
            raise GuardedCapsuleBinaryRPCError(
                f"{response.get('error_type', 'RemoteError')}: "
                f"{response.get('error', '')}"
            )
        return response, response_payload

    def describe(self) -> dict[str, Any]:
        response, _ = self._exchange({"op": "describe"}, b"")
        result = response.get("result")
        if not isinstance(result, Mapping):
            raise GuardedCapsuleBinaryRPCError("describe response is malformed")
        return dict(result)

    def execute(
        self, capsule: str, inputs: Sequence[Any], *, request_id: str,
        output_device: torch.device | str = "cpu",
        allow_whole_storage_upload: bool = False,
    ) -> tuple[Any, Mapping[str, Any]]:
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("non-empty request_id is required")
        try:
            tree, manifest, payload = _bundle_tree(
                tuple(inputs), continuation_id=f"binary-input-{request_id}",
                allow_whole_storage_upload=allow_whole_storage_upload,
            )
        except GuardedCapsuleRPCError as exc:
            raise GuardedCapsuleBinaryRPCError(str(exc)) from exc
        header = {
            "capsule": capsule,
            "input_manifest": _manifest_object(manifest),
            "input_tree": tree,
            "op": "execute",
            "request_id": request_id,
            "whole_storage_upload_authorized": bool(allow_whole_storage_upload),
        }
        raw = payload or b""
        try:
            response, output_payload = self._execute_exchange(header, raw)
        except (EOFError, OSError, TimeoutError):
            response, output_payload = self._execute_exchange(header, raw)
        result = response.get("result")
        if not isinstance(result, Mapping):
            raise GuardedCapsuleBinaryRPCError("execute response is malformed")
        output_manifest_value = result.get("output_manifest")
        output_manifest = (
            None if output_manifest_value is None
            else _canonical_json(output_manifest_value)
        )
        output = _unbundle_tree(
            result.get("output_tree"), output_manifest, output_payload,
            device=torch.device(output_device),
        )
        receipt = result.get("receipt")
        if not isinstance(receipt, Mapping):
            raise GuardedCapsuleBinaryRPCError("execute receipt is malformed")
        return output, receipt


__all__ = [
    "GuardedCapsuleBinaryRPCClient", "GuardedCapsuleBinaryRPCError",
    "GuardedCapsuleBinaryRPCServer", "MAGIC", "MAX_CONTROL_HEADER_BYTES",
    "MAX_RAW_PAYLOAD_BYTES", "PREFIX_BYTES", "PREFIX_STRUCT", "VERSION",
]
