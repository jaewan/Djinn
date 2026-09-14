"""Bounded, non-pickle TCP transport for :mod:`storage_graph_m0`.

The framing is an eight-byte big-endian length followed by canonical JSON. Bytes
use an explicit base64 tagged node.  Programs are deployed and registered on the
worker; callable code is never accepted from the client.
"""

from __future__ import annotations

import base64
import json
import socket
import socketserver
import struct
import threading
from typing import Any, Mapping

from djinn.server.registered_transition import join_continuation, split_continuation
from djinn.server.storage_graph_m0 import StorageGraphM0Worker


MAX_FRAME_BYTES = 128 * 1024 * 1024


class StorageGraphRPCError(RuntimeError):
    pass


def _wire(value: Any) -> Any:
    if isinstance(value, bytes):
        return {"__bytes_b64__": base64.b64encode(value).decode("ascii")}
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("RPC mappings require string keys")
        return {key: _wire(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_wire(v) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"cannot encode RPC value {type(value)!r}")


def _unwire(value: Any) -> Any:
    if isinstance(value, dict):
        if set(value) == {"__bytes_b64__"}:
            encoded = value["__bytes_b64__"]
            if not isinstance(encoded, str):
                raise StorageGraphRPCError("base64 node must contain a string")
            try:
                return base64.b64decode(encoded, validate=True)
            except ValueError as exc:
                raise StorageGraphRPCError("invalid base64 node") from exc
        return {str(k): _unwire(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_unwire(v) for v in value]
    return value


def _encode(value: Any) -> bytes:
    payload = json.dumps(
        _wire(value), sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()
    if len(payload) > MAX_FRAME_BYTES:
        raise StorageGraphRPCError("RPC frame exceeds the M0 bound")
    return struct.pack("!Q", len(payload)) + payload


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    parts = bytearray()
    while len(parts) < size:
        chunk = sock.recv(size - len(parts))
        if not chunk:
            raise EOFError("connection closed during frame")
        parts.extend(chunk)
    return bytes(parts)


def _recv(sock: socket.socket) -> Any:
    size = struct.unpack("!Q", _recv_exact(sock, 8))[0]
    if size > MAX_FRAME_BYTES:
        raise StorageGraphRPCError("RPC frame exceeds the M0 bound")
    try:
        return _unwire(json.loads(_recv_exact(sock, size).decode("utf-8")))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StorageGraphRPCError("malformed RPC JSON") from exc


class _Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, worker: StorageGraphM0Worker):
        self.worker = worker
        super().__init__(address, _Handler)


class _Handler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        while True:
            try:
                request = _recv(self.request)
            except EOFError:
                return
            except Exception as exc:
                response = {
                    "ok": False, "error_type": type(exc).__name__, "error": str(exc),
                }
                self.request.sendall(_encode(response))
                return  # malformed framing cannot be safely resynchronized
            try:
                result = self.server.dispatch(request)  # type: ignore[attr-defined]
                response = {"ok": True, "result": result}
            except Exception as exc:
                response = {
                    "ok": False, "error_type": type(exc).__name__, "error": str(exc),
                }
            self.request.sendall(_encode(response))


def _dispatch(self: _Server, request: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(request, Mapping):
        raise StorageGraphRPCError("request must be a mapping")
    op = request.get("op")
    if op == "open":
        return self.worker.open_session(
            session_id=request.get("session_id"), epoch=request.get("session_epoch"),
        )
    if op == "heartbeat":
        return self.worker.heartbeat(
            session_id=request.get("session_id"), epoch=request.get("session_epoch"),
        )
    if op == "close":
        return self.worker.close_session(
            session_id=request.get("session_id"), epoch=request.get("session_epoch"),
        )
    if op == "seed":
        bundle = join_continuation(request.get("manifest"), request.get("payload"))
        return self.worker.seed(
            session_id=request.get("session_id"), epoch=request.get("session_epoch"),
            continuation_id=request.get("continuation_id"), bundle=bundle,
            publication_mode=request.get("publication_mode", "canonical"),
            native_transaction_engine=request.get(
                "native_transaction_engine", "optimized"
            ),
        )
    if op == "execute":
        body = request.get("request")
        if not isinstance(body, Mapping):
            raise StorageGraphRPCError("execute request body must be a mapping")
        return self.worker.execute(body)
    if op == "read":
        bundle, description = self.worker.read(
            graph_id=request.get("graph_id"), session_id=request.get("session_id"),
        )
        manifest, payload = split_continuation(bundle)
        return {"manifest": manifest, "payload": payload, "description": description}
    raise StorageGraphRPCError(f"unknown RPC operation {op!r}")


_Server.dispatch = _dispatch  # type: ignore[attr-defined]


class StorageGraphM0Server:
    def __init__(self, worker: StorageGraphM0Worker, *, host: str = "127.0.0.1", port: int = 0):
        self._server = _Server((host, port), worker)
        self._thread: threading.Thread | None = None

    @property
    def address(self) -> tuple[str, int]:
        host, port = self._server.server_address[:2]
        return str(host), int(port)

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("server already started")
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None


class StorageGraphM0Client:
    def __init__(
        self, host: str, port: int, *, timeout: float = 30.0,
        persistent: bool = False,
    ):
        self.address = (host, port)
        self.timeout = timeout
        self.persistent = bool(persistent)
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self.connection_count = 0
        self.wire_request_bytes = 0
        self.wire_reply_bytes = 0

    def _connect(self) -> socket.socket:
        sock = socket.create_connection(self.address, timeout=self.timeout)
        self.connection_count += 1
        return sock

    def close(self) -> None:
        with self._lock:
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

    def _call(self, request: Mapping[str, Any]) -> dict[str, Any]:
        encoded_request = _encode(request)
        with self._lock:
            if not self.persistent:
                with self._connect() as sock:
                    sock.sendall(encoded_request)
                    response = _recv(sock)
            else:
                if self._sock is None:
                    self._sock = self._connect()
                try:
                    self._sock.sendall(encoded_request)
                    response = _recv(self._sock)
                except Exception:
                    self._sock.close()
                    self._sock = None
                    raise
            # Canonical encoding makes these the exact framed application
            # bytes emitted by the endpoints. They exclude TCP/IP, TLS,
            # retransmission, and kernel/network-stack overhead.
            self.wire_request_bytes += len(encoded_request)
            self.wire_reply_bytes += len(_encode(response))
        if not response.get("ok"):
            raise StorageGraphRPCError(
                f"{response.get('error_type', 'RemoteError')}: {response.get('error', '')}"
            )
        return response["result"]

    def open_session(self, *, session_id: str, epoch: int) -> dict[str, Any]:
        return self._call({"op": "open", "session_id": session_id, "session_epoch": epoch})

    def heartbeat(self, *, session_id: str, epoch: int) -> dict[str, Any]:
        return self._call({
            "op": "heartbeat", "session_id": session_id, "session_epoch": epoch,
        })

    def close_session(self, *, session_id: str, epoch: int) -> dict[str, Any]:
        return self._call({
            "op": "close", "session_id": session_id, "session_epoch": epoch,
        })

    def seed(
        self, *, session_id: str, epoch: int, continuation_id: str, bundle,
        publication_mode: str = "canonical",
        native_transaction_engine: str = "optimized",
    ) -> dict[str, Any]:
        manifest, payload = split_continuation(bundle)
        return self._call({
            "op": "seed", "session_id": session_id, "session_epoch": epoch,
            "continuation_id": continuation_id, "manifest": manifest, "payload": payload,
            "publication_mode": publication_mode,
            "native_transaction_engine": native_transaction_engine,
        })

    def execute(self, request: Mapping[str, Any]) -> dict[str, Any]:
        envelope = {"op": "execute", "request": dict(request)}
        try:
            return self._call(envelope)
        except (EOFError, OSError, TimeoutError):
            # The server may have committed before the reply was lost. Execute
            # requests carry complete idempotency identity, so reconnect and
            # resend the exact same envelope once; the worker returns its receipt
            # rather than executing twice. Application/protocol errors arrive as
            # StorageGraphRPCError and are deliberately not retried.
            return self._call(envelope)

    def read(self, *, graph_id: str, session_id: str):
        result = self._call({"op": "read", "graph_id": graph_id, "session_id": session_id})
        return join_continuation(result["manifest"], result["payload"]), result["description"]

    @staticmethod
    def output_bundle(receipt: Mapping[str, Any]):
        return join_continuation(receipt["output_manifest"], receipt["output_payload"])


__all__ = [
    "MAX_FRAME_BYTES", "StorageGraphM0Client", "StorageGraphM0Server",
    "StorageGraphRPCError",
]
