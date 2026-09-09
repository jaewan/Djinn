"""Transport-matched equal-information substitute for LOCAL_LOOPBACK.

CPU client + spawned CUDA worker over 127.0.0.1 TCP, length-prefixed frames
with SecureSerializer (same codec Djinn uses for tensor payloads). Wraps
ExplicitTensorProcessArm: shared Text / 2D, no Djinn lineage/CAS/fat receipts.

Primary latency baseline for apples-to-apples process+wire comparison.
Not a paper result. Label: LOCAL_LOOPBACK.
"""

from __future__ import annotations

import socket
import struct
import sys
from pathlib import Path
from typing import Any, Sequence

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from djinn.core.secure_serializer import SecureSerializer

# Private substitute opcodes (not Djinn MessageType).
OP_ADOPT = 0xA1
OP_EXECUTE = 0xA2
OP_INVENTORY = 0xA3
OP_SHUTDOWN = 0xA4
OP_OK = 0x00
OP_ERR = 0xFF

_HEADER = struct.Struct(">BQ")  # opcode, payload length


def frame_message(opcode: int, payload: dict[str, Any]) -> bytes:
    body = SecureSerializer.serialize_request(payload)
    return _HEADER.pack(opcode & 0xFF, len(body)) + body


def read_exact(conn: socket.socket, n: int) -> bytes:
    chunks: list[bytes] = []
    got = 0
    while got < n:
        chunk = conn.recv(n - got)
        if not chunk:
            raise ConnectionError("socket closed while reading")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def read_frame(conn: socket.socket) -> tuple[int, dict[str, Any], int]:
    header = read_exact(conn, _HEADER.size)
    opcode, length = _HEADER.unpack(header)
    body = read_exact(conn, int(length)) if length else b""
    payload = SecureSerializer.deserialize_request(body) if body else {}
    return int(opcode), payload, _HEADER.size + len(body)


def send_frame(conn: socket.socket, opcode: int, payload: dict[str, Any]) -> int:
    framed = frame_message(opcode, payload)
    conn.sendall(framed)
    return len(framed)


class TensorProcessTcpClient:
    """CPU-only client over a persistent TCP connection to the EI worker."""

    def __init__(self, address: str):
        host, port_s = address.rsplit(":", 1)
        self._sock = socket.create_connection((host, int(port_s)), timeout=120.0)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.wire_request_bytes = 0
        self.wire_response_bytes = 0
        self.wire_steady_request_bytes = 0
        self.wire_steady_response_bytes = 0

    def _round_trip(
        self,
        opcode: int,
        payload: dict[str, Any],
        *,
        count_steady: bool = False,
    ) -> dict[str, Any]:
        sent = send_frame(self._sock, opcode, payload)
        self.wire_request_bytes += sent
        if count_steady:
            self.wire_steady_request_bytes += sent
        resp_op, resp, recv_n = read_frame(self._sock)
        self.wire_response_bytes += recv_n
        if count_steady:
            self.wire_steady_response_bytes += recv_n
        if resp_op == OP_ERR:
            raise RuntimeError(resp.get("error", "tcp worker error"))
        if resp_op != OP_OK:
            raise RuntimeError(f"unexpected tcp opcode {resp_op:#x}")
        return resp

    def adopt(self, session_id: str) -> dict[str, Any]:
        return self._round_trip(OP_ADOPT, {"session_id": session_id})

    def execute(
        self,
        session_id: str,
        inputs: Sequence[torch.Tensor],
        target: torch.Tensor,
        *,
        count_steady: bool = False,
    ) -> dict[str, Any]:
        host_inputs = {
            str(index): tensor.detach().to("cpu").contiguous()
            for index, tensor in enumerate(inputs)
        }
        host_target = target.detach().to("cpu").contiguous()
        return self._round_trip(
            OP_EXECUTE,
            {
                "session_id": session_id,
                "inputs": host_inputs,
                "target": host_target,
            },
            count_steady=count_steady,
        )

    def physical_inventory(self) -> dict[str, Any]:
        return self._round_trip(OP_INVENTORY, {})

    def close(self) -> None:
        try:
            send_frame(self._sock, OP_SHUTDOWN, {})
        except OSError:
            pass
        try:
            self._sock.close()
        except OSError:
            pass


def serve_worker(
    arm: Any,
    *,
    ready_path: Path,
    r_bytes: int,
    d_bytes: int,
    channel: str = "ei_tcp_secure_serializer",
) -> None:
    """Blocking accept loop; exits when ready_path is removed or SHUTDOWN."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(1.0)
    host, port = listener.getsockname()
    address = f"{host}:{port}"
    ready_path.write_text(
        "\n".join([
            f"address={address}",
            f"R_bytes={int(r_bytes)}",
            f"D_bytes={int(d_bytes)}",
            f"channel={channel}",
        ]),
        encoding="utf-8",
    )
    conn: socket.socket | None = None
    try:
        while ready_path.exists():
            if conn is None:
                try:
                    conn, _addr = listener.accept()
                except socket.timeout:
                    continue
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.settimeout(120.0)
            try:
                opcode, payload, _n = read_frame(conn)
            except (ConnectionError, TimeoutError, OSError):
                try:
                    conn.close()
                except OSError:
                    pass
                conn = None
                continue
            try:
                if opcode == OP_SHUTDOWN:
                    send_frame(conn, OP_OK, {"status": "shutdown"})
                    break
                if opcode == OP_ADOPT:
                    result = arm.adopt(str(payload["session_id"]))
                    send_frame(conn, OP_OK, result)
                elif opcode == OP_EXECUTE:
                    session_id = str(payload["session_id"])
                    raw_inputs = payload["inputs"]
                    ordered = tuple(
                        raw_inputs[str(i)] if str(i) in raw_inputs else raw_inputs[i]
                        for i in range(len(raw_inputs))
                    )
                    device_inputs = tuple(t.to(arm.device) for t in ordered)
                    device_target = payload["target"].to(arm.device)
                    result = arm.execute(session_id, device_inputs, device_target)
                    # Slim wire ack: match EI substitute contract (no fat views).
                    send_frame(
                        conn,
                        OP_OK,
                        {
                            "status": result["status"],
                            "loss": result["loss"],
                            "logical_data_versions": result["logical_data_versions"],
                            "executor": result.get("executor"),
                            "elapsed_s": result.get("elapsed_s"),
                        },
                    )
                elif opcode == OP_INVENTORY:
                    send_frame(conn, OP_OK, arm.physical_inventory())
                else:
                    send_frame(conn, OP_ERR, {"error": f"unknown opcode {opcode:#x}"})
            except Exception as exc:  # noqa: BLE001 — surface to client
                send_frame(conn, OP_ERR, {"error": f"{type(exc).__name__}: {exc}"})
    finally:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        listener.close()
