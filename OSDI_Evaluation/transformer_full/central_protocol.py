"""Bounded binary protocol for the persistent centralized GPT-2 control.

The control deliberately uses one request per TCP connection, matching the
current RemoteTensor RPC connection policy.  Metadata is canonical JSON and
tensor bodies are contiguous native-endian bytes.  This module contains no
CUDA or model code so clients and protocol tests stay GPU-free.
"""
from __future__ import annotations

import hashlib
import json
import math
import socket
import struct


MAGIC = b"DCTF"
VERSION = 1
REQUEST = 1
RESPONSE = 2
ERROR = 255
HEADER = struct.Struct(">4sBBIQ")
MAX_METADATA_BYTES = 64 * 1024
MAX_PAYLOAD_BYTES = 4 * 1024 * 1024
IO_CHUNK_BYTES = 1024 * 1024


def canonical_json(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def contract_sha256(value) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _exact(sock: socket.socket, size: int) -> bytes:
    if not 0 <= size <= MAX_PAYLOAD_BYTES:
        raise ValueError("invalid bounded receive size")
    result = bytearray(size)
    view = memoryview(result)
    offset = 0
    while offset < size:
        count = sock.recv_into(view[offset:min(size, offset + IO_CHUNK_BYTES)])
        if count == 0:
            raise EOFError("truncated central-control frame")
        offset += count
    return bytes(result)


def send_frame(sock: socket.socket, kind: int, metadata: dict, payload: bytes) -> int:
    if kind not in (REQUEST, RESPONSE, ERROR) or type(metadata) is not dict:
        raise ValueError("invalid central-control frame")
    meta = canonical_json(metadata)
    body = memoryview(payload).cast("B")
    if len(meta) > MAX_METADATA_BYTES or len(body) > MAX_PAYLOAD_BYTES:
        raise ValueError("central-control frame exceeds bound")
    header = HEADER.pack(MAGIC, VERSION, kind, len(meta), len(body))
    sock.sendall(header)
    sock.sendall(meta)
    for offset in range(0, len(body), IO_CHUNK_BYTES):
        sock.sendall(body[offset:offset + IO_CHUNK_BYTES])
    return len(header) + len(meta) + len(body)


def recv_frame(sock: socket.socket) -> tuple[int, dict, bytes, int]:
    raw_header = _exact(sock, HEADER.size)
    magic, version, kind, meta_size, payload_size = HEADER.unpack(raw_header)
    if magic != MAGIC or version != VERSION or kind not in (REQUEST, RESPONSE, ERROR):
        raise ValueError("unsupported central-control frame")
    if meta_size > MAX_METADATA_BYTES or payload_size > MAX_PAYLOAD_BYTES:
        raise ValueError("central-control frame exceeds bound")
    raw_meta = _exact(sock, meta_size)

    def reject_constant(_value):
        raise ValueError("nonfinite JSON constant")

    def reject_duplicate(rows):
        result = {}
        for key, value in rows:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    metadata = json.loads(
        raw_meta, object_pairs_hook=reject_duplicate,
        parse_constant=reject_constant,
    )
    if type(metadata) is not dict:
        raise ValueError("central-control metadata must be an object")
    payload = _exact(sock, payload_size)
    return kind, metadata, payload, HEADER.size + meta_size + payload_size


def checked_shape(value, *, maximum_elements: int) -> tuple[int, ...]:
    if (type(value) is not list or not value or len(value) > 8
            or any(type(dim) is not int or dim <= 0 for dim in value)):
        raise ValueError("invalid tensor shape")
    shape = tuple(value)
    if math.prod(shape) > maximum_elements:
        raise ValueError("tensor shape exceeds contract")
    return shape
