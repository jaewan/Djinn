"""Receive wire-v2 model results directly into final owning CPU tensors.

One request at a time per raw asyncio socket, one overall deadline,
synchronous socket close on every failure. No StreamReader body,
tensor-payload slice or owning decode copy is created. A partially filled
tensor never escapes this operation.

A socket is reused for a later request only after a complete successful
exchange with a worker that advertised ``connection_reusable``, and only if
it shows neither EOF nor unexpected bytes when taken. Reuse never resends a
request: a failure on a reused socket fails the call like any other.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import json
import math
import os
import socket
import struct
import threading
import time
import weakref
from typing import Any

from djinn.core.dtype_registry import allocate_tensor_buffer, resolve_torch_dtype

MODEL_RPC_TIMEOUT_SECONDS = 300.0
MAX_RESPONSE_BYTES = 1024**3
MAX_METADATA_BYTES = 1024**2
MAX_CONTROL_BYTES = 1024**2
MAX_TENSORS = 256
IO_CHUNK_BYTES = 1024**2


@dataclass
class OwnedModelResponse:
    result: Any
    metrics: dict
    status: str
    message: str | None
    wire_body_bytes: int
    frame_sha256: str | None
    timings_ms: dict


def _json(raw):
    def pairs(rows):
        value = {}
        for key, item in rows:
            if key in value:
                raise ValueError('duplicate response metadata key')
            value[key] = item
        return value
    def invalid(_):
        raise ValueError('nonfinite response metadata')
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)


async def receive_into(loop, sock, destination, *, digest=None):
    """Fill a writable contiguous byte buffer or fail without publication."""
    view = memoryview(destination).cast('B')
    offset = 0
    while offset < len(view):
        end = min(len(view), offset + IO_CHUNK_BYTES)
        count = await loop.sock_recv_into(sock, view[offset:end])
        if count == 0:
            raise EOFError('incomplete response frame')
        if digest is not None:
            digest.update(view[offset:offset + count])
        offset += count


class _BodyReader:
    def __init__(self, loop, sock, length, hash_frame):
        self.loop, self.sock, self.remaining = loop, sock, length
        self.digest = hashlib.sha256() if hash_frame else None
        if self.digest is not None:
            self.digest.update(length.to_bytes(8, 'big'))
        self.allocation_ms = 0.0
        self.tensor_receive_ms = 0.0
        self.tensor_bytes = 0

    async def into(self, buffer):
        size = len(buffer)
        if size > self.remaining:
            raise ValueError('response field exceeds frame length')
        await receive_into(self.loop, self.sock, buffer, digest=self.digest)
        self.remaining -= size

    async def small(self, size, cap=MAX_METADATA_BYTES):
        if not 0 <= size <= cap or size > self.remaining:
            raise ValueError('response metadata field exceeds limit')
        value = bytearray(size)
        await self.into(value)
        return value

    async def integer(self, size):
        return int.from_bytes(await self.small(size, 8), 'big')

    async def tensor(self):
        shape_raw = await self.small(await self.integer(4), 4096)
        shape = _json(shape_raw)
        if (type(shape) is not list or len(shape) > 32
                or any(type(dim) is not int or dim < 0 or dim > MAX_RESPONSE_BYTES for dim in shape)):
            raise ValueError('invalid response tensor shape')
        dtype_name = (await self.small(await self.integer(4), 128)).decode('utf-8')
        dtype = resolve_torch_dtype(dtype_name)
        if dtype is None:
            raise ValueError('unsupported response tensor dtype')
        size = await self.integer(8)
        expected = math.prod(shape) * dtype.itemsize
        if size != expected or size > self.remaining or size > MAX_RESPONSE_BYTES:
            raise ValueError('response tensor byte length does not match geometry')
        start = time.perf_counter()
        tensor, buffer = allocate_tensor_buffer(shape, dtype)
        self.allocation_ms += (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        await self.into(buffer)
        self.tensor_receive_ms += (time.perf_counter() - start) * 1000
        self.tensor_bytes += size
        return tensor


async def receive_model_body(loop, sock, length, *, hash_frame=False):
    """Parse the existing body and publish only complete independent values."""
    if not 6 <= length <= MAX_RESPONSE_BYTES:
        raise ValueError('model response length outside bound')
    started = time.perf_counter()
    reader = _BodyReader(loop, sock, length, hash_frame)
    header = await reader.small(6, 6)
    version, metadata_length, kind = struct.unpack('>BIB', header)
    if version != 2 or kind not in (1, 2, 3, 4):
        raise ValueError('unsupported model response version or result type')
    metadata = _json(await reader.small(metadata_length))
    if (type(metadata) is not dict or type(metadata.get('status')) is not str
            or type(metadata.get('metrics', {})) is not dict
            or metadata.get('message') is not None and type(metadata['message']) is not str):
        raise ValueError('invalid model response metadata')
    structure = metadata.get('result_structure')
    if kind == 1:
        if structure is not None:
            raise ValueError('invalid single-tensor result structure')
        result = await reader.tensor()
    elif kind in (2, 3):
        count = await reader.integer(4)
        if count > MAX_TENSORS or type(structure) is not dict:
            raise ValueError('invalid model response tensor count')
        types = structure.get('types')
        if type(types) is not list or len(types) != count or any(type(v) is not str for v in types):
            raise ValueError('invalid model response element metadata')
        if kind == 2:
            keys = structure.get('keys')
            if (type(keys) is not list or len(keys) != count
                    or any(type(key) is not str for key in keys) or len(set(keys)) != count):
                raise ValueError('invalid model response keys')
            result = {}
            for key in keys:
                actual = (await reader.small(await reader.integer(4), 65536)).decode('utf-8')
                if actual != key:
                    raise ValueError('model response key mismatch')
                result[key] = await reader.tensor()
        else:
            if type(structure.get('length')) is not int or structure['length'] != count:
                raise ValueError('model response tuple length mismatch')
            result = tuple([await reader.tensor() for _ in range(count)])
    else:
        if structure != {'type': 'NoneType'}:
            raise ValueError('unsupported custom model response')
        result = None
    if reader.remaining:
        raise ValueError('trailing model response bytes')
    complete_ms = (time.perf_counter() - started) * 1000
    return OwnedModelResponse(
        result, metadata.get('metrics', {}), metadata['status'], metadata.get('message'),
        length, reader.digest.hexdigest() if reader.digest is not None else None,
        {'body_receive_and_parse_ms': complete_ms,
         'allocation_ms': reader.allocation_ms, 'tensor_receive_ms': reader.tensor_receive_ms,
         'metadata_and_publish_ms': max(0.0, complete_ms - reader.allocation_ms - reader.tensor_receive_ms),
         'tensor_bytes': reader.tensor_bytes},
    )


async def exchange_owned_model(loop, sock, request, *, hash_frame=False, on_request_sent=None):
    """Exchange one bounded binary model frame on an exclusively owned connected socket.

    The caller enforces the overall deadline, and discards the socket on any
    failure. A lost reply never authorizes resending the request.
    """
    header = b'\x06' + len(request).to_bytes(8, 'big')
    if len(request) <= 64 * 1024:
        # One send for a small request: the same bytes, one syscall and loop turn.
        await loop.sock_sendall(sock, header + request)
    else:
        await loop.sock_sendall(sock, header)
        view = memoryview(request)
        for offset in range(0, len(view), IO_CHUNK_BYTES):
            await loop.sock_sendall(sock, view[offset:offset + IO_CHUNK_BYTES])
    if on_request_sent is not None:
        on_request_sent()
    header = bytearray(9)
    await receive_into(loop, sock, header)
    kind, length = struct.unpack('>BQ', header)
    if kind == 6:
        result = await receive_model_body(loop, sock, length, hash_frame=hash_frame)
        return kind, result
    if kind != 255 or length > MAX_CONTROL_BYTES:
        raise ValueError('unexpected model response message or oversized error')
    error = bytearray(length)
    await receive_into(loop, sock, error)
    return kind, bytes(error)


_IDLE = weakref.WeakKeyDictionary()
_IDLE_LOCK = threading.Lock()
_IDLE_PER_ADDRESS = 4


def _reuse_enabled():
    return os.environ.get('DJINN_MODEL_CONNECTION_REUSE', '1') == '1'


def _take_idle(loop, key):
    """An idle socket for this loop and address that is still quiet, or None."""
    while True:
        with _IDLE_LOCK:
            pool = _IDLE.get(loop)
            sockets = pool[0].get(key) if pool else None
            if not sockets:
                return None
            sock = sockets.pop()
            if not sockets:
                del pool[0][key]
        try:
            data = sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
        except (BlockingIOError, InterruptedError):
            return sock          # open and silent: usable
        except OSError:
            sock.close()
            continue
        # EOF (worker closed) or bytes nobody asked for: never reuse.
        sock.close()


def _close_pool(addresses):
    for sockets in addresses.values():
        for sock in sockets:
            sock.close()
    addresses.clear()


def _return_idle(loop, key, sock):
    with _IDLE_LOCK:
        if loop.is_closed():
            sock.close()
            return
        pool = _IDLE.get(loop)
        if pool is None:
            addresses = {}
            pool = _IDLE[loop] = addresses, weakref.finalize(loop, _close_pool, addresses)
        sockets = pool[0].setdefault(key, [])
        if len(sockets) < _IDLE_PER_ADDRESS:
            sockets.append(sock)
        else:
            sock.close()


def close_idle_connections(loop=None):
    """Close idle sockets for one retiring loop, or for the entire client."""
    with _IDLE_LOCK:
        if loop is None:
            pools = list(_IDLE.values())
            _IDLE.clear()
        else:
            pool = _IDLE.pop(loop, None)
            pools = [pool] if pool is not None else []
    for _, close in pools:
        close()


async def request_owned_model(server_address, request, *, timeout=None, hash_frame=False, on_request_sent=None):
    """Send EXECUTE_MODEL and receive its complete owned result or error bytes.

    Wire framing is identical to the stream implementation. No retry is made:
    a timed-out request might already have executed remotely. The caller owns
    invocation/replay policy. Closing a raw socket does not await unsent bytes.
    """
    if not isinstance(request, bytes) or len(request) > MAX_RESPONSE_BYTES:
        raise ValueError('bounded immutable model request required')
    host, port_text = server_address.rsplit(':', 1)
    host = host.removeprefix('[').removesuffix(']')
    port = int(port_text)
    if not host or not 0 < port < 65536:
        raise ValueError('invalid model server address')
    timeout = MODEL_RPC_TIMEOUT_SECONDS if timeout is None else timeout
    if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('model RPC timeout must be finite and positive')
    loop = asyncio.get_running_loop()
    key = (host, port)
    reuse = _reuse_enabled()
    sock = _take_idle(loop, key) if reuse else None
    reused = sock is not None
    keep = False
    if sock is None:
        sock = socket.socket(socket.AF_INET6 if ':' in host else socket.AF_INET, socket.SOCK_STREAM)
    try:
        if not reused:
            sock.setblocking(False)
            # Match asyncio's TCP transport for the short request/header fragments.
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        async with asyncio.timeout(timeout):
            started = time.perf_counter()
            if not reused:
                await loop.sock_connect(sock, (host, port))
            kind, value = await exchange_owned_model(
                loop, sock, request, hash_frame=hash_frame, on_request_sent=on_request_sent)
            if isinstance(value, OwnedModelResponse):
                value.timings_ms['request_through_return_ms'] = (time.perf_counter() - started) * 1000
                value.timings_ms['connection_reused'] = reused
                keep = reuse and kind == 6 and value.metrics.get('connection_reusable') is True
            return kind, value
    finally:
        if keep:
            _return_idle(loop, key, sock)
        else:
            sock.close()
