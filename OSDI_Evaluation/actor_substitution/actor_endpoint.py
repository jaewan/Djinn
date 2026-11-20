"""Independent actor TCP endpoint, binary f32 payloads and bounded response custody."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import socketserver
import struct
import sys
import threading
import time
import uuid

import torch

from .actor_core import ActorCore
from .contract import BackendFailure

HEADER = struct.Struct("!IQ")
MAX_META = 1024**2
MAX_PAYLOAD = 16 * 1024**2
RESPONSE_CAPACITY = 128 * 1024**2
RESPONSE_SLOTS = 256
RESPONSE_METADATA_CHARGE = 4096


def receive_exact(connection, count):
    chunks = bytearray(count)
    view = memoryview(chunks)
    offset = 0
    while offset < count:
        received = connection.recv_into(view[offset:])
        if received == 0:
            raise EOFError("incomplete actor frame")
        offset += received
    return chunks


def receive_frame(connection):
    meta_bytes, payload_bytes = HEADER.unpack(receive_exact(connection, HEADER.size))
    if meta_bytes > MAX_META or payload_bytes > MAX_PAYLOAD:
        raise ValueError("actor frame exceeds admission envelope")
    metadata = json.loads(receive_exact(connection, meta_bytes))
    payload = receive_exact(connection, payload_bytes)
    return metadata, payload


def encode_metadata(metadata):
    value = json.dumps(metadata, allow_nan=False, separators=(",", ":")).encode()
    if len(value) > MAX_META:
        raise ValueError("actor metadata exceeds envelope")
    return value


def send_frame(connection, metadata, payload=b""):
    encoded = encode_metadata(metadata)
    connection.sendall(HEADER.pack(len(encoded), len(payload)))
    connection.sendall(encoded)
    if payload:
        connection.sendall(payload)


class Hooks:
    """Only pauses or raises at real backend boundaries; retains no tensors."""

    def __init__(self, emit, timeout):
        self.lock = threading.Lock()
        self.emit = emit
        self.timeout = timeout
        self.record = None

    def install(self, point, owner, abandon=False):
        if point not in ("after_write", "before_send"):
            raise ValueError("unknown pause boundary")
        with self.lock:
            if self.record and not self.record["released"]:
                raise ValueError("hook already active")
            ident = uuid.uuid4().hex
            self.record = dict(id=ident, point=point, owner=owner, abandon=abandon,
                               paused=False, released=False, release=threading.Event())
            return ident

    def status(self, ident):
        with self.lock:
            if not self.record or self.record["id"] != ident:
                raise ValueError("unknown hook")
            return {key: value for key, value in self.record.items() if key != "release"}

    def release(self, ident):
        with self.lock:
            if not self.record or self.record["id"] != ident:
                raise ValueError("unknown hook")
            if not self.record["released"]:
                self.emit("barrier_released", owner=self.record["owner"], hook_id=ident)
                self.record["released"] = True
                self.record["release"].set()

    def __call__(self, point, *, owner):
        with self.lock:
            record = self.record
            if not record or record["point"] != point or record["owner"] != owner:
                return
            if record["released"]:
                return
            record["paused"] = True
            event, abandon, ident = record["release"], record["abandon"], record["id"]
            self.emit("barrier_entered", owner=owner, hook_id=ident, point=point)
        if not event.wait(self.timeout):
            raise BackendFailure("timeout", "TestBarrierTimeout", point)
        if abandon:
            raise BrokenPipeError("injected delivery abandonment at backend send boundary")


@dataclass
class ResponseTicket:
    charge: int
    tensor: torch.Tensor | None = None
    payload: bytes | None = None
    frame_bytes: int = 0


class ResponseCustody:
    """The endpoint, not its client adapter, owns response payloads until terminal."""

    def __init__(self, emit):
        self.lock = threading.Lock()
        self.emit = emit
        self.tickets = {}
        self.peak = 0
        self.serialization_copy_bytes = 0

    def reserve(self, logical_bytes):
        charge = 2 * logical_bytes + RESPONSE_METADATA_CHARGE
        with self.lock:
            if (len(self.tickets) >= RESPONSE_SLOTS or
                    sum(value.charge for value in self.tickets.values()) + charge > RESPONSE_CAPACITY):
                raise BackendFailure("known_uncommitted", "ResponseCapacity")
            ident = uuid.uuid4().hex
            self.tickets[ident] = ResponseTicket(charge)
            self.peak = max(self.peak, sum(value.charge for value in self.tickets.values()))
            return ident

    def install(self, ident, tensor, payload, frame_bytes, owner):
        with self.lock:
            value = self.tickets[ident]
            if tensor.numel() * 4 + frame_bytes > value.charge:
                raise BackendFailure("known_uncommitted", "ResponseChargeExceeded")
            value.tensor, value.payload, value.frame_bytes = tensor, payload, frame_bytes
            self.serialization_copy_bytes += len(payload)
        self.emit("response_custody_acquired", owner=owner, ticket=ident,
                  charged_bytes=value.charge, payload_bytes=len(payload), frame_bytes=frame_bytes)

    def finish(self, ident, owner, outcome):
        with self.lock:
            if ident not in self.tickets:
                raise RuntimeError("response custody released twice")
            del self.tickets[ident]
        self.emit("response_terminal", owner=owner, ticket=ident, outcome=outcome)

    def inventory(self):
        with self.lock:
            return dict(pending_response_bytes=sum(value.charge for value in self.tickets.values()),
                        pending_response_count=len(self.tickets), peak_response_charged_bytes=self.peak,
                        response_payload_bytes=sum(len(value.payload or b"") for value in self.tickets.values()),
                        response_snapshot_bytes=sum(value.tensor.numel() * 4 if value.tensor is not None else 0
                                                    for value in self.tickets.values()),
                        response_frame_bytes=sum(value.frame_bytes for value in self.tickets.values()),
                        response_serialization_copy_bytes=self.serialization_copy_bytes,
                        response_capacity_bytes=RESPONSE_CAPACITY,
                        response_slots=RESPONSE_SLOTS)


class ActorServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, device="cpu", timeout=10):
        self.timeout_seconds = timeout
        self.core = ActorCore(device)
        if os.environ.get("DJINN_ACTOR_CLEAN_TIMING") == "1":
            self.core.emit = lambda *args, **kwargs: None
        if os.environ.get("DJINN_ACTOR_GPU_DIAGNOSTIC") == "1":
            from .gpu_observer import install_actor
            self.gpu_observer = install_actor(self.core)
        self.hooks = Hooks(self.core.emit, timeout)
        self.core.hook = self.hooks
        self.responses = ResponseCustody(self.core.emit)
        super().__init__(address, ActorHandler)

    def inventory(self):
        result = {**self.core.inventory(), **self.responses.inventory()}
        if hasattr(self, "gpu_observer"):
            result["gpu_diagnostic"] = self.gpu_observer.snapshot()
        return result

    def dispatch(self, request, payload):
        op, owner, authority = request["op"], request.get("owner"), request.get("authority")
        core = self.core
        if op == "ping":
            return dict(pid=os.getpid(), device=str(core.device), torch_version=torch.__version__,
                        cuda_initialized=torch.cuda.is_initialized(), core_module=core.__class__.__module__,
                        python_version=sys.version.split()[0], executable=sys.executable,
                        environment={key: os.environ.get(key) for key in
                                     ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONHASHSEED")},
                        imported_djinn_modules=[name for name in sys.modules if name.split(".")[0] == "djinn"],
                        module_origins={name: getattr(module, "__file__", None)
                                        for name, module in sys.modules.copy().items()})
        if op == "inventory":
            return self.inventory()
        if op == "events":
            return core.events(request.get("after", 0))
        if op == "fault_evidence":
            return core.fault_evidence()
        if op == "hook_install":
            return self.hooks.install(request["point"], owner, request.get("abandon", False))
        if op == "hook_status":
            return self.hooks.status(request["hook"])
        if op == "hook_release":
            self.hooks.release(request["hook"])
            return None
        if op == "shutdown":
            if self.inventory()["pending_response_count"] or core.inventory()["active_requests"]:
                raise BackendFailure("known_uncommitted", "ShutdownBusy")
            return None
        if op == "open":
            return core.open(owner)
        common = dict(authority=authority)
        if op == "publish_shared":
            shape = request["shape"]
            if (len(shape) != 2 or any(type(dim) is not int or dim <= 0 for dim in shape)
                    or shape[0] * shape[1] * 4 != len(payload)):
                raise BackendFailure("unsupported", "InputShape")
            value = torch.frombuffer(payload, dtype=torch.float32).reshape(shape)
            return core.publish_shared(owner, value, **common)
        if op == "attach":
            return core.attach(owner, request["capability"], **common)
        if op == "private_clone":
            return core.private_clone(owner, request["handle"], **common)
        if op == "view":
            return core.view(owner, request["handle"], request["kind"],
                             request.get("start"), request.get("stop"), **common)
        if op == "mutate":
            return core.mutate(owner, request["writes"], fault=request.get("fault"),
                               expected_versions=request.get("expected_versions"), **common)
        if op == "metadata":
            return core.metadata(owner, request["handle"], **common)
        if op == "park":
            return core.park(owner, **common)
        if op == "release":
            return core.release(owner, request["handle"], **common)
        if op == "close":
            core.emit("close_submitted", owner=owner)
            return core.close(owner, **common)
        raise BackendFailure("unsupported", "Operation", op)


class ActorHandler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(self.server.timeout_seconds)
        request = {}
        ticket = None
        terminal = "delivery_abandoned"
        try:
            request, payload = receive_frame(self.request)
            if request.get("op") == "observe":
                owner = request["owner"]
                common = dict(authority=request.get("authority"))
                geometry = self.server.core.metadata(owner, request["handle"], **common)
                nbytes = 4
                for dim in geometry["shape"]:
                    nbytes *= dim
                # Reservation is before the actual snapshot/execution scope.
                ticket = self.server.responses.reserve(nbytes)
                tensor = self.server.core.observe(owner, request["handle"], **common)
                body = tensor.numpy().tobytes(order="C")
                metadata = dict(ok=True, result=dict(shape=list(tensor.shape), dtype="torch.float32"))
                encoded = encode_metadata(metadata)
                self.server.responses.install(ticket, tensor, body,
                                              HEADER.size + len(encoded) + len(body), owner)
                self.server.hooks("before_send", owner=owner)
                send_frame(self.request, metadata, body)
                terminal = "success"
            else:
                result = self.server.dispatch(request, payload)
                send_frame(self.request, dict(ok=True, result=result))
                if request.get("op") == "shutdown":
                    # Acknowledge before the main server closes daemon handlers.
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
        except BaseException as error:
            if isinstance(error, BackendFailure):
                category, code, detail = error.category, error.code, error.detail
            elif (request.get("op") == "observe" and ticket is not None
                  and isinstance(error, (BrokenPipeError, ConnectionError, EOFError))):
                category, code, detail = "delivery_abandoned", type(error).__name__, str(error)
            else:
                # A dispatch may already have committed before response
                # encoding or sending failed. Only the core's explicit
                # BackendFailure can certify a known-uncommitted outcome.
                category, code, detail = "unknown", type(error).__name__, str(error)
            terminal = category
            try:
                send_frame(self.request, dict(ok=False, category=category, code=code, detail=detail))
            except (OSError, EOFError):
                pass
        finally:
            if ticket is not None:
                tensor = body = None
                self.server.responses.finish(ticket, request["owner"], terminal)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--timeout", type=float, default=10)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with ActorServer(("127.0.0.1", 0), args.device, args.timeout) as server:
        args.status.write_text(json.dumps(dict(host=server.server_address[0],
                                              port=server.server_address[1], pid=os.getpid())) + "\n")
        server.serve_forever(poll_interval=0.05)


if __name__ == "__main__":
    main()
