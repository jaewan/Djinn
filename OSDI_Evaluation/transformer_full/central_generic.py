"""Trusted evaluation comparator: generic tensor regions over bounded TCP.

The model is loaded once; independent sessions attach ordinary native tensors.
Only admitted read-only tensor IR is accepted, never Python or pickle. This is
an evaluation service, not Djinn's lease, quarantine, or crash-recovery runtime.
The worker budget bounds unique retained backing, not transient workspace.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import threading
import time
from types import SimpleNamespace
import uuid

import torch
from torch.utils import _pytree

from djinn.core.remote_tensor_contract import (
    MAX_REGION_INVOCATIONS, MAX_REGION_OPS, MAX_REGION_SYMBOLS,
    decode_tree, dtype_from_name, resolve_remote_operator,
)
from djinn.core.remote_tensor_region import (
    OBSERVE_SCHEMA, REGION_SCHEMA, framework_abi_version, input_signature,
)
from djinn.frontend.core.remote_tensor_plan import RemoteTensorPlan, _inputs, _object_signature
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession
from djinn.frontend.core.remote_tensor_v2 import RemoteTensorV2, RemoteTensorV2Error, _RUNTIMES
from djinn.server.remote_region_executor import build_region_executable

from .acquire import SNAPSHOT, load, write_json
from .central_protocol import (
    ERROR, REQUEST, RESPONSE, MAX_PAYLOAD_BYTES, canonical_json, recv_frame, send_frame,
)

SCHEMA = "djinn.eval-central-generic/1"
MAX_HANDLES = 512
MAX_PLANS = 32
MAX_SESSIONS = 64
MAX_PLAN_BYTES = 4 * 1024**2
DEFAULT_WORKER_BYTES = 1024**3
DEFAULT_HOST_BYTES = 8 * 1024**2
_SPEC_FIELDS = {
    "nodes", "inputs", "guards", "input_objects", "exports", "export_order",
    "result", "device", "result_guards", "torch_version", "schema",
}


def _json(payload):
    def unique(rows):
        result = {}
        for key, value in rows:
            if key in result:
                raise ValueError("duplicate plan field")
            result[key] = value
        return result

    def finite(_value):
        raise ValueError("nonfinite plan constant")

    return json.loads(payload, object_pairs_hook=unique, parse_constant=finite)


def _geometry(info, bound):
    dtype = dtype_from_name(info["dtype"])
    shape, stride = info["shape"], info["stride"]
    offset, size = info["storage_offset"], info["storage_bytes"]
    if (type(shape) is not list or len(shape) > 8
            or any(type(dim) is not int or dim <= 0 for dim in shape)
            or type(stride) is not list or len(stride) != len(shape)
            or any(type(step) is not int or step < 0 for step in stride)
            or type(offset) is not int or offset < 0
            or type(size) is not int or not 0 < size <= bound
            or size % dtype.itemsize
            or (offset + sum((dim - 1) * step for dim, step in zip(shape, stride)) + 1)
            * dtype.itemsize > size):
        raise ValueError("invalid tensor geometry")
    return dtype


def _metadata(handle, value, storage_id):
    return dict(handle=handle, storage_id=storage_id, shape=list(value.shape),
                stride=list(value.stride()), storage_offset=value.storage_offset(),
                storage_bytes=value.untyped_storage().nbytes(), dtype=str(value.dtype))


def _unique_bytes(values):
    return sum({value.untyped_storage()._cdata: value.untyped_storage().nbytes()
                for value in values}.values())


def deduplicate_model_state(cpu_state, device):
    """Upload each distinct immutable typed byte sequence once at onboarding.

    Input state follows the same contiguous upload semantics as the managed
    client. Shape remains per binding; equal typed bytes may share backing
    across differently shaped tensors. Hash matches are checked byte-for-byte.
    The temporary digest index and CPU references do not survive this function.
    """
    device = torch.device(device)
    started = time.perf_counter_ns()
    index, state = {}, {}
    dedup_ns = upload_ns = 0
    uploads = 0
    for name, original in cpu_state.items():
        if original.device.type != "cpu" or str(original.dtype) not in (
                "torch.float32", "torch.int64", "torch.bool"):
            raise ValueError("model deduplication requires admitted CPU tensor state")
        step = time.perf_counter_ns()
        cpu = original.detach().contiguous()
        raw = cpu.reshape(-1).view(torch.uint8)
        key = (str(cpu.dtype), hashlib.sha256(memoryview(raw.numpy())).hexdigest())
        matched = next((target for reference, target in index.get(key, ())
                        if torch.equal(raw, reference)), None)
        dedup_ns += time.perf_counter_ns() - step
        if matched is None:
            step = time.perf_counter_ns()
            matched = cpu.reshape(-1).to(device, copy=True)
            upload_ns += time.perf_counter_ns() - step
            index.setdefault(key, []).append((raw, matched))
            uploads += 1
        state[name] = matched.view(cpu.shape)
    if device.type == "cuda":
        step = time.perf_counter_ns()
        torch.cuda.synchronize(device)
        upload_ns += time.perf_counter_ns() - step
    return state, dict(
        model_upload_and_dedup_ms=(time.perf_counter_ns() - started) / 1e6,
        model_dedup_ms=dedup_ns / 1e6, model_upload_ms=upload_ns / 1e6,
        model_state_bindings=len(state), model_unique_uploads=uploads,
        model_deduplicated_bindings=len(state) - uploads,
        model_source_unique_bytes=_unique_bytes(cpu_state.values()),
        model_uploaded_unique_bytes=_unique_bytes(state.values()),
    )


@dataclass
class _Session:
    handles: dict = field(default_factory=dict)
    plans: dict = field(default_factory=dict)


class GenericCentralRuntime:
    """Small native tensor executor shared by CLI and CPU control tests."""

    def __init__(self, model_state, *, device="cpu", worker_bytes=DEFAULT_WORKER_BYTES,
                 host_bytes=DEFAULT_HOST_BYTES):
        self.device = torch.device(device)
        if (type(worker_bytes) is not int or worker_bytes <= 0
                or type(host_bytes) is not int or host_bytes <= 0):
            raise ValueError("invalid comparator budgets")
        self.worker_bytes = worker_bytes
        self.host_bytes = host_bytes
        self.response_bytes = min(host_bytes, MAX_PAYLOAD_BYTES)
        self.model_state = dict(model_state)
        if any(value.device != self.device or str(value.dtype) not in
               ("torch.float32", "torch.int64", "torch.bool")
               for value in self.model_state.values()):
            raise ValueError("model state device/dtype mismatch")
        if _unique_bytes(self.model_state.values()) > worker_bytes:
            raise ValueError("model exceeds retained-backing budget")
        self.sessions = {}
        self.storage_ids = {}
        self.requests = self.failures = self.executions = self.definitions = 0
        self.closed_sessions = 0
        self.lock = threading.RLock()

    def _values(self):
        return list(self.model_state.values()) + [
            value for session in self.sessions.values() for value in session.handles.values()
        ]

    def _describe(self, handle, value):
        token = value.untyped_storage()._cdata
        sid = self.storage_ids.setdefault(token, "storage:" + uuid.uuid4().hex)
        return _metadata(handle, value, sid)

    def _admit(self, values):
        if _unique_bytes(self._values() + list(values)) > self.worker_bytes:
            raise ValueError("retained-backing budget exceeded")

    def _install(self, session, values):
        if len(session.handles) + len(values) > MAX_HANDLES:
            raise ValueError("session handle bound exceeded")
        self._admit(values)
        descriptions = []
        for value in values:
            handle = "tensor:" + uuid.uuid4().hex
            session.handles[handle] = value
            descriptions.append(self._describe(handle, value))
        return descriptions

    def stats(self):
        all_values = self._values()
        live = {value.untyped_storage()._cdata for value in all_values}
        self.storage_ids = {token: sid for token, sid in self.storage_ids.items() if token in live}
        model_tokens = {value.untyped_storage()._cdata for value in self.model_state.values()}
        result = dict(
            sessions=len(self.sessions),
            handles=sum(len(session.handles) for session in self.sessions.values()),
            plans=sum(len(session.plans) for session in self.sessions.values()),
            unique_tensor_bytes=_unique_bytes(all_values),
            model_bytes=_unique_bytes(self.model_state.values()),
            private_tensor_bytes=_unique_bytes([
                value for value in all_values if value.untyped_storage()._cdata not in model_tokens]),
            logical_tensor_bytes=sum(_unique_bytes(session.handles.values())
                                     for session in self.sessions.values()),
            requests=self.requests, failures=self.failures, executions=self.executions,
            definitions=self.definitions, closed_sessions=self.closed_sessions,
            worker_bytes=self.worker_bytes, host_bytes=self.host_bytes,
            response_frame_bytes=self.response_bytes,
            host_budget_scope="serialized response payload; no parked state or process RSS guarantee",
            budget_scope="unique retained backing; transient workspace measured separately",
        )
        if self.device.type == "cuda":
            result.update(gpu_allocated_bytes=torch.cuda.memory_allocated(self.device),
                          gpu_reserved_bytes=torch.cuda.memory_reserved(self.device),
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
        return result

    def _define(self, session, payload):
        if not 0 < len(payload) <= MAX_PLAN_BYTES:
            raise ValueError("region definition exceeds bound")
        spec = _json(payload)
        if (type(spec) is not dict or set(spec) != _SPEC_FIELDS
                or spec["schema"] != REGION_SCHEMA
                or spec["torch_version"] != framework_abi_version()
                or spec["device"] != str(self.device)):
            raise ValueError("invalid region schema or target")
        if (type(spec["nodes"]) is not list or not 1 <= len(spec["nodes"]) <= MAX_REGION_OPS
                or type(spec["inputs"]) is not list
                or not 1 <= len(spec["inputs"]) <= MAX_HANDLES
                or len(spec["guards"]) != len(spec["inputs"])
                or len(spec["input_objects"]) != len(spec["inputs"])
                or type(spec["exports"]) is not dict
                or not 1 <= len(spec["exports"]) <= MAX_HANDLES
                or spec["export_order"] != sorted(spec["exports"])):
            raise ValueError("invalid bounded region structure")
        key = hashlib.sha256(canonical_json(spec)).hexdigest()
        if key in session.plans:
            return key
        if len(session.plans) >= MAX_PLANS:
            raise ValueError("session plan bound exceeded")
        backings, objects, environment = {}, {}, {}
        input_values = []
        for index, (name, guard) in enumerate(zip(spec["inputs"], spec["guards"])):
            if (type(name) is not str or not name.startswith("input:")
                    or type(guard) is not dict
                    or set(guard) != {"backing", "object", "shape", "stride",
                                      "storage_offset", "storage_bytes", "dtype"}
                    or type(guard["backing"]) is not int or guard["backing"] < 0
                    or type(guard["object"]) is not int or guard["object"] < 0):
                raise ValueError("invalid input guard")
            dtype = _geometry(guard, self.worker_bytes)
            backing = backings.setdefault(
                guard["backing"], torch.empty(guard["storage_bytes"] // dtype.itemsize,
                                              dtype=dtype, device="meta"))
            if str(backing.dtype) != guard["dtype"] or backing.untyped_storage().nbytes() != guard["storage_bytes"]:
                raise ValueError("inconsistent backing guard")
            value = objects.setdefault(guard["object"], backing.as_strided(
                guard["shape"], guard["stride"], guard["storage_offset"]))
            if name in environment and environment[name] is not value:
                raise ValueError("inconsistent repeated input")
            environment[name] = value
            input_values.append(value)
        descriptors = [_metadata(str(id(value)), value, str(value.untyped_storage()._cdata))
                       for value in input_values]
        if input_signature(descriptors) != spec["guards"]:
            raise ValueError("input alias guards are not canonical")
        metadata = []
        for node in spec["nodes"]:
            if type(node) is not dict or set(node) != {"operator", "args", "kwargs", "outputs"}:
                raise ValueError("invalid region node")
            function = resolve_remote_operator(node["operator"])
            if any(argument.alias_info is not None and argument.alias_info.is_write
                   for argument in function._schema.arguments):
                raise ValueError("central generic regions require read-only operators")
            args = decode_tree(node["args"], environment.__getitem__, device="meta")
            kwargs = decode_tree(node["kwargs"], environment.__getitem__, device="meta")
            with torch.no_grad():
                result = function(*args, **kwargs)
            values = _pytree.tree_leaves(result)
            names = node["outputs"]
            if (type(names) is not list or not names or len(names) != len(values)
                    or len(set(names)) != len(names)
                    or any(type(name) is not str or not name.startswith("group:")
                           or name in environment for name in names)
                    or any(not torch.is_tensor(value) or value.device.type != "meta"
                           for value in values)):
                raise ValueError("region output arity or identity mismatch")
            environment.update(zip(names, values))
            if len(environment) > MAX_REGION_SYMBOLS:
                raise ValueError("region symbol bound exceeded")
            metadata.append(SimpleNamespace(function=function, output_handles=len(values),
                                            output_bytes=sum(v.numel() * v.element_size() for v in values)))
        for name, expected in spec["exports"].items():
            value = environment[name]
            actual = _metadata(name, value, "unused")
            if expected != {key: actual[key] for key in
                            ("shape", "stride", "storage_offset", "storage_bytes", "dtype")}:
                raise ValueError("region export geometry mismatch")
        exported = [environment[name] for name in spec["export_order"]]
        result_descriptors = descriptors + [
            _metadata(str(id(value)), value, str(value.untyped_storage()._cdata)) for value in exported]
        if input_signature(result_descriptors) != spec["result_guards"]:
            raise ValueError("region result alias guards mismatch")
        decode_tree(spec["result"], spec["exports"].__getitem__)
        region = dict(inputs=spec["inputs"], guards=spec["guards"],
                      exports=spec["export_order"], device=spec["device"])
        input_tokens = {value.untyped_storage()._cdata for value in input_values}
        executable = build_region_executable(
            spec["nodes"], region, metadata,
            retained_output_backing_bytes=_unique_bytes([
                value for value in exported if value.untyped_storage()._cdata not in input_tokens]),
            observation_bytes=sum(value.numel() * value.element_size() for value in exported),
        )
        session.plans[key] = (spec, executable)
        self.definitions += 1
        return key

    def _bind(self, session, spec, handles):
        if type(handles) is not list or len(handles) != len(spec["inputs"]):
            raise ValueError("region invocation input arity mismatch")
        values = [session.handles[handle] for handle in handles]
        descriptors = [self._describe(handle, value) for handle, value in zip(handles, values)]
        if input_signature(descriptors) != spec["guards"]:
            raise ValueError("region invocation geometry or alias mismatch")
        return values

    def _snapshots(self, rows):
        size = sum(value.numel() * value.element_size() for row in rows for value in row)
        if not 0 < size <= self.response_bytes:
            raise ValueError("host response budget exceeded")
        body = bytearray(size)
        descriptions, offset = [], 0
        for row in rows:
            row_descriptions = []
            for value in row:
                raw = value.detach().contiguous().cpu().numpy().tobytes()
                body[offset:offset + len(raw)] = raw
                row_descriptions.append(dict(shape=list(value.shape), dtype=str(value.dtype),
                                             byte_offset=offset, byte_count=len(raw)))
                offset += len(raw)
            descriptions.append(row_descriptions)
        return dict(observations=descriptions), body

    def handle(self, request, payload=b""):
        with self.lock:
            self.requests += 1
            try:
                if request.get("schema") != SCHEMA or type(request.get("request_id")) is not str:
                    raise ValueError("invalid central generic request")
                result, body = self._handle(request, payload)
                return dict(result, schema=SCHEMA, request_id=request["request_id"]), body
            except Exception:
                self.failures += 1
                raise

    def _handle(self, request, payload):
        op = request.get("op")
        fields = {"schema", "request_id", "op"}
        extras = {"open": set(), "stats": set(), "close": set(),
                  "upload": {"dtype", "shape", "immutable"},
                  "define_region": set(), "invoke": {"plan", "mode", "invocations"},
                  "release": {"handles"}, "materialize": {"handle"}}
        if op not in extras:
            raise ValueError("unsupported central generic operation")
        if op != "open":
            fields.add("session_id")
        if set(request) != fields | extras[op]:
            raise ValueError("unexpected central generic request fields")
        if op not in ("upload", "define_region") and payload:
            raise ValueError("unexpected request payload")
        if op == "open":
            if len(self.sessions) >= MAX_SESSIONS:
                raise ValueError("session bound exceeded")
            session_id = uuid.uuid4().hex
            session = _Session()
            descriptions = self._install(session, self.model_state.values())
            self.sessions[session_id] = session
            return dict(session_id=session_id, device=str(self.device),
                        model_names=list(self.model_state), model_state=descriptions,
                        worker_bytes=self.worker_bytes, host_bytes=self.host_bytes,
                        response_frame_bytes=self.response_bytes), b""
        session = self.sessions[request["session_id"]]
        if op == "stats":
            return self.stats(), b""
        if op == "close":
            del self.sessions[request["session_id"]]
            session.handles.clear()
            session.plans.clear()
            self.closed_sessions += 1
            return dict(closed=True, stats=self.stats()), b""
        if op == "define_region":
            return dict(plan=self._define(session, payload)), b""
        if op == "upload":
            dtype = dtype_from_name(request["dtype"])
            shape = request["shape"]
            if (type(shape) is not list or len(shape) > 8
                    or any(type(dim) is not int or dim <= 0 for dim in shape)
                    or type(request["immutable"]) is not bool
                    or len(payload) != math.prod(shape) * dtype.itemsize
                    or not 0 < len(payload) <= MAX_PAYLOAD_BYTES):
                raise ValueError("invalid bounded tensor upload")
            if len(session.handles) >= MAX_HANDLES:
                raise ValueError("session handle bound exceeded")
            if _unique_bytes(self._values()) + len(payload) > self.worker_bytes:
                raise ValueError("retained-backing budget exceeded")
            value = torch.frombuffer(bytearray(payload), dtype=dtype).reshape(shape).to(self.device)
            return dict(tensor=self._install(session, [value])[0]), b""
        if op == "release":
            handles = request["handles"]
            if (type(handles) is not list or len(handles) > MAX_HANDLES
                    or len(set(handles)) != len(handles)
                    or any(handle not in session.handles for handle in handles)):
                raise ValueError("invalid released handles")
            for handle in handles:
                del session.handles[handle]
            return dict(released=handles), b""
        if op == "materialize":
            return self._snapshots([[session.handles[request["handle"]]]])
        spec, executable = session.plans[request["plan"]]
        mode, invocations = request["mode"], request["invocations"]
        if (mode not in ("run", "observe", "observe_many") or type(invocations) is not list
                or not 1 <= len(invocations) <= MAX_REGION_INVOCATIONS
                or (mode != "observe_many" and len(invocations) != 1)):
            raise ValueError("invalid bounded region invocation")
        values = [self._bind(session, spec, handles) for handles in invocations]
        snapshot_bytes = sum(math.prod(info["shape"]) * dtype_from_name(info["dtype"]).itemsize
                             for info in spec["exports"].values()) * len(values)
        if mode != "run" and not 0 < snapshot_bytes <= self.response_bytes:
            raise ValueError("host response budget exceeded")
        new_exports = sum(name not in spec["inputs"] for name in spec["exports"])
        if mode == "run" and len(session.handles) + new_exports > MAX_HANDLES:
            raise ValueError("session handle bound exceeded")
        with torch.no_grad():
            rows = [executable(arguments) for arguments in values]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.executions += len(rows)
        for row in rows:
            for value, expected in zip(row, (spec["exports"][name] for name in spec["export_order"])):
                if list(value.shape) != expected["shape"] or str(value.dtype) != expected["dtype"]:
                    raise ValueError("region execution output geometry mismatch")
        if mode == "run":
            bindings = dict(zip(spec["inputs"], invocations[0]))
            new_outputs = self._install(session, [
                value for name, value in zip(spec["export_order"], rows[0]) if name not in bindings])
            published = iter(new_outputs)
            descriptions = [self._describe(bindings[name], session.handles[bindings[name]])
                            if name in bindings else next(published)
                            for name in spec["export_order"]]
            return dict(outputs=descriptions), b""
        return self._snapshots(rows)


@dataclass(frozen=True)
class CentralPlan:
    capture: RemoteTensorPlan
    key: str
    owner: str

    def run(self, session, *inputs):
        return self._invoke(session, [inputs], "run")

    def observe(self, session, *inputs):
        return self._invoke(session, [inputs], "observe")

    def observe_many(self, session, input_sets):
        return self._invoke(session, input_sets, "observe_many")

    def _invoke(self, session, input_sets, mode):
        with session._lock:
            if session.runtime_id != self.owner:
                raise ValueError("central plan belongs to another session")
            spec = self.capture._spec
            if type(input_sets) not in (tuple, list) or not 1 <= len(input_sets) <= MAX_REGION_INVOCATIONS:
                raise ValueError("invalid bounded central invocation")
            invocations = []
            for inputs in input_sets:
                handles, guards = _inputs(session, inputs)
                if guards != spec["guards"] or _object_signature(inputs) != spec["input_objects"]:
                    raise ValueError("central invocation metadata or alias mismatch")
                invocations.append(handles)
            reply, payload = session._call("invoke", plan=self.key, mode=mode, invocations=invocations)
            exports = spec["export_order"]
            if mode == "run":
                if len(reply["outputs"]) != len(exports):
                    raise ValueError("central publication output arity mismatch")
                existing = {value.handle_id: value for value in input_sets[0]}
                observed = {name: existing[info["handle"]] if info["handle"] in existing else session._wrap(info)
                            for name, info in zip(exports, reply["outputs"])}
                return decode_tree(spec["result"], observed.__getitem__)
            rows = session._decode_snapshots(reply, payload)
            if len(rows) != len(input_sets) or any(len(row) != len(exports) for row in rows):
                raise ValueError("central observation output arity mismatch")
            result = []
            for row in rows:
                for value, name in zip(row, exports):
                    if list(value.shape) != spec["exports"][name]["shape"] or str(value.dtype) != spec["exports"][name]["dtype"]:
                        raise ValueError("central observation output geometry mismatch")
                result.append(decode_tree(spec["result"], dict(zip(exports, row)).__getitem__))
            return result if mode == "observe_many" else result[0]


class CentralSession:
    """GPU-free metadata capture plus the generic native comparator transport."""

    wrapper_metadata = RemoteTensorSession.wrapper_metadata
    view = RemoteTensorSession.view

    def __init__(self, address, timeout=600):
        self.address, self.timeout = address, timeout
        self.runtime_id = "central:" + uuid.uuid4().hex
        self._lock = threading.RLock()
        self._views, self._versions = {}, {}
        self._group = None
        self._closed = self._ambiguous = False
        self.bytes_sent = self.bytes_received = 0
        self.session_id = None
        self.close_stats = None
        self.region_schema, self.observe_schema = REGION_SCHEMA, OBSERVE_SCHEMA
        _RUNTIMES[self.runtime_id] = self
        reply, _ = self._call("open")
        self.session_id = reply["session_id"]
        self.execution_device = reply["device"]
        self.max_bytes, self.host_bytes = reply["worker_bytes"], reply["host_bytes"]
        self.model_names = tuple(reply["model_names"])
        self.model_state = tuple(self._wrap(info) for info in reply["model_state"])

    def _call(self, op, payload=b"", **fields):
        if self._closed or (self._ambiguous and op != "close"):
            raise RemoteTensorV2Error("central session is closed or ambiguous")
        request = dict(schema=SCHEMA, request_id=uuid.uuid4().hex, op=op, **fields)
        if op != "open":
            request["session_id"] = self.session_id
        profile_tag = os.environ.get("DJINN_REMOTE_TENSOR_PROFILE_TAG")
        profiled = bool(profile_tag and os.environ.get("DJINN_REMOTE_TENSOR_PROFILE_DIR"))
        profile_started = time.perf_counter_ns() if profiled else 0
        try:
            host, port = self.address.rsplit(":", 1)
            with socket.create_connection((host, int(port)), timeout=self.timeout) as connection:
                connection.settimeout(self.timeout)
                connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.bytes_sent += send_frame(connection, REQUEST, request, payload)
                kind, reply, body, size = recv_frame(connection)
                self.bytes_received += size
            if (kind not in (RESPONSE, ERROR) or reply.get("schema") != SCHEMA
                    or reply.get("request_id") != request["request_id"]):
                raise ValueError("invalid central generic acknowledgement")
            if kind == ERROR:
                raise RemoteTensorV2Error(reply.get("error", "central refusal"))
            if profiled:
                from djinn.core.remote_tensor_profile import emit
                emit("central_client", dict(
                    tag=profile_tag, session_id=self.session_id, op=op,
                    mode=fields.get("mode"), request_id=request["request_id"],
                    exchange_ms=(time.perf_counter_ns()-profile_started)/1e6,
                    central_service_ms=reply["service_ms"],
                ))
            return reply, body
        except Exception:
            self._ambiguous = True
            raise

    def _wrap(self, info):
        _geometry(info, self.max_bytes)
        self._views[info["handle"]] = info
        self._versions.setdefault(info["storage_id"], 0)
        return RemoteTensorV2._from_handle(self, info["handle"], info["storage_id"])

    def execute(self, function, args, kwargs):
        if self._group is None:
            raise RemoteTensorV2Error("central operators require explicit region capture")
        return self._group.record(function, args, kwargs)

    def tensor(self, value, immutable=False):
        if type(value) is not torch.Tensor or value.device.type != "cpu" or value.requires_grad:
            raise ValueError("central upload requires a plain CPU no-grad tensor")
        raw = value.detach().contiguous().numpy().tobytes()
        with self._lock:
            reply, _ = self._call("upload", payload=raw, dtype=str(value.dtype),
                                  shape=list(value.shape), immutable=immutable)
            return self._wrap(reply["tensor"])

    def capture(self, function, *inputs):
        with self._lock:
            captured = RemoteTensorPlan.capture(self, function, *inputs)
            reply, _ = self._call("define_region", payload=captured._serialized.encode())
            return CentralPlan(captured, reply["plan"], self.runtime_id)

    def _decode_snapshots(self, reply, payload):
        rows, offset = [], 0
        if type(reply.get("observations")) is not list or len(payload) > self.host_bytes:
            raise ValueError("invalid bounded central observation")
        for row in reply["observations"]:
            values = []
            if type(row) is not list:
                raise ValueError("invalid central observation row")
            for info in row:
                dtype = dtype_from_name(info["dtype"])
                shape = info["shape"]
                if (type(shape) is not list or len(shape) > 8
                        or any(type(dim) is not int or dim <= 0 for dim in shape)):
                    raise ValueError("invalid central snapshot shape")
                count = math.prod(shape) * dtype.itemsize
                if (info != dict(shape=shape, dtype=str(dtype), byte_offset=offset, byte_count=count)
                        or offset + count > len(payload)):
                    raise ValueError("invalid central snapshot geometry")
                values.append(torch.frombuffer(bytearray(memoryview(payload)[offset:offset + count]),
                                               dtype=dtype).reshape(shape))
                offset += count
            rows.append(values)
        if offset != len(payload):
            raise ValueError("central observation payload length mismatch")
        return rows

    def materialize(self, value, *, clone=True):
        if not clone:
            raise ValueError("central materialization requires an owned copy")
        with self._lock:
            handles, _ = _inputs(self, [value])
            reply, body = self._call("materialize", handle=handles[0])
            return self._decode_snapshots(reply, body)[0][0]

    def release(self, *values):
        if not values:
            return 0
        with self._lock:
            handles, _ = _inputs(self, values)
            handles = list(dict.fromkeys(handles))
            reply, _ = self._call("release", handles=handles)
            if reply.get("released") != handles:
                raise ValueError("invalid central release acknowledgement")
            for handle in handles:
                del self._views[handle]
            live = {info["storage_id"] for info in self._views.values()}
            self._versions = {sid: version for sid, version in self._versions.items() if sid in live}
            return len(handles)

    def stats(self):
        with self._lock:
            reply, _ = self._call("stats")
            return reply

    def close(self):
        with self._lock:
            if self._closed:
                return
            reply, _ = self._call("close")
            self.close_stats = reply["stats"]
            self._closed = True
            self._views.clear()
            self._versions.clear()
            self.model_state = ()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def serve_connection(connection, runtime):
    connection.settimeout(600)
    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    request = {}
    try:
        kind, request, payload, _ = recv_frame(connection)
        if kind != REQUEST:
            raise ValueError("expected central generic request")
        started = time.perf_counter_ns()
        response, body = runtime.handle(request, payload)
        response["service_ms"] = (time.perf_counter_ns() - started) / 1e6
        send_frame(connection, RESPONSE, response, body)
    except (EOFError, ConnectionError):
        return
    except Exception as error:
        send_frame(connection, ERROR, dict(schema=SCHEMA, request_id=request.get("request_id"),
                                          error=str(error)), b"")


def serve(host, port, output, *, worker_bytes=DEFAULT_WORKER_BYTES, host_bytes=DEFAULT_HOST_BYTES):
    import transformers

    os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter_ns()
    model, _ = load(torch, transformers)
    loaded = time.perf_counter_ns()
    cpu_state = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    state, upload_stats = deduplicate_model_state(cpu_state, "cuda:0")
    del model, cpu_state
    runtime = GenericCentralRuntime(state,
                                    device="cuda:0", worker_bytes=worker_bytes, host_bytes=host_bytes)
    del state
    torch.cuda.synchronize()
    status = dict(schema=SCHEMA, checkpoint=str(SNAPSHOT), pid=os.getpid(),
                  load_ms=(time.perf_counter_ns() - started) / 1e6,
                  model_cpu_load_ms=(loaded - started) / 1e6,
                  torch_version=str(torch.__version__), transformers_version=transformers.__version__,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  dtype="float32", attention="eager", connection_policy="one request per TCP connection",
                  guarantees="trusted evaluation; no Djinn lease/quarantine/recovery guarantees",
                  configured_host_bytes=host_bytes, **upload_stats, **runtime.stats())
    write_json(output / "server.json", status)
    stopped = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stopped.set())
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    listener = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((host, port))
    listener.listen(128)
    listener.settimeout(0.5)
    print(json.dumps(dict(status="ready", host=host, port=port, **status)), flush=True)
    try:
        while not stopped.is_set():
            try:
                connection, _ = listener.accept()
            except socket.timeout:
                continue
            with connection:
                serve_connection(connection, runtime)
    finally:
        listener.close()
        write_json(output / "server.json", dict(status, **runtime.stats(), stopped=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    command = sub.add_parser("serve")
    command.add_argument("--host", default="127.0.0.1")
    command.add_argument("--port", required=True, type=int)
    command.add_argument("--output", required=True, type=Path)
    command.add_argument("--worker-bytes", type=int, default=DEFAULT_WORKER_BYTES)
    command.add_argument("--host-bytes", type=int, default=DEFAULT_HOST_BYTES)
    args = parser.parse_args()
    serve(args.host, args.port, args.output, worker_bytes=args.worker_bytes, host_bytes=args.host_bytes)


if __name__ == "__main__":
    main()
