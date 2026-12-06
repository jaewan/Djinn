"""Synchronous eager RemoteTensorV2 transport through the Djinn worker protocol.

Explicit placement/materialization, logical CPU wrapper metadata, actual remote
execution. No local operator fallback and no replay after ambiguous transport.
"""

import struct
import threading
import uuid
import asyncio
import math
import os
import time
import weakref
from dataclasses import dataclass
import torch
from torch.utils._python_dispatch import return_and_correct_aliasing
from djinn.core.remote_tensor_contract import (
    SCHEMA, OUTCOME_SCHEMA, RENEWAL_SCHEMA, CLOSE_SCHEMA, SHARED_CAPABILITY_SCHEMA,
    PHASE_RETAIN_SCHEMA,
    MAX_BYTES, MAX_CONFIGURED_BYTES, SUPPORTED_DTYPES, dtype_from_name,
    encode_tree, decode_tree, response_max_bytes, validate_outcome, validate_close_outcome,
    validate_shared_capability, validate_region_temporary_bytes, validate_phase_options,
)
from djinn.core.remote_tensor_region import REGION_BUDGET_SCHEMA
from djinn.core.secure_serializer import SecureSerializer
from djinn.wire.transport.protocol import MessageType
from djinn.wire.tcp_options import connect_with_deadline
from djinn.frontend.core.operator_identity import identity_from_callable
from .remote_tensor_v2 import RemoteTensorV2, RemoteTensorV2Error, RemoteView, _RUNTIMES


@dataclass(frozen=True)
class SharedTensorCapability:
    """Transferable authority to attach to verified immutable worker backing."""

    worker_epoch: str
    token: str

    def to_dict(self):
        return dict(schema=SHARED_CAPABILITY_SCHEMA,
                    worker_epoch=self.worker_epoch, token=self.token)

    @classmethod
    def from_dict(cls, value):
        if type(value) is not dict:
            raise RemoteTensorV2Error("invalid shared tensor capability")
        epoch = value.get("worker_epoch")
        try:
            token = validate_shared_capability(value, epoch)
        except ValueError as error:
            raise RemoteTensorV2Error(str(error)) from error
        return cls(epoch, token)


def _exchange(address, body, timeout, *, max_response=3 * MAX_BYTES,
              message_type=MessageType.REMOTE_TENSOR, profile=None, owned_response=False):
    """One deadline for numeric connects and I/O; never replay.

    Hostname resolution retains synchronous compatibility and cannot itself
    be interrupted. An expired resolver result sends no request bytes.
    """
    started_ns = time.perf_counter_ns()
    deadline = time.monotonic() + timeout
    host, port = address.rsplit(":", 1)
    with connect_with_deadline(host, int(port), deadline) as sock:
        from djinn.wire.tcp_options import configure_low_latency
        configure_low_latency(sock)
        connected_ns = time.perf_counter_ns()
        def remaining():
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("remote tensor RPC deadline exceeded")
            sock.settimeout(left)

        remaining()
        sock.sendall(bytes([message_type]) + struct.pack(">Q", len(body)))
        remaining()
        sock.sendall(body)
        sent_ns = time.perf_counter_ns()

        def exact(n, *, owned=False):
            # The frame length is checked before receiving its body. Fill one
            # bounded buffer instead of allocating and appending each chunk.
            # Keep the final immutable bytes boundary for the shared decoder.
            data = bytearray(n)
            view = memoryview(data)
            offset = 0
            while offset < n:
                remaining()
                count = sock.recv_into(view[offset:])
                if not count:
                    raise EOFError("remote tensor response lost")
                offset += count
            return data if owned else bytes(data)

        kind, size = exact(1)[0], struct.unpack(">Q", exact(8))[0]
        header_ns = time.perf_counter_ns()
        if kind not in (message_type, 0xFF) or size > max_response:
            raise ValueError("invalid remote tensor response frame")
        response_body = exact(size, owned=owned_response)
        body_ns = time.perf_counter_ns()
        response = (SecureSerializer.deserialize_response_owned(response_body)
                    if owned_response else SecureSerializer.deserialize_response(response_body))
        decoded_ns = time.perf_counter_ns()
        if profile is not None:
            profile.update(
                connect_ms=(connected_ns - started_ns) / 1e6,
                send_ms=(sent_ns - connected_ns) / 1e6,
                response_header_ms=(header_ns - sent_ns) / 1e6,
                response_body_ms=(body_ns - header_ns) / 1e6,
                decode_ms=(decoded_ns - body_ns) / 1e6,
                exchange_ms=(decoded_ns - started_ns) / 1e6,
                response_bytes=size,
            )
        return response, 9 + len(body), 9 + size


class _RemoteLeaseEndpoint:
    """Immutable credentials plus renewal health; never owns the client session."""
    def __init__(self, address, identity, ttl, timeout):
        self.address, self.identity = address, dict(identity)
        self.timeout = min(timeout, ttl / 6)
        self._lock = threading.Lock()
        self._health = "valid"
        self._deadline = time.monotonic() + ttl
        self.ttl = ttl
        self.terminal = False
        self.bytes_sent = 0
        self.bytes_received = 0

    def check(self):
        with self._lock:
            if self.terminal or self._health != "valid" or time.monotonic() >= self._deadline:
                raise RemoteTensorV2Error("remote lease renewal is uncertain or invalid; close remains available")

    def stop(self):
        with self._lock:
            self.terminal = True

    async def renew(self):
        if self.terminal:
            return False
        request = dict(self.identity, schema=SCHEMA, renewal_schema=RENEWAL_SCHEMA, op="renew")
        sent_at = time.monotonic()
        try:
            reply, sent, received = await asyncio.to_thread(
                _exchange, self.address, SecureSerializer.serialize_request(request),
                self.timeout, max_response=64 * 1024, message_type=MessageType.REMOTE_TENSOR_RENEW,
            )
            expected = {k: self.identity[k] for k in ("session_id", "epoch", "worker_epoch")}
            matched = (type(reply) is dict and reply.get("renewal_schema") == RENEWAL_SCHEMA
                       and all(reply.get(k) == v and type(reply.get(k)) is type(v) for k, v in expected.items()))
            acknowledged = (matched and reply.get("status") == "success"
                            and reply.get("renewed") is True
                            and time.monotonic() < sent_at + self.ttl)
            terminal = (type(reply) is dict and (
                reply.get("code") == "WORKER_GENERATION_FAILED"
                or (reply.get("renewal_schema") == RENEWAL_SCHEMA
                    and reply.get("session_id") == self.identity["session_id"]
                    and reply.get("epoch") == self.identity["epoch"]
                    and reply.get("code") == "LEASE_RENEWAL_REFUSED")))
            with self._lock:
                self.bytes_sent += sent
                self.bytes_received += received
                if self.terminal:
                    return False
                if terminal:
                    self.terminal = True
                self._health = "valid" if acknowledged else "uncertain"
                if acknowledged:
                    self._deadline = sent_at + self.ttl
            return acknowledged
        except (Exception, asyncio.CancelledError):
            with self._lock:
                self._health = "uncertain"
            return False

    def traffic_snapshot(self):
        with self._lock:
            return self.bytes_sent, self.bytes_received


class RemoteTensorSession:
    def __init__(self, address, *, session_id=None, epoch=1, timeout=30,
                 expected_max_bytes=None, region_temporary_bytes=0, expected_profile=None):
        if expected_profile is not None:
            from djinn.core.deployment_profile import PROFILE_NAMES
            if type(expected_profile) is not str or expected_profile not in PROFILE_NAMES:
                raise ValueError('unknown expected deployment profile')
        validate_region_temporary_bytes(region_temporary_bytes)
        if (expected_max_bytes is not None
                and (type(expected_max_bytes) is not int or expected_max_bytes <= 0)):
            raise ValueError("expected_max_bytes must be a positive integer")
        self.address = address
        self.session_id = session_id or "tensor-" + uuid.uuid4().hex
        self.epoch = epoch
        self.timeout = timeout
        self.runtime_id = uuid.uuid4().hex
        self._lock = threading.RLock()
        self._views = {}
        self._versions = {}
        self._shared_capabilities = {}
        self._closed = False
        self._disposal_state = "OPEN"
        self._ambiguous = False
        self._sequence = 0
        self._credentials = {}
        self._group = None
        self.bytes_sent = 0
        self.bytes_received = 0
        # OPEN is small and uses the original bound.  Every later response is
        # bounded by the worker-owned value negotiated in that acknowledgement.
        self.max_bytes = MAX_BYTES
        open_started = time.monotonic()
        region_profile = (dict(region_budget_schema=REGION_BUDGET_SCHEMA,
                               region_temporary_bytes=region_temporary_bytes)
                          if region_temporary_bytes else {})
        if expected_profile is not None:
            region_profile['expected_profile'] = expected_profile
        opened = self._call("open", expected_max_bytes=expected_max_bytes,
                            close_schema=CLOSE_SCHEMA, **region_profile)
        self.deployment_profile = opened.get('deployment_profile')
        if expected_profile is not None:
            from djinn.core.deployment_profile import PROFILE_SCHEMA
            if (type(self.deployment_profile) is not dict
                    or self.deployment_profile.get('schema') != PROFILE_SCHEMA
                    or self.deployment_profile.get('name') != expected_profile):
                raise RemoteTensorV2Error('worker did not negotiate requested deployment profile')
        if opened.get("schema") != SCHEMA:
            raise RemoteTensorV2Error("worker did not negotiate remote tensor schema")
        if opened.get("close_schema") != CLOSE_SCHEMA:
            raise RemoteTensorV2Error("worker did not negotiate authenticated remote close")
        negotiated = opened.get("max_bytes")
        if (type(negotiated) is not int or negotiated <= 0
                or negotiated > MAX_CONFIGURED_BYTES):
            raise RemoteTensorV2Error("worker negotiated invalid remote tensor capacity")
        if expected_max_bytes is not None and negotiated != expected_max_bytes:
            raise RemoteTensorV2Error("worker remote tensor capacity does not match requested profile")
        self.max_bytes = negotiated
        temporary = opened.get("region_temporary_bytes", 0)
        if (type(temporary) is not int or temporary != region_temporary_bytes
                or (region_temporary_bytes
                    and opened.get("region_budget_schema") != REGION_BUDGET_SCHEMA)):
            raise RemoteTensorV2Error("worker did not negotiate requested region temporary profile")
        self.region_budget_schema = opened.get("region_budget_schema")
        self.region_temporary_bytes = temporary
        self._credentials = {k: opened[k] for k in ("token", "worker_epoch")}
        self.execution_device = opened["execution_device"]
        self.region_schema = opened.get("region_schema")
        self.observe_schema = opened.get("observe_schema")
        self.observe_input_schema = opened.get("observe_input_schema")
        self.phase_retain_schema = opened.get("phase_retain_schema")
        ttl = opened.get("lease_timeout_seconds")
        if (opened.get("renewal_schema") != RENEWAL_SCHEMA or type(ttl) not in (int, float)
                or not math.isfinite(ttl) or ttl <= 0):
            raise RemoteTensorV2Error("worker did not negotiate bounded lease renewal")
        from djinn.core.session_lease import get_session_lease_renewer

        renewer = get_session_lease_renewer()
        self._lease_endpoint = _RemoteLeaseEndpoint(
            address, dict(session_id=self.session_id, epoch=epoch, **self._credentials),
            ttl, min(timeout, renewer.rpc_timeout_seconds / 2),
        )
        self._lease_endpoint._deadline = open_started + ttl
        key = (address, self._credentials["worker_epoch"], self.session_id, epoch, self._credentials["token"])
        renewer.register_exact(key, self._lease_endpoint, interval_seconds=min(renewer.interval_seconds, ttl / 3))
        self._lease_finalizer = weakref.finalize(self, renewer.unregister_exact, key)
        _RUNTIMES[self.runtime_id] = self

    def _call(self, op, *, _client_profile=None, **fields):
        if self._group is not None:
            self._group.failed = True
            raise RemoteTensorV2Error("RPC/materialization inside operator group is unsupported")
        if op != "close" and (self._closed or self._ambiguous or self._disposal_state != "OPEN"):
            raise RemoteTensorV2Error("remote tensor session is closed or ambiguous")
        if op != "close" and hasattr(self, "_lease_endpoint"):
            self._lease_endpoint.check()
        if op == "phase":
            self._check_phase_support(fields.get("terminal_placement", "park"),
                                      fields.get("retire_outputs", False))
            if (fields.get("terminal_placement") == "retain"
                    and fields.get("phase_retain_schema") != PHASE_RETAIN_SCHEMA):
                raise RemoteTensorV2Error("retained phase requires negotiated schema")
        self._sequence += 1
        request = dict(
            schema=SCHEMA,
            outcome_schema=OUTCOME_SCHEMA,
            op=op,
            session_id=self.session_id,
            epoch=self.epoch,
            sequence=self._sequence - 1,
            **self._credentials,
            **fields,
        )
        # Explicit stats remain available. Older workers may ignore this hint;
        # older clients omit it and retain their diagnostic reply contract.
        request.setdefault("include_stats", op in ("park", "restore"))
        profile_tag = os.environ.get("DJINN_REMOTE_TENSOR_PROFILE_TAG")
        profile = None
        if profile_tag and os.environ.get("DJINN_REMOTE_TENSOR_PROFILE_DIR"):
            request["_profile_tag"] = profile_tag
            profile = dict(_client_profile or {})
        try:
            serialize_started_ns = time.perf_counter_ns() if profile is not None else 0
            body = SecureSerializer.serialize_request(request)
            if profile is not None:
                profile["client_serialize_ms"] = (
                    time.perf_counter_ns() - serialize_started_ns
                ) / 1e6
            host, port = self.address.rsplit(":", 1)
            int(port)
        except BaseException:
            # No bytes have been sent, so the sequence remains available.
            self._sequence -= 1
            raise
        try:
            response, sent, received = _exchange(
                self.address, body, self.timeout,
                max_response=response_max_bytes(
                    self.max_bytes, op, fields.get("materialize_bytes")
                ),
                profile=profile,
                owned_response=op in ("materialize", "phase", "observe", "observe_many"),
            )
            self.bytes_sent += sent
            self.bytes_received += received
            if profile is not None:
                from djinn.core.remote_tensor_profile import emit
                emit("client", dict(
                    profile, tag=profile_tag, op=op,
                    session_id=self.session_id,
                    sequence=request["sequence"],
                ))
        except BaseException:
            # User interrupts/cancellation may arrive after the worker committed
            # but before its reply was consumed. Preserve the original interrupt
            # while fencing further work exactly as for a broken connection.
            self._ambiguous = True
            raise
        # CLOSE goes through the existing production close coordinator and may
        # be used to dispose an ambiguous session. It has no execution outputs.
        if op != "close":
            try:
                validate_outcome(response, request, self._credentials.get("worker_epoch"))
            except BaseException as error:
                self._ambiguous = True
                if not isinstance(error, Exception):
                    raise
                detail = (response.get("error") or response.get("message")) if isinstance(response, dict) else None
                raise RemoteTensorV2Error(detail or str(error)) from error
        if "error" in response or response.get("status") == "error":
            if op != "close" and not (
                response["commit_state"] == "uncommitted"
                and response["completion_state"] != "unknown"
                and response["placement_state"] != "unknown"
                and response["worker_health"] == "usable"
                and response["request_consumed"]
            ):
                self._ambiguous = True
            raise RemoteTensorV2Error(response.get("error") or response.get("message", "remote tensor refusal"))
        if op == "close":
            try:
                validate_close_outcome(response, request, self._credentials["worker_epoch"])
            except (ValueError, KeyError) as error:
                self._ambiguous = True
                raise RemoteTensorV2Error(str(error)) from error
        return response

    def wrapper_metadata(self, handle):
        info = self._views[handle]
        return dict(
            dtype=dtype_from_name(info["dtype"]), device=torch.device("cpu"),
            requires_grad=False, storage_size=info["storage_bytes"]
        )

    def view(self, handle, storage_id):
        if self._closed or self._ambiguous or self._disposal_state != "OPEN":
            raise RemoteTensorV2Error("remote tensor session is closed or ambiguous")
        if handle not in self._views:
            raise RemoteTensorV2Error("uncommitted or stale group tensor")
        value = self._views[handle]
        if value["storage_id"] != storage_id:
            raise RemoteTensorV2Error("storage identity mismatch")
        return RemoteView(
            storage_id,
            value["dtype"],
            tuple(value["shape"]),
            tuple(value["stride"]),
            value["storage_offset"],
            self._versions[storage_id],
        )

    def _outputs(self, response):
        try:
            self._versions.update(response["versions"])

            def wrapper(info):
                self._views[info["handle"]] = info
                return RemoteTensorV2._from_handle(self, info["handle"], info["storage_id"])

            return decode_tree(response["result"], wrapper)
        except BaseException:
            # The operation committed even if local descriptor reconstruction
            # fails. Partly updated metadata must never be used for more work.
            self._ambiguous = True
            raise

    def tensor(self, value, *, immutable=False):
        if (
            type(value) is not torch.Tensor
            or value.device.type != "cpu"
            or str(value.dtype) not in SUPPORTED_DTYPES
            or value.requires_grad
            or not value.is_contiguous()
            or value.numel() == 0
            or value.numel() * value.element_size() > self.max_bytes
        ):
            raise RemoteTensorV2Error(
                "placement requires a bounded contiguous no-grad supported CPU tensor"
            )
        client_profile = None
        if (os.environ.get("DJINN_REMOTE_TENSOR_PROFILE_TAG")
                and os.environ.get("DJINN_REMOTE_TENSOR_PROFILE_DIR")):
            payload_started_ns = time.perf_counter_ns()
            data = value.numpy().tobytes()
            client_profile = {
                "client_payload_copy_ms": (
                    time.perf_counter_ns() - payload_started_ns
                ) / 1e6
            }
        else:
            data = value.numpy().tobytes()
        with self._lock:
            response = self._call(
                "upload", shape=list(value.shape), dtype=str(value.dtype),
                data=data, immutable=immutable,
                _client_profile=client_profile,
            )
            result = self._outputs(response)
            if immutable:
                self._remember_shared_capability(result, response.get("shared_capability"))
            return result

    def _remember_shared_capability(self, value, payload):
        if not isinstance(value, RemoteTensorV2):
            self._ambiguous = True
            raise RemoteTensorV2Error("shared publication did not return one tensor")
        try:
            capability = SharedTensorCapability.from_dict(payload)
        except RemoteTensorV2Error:
            self._ambiguous = True
            raise
        if capability.worker_epoch != self._credentials["worker_epoch"]:
            self._ambiguous = True
            raise RemoteTensorV2Error("foreign worker shared tensor capability")
        self._shared_capabilities[value.storage_id] = capability
        return capability

    def publish_immutable(self, value):
        """Upload verified bytes once and return the tensor plus attach authority."""
        tensor = self.tensor(value, immutable=True)
        return tensor, self.shared_capability(tensor)

    def shared_capability(self, value):
        """Return this live immutable tensor's explicit transferable authority."""
        if (not isinstance(value, RemoteTensorV2) or value.runtime_id != self.runtime_id
                or value.handle_id not in self._views):
            raise RemoteTensorV2Error("capability requires a live owned remote tensor")
        capability = self._shared_capabilities.get(value.storage_id)
        if capability is None:
            raise RemoteTensorV2Error("tensor has no shared capability")
        return capability

    def attach_shared(self, capability):
        """Attach to backing explicitly delegated by another live owner."""
        if type(capability) is dict:
            capability = SharedTensorCapability.from_dict(capability)
        if not isinstance(capability, SharedTensorCapability):
            raise RemoteTensorV2Error("invalid shared tensor capability")
        if capability.worker_epoch != self._credentials.get("worker_epoch"):
            raise RemoteTensorV2Error("foreign worker shared tensor capability")
        with self._lock:
            response = self._call("attach_shared", capability=capability.to_dict())
            result = self._outputs(response)
            self._remember_shared_capability(result, response.get("shared_capability"))
            return result

    def execute(self, func, args, kwargs):
        from djinn.core.remote_tensor_contract import normalize_remote_operator_call
        if self._group is not None:
            return self._group.record(func, args, kwargs)
        identity = identity_from_callable(func)
        if identity is None:
            raise RemoteTensorV2Error("exact operator required")

        def handle(t):
            if not isinstance(t, RemoteTensorV2) or t.runtime_id != self.runtime_id:
                raise RemoteTensorV2Error("cannot mix local tensors or remote runtimes")
            if t.requires_grad:
                raise RemoteTensorV2Error("remote tensor profile does not support autograd")
            if t.handle_id not in self._views:
                raise RemoteTensorV2Error("released or stale remote tensor")
            return t.handle_id

        try:
            _, encoded_args, encoded_kwargs = normalize_remote_operator_call(
                identity.to_dict(), encode_tree(args, handle), encode_tree(dict(kwargs), handle))
        except ValueError as error:
            raise RemoteTensorV2Error(str(error)) from error
        response = self._call(
            "execute",
            operator=identity.to_dict(),
            args=encoded_args,
            kwargs=encoded_kwargs,
        )
        try:
            return return_and_correct_aliasing(func, args, dict(kwargs), self._outputs(response))
        except BaseException:
            self._ambiguous = True
            raise

    def materialize(self, value, *, clone=True):
        if value.runtime_id != self.runtime_id or not clone:
            raise RemoteTensorV2Error("materialization requires owned CPU copy")
        with self._lock:
            if value.handle_id not in self._views:
                raise RemoteTensorV2Error("released or stale remote tensor")
            reply = self._call("materialize", handle=value.handle_id)
            try:
                from .owned_output import owned_cpu_tensor
                return owned_cpu_tensor(reply["data"], dtype_from_name(reply["dtype"]), reply["shape"])
            except BaseException:
                self._ambiguous = True
                raise

    def release(self, *values):
        """Retire a batch of handles; aliases and other owners remain valid.

        This is ordered with execution, never replayed after ambiguous delivery.
        Released wrappers become invalid. Session close remains the backstop.
        """
        with self._lock:
            if self._group is not None:
                self._group.failed = True
                raise RemoteTensorV2Error("cannot release handles during operator group capture")
            if not values:
                return 0
            handles = []
            for value in values:
                if (not isinstance(value, RemoteTensorV2) or value.runtime_id != self.runtime_id
                        or value.handle_id not in self._views):
                    raise RemoteTensorV2Error("release requires live owned remote tensors")
                if value.handle_id not in handles:
                    handles.append(value.handle_id)
            response = self._call("release", handles=handles)
            try:
                expected = {sid: version for sid, version in self._versions.items()
                            if any(info["storage_id"] == sid for h, info in self._views.items()
                                   if h not in handles)}
                if response.get("released") != handles or response.get("versions") != expected:
                    raise ValueError("invalid handle release acknowledgement")
                for handle in handles:
                    del self._views[handle]
                self._versions = expected
                live_storages = {info["storage_id"] for info in self._views.values()}
                self._shared_capabilities = {
                    sid: capability for sid, capability in self._shared_capabilities.items()
                    if sid in live_storages
                }
            except BaseException:
                self._ambiguous = True
                raise
            return len(handles)

    def group(self):
        """Capture up to 32 operators for one transactional worker request."""
        from .remote_tensor_group import RemoteTensorGroup

        return RemoteTensorGroup(self)

    def _check_phase_support(self, terminal_placement, retire_outputs):
        try:
            validate_phase_options(terminal_placement, retire_outputs)
        except ValueError as error:
            raise RemoteTensorV2Error(str(error)) from error
        if (terminal_placement == "retain"
                and getattr(self, "phase_retain_schema", None) != PHASE_RETAIN_SCHEMA):
            raise RemoteTensorV2Error("worker did not negotiate retained phase support")

    def phase(self, output, *, terminal_placement="park", retire_outputs=False):
        """Capture, observe an existing output, and park or retain placement.

        Retain can retire every newly captured output handle. Original handles
        and aliases remain live; retired capture wrappers become stale.
        """
        from .remote_tensor_group import RemoteTensorGroup

        self._check_phase_support(terminal_placement, retire_outputs)
        return RemoteTensorGroup(self, phase_output=output,
                                 terminal_placement=terminal_placement,
                                 retire_outputs=retire_outputs)

    def park(self):
        """Declare this owner idle; shared backing waits for all owners."""
        with self._lock:
            return self._call("park")

    def restore(self):
        """Declare this owner active and restore its parked backing."""
        with self._lock:
            return self._call("restore")

    def stats(self):
        with self._lock:
            return self._call("stats")

    def traffic_snapshot(self):
        """Return framed foreground and renewal traffic observed by this session."""
        with self._lock:
            renewal_sent, renewal_received = self._lease_endpoint.traffic_snapshot()
            return dict(bytes_sent=self.bytes_sent + renewal_sent,
                        bytes_received=self.bytes_received + renewal_received)

    @property
    def disposal_state(self):
        """Local usability and whether remote cleanup has been confirmed."""
        return self._disposal_state

    def _dispose_local(self):
        if hasattr(self, "_lease_endpoint"):
            self._lease_endpoint.stop()
        if hasattr(self, "_lease_finalizer"):
            self._lease_finalizer()
        self._views.clear()
        self._versions.clear()
        self._shared_capabilities.clear()

    def dispose(self):
        """Stop local use/renewal without claiming remote cleanup.

        Minimal credentials remain available for a later explicit close retry.
        No network operation or tensor work is performed by local disposal.
        """
        with self._lock:
            if not self._closed:
                self._disposal_state = "DISPOSED_UNCONFIRMED"
            self._dispose_local()

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._disposal_state = "CLOSING"
            try:
                self._dispose_local()
                self._call("close", close_schema=CLOSE_SCHEMA)
            except BaseException:
                self._disposal_state = "DISPOSED_UNCONFIRMED"
                raise
            self._closed = True
            self._disposal_state = "CLOSED_CONFIRMED"

    def __enter__(self):
        return self

    def __exit__(self, *args):
        try:
            self.close()
        except Exception as close_error:
            original = args[1] if len(args) > 1 else None
            if original is None:
                raise
            # Preserve the application failure, but never silently claim that
            # cleanup succeeded. Python 3.11 displays this attached note.
            if hasattr(original, "add_note"):
                original.add_note(f"Remote tensor cleanup unconfirmed: {close_error}")
            else:
                original.remote_tensor_close_error = close_error
