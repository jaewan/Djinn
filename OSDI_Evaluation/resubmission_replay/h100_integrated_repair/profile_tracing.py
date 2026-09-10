"""Light scalar-only tracing for the prospectively selected owned-response path.

Original calls, payload objects and synchronization policies are unchanged.
No CUDA API, payload scan, hash, copy, or output retention is added. Source
hashing and patch installation happen outside all spans. Inclusive send/receive
spans overlap and must not be summed as a causal or kernel-time breakdown.
"""
from contextlib import contextmanager, ExitStack
import functools
import threading
import time

from OSDI_Evaluation.resubmission_replay.h100_profile.tracing import Recorder
from OSDI_Evaluation.resubmission_replay.response_attribution.service_tracing import service_tracing
from OSDI_Evaluation.resubmission_replay.response_attribution.tracing import _identity, _source, _callable

_LOCKS = {"client": threading.Lock(), "worker": threading.Lock()}
OWNED = {
    "serialize_execute_response_segments": (
        "djinn.core.model_execution_serializer.ModelExecutionSerializer.serialize_execute_response_segments",
        "djinn.core.model_execution_serializer", "ModelExecutionSerializer.serialize_execute_response_segments",
        "/djinn/core/model_execution_serializer.py"),
    "tensor_byte_view": ("djinn.core.dtype_registry.tensor_byte_view", "djinn.core.dtype_registry",
                         "tensor_byte_view", "/djinn/core/dtype_registry.py"),
    "request_owned_model": ("djinn.wire.owned_response.request_owned_model", "djinn.wire.owned_response",
                            "request_owned_model", "/djinn/wire/owned_response.py"),
    "owned_receive_into": ("djinn.wire.owned_response.receive_into", "djinn.wire.owned_response",
                           "receive_into", "/djinn/wire/owned_response.py"),
    # The receiver holds an import alias. Intercept that exact alias while
    # retaining provenance of the implementation in dtype_registry.
    "owned_allocate_tensor": ("djinn.wire.owned_response.allocate_tensor_buffer", "djinn.core.dtype_registry",
                              "allocate_tensor_buffer", "/djinn/core/dtype_registry.py"),
}
ROLE_NAMES = {"worker": {"serialize_execute_response_segments", "tensor_byte_view"},
              "client": {"request_owned_model", "owned_receive_into", "owned_allocate_tensor"}}


def _socket_fields(sock):
    result = {}
    for method, prefix in (("getsockname", "local"), ("getpeername", "peer")):
        address = getattr(sock, method)()
        result[prefix + "_host"], result[prefix + "_port"] = address[:2]
    return result


def _wrapper(recorder, name, original):
    if name == "request_owned_model":
        @functools.wraps(original)
        async def request(*args, **kwargs):
            with recorder.span(name, hash_frame_requested=bool(kwargs.get("hash_frame", False))) as span:
                kind, value = await original(*args, **kwargs)
                span.set(message_type=kind)
                from djinn.wire.owned_response import OwnedModelResponse
                if isinstance(value, OwnedModelResponse):
                    span.set(bytes=value.wire_body_bytes, status=value.status,
                             frame_hash_present=value.frame_sha256 is not None)
                    for key, number in value.timings_ms.items():
                        if type(number) in (int, float):
                            span.set(**{"receiver_" + key: number})
                return kind, value
        return request
    if name == "owned_receive_into":
        @functools.wraps(original)
        async def receive(loop, sock, destination, **kwargs):
            size = memoryview(destination).nbytes
            with recorder.span(name, requested_bytes=size, digest_enabled=kwargs.get("digest") is not None,
                               **_socket_fields(sock)) as span:
                result = await original(loop, sock, destination, **kwargs)
                # The original returns only after the complete destination is
                # filled. This is not a syscall/packet count.
                span.set(completed_bytes=size)
                return result
        return receive
    @functools.wraps(original)
    def synchronous(*args, **kwargs):
        with recorder.span(name) as span:
            value = original(*args, **kwargs)
            if name == "serialize_execute_response_segments":
                span.set(bytes=len(value), pieces=len(value.parts), owners=len(value.owners))
            elif name == "tensor_byte_view":
                tensor, view = value
                span.set(bytes=view.nbytes, device=str(tensor.device), dtype=str(tensor.dtype),
                         contiguous=tensor.is_contiguous())
            else:
                tensor, view = value
                span.set(bytes=view.nbytes, device=str(tensor.device), dtype=str(tensor.dtype),
                         contiguous=tensor.is_contiguous(), owns_storage=tensor._base is None)
            return value
    return synchronous


@contextmanager
def owned_tracing(recorder, role):
    if role not in _LOCKS or recorder.active_spans or recorder.kernel_owner is not None:
        raise RuntimeError("owned tracing requires a quiescent light client/worker recorder")
    lock = _LOCKS[role]
    if not lock.acquire(blocking=False):
        raise RuntimeError("owned tracing already installed for this role")
    installed, failure = [], None
    try:
        from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
        from djinn.core import dtype_registry
        from djinn.wire import owned_response
        definitions = ([(Codec, "serialize_execute_response_segments", "serialize_execute_response_segments", True),
                        (dtype_registry, "tensor_byte_view", "tensor_byte_view", False)] if role == "worker" else
                       [(owned_response, "request_owned_model", "request_owned_model", False),
                        (owned_response, "receive_into", "owned_receive_into", False),
                        (owned_response, "allocate_tensor_buffer", "owned_allocate_tensor", False)])
        prepared, hashes = [], {}
        for owner, attribute, name, static in definitions:
            original = vars(owner)[attribute]
            if static and not isinstance(original, staticmethod):
                raise TypeError("original staticmethod required")
            if getattr(_callable(original), "_integrated_owned_wrapper", False):
                raise RuntimeError("already wrapped owned component")
            source = _source(name, OWNED[name][0], original, hashes)
            source["instrumentation"] = "owned_response_wrapper"
            replacement = _wrapper(recorder, name, _callable(original))
            replacement._integrated_owned_wrapper = True
            if static:
                replacement = staticmethod(replacement)
            prepared.append((owner, attribute, original, replacement, source))
        for owner, attribute, original, replacement, source in prepared:
            setattr(owner, attribute, replacement)
            installed.append((owner, attribute, original, replacement, source))
            source.update({"installed_" + key: value for key, value in _identity(replacement).items()})
            recorder.sources.append(source)
        yield recorder
    except BaseException as exc:
        failure = exc
        raise
    finally:
        foreign = False
        try:
            for owner, attribute, original, replacement, source in reversed(installed):
                observed = vars(owner).get(attribute)
                changed = observed is not replacement
                foreign |= changed
                setattr(owner, attribute, original)
                after = vars(owner)[attribute]
                recorder.restoration.append({"name": source["name"], "target": source["target"],
                    **{"before_" + key: value for key, value in _identity(original).items()},
                    **{"installed_" + key: value for key, value in _identity(replacement).items()},
                    **{"observed_exit_" + key: value for key, value in _identity(observed).items()},
                    **{"restored_" + key: value for key, value in _identity(after).items()},
                    "foreign_change": changed, "exact_original_restored": after is original})
            foreign |= bool(recorder.active_spans)
        finally:
            lock.release()
        if foreign and failure is None:
            raise RuntimeError("owned tracing state changed during acquisition")

def _bytes(value):
    if isinstance(value, memoryview):
        return value.nbytes
    return len(value) if isinstance(value, (bytes, bytearray)) else None


class SocketProxy:
    """No buffering or payload conversion; the socket sees the exact objects."""
    def __init__(self, sock, recorder, role):
        self._socket, self._recorder, self._role = sock, recorder, role
        self._recv_totals = dict(recv_calls=0, recv_bytes=0, recv_wall_ns=0,
                                 recv_process_cpu_ns=0, recv_thread_cpu_ns=0)

    def __getattr__(self, name):
        return getattr(self._socket, name)

    def sendall(self, data, *args, **kwargs):
        fields = dict(bytes=_bytes(data), **_socket_fields(self._socket))
        with self._recorder.span(self._role + '_socket_sendall', **fields):
            return self._socket.sendall(data, *args, **kwargs)

    def recv_into(self, buffer, *args, **kwargs):
        # Fixed scalar counters: event count is independent of TCP chunking.
        wall = time.monotonic_ns()
        process, thread = time.process_time_ns(), time.thread_time_ns()
        try:
            result = self._socket.recv_into(buffer, *args, **kwargs)
            if type(result) is int and result >= 0:
                self._recv_totals['recv_bytes'] += result
            return result
        finally:
            self._recv_totals['recv_calls'] += 1
            self._recv_totals['recv_wall_ns'] += time.monotonic_ns() - wall
            self._recv_totals['recv_process_cpu_ns'] += time.process_time_ns() - process
            self._recv_totals['recv_thread_cpu_ns'] += time.thread_time_ns() - thread


def _baseline_wrapper(recorder, role, name, original, socket=False):
    @functools.wraps(original)
    def measured(*args, **kwargs):
        if socket:
            raw = args[0] if args else kwargs['sock']
            if isinstance(raw, SocketProxy):
                if raw._recorder is not recorder or raw._role != role:
                    raise RuntimeError('foreign socket tracing proxy')
                proxy = raw
            else:
                proxy = SocketProxy(raw, recorder, role)
            if args:
                args = (proxy,) + args[1:]
            else:
                kwargs = dict(kwargs, sock=proxy)
        fields, before, observed_socket = {}, None, None
        if '_wire_' in name:
            fields.update(_socket_fields(args[0] if args else kwargs['sock']))
        if name == 'baseline_execute_cpu_completed':
            owner = args[1] if len(args) > 1 else kwargs.get('owner')
            if type(owner) is str:
                fields['owner'] = owner
            for source, target in (('op', 'op'), ('cut', 'cut'), ('role', 'request_role')):
                value = kwargs.get(source)
                if type(value) in (str, int, bool):
                    fields[target] = value
        if name.endswith('_wire_read_into'):
            observed_socket = args[0] if args else kwargs.get('sock')
            buffer = args[1] if len(args) > 1 else kwargs.get('buffer')
            size = _bytes(buffer)
            if size is not None:
                fields['requested_bytes'] = size
            if isinstance(observed_socket, SocketProxy):
                before = dict(observed_socket._recv_totals)
        with recorder.span(name, **fields) as span:
            try:
                result = original(*args, **kwargs)
                if name == 'baseline_execute_cpu_completed':
                    # Original scalar clocks only: do not inspect/retain result[0].
                    metadata = result[1]
                    for field in ('worker_start_ns', 'model_returned_ns', 'cpu_materialized_ns',
                                  'output_d2h_payload_bytes', 'model_returned_boundary',
                                  'raw_output_dtype', 'output_materialization', 'output_cpu_is_pinned'):
                        if field in metadata and type(metadata[field]) in (str, int, bool, float):
                            span.set(**{field: metadata[field]})
                if name.endswith('_wire_recv_packet') and result[1] is not None:
                    tensor = result[1]
                    span.set(tensor_bytes=tensor.numel()*tensor.element_size(), output_device=str(tensor.device),
                             output_dtype=str(tensor.dtype), output_contiguous=tensor.is_contiguous(),
                             output_owns_storage=tensor._base is None)
                return result
            finally:
                if before is not None:
                    span.set(**{key: observed_socket._recv_totals[key] - value
                                for key, value in before.items()})
    measured._h100_profile_wrapper = True
    return measured


@contextmanager
def _baseline_tracing(recorder, role):
    from OSDI_Evaluation.resubmission_replay.whitebox_13b_timing import wire, retained
    definitions = [(wire, 'send_packet', role+'_wire_send_packet', True),
                   (wire, 'recv_packet', role+'_wire_recv_packet', True),
                   (wire, '_read_into', role+'_wire_read_into', False)]
    if role == 'worker':
        definitions += [(retained.Service, '_execute_timing', 'baseline_execute_cpu_completed', False),
                        (retained.Service, '_core', 'baseline_model_host_return', False),
                        (retained.RetainedLlama, 'capture', 'retained_capture_host_return', False),
                        (retained.RetainedLlama, 'resume', 'retained_resume_fp32_host_return', False),
                        (retained.RecomputeLlama, '_forward', 'recompute_forward_fp32_host_return', False)]
    installed, failure, hashes = [], None, {}
    try:
        prepared = []
        for owner, attribute, name, socket in definitions:
            original = vars(owner)[attribute]
            if getattr(original, '_h100_profile_wrapper', False):
                raise RuntimeError('refusing already wrapped baseline')
            target = owner.__name__ if owner is wire else owner.__module__+'.'+owner.__qualname__
            source = _source(name, target+'.'+attribute, original, hashes)
            source['instrumentation'] = 'delegating_profile_wrapper'
            replacement = _baseline_wrapper(recorder, role, name, original, socket)
            prepared.append((owner, attribute, original, replacement, source))
        for owner, attribute, original, replacement, source in prepared:
            setattr(owner, attribute, replacement)
            installed.append((owner, attribute, original, replacement, source))
            source.update({'installed_'+k: v for k, v in _identity(replacement).items()})
            recorder.sources.append(source)
        yield recorder
    except BaseException as exc:
        failure = exc
        raise
    finally:
        foreign = False
        for owner, attribute, original, replacement, source in reversed(installed):
            observed = vars(owner).get(attribute)
            changed = observed is not replacement
            foreign |= changed
            setattr(owner, attribute, original)
            after = vars(owner)[attribute]
            recorder.restoration.append({'name': source['name'], 'target': source['target'],
                **{'before_'+k: v for k, v in _identity(original).items()},
                **{'installed_'+k: v for k, v in _identity(replacement).items()},
                **{'observed_exit_'+k: v for k, v in _identity(observed).items()},
                **{'restored_'+k: v for k, v in _identity(after).items()},
                'foreign_change': changed, 'exact_original_restored': after is original})
        if (foreign or recorder.active_spans) and failure is None:
            raise RuntimeError('baseline tracing state changed during acquisition')


_BASELINE_LOCK = threading.Lock()


@contextmanager
def _baseline_profile_tracing(recorder, role, arm):
    if not _BASELINE_LOCK.acquire(blocking=False):
        raise RuntimeError("baseline profile tracing already installed")
    try:
        with _baseline_tracing(recorder, role):
            yield recorder
    finally:
        _BASELINE_LOCK.release()


@contextmanager
def profile_tracing(recorder, *, role, arm):
    if not isinstance(recorder, Recorder) or recorder.active_spans:
        raise RuntimeError("profile tracing requires a quiescent Recorder")
    if arm not in {"djinn", "retained", "recompute"} or role not in _LOCKS or recorder.kernel_owner is not None:
        raise ValueError("explicit light three-arm diagnostic required")
    with ExitStack() as stack:
        if arm == "djinn":
            stack.enter_context(owned_tracing(recorder, role))
            stack.enter_context(service_tracing(recorder, role=role))
        else:
            stack.enter_context(_baseline_profile_tracing(recorder, role, arm))
        yield recorder
