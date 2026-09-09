"""Opt-in timings of original service calls and delegating stream operations.

No framing, buffering limits, connections, tensor values, or synchronization
policy is changed. Writer timings describe enqueue/backpressure, not delivery.
The server's outer _handle_connection cleanup is not intercepted by its inner
message-handler proxy. Collectors keep scalar metadata, never stream payloads.
"""
from contextlib import contextmanager
import asyncio
import asyncio.selector_events
import functools
import threading

from .tracing import Recorder, _identity, _source


_LOCKS = {"client": threading.Lock(), "worker": threading.Lock()}


def _size(value):
    if isinstance(value, memoryview):
        return value.nbytes
    if isinstance(value, (bytes, bytearray)):
        return len(value)
    return None


def _buffer_size(writer):
    transport = getattr(writer, "transport", None)
    method = getattr(transport, "get_write_buffer_size", None)
    if method is None:
        return None
    try:
        size = method()
    except Exception:
        return None
    return size if type(size) is int and size >= 0 else None


def _endpoints(writer, connection):
    result = {"connection": connection}
    for source, prefix in (("sockname", "local"), ("peername", "peer")):
        try:
            address = writer.get_extra_info(source)
        except Exception:
            address = None
        valid = (isinstance(address, tuple) and len(address) >= 2
                 and type(address[0]) is str and type(address[1]) is int)
        result[prefix + "_host"] = address[0] if valid else None
        result[prefix + "_port"] = address[1] if valid else None
    return result


class ReaderProxy:
    """Delegate the exact read, returning its original bytes/exception."""
    def __init__(self, reader, recorder, role, fields):
        self._reader, self._recorder, self._role = reader, recorder, role
        self._fields = dict(fields)

    def __getattr__(self, name):
        return getattr(self._reader, name)

    async def readexactly(self, count):
        fields = dict(self._fields)
        if type(count) is int:
            fields["requested_bytes"] = count
        with self._recorder.span(self._role + "_readexactly", **fields) as span:
            result = await self._reader.readexactly(count)
            size = _size(result)
            if size is not None:
                span.set(bytes=size)
            return result


class WriterProxy:
    """No eager bytes()/memoryview() conversion; original write sees its input."""
    def __init__(self, writer, recorder, role, fields):
        self._writer, self._recorder, self._role = writer, recorder, role
        self._fields = dict(fields)

    def __getattr__(self, name):
        return getattr(self._writer, name)

    def write(self, data):
        fields = {**self._fields, "write_buffer_before": _buffer_size(self._writer)}
        size = _size(data)
        if size is not None:
            fields["bytes"] = size
        with self._recorder.span(self._role + "_write", **fields) as span:
            try:
                return self._writer.write(data)
            finally:
                span.set(write_buffer_after=_buffer_size(self._writer))

    async def drain(self):
        fields = {**self._fields, "write_buffer_before": _buffer_size(self._writer)}
        with self._recorder.span(self._role + "_drain", **fields) as span:
            try:
                return await self._writer.drain()
            finally:
                span.set(write_buffer_after=_buffer_size(self._writer))

    def close(self):
        with self._recorder.span(self._role + "_close", **self._fields):
            return self._writer.close()

    async def wait_closed(self):
        with self._recorder.span(self._role + "_wait_closed", **self._fields):
            return await self._writer.wait_closed()


class _State:
    def __init__(self, recorder, role):
        self.recorder, self.role, self.counter = recorder, role, 0

    def next_connection(self):
        self.counter += 1
        return self.counter

    def writer(self, raw, connection=None):
        if isinstance(raw, WriterProxy):
            if raw._recorder is not self.recorder or raw._role != self.role:
                raise RuntimeError("foreign stream proxy cannot be adopted")
            return raw
        connection = self.next_connection() if connection is None else connection
        return WriterProxy(raw, self.recorder, self.role, _endpoints(raw, connection))


def _client_wrapper(state, original):
    @functools.wraps(original)
    async def open_connection(*args, **kwargs):
        connection = state.next_connection()
        with state.recorder.span("open_connection", connection=connection):
            reader, writer = await original(*args, **kwargs)
        proxy = state.writer(writer, connection)
        return ReaderProxy(reader, state.recorder, "client", proxy._fields), proxy
    return open_connection


def _executor_wrapper(state, original):
    @functools.wraps(original)
    async def completed(instance, *args, **kwargs):
        owner = kwargs.get("session_id", args[2] if len(args) > 2 else None)
        fields = {"owner": owner if type(owner) is str else None}
        with state.recorder.span("executor_cpu_completed", **fields) as span:
            result = await original(instance, *args, **kwargs)
            # The captured original source waits for its existing CUDA event.
            # No tensor scan, new CUDA event/query, or synchronization is added.
            span.set(original_return_completed=True)
            return result
    return completed


def _server_wrapper(state, original):
    @functools.wraps(original)
    async def message(instance, reader, writer, msg_type, addr):
        proxy = state.writer(writer)
        fields = dict(proxy._fields)
        if isinstance(msg_type, int):
            fields["message_type"] = int(msg_type)
        with state.recorder.span("server_message", **fields):
            return await original(instance, reader, proxy, msg_type, addr)
    return message


def _stdlib_sources(recorder, hashes):
    sites = [(asyncio.StreamReader, name) for name in ("readexactly", "feed_data", "_wait_for_data")]
    sites += [(asyncio.StreamWriter, name) for name in ("write", "drain", "close", "wait_closed")]
    transport = asyncio.selector_events._SelectorSocketTransport
    sites += [(transport, name) for name in ("write", "_read_ready__data_received", "_write_ready")]
    for owner, attribute in sites:
        target = owner.__module__ + "." + owner.__qualname__ + "." + attribute
        row = _source("stdlib:" + owner.__qualname__ + "." + attribute,
                      target, getattr(owner, attribute), hashes)
        row["instrumentation"] = "source_only"
        recorder.sources.append(row)


@contextmanager
def service_tracing(recorder, role="client"):
    """Install only the selected process-role wrappers, outside timed spans.

    Can compose with component_tracing on the same Recorder. Client and worker
    contexts can coexist for bounded CPU loopback tests, but nested same-role
    installation refuses. Imported pre-existing open_connection aliases are not
    redirected; Coordinator calls asyncio.open_connection dynamically.
    """
    if not isinstance(recorder, Recorder) or recorder.active_spans or role not in _LOCKS:
        raise RuntimeError("service tracing requires a quiescent Recorder and client/worker role")
    lock = _LOCKS[role]
    if not lock.acquire(blocking=False):
        raise RuntimeError("service tracing role already installed")
    installed, failure = [], None
    try:
        state, hashes = _State(recorder, role), {}
        if role == "client":
            definitions = [(asyncio, "open_connection", "open_connection", _client_wrapper)]
        else:
            from djinn.server.hybrid_executor import HybridExecutor
            from djinn.server.server import DjinnServer
            definitions = [(HybridExecutor, "execute_with_lazy_outputs", "executor_cpu_completed", _executor_wrapper),
                           (DjinnServer, "_handle_message_type_protocol", "server_message", _server_wrapper)]
        prepared = []
        for owner, attribute, name, factory in definitions:
            original = vars(owner)[attribute]
            if not asyncio.iscoroutinefunction(original) or getattr(original, "_r9ah_service_wrapper", False):
                raise RuntimeError("expected an unwrapped original async service callable")
            target = owner.__name__ if owner is asyncio else owner.__module__ + "." + owner.__qualname__
            source = _source(name, target + "." + attribute, original, hashes)
            source["instrumentation"] = "service_wrapper"
            replacement = factory(state, original)
            replacement._r9ah_service_wrapper = True
            prepared.append((owner, attribute, original, replacement, source))
        _stdlib_sources(recorder, hashes)
        for owner, attribute, original, replacement, source in prepared:
            setattr(owner, attribute, replacement)
            installed.append((owner, attribute, original, replacement, source))
            actual = vars(owner)[attribute]
            source.update({"installed_" + key: value for key, value in _identity(actual).items()})
            recorder.sources.append(source)
            if actual is not replacement:
                raise RuntimeError("service installation identity differs")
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
            if recorder.active_spans:
                foreign = True
        finally:
            lock.release()
        if foreign and failure is None:
            raise RuntimeError("service tracing state changed during acquisition")
