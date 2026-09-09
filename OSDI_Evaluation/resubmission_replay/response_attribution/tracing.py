"""Opt-in scalar-only timings around the unchanged response component calls.

This is a diagnostic helper, not a replacement wire protocol. Source identities
are read before any timed span. No payload is copied, hashed, retained, inspected
for values, or written by this collector. The original hash/codec still does its
normal work. Existing aliases imported before installation are not intercepted.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import functools
import hashlib
import inspect
import math
from pathlib import Path
import threading
import time


_RESERVED = {"id", "parent_id", "role", "name", "start_ns", "end_ns", "error"}
_PATCH_LOCK = threading.Lock()


def _fields(values):
    for key, value in values.items():
        if not isinstance(key, str) or not key or key in _RESERVED:
            raise ValueError("reserved or invalid timing field")
        if value is not None and type(value) not in {str, bool, int, float}:
            raise TypeError("timing fields must be scalars, never payload objects")
        if type(value) is float and not math.isfinite(value):
            raise ValueError("nonfinite timing field")
        if type(value) is str and len(value) > 1024:
            raise ValueError("timing field exceeds bounded scalar metadata")
        if key == "bytes" and (type(value) is not int or value < 0):
            raise ValueError("bytes must be a nonnegative integer")
    return dict(values)


class _Span:
    def __init__(self, values):
        self.values, self.closed = _fields(values), False

    def set(self, **values):
        if self.closed:
            raise RuntimeError("cannot change a completed span")
        self.values.update(_fields(values))


class Recorder:
    """Bounded completed-order events; IDs are allocated in start order.

    Parent IDs describe inclusive nesting. Events must not be summed across
    levels to infer elapsed time. Sources/restoration are separate untimed
    observations and contain identities, not live callable/payload references.
    """
    def __init__(self, role, max_events=4096):
        if not isinstance(role, str) or not role or len(role) > 128:
            raise ValueError("explicit bounded role required")
        if type(max_events) is not int or max_events < 1:
            raise ValueError("positive integer event bound required")
        self.role, self.max_events = role, max_events
        self.events, self.sources, self.restoration = [], [], []
        self._count, self._active = 0, 0
        self._lock = threading.Lock()
        self._stack = ContextVar("r9ah_span_stack", default=())

    @property
    def active_spans(self):
        with self._lock:
            return self._active

    @contextmanager
    def span(self, name, **scalar_fields):
        if not isinstance(name, str) or not name or len(name) > 128:
            raise ValueError("explicit bounded span name required")
        handle = _Span(scalar_fields)
        stack = self._stack.get()
        with self._lock:
            if self._count >= self.max_events:
                raise RuntimeError("response-attribution event bound exhausted")
            self._count += 1
            identifier = self._count
            self._active += 1
        token = self._stack.set(stack + (identifier,))
        start, error = time.monotonic_ns(), None
        try:
            yield handle
        except BaseException as exc:
            # The type is enough for a failed trace. Do not stringify a possible
            # exception payload or replace the original exception/traceback.
            error = type(exc).__module__ + "." + type(exc).__qualname__
            raise
        finally:
            end = time.monotonic_ns()
            self._stack.reset(token)
            handle.closed = True
            row = {"id": identifier, "parent_id": stack[-1] if stack else None,
                   "role": self.role, "name": name, "start_ns": start,
                   "end_ns": end, **handle.values}
            if error is not None:
                row["error"] = error
            with self._lock:
                self.events.append(row)
                self._active -= 1


def _callable(descriptor):
    return descriptor.__func__ if isinstance(descriptor, staticmethod) else descriptor


def _identity(descriptor):
    function = _callable(descriptor)
    return {"descriptor_id": id(descriptor), "callable_id": id(function),
            "code_id": id(function.__code__) if hasattr(function, "__code__") else None}


def _source(name, target, descriptor, file_hashes):
    function = _callable(descriptor)
    filename = inspect.getsourcefile(function)
    if filename is not None:
        filename = str(Path(filename).resolve())
        if filename not in file_hashes:
            file_hashes[filename] = hashlib.sha256(Path(filename).read_bytes()).hexdigest()
    return {"name": name, "target": target,
            "module": getattr(function, "__module__", None),
            "qualname": getattr(function, "__qualname__", None),
            "source_file": filename,
            "source_file_sha256": file_hashes.get(filename),
            "first_line": function.__code__.co_firstlineno if hasattr(function, "__code__") else None,
            **{"before_" + key: value for key, value in _identity(descriptor).items()}}


def _input_bytes(args, kwargs):
    value = args[0] if args else kwargs.get("data")
    return {"bytes": len(value)} if isinstance(value, bytes) else {}


def _wrapper(recorder, name, original):
    @functools.wraps(original)
    def measured(*args, **kwargs):
        fields = {}
        if name.startswith("deserialize"):
            fields = _input_bytes(args, kwargs)
        elif name == "frame_payload_sha256" and all(isinstance(x, bytes) for x in args):
            fields = {"bytes": sum(map(len, args)), "chunks": len(args)}
        with recorder.span(name, **fields) as span:
            result = original(*args, **kwargs)
            if name.startswith("serialize") and isinstance(result, bytes):
                span.set(bytes=len(result))
            return result
    measured._r9ah_component_wrapper = True
    return measured


@contextmanager
def component_tracing(recorder):
    """Patch five dynamic call sites in an isolated diagnostic process.

    Restores the exact staticmethod descriptors/function, even on an original
    call's failure. A competing patch is reported and refused, never silently
    accepted. This must be entered/exited outside spans; it imports and records
    sources before timing. It does not initialize or query CUDA.
    """
    if not isinstance(recorder, Recorder) or recorder.active_spans:
        raise RuntimeError("component installation requires a quiescent Recorder")
    if not _PATCH_LOCK.acquire(blocking=False):
        raise RuntimeError("component tracing is already installed")
    installed, failure = [], None
    try:
        from djinn.core.model_execution_serializer import ModelExecutionSerializer
        from djinn.wire import traffic_accounting

        definitions = [(ModelExecutionSerializer, attribute, name, True) for attribute, name in (
            ("serialize_execute_response", "serialize_execute_response"),
            ("_serialize_tensor", "serialize_tensor"),
            ("deserialize_execute_response", "deserialize_execute_response"),
            ("_deserialize_tensor", "deserialize_tensor"))]
        definitions.append((traffic_accounting, "frame_payload_sha256", "frame_payload_sha256", False))
        prepared, hashes = [], {}
        for owner, attribute, name, static in definitions:
            original = vars(owner)[attribute]
            if static and not isinstance(original, staticmethod):
                raise TypeError("expected the original staticmethod descriptor")
            function = _callable(original)
            if getattr(function, "_r9ah_component_wrapper", False):
                raise RuntimeError("refusing an already wrapped component")
            target = owner.__module__ + "." + owner.__qualname__ if static else owner.__name__
            source = _source(name, target + "." + attribute, original, hashes)
            replacement = _wrapper(recorder, name, function)
            if static:
                replacement = staticmethod(replacement)
            prepared.append((owner, attribute, original, replacement, source))
        for owner, attribute, original, replacement, source in prepared:
            setattr(owner, attribute, replacement)
            installed.append((owner, attribute, original, replacement, source))
            actual = vars(owner)[attribute]
            source.update({"installed_" + key: value for key, value in _identity(actual).items()})
            recorder.sources.append(source)
            if actual is not replacement:
                raise RuntimeError("component installation identity differs")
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
            _PATCH_LOCK.release()
        if foreign and failure is None:
            raise RuntimeError("component tracing state changed during acquisition")
