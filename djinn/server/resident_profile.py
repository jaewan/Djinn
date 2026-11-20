"""Opt-in CPU span observer. No tensor access, CUDA events, or added waits.

Inclusive nested/overlapping spans MUST NOT be added as independent costs.
Dump only at the harness's resource-report boundary, outside timed EXECUTEs.
"""
import contextvars
import functools
import inspect
import json
from pathlib import Path
import time
from contextlib import asynccontextmanager


class Observer:
    def __init__(self, path, limit=50000):
        self.path = Path(path)
        self.limit = limit
        self.rows = []
        self.dropped = 0
        self.parent = contextvars.ContextVar('resident_profile_parent', default=None)
        self.request = contextvars.ContextVar('resident_profile_request', default=None)

    def begin(self, name):
        if len(self.rows) >= self.limit:
            self.dropped += 1
            return None
        row = dict(id=len(self.rows), name=name, parent=self.parent.get(),
                   request=self.request.get(), start_ns=time.monotonic_ns(), end_ns=None)
        self.rows.append(row)
        return row

    def wrap(self, function, name, request=False):
        if inspect.iscoroutinefunction(function):
            @functools.wraps(function)
            async def wrapped(*args, **kwargs):
                token = None
                if request:
                    payload = args[1]
                    token = self.request.set(payload.get('session_id') or payload.get('_session_id'))
                row = self.begin(name)
                if row is not None and name.startswith('DecodeCoordinator.') and name != 'DecodeCoordinator.submit':
                    row['members'] = [m.hold.lease.session_id for m in args[1].members]
                parent = self.parent.set(row['id'] if row else None)
                try:
                    return await function(*args, **kwargs)
                finally:
                    if row is not None:
                        row['end_ns'] = time.monotonic_ns()
                    self.parent.reset(parent)
                    if token is not None:
                        self.request.reset(token)
        else:
            @functools.wraps(function)
            def wrapped(*args, **kwargs):
                row = self.begin(name)
                parent = self.parent.set(row['id'] if row else None)
                try:
                    return function(*args, **kwargs)
                finally:
                    if row is not None:
                        row['end_ns'] = time.monotonic_ns()
                    self.parent.reset(parent)
        return wrapped

    def dump(self):
        if getattr(self, 'generation_profile', None) is not None:
            self.generation_profile.dump()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({'schema': 'resident-cpu-spans/1',
            'clock': 'monotonic_ns', 'inclusive': True, 'dropped': self.dropped,
            'rows': self.rows}, indent=2))

    def install(self):
        import os
        if os.environ.get('DJINN_GENERATION_PROFILE') in {'1', 'timers'}:
            from .generation_profile import install
            self.generation_profile = install(self.path)
        from djinn.server.server import DjinnServer
        from djinn.server.hybrid_executor import HybridExecutor
        from djinn.server.qos.decode_coordinator import DecodeCoordinator
        from djinn.server.multi_tenant.kv_session_manager import KVSessionManager
        from djinn.server.state_publication import CompletedState
        from djinn.server.kv_retention_charge import KVRetentionCharge
        from djinn.server import gpu_serialization
        for cls, names in [
            (DjinnServer, ['_handle_execute_model', '_execute_model_impl', '_store_v1_outcome',
                           '_commit_v1_output_charge', '_write_ingress_response',
                           '_register_model_binary_impl', '_handle_message_type_protocol']),
            (HybridExecutor, ['execute_with_lazy_outputs', '_move_inputs_to_gpu', '_materialize_to_cpu']),
            (DecodeCoordinator, ['submit', '_acquire_working_slot', '_execute']),
            (KVSessionManager, ['capture_publication_identity', 'update_kv']),
            (CompletedState, ['validate']),
            (KVRetentionCharge, ['release'])]:
            for name in names:
                original = getattr(cls, name)
                setattr(cls, name, self.wrap(original, cls.__name__+'.'+name,
                                            request=name == '_handle_execute_model'))
        from djinn.core.model_execution_serializer import ModelExecutionSerializer
        original_serialize = ModelExecutionSerializer.serialize_execute_response_segments
        ModelExecutionSerializer.serialize_execute_response_segments = staticmethod(
            self.wrap(original_serialize, 'ModelExecutionSerializer.serialize_execute_response_segments'))
        original_guard = gpu_serialization.gpu_execution_guard
        @asynccontextmanager
        async def guard(*args, **kwargs):
            row = self.begin('gpu_guard:'+kwargs.get('phase', 'unknown'))
            try:
                async with original_guard(*args, **kwargs):
                    if row is not None:
                        row['granted_ns'] = time.monotonic_ns()
                    yield
            finally:
                if row is not None:
                    row['end_ns'] = time.monotonic_ns()
        # Replace already-imported aliases too; later imports get the patched definition.
        import sys
        for name, module in list(sys.modules.items()):
            if name.startswith('djinn.') and getattr(module, 'gpu_execution_guard', None) is original_guard:
                setattr(module, 'gpu_execution_guard', guard)
        original_report = DjinnServer._handle_resource_report
        @functools.wraps(original_report)
        async def resource_report(*args, **kwargs):
            result = await original_report(*args, **kwargs)
            self.dump()
            return result
        DjinnServer._handle_resource_report = resource_report
        return self

    def install_supervisor(self, supervisor_class=None):
        """Observe CPU relay boundaries without importing worker/CUDA code.

        Byte counts use buffer lengths only. Payloads are never inspected or
        retained by the observer. The supervisor dumps once at close, outside
        the request interval; worker observation remains a separate process.
        """
        if supervisor_class is None:
            from djinn.server.worker_supervisor import WorkerSupervisor
            supervisor_class = WorkerSupervisor
        observer = self

        class Writer:
            def __init__(self, writer):
                self.writer = writer

            def __getattr__(self, name):
                return getattr(self.writer, name)

            def write(self, data):
                row = observer.begin('supervisor.public_write')
                try:
                    if row is not None:
                        row['bytes'] = len(data)
                    return self.writer.write(data)
                finally:
                    if row is not None:
                        row['end_ns'] = time.monotonic_ns()

            async def drain(self):
                row = observer.begin('supervisor.public_drain')
                try:
                    return await self.writer.drain()
                finally:
                    if row is not None:
                        row['end_ns'] = time.monotonic_ns()

        original_handle = supervisor_class._handle_connection
        @functools.wraps(original_handle)
        async def handle(instance, reader, writer):
            return await original_handle(instance, reader, Writer(writer))
        supervisor_class._handle_connection = self.wrap(
            handle, 'supervisor.connection')

        original_reply = supervisor_class._read_standard_reply
        @functools.wraps(original_reply)
        async def reply(*args, **kwargs):
            row = observer.begin('supervisor.backend_reply')
            parent = observer.parent.set(row['id'] if row is not None else None)
            try:
                result = await original_reply(*args, **kwargs)
                if row is not None:
                    row['bytes'] = len(result)
                return result
            finally:
                if row is not None:
                    row['end_ns'] = time.monotonic_ns()
                observer.parent.reset(parent)
        supervisor_class._read_standard_reply = reply

        # Fetch descriptors, not their bound values: wrapping a bound classmethod
        # and assigning a plain function silently changes method invocation.
        name = '_fatal_cuda_response'
        descriptor = inspect.getattr_static(supervisor_class, name)
        if isinstance(descriptor, (staticmethod, classmethod)):
            wrapped = self.wrap(descriptor.__func__, 'supervisor.fatal_response_check')
            setattr(supervisor_class, name, type(descriptor)(wrapped))
        else:
            setattr(supervisor_class, name, self.wrap(
                descriptor, 'supervisor.fatal_response_check'))

        original_close = supervisor_class.close
        @functools.wraps(original_close)
        async def close(*args, **kwargs):
            try:
                return await original_close(*args, **kwargs)
            finally:
                observer.dump()
        supervisor_class.close = close
        return self
