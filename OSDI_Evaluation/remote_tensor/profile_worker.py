"""Opt-in diagnostic launcher; preserves existing launches/fences and records host spans.

Not an uninstrumented timing acquisition. Spans nest and must not be summed.
No tensor values, extra CUDA events, fences, or profiler library are introduced.
"""
import dataclasses
import contextvars
import functools
import json
import os
from pathlib import Path
import runpy
import signal
import sys
import threading
import time
from contextlib import asynccontextmanager, contextmanager

request_kind = contextvars.ContextVar("profile_request_kind", default="outside_request")
rows = []
lock = threading.RLock()


def record(name, start):
    with lock:
        if len(rows) < 20000:
            rows.append(dict(phase=name, start_ns=start, end_ns=time.perf_counter_ns(),
                             thread=threading.get_ident(), operation=request_kind.get()))


def measured(name, function):
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        start = time.perf_counter_ns()
        try:
            return function(*args, **kwargs)
        finally:
            record(name, start)
    return wrapped


def main():
    import djinn.server.remote_tensor_runtime as runtime
    import djinn.server.remote_tensor_transaction as transaction
    import djinn.server.remote_tensor_groups as groups
    from djinn.core.secure_serializer import SecureSerializer

    # Keep the actual supervisor/private-worker topology. Propagate this
    # diagnostic launcher through the supervisor's existing child-command hook.
    from djinn.server.worker_supervisor import WorkerSupervisor
    initialize = WorkerSupervisor.__init__
    def initialize_profiled(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        if self.child_command is None:
            self.child_command = [sys.executable, "-m", __spec__.name, *self.child_arguments]
    WorkerSupervisor.__init__ = initialize_profiled

    cls = runtime.RemoteTensorRuntime
    handle = cls.handle
    async def handled(self, request):
        token = request_kind.set(request.get("op", "unknown"))
        start = time.perf_counter_ns()
        try:
            return await handle(self, request)
        finally:
            record("runtime_request_span", start)
            request_kind.reset(token)
    cls.handle = handled
    prepare = cls._prepare
    def prepared(*args, **kwargs):
        value = measured('metadata_prepare', prepare)(*args, **kwargs)
        return dataclasses.replace(value, operation=measured('staging_and_native_launch', value.operation))
    cls._prepare = prepared
    cls._budget = measured('budget_census', cls._budget)
    cls.stats = measured('worker_census', cls.stats)
    for name in ('prepare_publication', 'install_publication'):
        wrapped = measured(name, getattr(transaction, name))
        setattr(transaction, name, wrapped)
        setattr(runtime, name, wrapped)
        setattr(groups, name, wrapped)
    groups.prepare_group_publication = measured('group_final_binding', groups.prepare_group_publication)
    preflight = runtime.device_allocation_preflight
    @contextmanager
    def preflighted(*args, **kwargs):
        start = time.perf_counter_ns()
        exiting = None
        try:
            with preflight(*args, **kwargs):
                record('allocation_preflight_enter', start)
                try:
                    yield
                finally:
                    exiting = time.perf_counter_ns()
        finally:
            record('allocation_preflight_exit' if exiting is not None else 'allocation_preflight_refusal',
                   exiting if exiting is not None else start)
    runtime.device_allocation_preflight = groups.device_allocation_preflight = preflighted
    complete = runtime.run_completion_safe
    async def completion(operation, fence, *args, **kwargs):
        queued = time.perf_counter_ns()
        def launched():
            record('worker_handoff_wait', queued)
            return operation()
        try:
            return await complete(launched, measured('existing_completion_fence', fence), *args, **kwargs)
        finally:
            record('completion_safe_span', queued)
    runtime.run_completion_safe = completion
    guard = runtime.gpu_execution_guard
    @asynccontextmanager
    async def guarded(*args, **kwargs):
        queued = time.perf_counter_ns()
        async with guard(*args, **kwargs):
            record('gpu_admission_wait', queued)
            yield
    runtime.gpu_execution_guard = guarded
    SecureSerializer.serialize_response = staticmethod(measured('response_serialize', SecureSerializer.serialize_response))

    def dump():
        base = Path(os.environ['DJINN_QUALIFY_COMPONENT_PROFILE'])
        path = base.with_name(base.stem + f".{os.getpid()}" + base.suffix)
        with lock:
            path.write_text(json.dumps(dict(schema='djinn.remote-host-spans/1',
                process_role='worker' if '--worker-child' in sys.argv else 'supervisor',
                interpretation='nested host spans; instrumented only; not GPU kernel durations',
                truncated=len(rows) >= 20000, rows=rows), indent=2) + '\n')
    def terminate(signum, frame):
        dump()
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, terminate)
    try:
        runpy.run_module('djinn.server.server_main', run_name='__main__')
    finally:
        dump()


if __name__ == '__main__':
    main()
