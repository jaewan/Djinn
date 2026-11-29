"""Opt-in inclusive CPU wall spans; no added CUDA fence or tensor retention."""
from contextlib import ExitStack, contextmanager
import functools
import inspect
import contextvars
import threading
import time
from unittest.mock import patch


class Spans:
    def __init__(self):
        self.rows = []
        self.lock = threading.Lock()
        self.session = contextvars.ContextVar('phase_span_session', default=None)

    def begin(self, name, args):
        first = args[0] if args else None
        row = dict(name=name, start_ns=time.monotonic_ns(), end_ns=None,
            thread=threading.get_ident(), success=False,
            session_id=first.get('session_id') if isinstance(first, dict) else first if isinstance(first, str) else self.session.get())
        if isinstance(first, dict): row['phase'] = first.get('phase')
        with self.lock:
            if len(self.rows) >= 2048:
                raise RuntimeError('bounded phase span inventory exceeded')
            self.rows.append(row)
        return row

    def wrap(self, original, name, *, method=True):
        if inspect.iscoroutinefunction(original):
            @functools.wraps(original)
            async def wrapped(*args, **kwargs):
                row = self.begin(name, args[1:] if method else args)
                token = self.session.set(row['session_id'])
                try:
                    result = await original(*args, **kwargs)
                    row['success'] = True
                    if type(result) is int: row['returned_bytes'] = result
                    return result
                finally:
                    row['end_ns'] = time.monotonic_ns()
                    self.session.reset(token)
        else:
            @functools.wraps(original)
            def wrapped(*args, **kwargs):
                row = self.begin(name, args[1:] if method else args)
                token = self.session.set(row['session_id'])
                try:
                    result = original(*args, **kwargs)
                    row['success'] = True
                    if type(result) is int: row['returned_bytes'] = result
                    return result
                finally:
                    row['end_ns'] = time.monotonic_ns()
                    self.session.reset(token)
        return wrapped

    @contextmanager
    def install(self):
        from djinn.server.server import DjinnServer
        from djinn.handlers.agent_handler import AgentPhaseHandler
        from djinn.server.multi_tenant.kv_session_manager import KVSessionManager
        from djinn.server.host_swap_pool_v2 import HostSwapPool
        from djinn.server.persistent_state_store import PersistentStateStore
        from djinn.server import gpu_serialization, owned_thread
        import torch
        targets = [(DjinnServer, '_handle_signal_phase'),
            (AgentPhaseHandler, '_handle_io_wait'), (AgentPhaseHandler, '_handle_compute'),
            (KVSessionManager, 'evict_kv_to_host'), (KVSessionManager, 'restore_kv_from_host'),
            (HostSwapPool, 'allocate_and_swap'), (HostSwapPool, 'restore_and_copy'),
            (PersistentStateStore, 'renew_session_lease'), (PersistentStateStore, 'park_session'),
            (PersistentStateStore, 'restore_session')]
        with ExitStack() as stack:
            for cls, name in targets:
                stack.enter_context(patch.object(cls, name, self.wrap(getattr(cls, name), cls.__name__ + '.' + name)))
            for module, name, label in ((torch.cuda, 'synchronize', 'cuda.device_fence'),
                    (gpu_serialization, '_acquire_with_deadline', 'gpu.guard_acquire'),
                    (owned_thread, 'run_owned_thread', 'owned_thread.join')):
                stack.enter_context(patch.object(module, name, self.wrap(getattr(module, name), label, method=False)))
            stack.enter_context(patch.object(torch.cuda.Event, 'synchronize',
                self.wrap(torch.cuda.Event.synchronize, 'cuda.event_fence')))
            yield self
