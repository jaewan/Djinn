"""Opt-in inclusive CPU wall spans; no added CUDA fence or tensor retention."""
from contextlib import ExitStack, contextmanager
import functools
import inspect
import threading
import time
from unittest.mock import patch


class Spans:
    def __init__(self):
        self.rows = []
        self.lock = threading.Lock()

    def begin(self, name, args):
        first = args[0] if args else None
        row = dict(name=name, start_ns=time.monotonic_ns(), end_ns=None,
            thread=threading.get_ident(), success=False,
            session_id=first.get('session_id') if isinstance(first, dict) else first if isinstance(first, str) else None)
        if isinstance(first, dict): row['phase'] = first.get('phase')
        with self.lock:
            if len(self.rows) >= 2048:
                raise RuntimeError('bounded phase span inventory exceeded')
            self.rows.append(row)
        return row

    def wrap(self, original, name):
        if inspect.iscoroutinefunction(original):
            @functools.wraps(original)
            async def wrapped(owner, *args, **kwargs):
                row = self.begin(name, args)
                try:
                    result = await original(owner, *args, **kwargs)
                    row['success'] = True
                    if type(result) is int: row['returned_bytes'] = result
                    return result
                finally:
                    row['end_ns'] = time.monotonic_ns()
        else:
            @functools.wraps(original)
            def wrapped(owner, *args, **kwargs):
                row = self.begin(name, args)
                try:
                    result = original(owner, *args, **kwargs)
                    row['success'] = True
                    if type(result) is int: row['returned_bytes'] = result
                    return result
                finally:
                    row['end_ns'] = time.monotonic_ns()
        return wrapped

    @contextmanager
    def install(self):
        from djinn.server.server import DjinnServer
        from djinn.handlers.agent_handler import AgentPhaseHandler
        from djinn.server.multi_tenant.kv_session_manager import KVSessionManager
        from djinn.server.host_swap_pool_v2 import HostSwapPool
        from djinn.server.persistent_state_store import PersistentStateStore
        targets = [(DjinnServer, '_handle_signal_phase'),
            (AgentPhaseHandler, '_handle_io_wait'), (AgentPhaseHandler, '_handle_compute'),
            (KVSessionManager, 'evict_kv_to_host'), (KVSessionManager, 'restore_kv_from_host'),
            (HostSwapPool, 'allocate_and_swap'), (HostSwapPool, 'restore_and_copy'),
            (PersistentStateStore, 'renew_session_lease'), (PersistentStateStore, 'park_session'),
            (PersistentStateStore, 'restore_session')]
        with ExitStack() as stack:
            for cls, name in targets:
                stack.enter_context(patch.object(cls, name, self.wrap(getattr(cls, name), cls.__name__ + '.' + name)))
            yield self
