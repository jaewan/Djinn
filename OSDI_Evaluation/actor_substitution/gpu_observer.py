"""Evaluation-only scalar CUDA evidence; no retained tensor or extra device fence.

Installed only in diagnostic workers. Dispatch copy counts describe explicit
ATen copies, not undocumented driver bounce buffers. CUDA allocator peaks and
process RSS are separate observations. Event objects are diagnostic only.
"""
from contextlib import contextmanager
import os
import resource
import threading
import time

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class Observer:
    def __init__(self):
        self.lock = threading.RLock()
        self.copies = {}
        self.events = []
        self.pending = None
        self.peak_allocated = 0
        self.peak_reserved = 0
        self.inventory_peaks = {}
        self.delayed_native_writes = 0
        if os.environ.get('DJINN_ACTOR_ASYNC_CONTROL') == '1':
            # Cold CUDA module loading can synchronize the first add and consume
            # the injected delay. Warm only an unrelated scratch tensor before
            # any history, then drop it. No extra fence is added to a request.
            scratch = torch.zeros(16, dtype=torch.float32, device='cuda:0')
            scratch.add_(1)
            torch.cuda._sleep(1)
            torch.cuda.synchronize()
            del scratch

    def sample(self):
        if torch.cuda.is_initialized():
            with self.lock:
                self.peak_allocated = max(self.peak_allocated, torch.cuda.max_memory_allocated())
                self.peak_reserved = max(self.peak_reserved, torch.cuda.max_memory_reserved())

    def inventory(self, values):
        with self.lock:
            for key in ("resident_bytes", "parked_bytes", "staging_bytes", "movement_extra_bytes"):
                if key in values:
                    self.inventory_peaks[key] = max(self.inventory_peaks.get(key, 0), values[key])

    def copy(self, source, dest):
        if source.device.type == 'meta' or dest.device.type == 'meta':
            return
        key = source.device.type + '_to_' + dest.device.type
        with self.lock:
            self.copies[key] = self.copies.get(key, 0) + dest.numel() * dest.element_size()

    def inject(self):
        # Actual issued CUDA work remains outstanding at the failure boundary.
        # This is a fault-control delay only, never part of clean measurements.
        if os.environ.get('DJINN_ACTOR_ASYNC_CONTROL') != '1':
            return
        event = torch.cuda.Event()
        event.record()
        with self.lock:
            self.pending = event
            self.events.append(dict(name='cuda_event_issued', boundary='after_delayed_native_tensor_write', complete=event.query(),
                                    t_ns=time.monotonic_ns()))

    def joined(self):
        with self.lock:
            if self.pending is not None:
                self.events.append(dict(name='cuda_event_after_native_fence',
                                        complete=self.pending.query(), t_ns=time.monotonic_ns()))
                self.pending = None
        self.sample()

    def snapshot(self):
        self.sample()
        with self.lock:
            return dict(explicit_aten_copy_bytes=dict(self.copies), events=list(self.events),
                        inventory_peaks=dict(self.inventory_peaks), delayed_native_writes=self.delayed_native_writes,
                        peak_cuda_allocated_bytes=self.peak_allocated,
                        peak_cuda_reserved_bytes=self.peak_reserved,
                        cuda_allocated_bytes=torch.cuda.memory_allocated() if torch.cuda.is_initialized() else 0,
                        cuda_reserved_bytes=torch.cuda.memory_reserved() if torch.cuda.is_initialized() else 0,
                        process_max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                        cuda_initialized=torch.cuda.is_initialized(), pid=os.getpid())


class Copies(TorchDispatchMode):
    def __init__(self, observer):
        super().__init__()
        self.observer = observer

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        if (name == 'aten.add_.Tensor' and args[0].device.type == 'cuda'
                and os.environ.get('DJINN_ACTOR_ASYNC_CONTROL') == '1'):
            # Delay precedes the real mutation on the same CUDA stream. Thus
            # the pending event covers an outstanding tensor use, not only an
            # unrelated delay kernel queued after the write already completed.
            torch.cuda._sleep(1_500_000_000)
            with self.observer.lock:
                self.observer.delayed_native_writes += 1
        result = func(*args, **(kwargs or {}))
        if name in ('aten.clone.default', 'aten._to_copy.default'):
            self.observer.copy(args[0], result)
        elif name == 'aten.copy_.default':
            self.observer.copy(args[1], args[0])
        self.observer.sample()
        return result


def install_actor(core):
    observer = Observer()
    refresh = core._refresh_inventory
    def refreshed():
        refresh()
        observer.inventory(core.inventory())
    core._refresh_inventory = refreshed
    original = core._request

    @contextmanager
    def request(owner):
        with Copies(observer), original(owner) as issued:
            yield issued
        observer.sample()

    core._request = request
    join = core._join_device

    def joined():
        join()
        observer.joined()

    core._join_device = joined
    emit = core.emit

    def emitted(name, **fields):
        if name == 'tentative_write':
            observer.inject()
        emit(name, **fields)

    core.emit = emitted
    return observer


def install_managed(state):
    import djinn.server.remote_tensor_runtime as module
    observer = Observer()
    state.gpu_observer = observer
    original = module.run_completion_safe
    publish = module.install_publication
    def published(runtime, record, publication):
        result = publish(runtime, record, publication)
        inventory = runtime.inventory()
        if inventory.get("complete"):
            observer.inventory(inventory.get("totals", {}))
        return result
    module.install_publication = published

    async def completed(operation, synchronize, **kwargs):
        def observed():
            with Copies(observer):
                return operation()
        def joined():
            synchronize()
            observer.joined()
        try:
            return await original(observed, joined, **kwargs)
        finally:
            runtime = state.runtime_ref()
            if runtime is not None:
                inventory = runtime.inventory()
                if inventory.get("complete"):
                    observer.inventory(inventory.get("totals", {}))

    module.run_completion_safe = completed
    emit = state.event

    def emitted(name, **fields):
        if name == 'tentative_write':
            observer.inject()
        return emit(name, **fields)

    state.event = emitted
