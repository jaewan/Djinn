"""Evaluation-only allocator ceiling and lifetime high-water recorder.

Not a physical GPU partition: CUDA context/library allocations outside PyTorch
are observed separately. Install in the GPU worker before model/VMU allocation.
"""
from __future__ import annotations

import atexit
import json
import math
import os
from pathlib import Path
import resource
import sys
import threading


class AllocatorBudget:
    def __init__(self, torch_module, budget_gib, output_path, *, device=0):
        value = float(budget_gib)
        if not math.isfinite(value) or value <= 0:
            raise ValueError('allocator budget must be finite and positive')
        self.torch = torch_module
        self.device = device
        self.path = Path(output_path)
        self.limit_bytes = int(value * 1024**3)
        self.total_bytes = int(torch_module.cuda.get_device_properties(device).total_memory)
        if not 0 < self.limit_bytes <= self.total_bytes:
            raise ValueError('allocator budget exceeds device capacity')
        if torch_module.cuda.memory_allocated(device) or torch_module.cuda.memory_reserved(device):
            raise RuntimeError('allocator budget must precede model/VMU allocation')
        self.lock = threading.RLock()
        self.peak_allocated = self.peak_reserved = 0
        self.original_reset = torch_module.cuda.reset_peak_memory_stats
        torch_module.cuda.set_per_process_memory_fraction(self.limit_bytes / self.total_bytes, device)
        # The runtime already resets per-request statistics. Save each outgoing
        # window; do not change those resets or silently discard startup peaks.
        def reset(device=None):
            self.observe()
            return self.original_reset(device)
        self.reset_wrapper = reset
        torch_module.cuda.reset_peak_memory_stats = reset
        self.sample('installed')
        atexit.register(self._at_exit)

    def observe(self):
        with self.lock:
            import torch as _real_torch
            if self.torch is _real_torch:
                from .cuda_memory_snapshot import allocator_counters
                counters = allocator_counters(self.device)
                peak_allocated, peak_reserved = counters.peak_allocated, counters.peak_reserved
            else:  # an injected torch double (tests): use its public API
                cuda = self.torch.cuda
                peak_allocated = int(cuda.max_memory_allocated(self.device))
                peak_reserved = int(cuda.max_memory_reserved(self.device))
            self.peak_allocated = max(self.peak_allocated, peak_allocated)
            self.peak_reserved = max(self.peak_reserved, peak_reserved)

    def sample(self, label='sample'):
        with self.lock:
            self.observe()
            cuda = self.torch.cuda
            value = dict(schema='evaluation-allocator-budget/1', pid=os.getpid(), label=label,
                device=self.device, budget_bytes=self.limit_bytes, total_device_bytes=self.total_bytes,
                allocated_bytes=int(cuda.memory_allocated(self.device)),
                reserved_bytes=int(cuda.memory_reserved(self.device)),
                lifetime_peak_allocated_bytes=self.peak_allocated,
                lifetime_peak_reserved_bytes=self.peak_reserved,
                process_peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,
                scope='PyTorch allocator ceiling; not a whole-device or host-memory partition')
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(self.path.suffix + '.tmp')
            temporary.write_text(json.dumps(value, indent=2))
            temporary.replace(self.path)
            return value

    def _at_exit(self):
        try:
            self.sample('process_exit')
        except Exception:
            pass  # Last successful sample remains; reducer flags missing evidence.

    def install_resource_report(self, server_class):
        original = server_class._handle_resource_report
        budget = self
        async def report(server, request):
            result = await original(server, request)
            result['evaluation_allocator_budget'] = budget.sample('resource_report')
            module = sys.modules.get('djinn.server.host_swap_pool_v2')
            pool = getattr(module, '_global_swap_pool', None)
            if pool is not None:
                with pool._lock:
                    result['evaluation_kv_host'] = dict(capacity_bytes=pool.pool_size_bytes,
                        used_bytes=sum(mapping.size_bytes for mapping in pool.swapped_sessions.values()))
            return result
        server_class._handle_resource_report = report


def install_from_environment(*, worker_child):
    """The supervisor must never initialize CUDA for this evaluation hook."""
    value = os.environ.get('DJINN_EVAL_ALLOCATOR_BUDGET_GIB')
    path = os.environ.get('DJINN_EVAL_ALLOCATOR_BUDGET_PATH')
    if not worker_child or (value is None and path is None):
        return None
    if value is None or not path:
        raise ValueError('evaluation allocator budget and output path must both be configured')
    import torch
    return AllocatorBudget(torch, value, path)
