"""Measurement-only single-device cumulative peaks across request-level resets.

Install before server/model construction. No sampling approximation: observe the
allocator's counters before each reset, plus at the final endpoint. Does not
claim driver memory or allocations outside the PyTorch allocator.
"""
class AllocatorObserver:
    def __init__(self, cuda):
        self.cuda = cuda
        self.original = None
        self.allocated = self.reserved = self.resets = 0

    def snapshot(self):
        if self.cuda.is_initialized():
            self.allocated = max(self.allocated, self.cuda.max_memory_allocated())
            self.reserved = max(self.reserved, self.cuda.max_memory_reserved())
        return {'cumulative_peak_allocated': self.allocated, 'cumulative_peak_reserved': self.reserved,
                'observed_resets': self.resets, 'coverage': 'installed-before-worker-construction; PyTorch device-0 allocator'}

    def install(self):
        if self.original is not None:
            raise RuntimeError('already installed')
        self.original = self.cuda.reset_peak_memory_stats
        def reset(*args, **kwargs):
            self.snapshot()
            self.resets += 1
            return self.original(*args, **kwargs)
        self.cuda.reset_peak_memory_stats = reset
        return self

    def close(self):
        if self.original is not None:
            self.snapshot()
            self.cuda.reset_peak_memory_stats = self.original
            self.original = None
