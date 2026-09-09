import pytest
from allocator_observer import AllocatorObserver


class FakeCuda:
    initialized = False
    allocated = reserved = 0
    def is_initialized(self): return self.initialized
    def max_memory_allocated(self): return self.allocated
    def max_memory_reserved(self): return self.reserved
    def reset_peak_memory_stats(self, *args, **kwargs): self.allocated = self.reserved = 0


def test_cumulative_peaks_survive_resets_and_restore_binding():
    cuda = FakeCuda(); original = cuda.reset_peak_memory_stats
    observer = AllocatorObserver(cuda).install()
    assert observer.snapshot()['cumulative_peak_allocated'] == 0
    cuda.initialized = True; cuda.allocated = 41; cuda.reserved = 44
    cuda.reset_peak_memory_stats()
    cuda.allocated = 39; cuda.reserved = 42
    cuda.reset_peak_memory_stats(0)
    cuda.allocated = 40; cuda.reserved = 43
    assert observer.snapshot()['cumulative_peak_allocated'] == 41
    assert observer.snapshot()['cumulative_peak_reserved'] == 44
    assert observer.snapshot()['observed_resets'] == 2
    with pytest.raises(RuntimeError): observer.install()
    observer.close()
    assert cuda.reset_peak_memory_stats == original


def test_real_qualification_gate_includes_reset_aware_startup_peak():
    from headroom_observations import OPERATIONS, observed_gpu_memory
    row = {'resources': {'cuda_peak_allocated': 39, 'cumulative_peak_allocated': 41,
        'coverage': 'installed-before-worker-construction; PyTorch device-0 allocator'},
        'execution': {name: {'cuda_peak_allocated': 39} for name in OPERATIONS}}
    result = observed_gpu_memory([row], nn=False, ceiling_bytes=40)
    assert not result['observed_ceiling_pass']
    assert result['djinn_registration_and_between_request_peak_complete']
    row['resources']['cumulative_peak_allocated'] = 39
    assert observed_gpu_memory([row], nn=False, ceiling_bytes=40)['observed_ceiling_pass']
    del row['resources']['coverage']
    with pytest.raises(ValueError): observed_gpu_memory([row], nn=False, ceiling_bytes=40)
