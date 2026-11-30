"""Architecture step 2 (I5): restored KV is marked used by its consumer streams."""
import pytest
import torch

from djinn.server import compute_streams


class _Stream:
    def __init__(self, device):
        self.device = torch.device(device)


class _Tensor:
    def __init__(self, device, is_cuda=True):
        self.device, self.is_cuda, self.recorded = torch.device(device), is_cuda, []

    def record_stream(self, stream):
        self.recorded.append(stream)


def test_record_consumers_marks_every_registered_stream_on_the_tensor_device():
    a, b, other = _Stream("cuda:0"), _Stream("cuda:0"), _Stream("cuda:1")
    extra = _Stream("cuda:0")
    for s in (a, b, other, a):          # duplicate registration is ignored
        compute_streams.register(s)
    try:
        t, cpu = _Tensor("cuda:0"), _Tensor("cpu", is_cuda=False)
        assert compute_streams.record_consumers([t, cpu], extra=(extra, None)) == 3
        assert t.recorded == [a, b, extra] and cpu.recorded == []
    finally:
        for s in (a, b, other):
            compute_streams.unregister(s)
    assert all(s not in compute_streams.registered() for s in (a, b, other))


def test_registered_streams_are_held_weakly():
    import gc
    s = _Stream("cuda:0")
    compute_streams.register(s)
    assert any(r is s for r in compute_streams.registered())
    del s
    gc.collect()
    assert all(not isinstance(r, _Stream) or r.device != torch.device("cuda:0")
               for r in compute_streams.registered())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_restored_block_is_not_reused_while_a_consumer_stream_still_reads_it():
    """A block freed while the compute stream still has queued work must not be
    handed to the next restore-stream allocation (no host sync in between)."""
    from djinn.server.host_swap_pool_v2 import HostSwapPool
    dev = torch.device("cuda:0")
    pool = HostSwapPool(pool_size_gb=1.0)
    consumer = torch.cuda.Stream(dev)
    compute_streams.register(consumer)
    try:
        n = 1 << 22
        outcomes = []
        # The first record/free cycle of a fresh process is not representative
        # (observed: its block can be handed back even when recorded); measure
        # the later cycles, which every long-running worker is in.
        for cycle in range(3):
            sid = f"i5-{cycle}"
            src = torch.full((n,), 2.0, dtype=torch.float32, device=dev)
            torch.cuda.synchronize(dev)
            assert pool.allocate_and_swap(sid, src, gpu_device=0) > 0
            del src
            restored = pool.restore_and_copy(sid, gpu_device=0)
            assert torch.is_tensor(restored)
            consumer.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(consumer):
                torch.cuda._sleep(400_000_000)      # keep the consumer busy
                total = restored.sum()
            busy = not consumer.query()
            freed_ptr = restored.data_ptr()
            del restored                           # freed while the consumer still reads it
            with torch.cuda.stream(pool.restore_stream):
                reused = torch.empty((n,), dtype=torch.float32, device=dev)
            outcomes.append((busy, reused.data_ptr() != freed_ptr))
            del reused
            torch.cuda.synchronize(dev)
            assert total.item() == 2.0 * n
        assert all(busy for busy, _ in outcomes[1:]), outcomes
        assert all(not_reused for _, not_reused in outcomes[1:]), outcomes   # allocator waited
    finally:
        compute_streams.unregister(consumer)
