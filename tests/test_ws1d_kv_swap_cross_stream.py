import pytest
import torch

from djinn.server.host_swap_pool_v2 import HostSwapPool

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


@pytest.mark.gpu
@pytest.mark.concurrency
def test_restore_waits_for_h2d_before_returning_kv():
    """WS-1d: KV-swap restore cross-stream use-after-free / read-before-copy.

    HostSwapPool.restore_and_copy() issues the async H2D copy of the KV cache on
    its dedicated ``restore_stream`` (non_blocking=True) and hands the resulting
    GPU tensor back to the caller. The caller (kv_session_manager) then feeds it
    to model.forward() on the DEFAULT/compute stream. Before the fix the restore
    event was recorded on the wrong stream and never waited on, so the default
    stream read the freshly ``empty_like``-allocated destination BEFORE the copy
    populated it -- a cross-stream race that returns garbage KV.

    Run under compute-sanitizer:
        compute-sanitizer --tool initcheck  pytest -m 'gpu and concurrency' -k restore_waits
        compute-sanitizer --tool synccheck  pytest -m 'gpu and concurrency' -k restore_waits
    Without the wait_event, the default-stream consumer reads the uninitialized
    destination block => initcheck flags an uninitialized global read and the
    value assertion below fails. With the fix the default stream waits on the
    restore-stream copy, so the read is of fully-copied memory and it is clean.
    """
    dev = torch.device("cuda:0")
    pool = HostSwapPool(pool_size_gb=1.0)
    assert pool.restore_stream is not None, "test requires the dedicated restore stream"

    n = 1 << 22  # 4M floats (16 MiB) -- large enough that a stale/uninit read differs
    SENTINEL = 3.0

    # Source KV on GPU with a known pattern, then swap it out to pinned host.
    src_gpu = torch.full((n,), SENTINEL, dtype=torch.float32, device=dev)
    torch.cuda.synchronize(dev)
    assert pool.allocate_and_swap("ws1d_sess", src_gpu, gpu_device=0) > 0

    # Deterministically widen the race window: park a long kernel on the restore
    # stream so the H2D copy that restore_and_copy enqueues lands BEHIND it. If
    # the default stream does not wait on the restore stream, its consumer read
    # runs first, before the copy has written a single byte.
    with torch.cuda.stream(pool.restore_stream):
        torch.cuda._sleep(200_000_000)  # ~100+ ms on an A40

    # Restore: enqueues the H2D copy on restore_stream (behind the sleep above).
    restored = pool.restore_and_copy("ws1d_sess", gpu_device=0)
    assert restored is not None and restored.is_cuda

    # Consume on the DEFAULT stream (mimics model.forward reading the KV cache).
    # Correct behavior: this observes SENTINEL. Racy behavior: reads the
    # uninitialized empty_like destination because the copy has not run yet.
    out = restored + 1.0
    torch.cuda.synchronize(dev)

    assert torch.all(out == SENTINEL + 1.0), (
        "cross-stream UAF/read-before-copy: default stream consumed KV before the "
        "restore-stream H2D copy completed (WS-1d)"
    )

    pool.clear()


@pytest.mark.gpu
@pytest.mark.concurrency
def test_swap_source_not_reused_until_d2h_done():
    """WS-1d (swap-out side): the caller frees the GPU source right after
    allocate_and_swap() returns (kv_session_manager sets sess.kv_cache=None), yet
    the async D2H copy still reads it on ``swap_stream``. The fix record_stream()s
    the source onto swap_stream and orders the caller's stream behind the copy, so
    the caching allocator cannot hand the source block to a later kernel while the
    D2H read is still in flight, and the swapped-out copy is correct.

    Under compute-sanitizer racecheck/synccheck this exercises the free/reuse
    ordering of the source block against the D2H read; the round-trip value check
    catches a torn copy directly.
    """
    dev = torch.device("cuda:0")
    pool = HostSwapPool(pool_size_gb=1.0)
    assert pool.swap_stream is not None

    n = 1 << 22
    SENTINEL = 5.0

    src_gpu = torch.full((n,), SENTINEL, dtype=torch.float32, device=dev)

    # Park a long kernel on the swap stream so the D2H copy enqueued by
    # allocate_and_swap lands behind it: the source is still needed well after
    # the call returns and the caller drops its reference.
    with torch.cuda.stream(pool.swap_stream):
        torch.cuda._sleep(200_000_000)

    assert pool.allocate_and_swap("ws1d_swap", src_gpu, gpu_device=0) > 0

    # Caller drops the GPU source immediately (as kv_session_manager does).
    del src_gpu
    # Aggressively provoke reuse of the just-freed source block on the default
    # stream. Without record_stream/ordering this write can race the D2H read.
    filler = torch.zeros(n, dtype=torch.float32, device=dev)
    filler.fill_(-1.0)
    torch.cuda.synchronize(dev)

    # The pinned host copy must equal the original SENTINEL, not the poison.
    restored = pool.restore_and_copy("ws1d_swap", gpu_device=0)
    torch.cuda.synchronize(dev)
    assert restored is not None
    assert torch.all(restored == SENTINEL), (
        "swap-out D2H raced the source free/reuse: pinned copy is corrupted (WS-1d)"
    )

    pool.clear()
