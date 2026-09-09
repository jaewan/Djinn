import pytest
import torch

from djinn.backend.runtime.unified_vmu import get_vmu

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


@pytest.mark.gpu
@pytest.mark.concurrency
def test_lease_expiry_drains_before_arena_reuse():
    """WS-1c/M9: freeing a session must drain its in-flight kernels BEFORE the
    Data-segment arena is reclaimed, otherwise a new session reusing the same
    offset races the dead session's writes on the shared slab.

    Run under compute-sanitizer:
        compute-sanitizer --tool racecheck  pytest -m 'gpu and concurrency' -k lease_expiry
        compute-sanitizer --tool synccheck  pytest -m 'gpu and concurrency' -k lease_expiry
    Without the free_session() synchronize this reports a write-after-free /
    cross-stream hazard on the reused slab region; with the fix it is clean.
    """
    vmu = get_vmu()
    dev = vmu.device

    n = 1 << 16              # 65536 floats
    size_bytes = n * 4

    # --- Session A: reserve arena, get a slab view, launch in-flight kernels ---
    sid_a = "ws1c_sessA"
    vmu.reserve_session_arena(sid_a, size_bytes)
    off_a = vmu.allocate_session_data(sid_a, size_bytes)
    view_a = vmu.get_session_data_view(sid_a, off_a, size_bytes, torch.float32)

    # Keep the GPU busy WRITING into A's arena on a side stream. We deliberately
    # do NOT synchronize this stream ourselves -- the ONLY thing that may drain
    # it before reuse is free_session_data().
    busy = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(busy):
        for _ in range(200):
            view_a.mul_(1.0001).add_(1.0)

    # --- Lease expiry / kill: reclaim A's arena. The fix drains 'busy' here. ---
    assert vmu.free_session_data(sid_a) is True

    # --- Session B: reuse the just-reclaimed offset and write a known pattern ---
    sid_b = "ws1c_sessB"
    vmu.reserve_session_arena(sid_b, size_bytes)
    off_b = vmu.allocate_session_data(sid_b, size_bytes)
    # A was the top of the bump allocator, so its bytes must be reused verbatim.
    assert off_b == off_a, (
        f"expected arena reuse (off_a={off_a}, off_b={off_b}); "
        "test would not exercise the race otherwise"
    )
    view_b = vmu.get_session_data_view(sid_b, off_b, size_bytes, torch.float32)

    # Write on the default stream. If A's kernels were NOT drained, these writes
    # race A's still-running mul_/add_ on the same global memory.
    view_b.fill_(7.0)
    torch.cuda.synchronize(dev)

    # Correctness: B's memory holds exactly what B wrote -- no interleaving from A.
    assert torch.all(view_b == 7.0), "cross-session corruption: A's kernels bled into B"

    # cleanup
    vmu.free_session_data(sid_b)