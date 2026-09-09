import pytest
import torch

from djinn.backend.runtime.ring_buffer import WeightRingBuffer, ModelState

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


@pytest.mark.gpu
@pytest.mark.concurrency
def test_offset_reuse_drains_reader_stream():
    """WS-1h hazard #3: restoring a model into a reused ring-buffer offset must
    drain in-flight reader kernels BEFORE it overwrites those bytes, otherwise the
    restore's write races a compute kernel still reading the evicted model's
    weights at the same offset.

    Run under compute-sanitizer:
        compute-sanitizer --tool racecheck  pytest -m 'gpu and concurrency' -k offset_reuse
        compute-sanitizer --tool synccheck  pytest -m 'gpu and concurrency' -k offset_reuse
    Without the drain in restore_model()/_allocate_contiguous_space this reports a
    write-after-read / cross-stream hazard on the reused region; with the fix it is
    clean and the reader observes a consistent snapshot.
    """
    device = torch.device("cuda:0")

    # Two equal single-layer models; the buffer holds exactly both plus slack.
    rows, cols = 4096, 4096
    dtype = torch.float16
    layer_bytes = rows * cols * 2
    capacity = 2 * layer_bytes + (1 << 20)  # +1MB slack for alignment

    rb = WeightRingBuffer(capacity_bytes=capacity, device=device)

    def make_sd(v):
        return {
            "model.layers.0.w": torch.full((rows, cols), v, dtype=dtype, device="cpu")
        }

    rb.register_model("A", make_sd(1.0))
    rb.register_model("B", make_sd(2.0))

    # A is placed at the low offset; snapshot B's GPU weights for later restore via
    # the real API (must be called while B is still RESIDENT).
    b_weights = rb.get_model_weights_from_buffer("B")

    # Live view into A's region (offset 0).
    a_view = rb.get_layer_view("A", "model.layers.0.w")

    # Launch a long-running READ of A on a separate compute stream and keep it in
    # flight -- do NOT synchronize it. This is the reader a naive restore races.
    compute = torch.cuda.Stream(device=device)
    acc = torch.zeros((), dtype=torch.float32, device=device)
    with torch.cuda.stream(compute):
        for _ in range(300):
            acc = acc + a_view.float().sum()

    # Free A's region, then restore B into it: _allocate_contiguous_space hands back
    # A's now-free low offset, and restore_model overwrites it. Without a drain this
    # write races the reader above on the same bytes.
    rb.evict_model("A")
    rb.evict_model("B")
    restored = rb.restore_model("B", b_weights)
    assert restored > 0
    assert rb.get_model_state("B") == ModelState.RESIDENT
    # Confirm the reuse actually happened at A's old offset (else no race exercised).
    assert rb.registrations["B"].buffer_start_offset == 0

    torch.cuda.synchronize(device)

    # Correctness: B restored intact, and the reader saw a torn-free snapshot.
    b_view = rb.get_layer_view("B", "model.layers.0.w")
    assert torch.allclose(b_view.float(), torch.full((rows, cols), 2.0, device=device))
    assert torch.isfinite(acc).item()


@pytest.mark.gpu
@pytest.mark.concurrency
def test_defrag_relocates_wrapped_model_without_corruption():
    """WS-1h hazard #2: defragmentation must snapshot a wrapped model whole before
    writing it back. The old two-part copy wrote part 1 over the very bytes part 2
    still had to read (and used overlapping copy_ = undefined memmove), silently
    corrupting the relocated weights. The staging-buffer fix moves the data intact.
    """
    device = torch.device("cuda:0")
    rb = WeightRingBuffer(capacity_bytes=(8 << 20), device=device)

    data = torch.arange(9, dtype=torch.float32, device="cpu").reshape(3, 3) + 300.0
    rb.register_model("W", {"model.layers.0.w": data})
    reg = rb.registrations["W"]
    sz = reg.buffer_end_offset - reg.buffer_start_offset

    # Manually wrap W across the buffer end: last 8 bytes at the tail, rest at front.
    raw = data.contiguous().view(torch.uint8).flatten().to(device)
    old_start = rb.capacity_bytes - 8
    old_end = sz - 8
    rb.buffer[old_start:rb.capacity_bytes].copy_(raw[:8])
    rb.buffer[0:old_end].copy_(raw[8:])
    reg.buffer_start_offset = old_start
    reg.buffer_end_offset = old_end  # end < start => wrapped
    reg.layer_allocations["model.layers.0.w"].offset = old_start

    rb._defragment()
    torch.cuda.synchronize(device)

    got = rb.get_layer_view("W", "model.layers.0.w")
    assert torch.allclose(got, data.to(device)), (got, data)
    assert reg.buffer_start_offset == 0
