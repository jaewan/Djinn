"""WS-1g/H3: event-based reader/writer handoff on a reused ring-buffer region.

read_pin no longer drains the compute stream when it releases the pin. Instead
it records a CUDA event on the compute stream when the last reader exits, and the
writer path (ModelSwitchCoordinator._select_and_evict_victim) makes the swap
pool's restore stream wait on that event before restoring another model into the
evicted model's freed region. This preserves reader/compute overlap while making
reuse-before-read impossible.

Run under compute-sanitizer (Class-B gate):
    compute-sanitizer --tool racecheck pytest -m 'gpu and concurrency' -k evict_reuse
    compute-sanitizer --tool synccheck pytest -m 'gpu and concurrency' -k evict_reuse

Without restore_stream.wait_event(reader_event) in _select_and_evict_victim this
reports a write-after-read / cross-stream hazard on the reused region (the restore
copy on restore_stream overwrites bytes the reader's compute kernels are still
reading). With the fix it is clean and B is restored intact.
"""
import pytest
import torch

from djinn.backend.runtime.ring_buffer import WeightRingBuffer, ModelState
from djinn.server.model_weight_swap_pool import ModelWeightSwapPool
from djinn.server.model_switch_coordinator import ModelSwitchCoordinator
from djinn.policies.model_lru import ModelLRUPolicy

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)

LAYER = "model.layers.0.w"


@pytest.mark.gpu
@pytest.mark.concurrency
async def test_evict_reuse_waits_on_reader_event():
    device = torch.device("cuda:0")

    rows, cols = 4096, 4096
    dtype = torch.float16
    layer_bytes = rows * cols * 2  # ~32MiB
    # Buffer holds exactly ONE model (+1MiB slack) so restoring B is forced to
    # evict A and REUSE A's freed region at offset 0 -- the reuse-during-read
    # window this test exercises.
    capacity = layer_bytes + (1 << 20)

    rb = WeightRingBuffer(capacity_bytes=capacity, device=device)
    swap_pool = ModelWeightSwapPool(pool_size_gb=1.0)
    coord = ModelSwitchCoordinator(
        ring_buffer=rb,
        swap_pool=swap_pool,
        eviction_policy=ModelLRUPolicy(),
        max_concurrent_switches=1,
    )

    def make_sd(v):
        return {LAYER: torch.full((rows, cols), v, dtype=dtype, device="cpu")}

    # Stage B in the swap pool (creating its pinned host copy) and free the
    # buffer, then register A at offset 0. Now only A is resident; B is swapped
    # and must be restored later.
    rb.register_model("B", make_sd(2.0))
    assert swap_pool.evict_model_direct("B", rb, 0) > 0
    rb.evict_model("B")
    rb.register_model("A", make_sd(1.0))
    assert rb.registrations["A"].buffer_start_offset == 0
    assert rb.get_model_state("A") == ModelState.RESIDENT
    assert swap_pool.has_model("B")

    acc = torch.zeros((), dtype=torch.float32, device=device)

    # Reader: pin A and launch a long chain of reads of A's region on the compute
    # (default) stream, WITHOUT synchronizing. On pin release read_pin records the
    # completion event on this stream; the kernels stay in flight afterwards.
    async with coord.read_pin("A"):
        a_view = rb.get_layer_view("A", LAYER)
        for _ in range(400):
            acc = acc + a_view.float().sum()

    # Writer: restoring B cannot fit, so ensure_model_resident evicts A and reuses
    # A's region at offset 0 while A's reader kernels above are still executing.
    # The fix makes restore_stream wait on the recorded reader event first.
    ok = await coord.ensure_model_resident("B")
    assert ok
    assert rb.get_model_state("B") == ModelState.RESIDENT
    # Confirm the reuse actually happened at A's old offset (else no race window
    # was exercised and the test would be vacuous).
    assert rb.registrations["B"].buffer_start_offset == 0
    assert rb.get_model_state("A") == ModelState.SWAPPED

    torch.cuda.synchronize(device)

    # Functional sanity: B landed intact at the reused offset and the reader
    # produced finite output. (The authoritative signal for this test is the
    # compute-sanitizer verdict above; concurrent reads cannot corrupt B's bytes,
    # so these asserts alone do not prove ordering.)
    b_view = rb.get_layer_view("B", LAYER)
    assert torch.allclose(
        b_view.float(), torch.full((rows, cols), 2.0, device=device)
    )
    assert torch.isfinite(acc).item()
