import pytest
import torch

from djinn.backend.runtime.ring_buffer import WeightRingBuffer
from djinn.backend.runtime.weight_streamer import WeightStreamer

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


def _build_oversubscribed_streamer(dev):
    """Register a model that exceeds the ring buffer so it enters block-
    granularity fractional residency: several STREAMED transformer blocks and a
    small pool of reusable streaming slots (num_slots kept internally).

    Returns (ring_buffer, streamer, model_id, registration).
    """
    n_layers = 8
    dim = 256  # (256,256) fp32 = 256 KiB per layer
    state_dict = {
        f"model.layers.{i}.weight": torch.zeros(dim, dim, dtype=torch.float32)
        for i in range(n_layers)
    }
    total = sum(t.numel() * t.element_size() for t in state_dict.values())

    # Half the model fits -> guaranteed oversubscription -> streamed blocks+slots.
    rb = WeightRingBuffer(capacity_bytes=int(total * 0.5), device=dev)
    model_id = "ws1e"
    reg = rb.register_model(model_id, state_dict)

    if not reg.streaming_slots or not any(not b.is_resident for b in reg.blocks):
        pytest.skip("registration did not produce streamed blocks / slots")

    streamer = WeightStreamer(ring_buffer=rb, device=dev)
    return rb, streamer, model_id, reg


def _same_slot_pair(reg):
    """Pick two STREAMED blocks that map to the SAME slot (b1 = b0 + num_slots),
    i.e. b1 reuses b0's slot (block_idx % num_slots)."""
    num_slots = len(reg.streaming_slots)
    streamed = [b.block_idx for b in reg.blocks if not b.is_resident]
    streamed_set = set(streamed)
    b0 = streamed[0]
    b1 = b0 + num_slots
    if b1 not in streamed_set:
        pytest.skip("not enough streamed blocks to force slot reuse")
    slot_id = b0 % num_slots
    assert b1 % num_slots == slot_id
    return b0, b1, slot_id, num_slots


@pytest.mark.gpu
@pytest.mark.concurrency
def test_prefetch_waits_for_compute_before_overwriting_slot():
    """WS-1e (WAR): the prefetch H2D copy that reuses a streaming slot must not
    overwrite it until the compute stream has finished READING the block that
    currently occupies it.

    Before the fix StreamingSlot.done_event is never recorded (no post-forward
    hook) and prefetch_block only does a CPU synchronize on that never-recorded
    event -- a no-op -- so the prefetch of block b0+num_slots stomps the slot
    while block b0's compute kernel is still reading it: a cross-stream
    write-after-read.

    Run under compute-sanitizer:
        compute-sanitizer --tool racecheck  pytest -m 'gpu and concurrency' -k prefetch_waits
        compute-sanitizer --tool synccheck  pytest -m 'gpu and concurrency' -k prefetch_waits

    The compute-stream read is parked behind a long torch.cuda._sleep so an
    UNSYNCHRONIZED prefetch write lands first and the captured read observes the
    overwriting block's bytes; the value assertion catches this deterministically
    and the missing done_event dependency is what racecheck/synccheck exercise.
    With the fix the prefetch stream waits on the compute-recorded done_event, so
    the read completes on the original bytes before the overwrite.
    """
    dev = torch.device("cuda:0")
    rb, streamer, model_id, reg = _build_oversubscribed_streamer(dev)
    b0, b1, slot_id, _ = _same_slot_pair(reg)

    blk0 = reg.blocks[b0]
    blk1 = reg.blocks[b1]
    slot = reg.streaming_slots[slot_id]

    # Known, distinct byte patterns for the two blocks that share the slot.
    blk0.host_buffer.fill_(0xAA)
    blk1.host_buffer.fill_(0xBB)
    nbytes = blk0.total_bytes
    slot_view = rb.buffer[slot.offset:slot.offset + nbytes]

    # --- Prefetch block b0 into the slot (records slot.ready_event) ---
    streamer.prefetch_block(model_id, b0)

    compute = torch.cuda.current_stream()
    # Compute waits for the prefetch to finish (the RAW guard the pre-hook does).
    compute.wait_event(slot.ready_event)

    # Simulate compute READING b0's weights, but delay it so an unsynchronized
    # overwrite would win the race. 'captured' is the value compute observes.
    torch.cuda._sleep(300_000_000)          # ~150+ ms on an A40
    captured = slot_view.clone()            # READ b0 (executes after the sleep)

    # Post-forward hook records done_event on the compute stream. Guarded so the
    # test also runs against pre-fix source (method absent) and reproduces the
    # hazard there rather than erroring out.
    if hasattr(streamer, "record_block_done"):
        streamer.record_block_done(model_id, b0)

    # Prefetch b1 into the SAME slot -> WRITE-after-READ on the slot.
    streamer.prefetch_block(model_id, b1)
    torch.cuda.synchronize()

    assert torch.all(captured == 0xAA), (
        "WS-1e WAR: prefetch of block %d overwrote slot %d while block %d's "
        "compute was still reading it (missing done_event wait)" % (b1, slot_id, b0)
    )


@pytest.mark.gpu
@pytest.mark.concurrency
def test_block_to_slot_cleared_so_second_pass_restreams():
    """WS-1e (stale weights across two decode passes): block_to_slot is per-pass
    bookkeeping that must not survive into the next token.

    Before the fix registration.block_to_slot is never cleared: once block b0 is
    streamed into slot S, its entry persists even after block b0+num_slots
    overwrites slot S in the same pass. On decode token #2 prefetch_block sees
    b0 as 'already in a slot' and early-returns, so the pre-hook binds b0's
    params to slot S -- which now holds a DIFFERENT block's weights -> stale
    weights / wrong token.

    This is deterministic (bookkeeping + slot-byte assertions); it is also safe
    under compute-sanitizer synccheck/racecheck (no spurious errors).
    """
    dev = torch.device("cuda:0")
    rb, streamer, model_id, reg = _build_oversubscribed_streamer(dev)
    b0, b1, slot_id, _ = _same_slot_pair(reg)

    blk0 = reg.blocks[b0]
    blk1 = reg.blocks[b1]
    slot = reg.streaming_slots[slot_id]
    blk0.host_buffer.fill_(0xA5)
    blk1.host_buffer.fill_(0x5A)
    nbytes = blk0.total_bytes
    slot_view = rb.buffer[slot.offset:slot.offset + nbytes]

    # ---- Decode pass 1 ----
    streamer.prefetch_block(model_id, b0)     # slot <- b0
    torch.cuda.synchronize()
    assert reg.block_to_slot.get(b0) == slot_id

    # A later block sharing the slot streams in during the SAME pass.
    streamer.prefetch_block(model_id, b1)     # slot <- b1 (reuses slot_id)
    torch.cuda.synchronize()

    assert reg.block_to_slot.get(b1) == slot_id
    assert b0 not in reg.block_to_slot, (
        "WS-1e stale mapping: block %d still maps to slot %d after block %d "
        "overwrote it (block_to_slot never cleared on reuse)" % (b0, slot_id, b1)
    )

    # ---- Decode pass 2 (next token) ----
    # begin_pass() is auto-invoked by the pre-hook at a real pass boundary; call
    # it directly here. Guarded so the test also runs against pre-fix source.
    if hasattr(streamer, "begin_pass"):
        streamer.begin_pass(model_id)

    # Pass 2 must RE-STREAM b0, because its pass-1 slot was overwritten by b1.
    streamer.prefetch_block(model_id, b0)
    torch.cuda.synchronize()

    assert reg.block_to_slot.get(b0) == slot_id
    assert torch.all(slot_view == 0xA5), (
        "WS-1e stale weights on decode pass 2: slot %d holds block %d's bytes, "
        "not the re-streamed block %d" % (slot_id, b1, b0)
    )