"""Ring registration contract: refuse what cannot stream, and stay dtype-aligned.

S2 obligations from DJINN_RESUBMISSION_MASTER_PLAN.md. Two defects motivated
these, both found by sweeping ring capacity rather than testing the one
configuration the capacity harness happens to use.

1. **Zero-slot registration reported success.** A ring too small to hold even one
   streaming slot still marked every block streamed, installed hooks, and
   returned normally. Each prefetch then failed ("No streaming slots available
   ... This should not happen"), the modules kept their original resident
   tensors, and the forward produced bit-exact output -- so the server reported
   streaming, would have measured resident-speed decode, and nothing said
   otherwise. That is the failure `attach_ring_streaming` was written to stop
   ("streamed nothing, and held the whole model resident"), reachable again by a
   different route.

2. **Offsets were only accidentally dtype-aligned.** Slots are viewed uint8 ->
   fp16 at bind time, and torch refuses a view whose storage_offset is not
   divisible by the element size. Neither the VMU tail reservation nor the slot
   offsets were aligned, so a capacity like int(0.3 * 1024**3) == 322122547
   (odd) failed registration outright. Whole- and half-GB capacities are even,
   which is why this stayed latent.
"""
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)

GiB = 1024 ** 3


@pytest.fixture(autouse=True)
def fresh_shared_ring(monkeypatch):
    """attach_ring_streaming keeps one ring per device; each case needs its own."""
    import djinn.server.ring_buffer_model_cache as rbmc
    monkeypatch.setattr(rbmc, "_SHARED_RING", {}, raising=False)


def _tiny_model():
    return torch.nn.Sequential(
        torch.nn.Linear(512, 2048), torch.nn.ReLU(), torch.nn.Linear(2048, 512)
    ).half().cuda().eval()


def test_zero_slot_registration_is_refused():
    """A ring that cannot hold one slot must raise, not report streaming."""
    from djinn.backend.runtime.ring_buffer import WeightRingBuffer

    model = _tiny_model()
    ring = WeightRingBuffer(capacity_bytes=64 * 1024, device="cuda:0")
    with pytest.raises(RuntimeError, match="cannot hold a single"):
        ring.register_model(model_id="m", state_dict=dict(model.state_dict()))


def test_tail_reservation_start_is_aligned_for_odd_sizes():
    from djinn.backend.runtime.unified_vmu import _TAIL_ALIGNMENT, TextSegment

    seg = TextSegment(capacity=64 * 1024 * 1024, device=torch.device("cuda:0"))
    view = seg.reserve_tail(1024 * 1024 + 1, name="odd")      # odd size
    assert view.storage_offset() % _TAIL_ALIGNMENT == 0, (
        f"tail reservation start {view.storage_offset()} is not "
        f"{_TAIL_ALIGNMENT}-byte aligned")
    assert view.numel() == 1024 * 1024 + 1, "caller must get the bytes it asked for"


@pytest.mark.parametrize("capacity_gb", [0.2, 0.3])
def test_streaming_capacities_bind_and_stay_bit_exact(capacity_gb, monkeypatch):
    """Capacities that genuinely stream must bind and match a resident oracle.

    0.2 GB and 0.3 GB both failed before the alignment repair: one could not view
    its slots, the other could not view the VMU tail.

    This is also the only guard on slot-offset alignment. A narrower unit test
    was tried and removed for being vacuous: with a freshly allocated ring the
    base storage offset is 0, and every fp16 parameter occupies an even number
    of bytes, so slot offsets come out aligned no matter what the code does.
    The misalignment needs the real path -- a base that is a view into the VMU
    tail, plus an odd `slot_capacity` accumulating across several slots. Removing
    `_align_up` from slot allocation fails this test with the historical error,
    "storage_offset() must be divisible by 2 to view Byte as Half".
    """
    from transformers import AutoModelForCausalLM
    from djinn.server.ring_buffer_model_cache import attach_ring_streaming

    ids = torch.tensor([[464, 3139, 286, 4881]], device="cuda:0")
    ref = AutoModelForCausalLM.from_pretrained("gpt2", torch_dtype=torch.float16).cuda().eval()
    with torch.no_grad():
        expect = ref(input_ids=ids).logits.clone()
    del ref
    torch.cuda.empty_cache()

    model = AutoModelForCausalLM.from_pretrained("gpt2", torch_dtype=torch.float16).cuda().eval()
    hooks = attach_ring_streaming(
        model=model, fingerprint="g", device="cuda:0",
        capacity_bytes=int(capacity_gb * GiB),
    )
    reg = hooks.ring_buffer.registrations["g"]
    assert reg.streaming_slots, "this capacity is supposed to stream"
    assert sum(1 for b in reg.blocks if not b.is_resident) > 0

    with torch.no_grad():
        out = model(input_ids=ids).logits
    assert torch.equal(out, expect), (
        f"streamed output differs from the resident oracle by "
        f"{(out - expect).abs().max().item()}")
