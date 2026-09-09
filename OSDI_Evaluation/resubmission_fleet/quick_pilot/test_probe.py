"""CPU admission counterexamples for R9-T; no probe/model/GPU execution.

The full-prefix high-water and reported free bytes come from the preserved
R9-S b0_c8192_n80_djinn_resident cell. The one-GiB smaller workspace is a
deliberate hypothetical control, not a claimed R9-T measurement. These tests
exercise the actual controller; they do not supply a replacement predictor.
"""
from contextlib import nullcontext

import pytest

import djinn.server.gpu_reservation as reservation


GIB = 1024**3
SAFETY_BYTES = 5 * GIB // 2
OBSERVED_FULL_PREFIX_WORKSPACE = 8_002_798_080
OBSERVED_REFUSAL_FREE_BYTES = 10_439_491_584
HYPOTHETICAL_SMALL_WORKSPACE = GIB
FULL_PREFIX_LOGITS_BYTES = 8192 * 152064 * (2 + 4)


@pytest.fixture
def cuda_counters(monkeypatch):
    """Replace every CUDA call the controller can make, including reclaim."""
    state = {
        "free": OBSERVED_REFUSAL_FREE_BYTES,
        "total": 48 * GIB,
        "allocated": 16 * GIB,
        "reserved": 32 * GIB,
        "peak_allocated": 16 * GIB,
        "peak_reserved": 32 * GIB,
        "reclaims": 0,
        "free_after_reclaim": None,
    }

    def reclaim():
        state["reclaims"] += 1
        if state["free_after_reclaim"] is not None:
            state["free"] = state["free_after_reclaim"]

    monkeypatch.delenv("DJINN_DEFAULT_FORWARD_WORKSPACE_BYTES", raising=False)
    monkeypatch.setattr(reservation.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(reservation.torch.cuda, "device", lambda _device: nullcontext())
    monkeypatch.setattr(
        reservation.torch.cuda, "mem_get_info",
        lambda _device: (state["free"], state["total"]),
    )
    monkeypatch.setattr(reservation.torch.cuda, "empty_cache", reclaim)
    monkeypatch.setattr(
        reservation.torch.cuda, "memory_allocated",
        lambda _device: state["allocated"],
    )
    monkeypatch.setattr(
        reservation.torch.cuda, "memory_reserved",
        lambda _device: state["reserved"],
    )
    monkeypatch.setattr(
        reservation.torch.cuda, "max_memory_allocated",
        lambda _device: state["peak_allocated"],
    )
    monkeypatch.setattr(
        reservation.torch.cuda, "max_memory_reserved",
        lambda _device: state["peak_reserved"],
    )
    return state


def test_cached_nine_token_suffix_inherits_full_prefix_phase_highwater(cuda_counters):
    controller = reservation.GpuReservationController(safety_margin_bytes=SAFETY_BYTES)
    initial_decode_workspace = controller.workspace_bytes("llm_decode")
    controller.observe_workspace("llm_prefill", OBSERVED_FULL_PREFIX_WORKSPACE)
    # Both visits carry llm_prefill in the actual fleet client. The controller
    # receives no query-length/cache-length distinction for the nine-token suffix.
    controller.observe_workspace("llm_prefill", HYPOTHETICAL_SMALL_WORKSPACE)

    assert controller.workspace_bytes("prefill") == OBSERVED_FULL_PREFIX_WORKSPACE
    assert controller.workspace_bytes("llm_decode") == initial_decode_workspace
    launched = False
    with pytest.raises(reservation.GpuReservationRejected) as caught:
        with controller.reservation(phase="llm_prefill"):
            launched = True

    assert not launched
    assert caught.value.required_bytes == OBSERVED_FULL_PREFIX_WORKSPACE
    assert caught.value.free_bytes == OBSERVED_REFUSAL_FREE_BYTES
    assert caught.value.safety_margin_bytes == SAFETY_BYTES
    assert cuda_counters["reclaims"] == 1
    assert controller.stats()["admitted"] == 0
    assert controller.stats()["rejected"] == 1


def test_low_physical_headroom_refuses_despite_large_allocator_cache(cuda_counters):
    controller = reservation.GpuReservationController(safety_margin_bytes=SAFETY_BYTES)
    controller.observe_workspace("prefill", HYPOTHETICAL_SMALL_WORKSPACE)
    cuda_counters["free"] = 3 * GIB
    # A large reserved-minus-allocated value is not a physical free-byte grant.
    cuda_counters["reserved"] = cuda_counters["peak_reserved"] = 40 * GIB
    cuda_counters["allocated"] = cuda_counters["peak_allocated"] = 16 * GIB
    assert cuda_counters["reserved"] - cuda_counters["allocated"] > HYPOTHETICAL_SMALL_WORKSPACE + SAFETY_BYTES
    with pytest.raises(reservation.GpuReservationRejected) as caught:
        with controller.reservation(phase="prefill"):
            pytest.fail("insufficient physical headroom must refuse before launch")

    assert caught.value.required_bytes == HYPOTHETICAL_SMALL_WORKSPACE
    assert caught.value.free_bytes == 3 * GIB
    assert caught.value.safety_margin_bytes == SAFETY_BYTES
    assert cuda_counters["reclaims"] == 1
    assert controller.stats()["active"] == 0


def test_reclaim_admits_only_after_physical_free_bytes_increase(cuda_counters):
    controller = reservation.GpuReservationController(safety_margin_bytes=SAFETY_BYTES)
    controller.observe_workspace("prefill", OBSERVED_FULL_PREFIX_WORKSPACE)
    sufficient = OBSERVED_FULL_PREFIX_WORKSPACE + SAFETY_BYTES
    cuda_counters["free_after_reclaim"] = sufficient

    with controller.reservation(phase="llm_prefill") as sample:
        assert sample.free_bytes == sufficient
        assert sample.required_bytes == OBSERVED_FULL_PREFIX_WORKSPACE
        assert sample.safety_margin_bytes == SAFETY_BYTES

    assert cuda_counters["reclaims"] == 1
    assert controller.stats()["admitted"] == 1
    assert controller.stats()["rejected"] == 0
    assert controller.stats()["active"] == 0


def test_small_phase_history_can_admit_unseen_full_logits_requirement_limitation(cuda_counters):
    """Pin an existing limitation, not a claim that the admitted forward fits."""
    controller = reservation.GpuReservationController(safety_margin_bytes=SAFETY_BYTES)
    controller.observe_workspace("llm_prefill", HYPOTHETICAL_SMALL_WORKSPACE)
    cuda_counters["free"] = 6 * GIB

    # G=1 returns the entire first forward's logits. Pinned Qwen constructs its
    # FP16 head output then its FP32 copy. Their known size alone exceeds this
    # free memory, but the phase-only historical ledger has never seen it.
    assert FULL_PREFIX_LOGITS_BYTES > cuda_counters["free"]
    with controller.reservation(phase="llm_prefill") as sample:
        assert sample.required_bytes == HYPOTHETICAL_SMALL_WORKSPACE
        assert sample.required_bytes + sample.safety_margin_bytes <= sample.free_bytes
        assert FULL_PREFIX_LOGITS_BYTES + sample.safety_margin_bytes > sample.free_bytes
        # Deliberately do not launch or allocate: this admission is not safe
        # evidence for the unseen full-prefix operation.

    assert controller.stats()["admitted"] == 1
    # Supplying the actual known allocation size correctly refuses the same
    # available memory. A smaller measured high-water is not an upper bound.
    with pytest.raises(reservation.GpuReservationRejected) as caught:
        with controller.reservation(
            phase="llm_prefill", required_bytes=FULL_PREFIX_LOGITS_BYTES,
        ):
            pytest.fail("known full-logit allocation exceeds physical headroom")
    assert caught.value.required_bytes == FULL_PREFIX_LOGITS_BYTES
    assert caught.value.safety_margin_bytes == SAFETY_BYTES
    assert controller.stats()["rejected"] == 1
