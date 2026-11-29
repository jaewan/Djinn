"""The ring budget must come from the segment that has to supply it.

UnifiedVMU sizes its Text Segment against the driver's FREE memory at
construction. The ring budget was derived from the device TOTAL instead, so
whenever anything already held device memory the budget promised more Text than
existed: the ring was sized to the promise and registration died inside
TextSegment.reserve_tail with a shortfall, rather than routing the model to a
path that could take it.
"""
from types import SimpleNamespace

import pytest

from djinn.server import resilient_model_handler as handler


class _Segment:
    def __init__(self, usable, offset=0):
        self.usable_capacity, self.current_offset = usable, offset


@pytest.fixture
def no_vmu(monkeypatch):
    from djinn.backend.runtime import unified_vmu
    monkeypatch.setattr(unified_vmu, "_global_vmus", {}, raising=False)
    return unified_vmu


@pytest.fixture
def live_vmu(monkeypatch):
    from djinn.backend.runtime import unified_vmu

    def install(usable, offset=0):
        monkeypatch.setattr(unified_vmu, "_global_vmus",
                            {0: SimpleNamespace(text_segment=_Segment(usable, offset))},
                            raising=False)
    return install


GIB = 1024 ** 3


def test_budget_reports_what_the_live_segment_can_actually_give(live_vmu):
    live_vmu(usable=20 * GIB, offset=6 * GIB)
    _total, text_gb = handler._device_and_text_budget_gb(0)
    assert text_gb == pytest.approx(14.0)          # 20 usable - 6 already taken


def test_budget_never_exceeds_the_segment_after_a_prior_placement(live_vmu):
    """The failure mode: a budget larger than the supply."""
    live_vmu(usable=22 * GIB, offset=0)
    _total, empty_gb = handler._device_and_text_budget_gb(0)
    live_vmu(usable=22 * GIB, offset=13 * GIB)     # one 13 GiB model resident
    _total, after_gb = handler._device_and_text_budget_gb(0)
    assert after_gb < empty_gb
    # A ring sized from this budget must fit in what remains.
    assert after_gb * handler.RING_SHARE_OF_TEXT <= 22 - 13


def test_falls_back_to_ratios_only_when_no_vmu_exists(no_vmu):
    total_gb, text_gb = handler._device_and_text_budget_gb(0)
    if total_gb == 0.0:
        pytest.skip("no CUDA device to report a total for")
    assert text_gb > 0.0                            # ratio path still yields a budget


def test_sizing_query_never_constructs_a_vmu(no_vmu, monkeypatch):
    """A budget question must not reserve device memory as a side effect."""
    def explode(*_args, **_kwargs):
        raise AssertionError("sizing constructed a UnifiedVMU")
    monkeypatch.setattr(no_vmu, "UnifiedVMU", explode, raising=False)
    monkeypatch.setattr(no_vmu, "get_vmu", explode, raising=False)
    handler._device_and_text_budget_gb(0)
    assert handler.live_text_available_bytes(0) is None


def test_live_available_is_none_without_a_segment(monkeypatch):
    from djinn.backend.runtime import unified_vmu
    monkeypatch.setattr(unified_vmu, "_global_vmus", {0: SimpleNamespace(text_segment=None)},
                        raising=False)
    assert handler.live_text_available_bytes(0) is None


def test_residency_decision_uses_text_headroom_not_free_vram(monkeypatch, live_vmu):
    """A model the Text Segment cannot hold must be routed to streaming, not resident."""
    import torch
    import djinn.server.model_cache_v23 as module

    # A device reporting plenty free, but a Text Segment with almost nothing left.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (40 * GIB, 48 * GIB))
    live_vmu(usable=22 * GIB, offset=21 * GIB)          # 1 GiB of Text left
    monkeypatch.setenv("GENIE_VMU_RING_THRESHOLD", "0.8")

    routed = {}

    def record_ring(**kwargs):
        routed["streaming"] = True
        raise RuntimeError("stop after the routing decision")

    monkeypatch.setattr(module, "attach_ring_streaming", record_ring, raising=False)
    monkeypatch.setattr("djinn.server.ring_buffer_model_cache.attach_ring_streaming",
                        record_ring, raising=False)
    monkeypatch.setattr(module, "_device_and_text_budget_gb", lambda idx: (48.0, 1.0),
                        raising=False)

    class Two(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # 2 GiB: comfortably under 40 GiB free VRAM x 0.8, far over 1 GiB of Text.
            self.weight = torch.nn.Parameter(
                torch.empty(GIB, dtype=torch.float16), requires_grad=False)

    cache = module.ModelCacheV23(vmu=SimpleNamespace(device=torch.device("cuda:0")))
    cache.register_model("fp-two-gib", Two().eval())

    # Deciding from free VRAM (40 GiB) would have kept this resident and handed it
    # to a Text Segment with 1 GiB free. Deciding from Text headroom streams it.
    assert routed.get("streaming") is True, (
        "model was routed to the resident path despite 1 GiB of Text headroom")


def test_an_unreadable_device_total_does_not_erase_a_known_text_budget(live_vmu, monkeypatch):
    """The two facts are independent, and conflating them hid three failures.

    `_device_and_text_budget_gb` read the device total first and returned
    (0.0, 0.0) if that raised -- before asking the live Text Segment, which is
    the source its own docstring says it prefers. On any host without a visible
    CUDA device the budget therefore read as zero even when a segment could
    answer, and the three tests above failed rather than skipped, which is a
    failure that trains a reader to ignore failures.

    The caller uses the device total only for a log line; the budget is what
    decides placement.
    """
    import torch

    live_vmu(usable=20 * GIB, offset=6 * GIB)

    def no_device(_gpu_id):
        raise RuntimeError("no CUDA device visible")

    monkeypatch.setattr(torch.cuda, "get_device_properties", no_device)
    total_gb, text_gb = handler._device_and_text_budget_gb(0)

    assert total_gb == 0.0, "an unreadable device total should report as unknown"
    assert text_gb == pytest.approx(14.0), (
        "the live segment could answer and was not asked")


def test_no_device_and_no_segment_still_reports_nothing(no_vmu, monkeypatch):
    """The ratio fallback derives its budget from the total, so without either
    there is genuinely nothing to report -- and inventing a budget there is how
    a ring gets sized to memory that does not exist."""
    import torch

    def no_device(_gpu_id):
        raise RuntimeError("no CUDA device visible")

    monkeypatch.setattr(torch.cuda, "get_device_properties", no_device)
    assert handler._device_and_text_budget_gb(0) == (0.0, 0.0)
