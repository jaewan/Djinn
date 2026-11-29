"""Shape-scaled workspace estimates and turn-aware persistent admission."""
import pytest
import torch

from djinn.server.gpu_reservation import GpuReservationController, GpuReservationRejected

MIB = 1024**2


@pytest.fixture
def device(monkeypatch):
    state = {"free": 10_000 * MIB}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (state["free"], 48_000 * MIB))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    class _Device:
        def __init__(self, *_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(torch.cuda, "device", _Device)
    return state


def controller(margin=1000 * MIB):
    c = GpuReservationController(safety_margin_bytes=margin)
    c._observe_boundary = lambda *a, **k: None
    return c


def test_estimates_use_exact_then_dominating_then_phase_buckets():
    c = controller()
    c.observe_workspace_shape("prefill", 2048, 0, 2000 * MIB)
    c.observe_workspace_shape("prefill", 16, 2048, 40 * MIB)
    assert c.workspace_estimate("prefill", 16, 2048) == 40 * MIB          # exact bucket
    assert c.workspace_estimate("prefill", 12, 1500) == 40 * MIB          # same buckets
    assert c.workspace_estimate("prefill", 8, 1024) == 40 * MIB           # tightest dominating
    assert c.workspace_estimate("prefill", 4096, 4096) == 2000 * MIB      # beyond: phase high-water
    assert c.workspace_estimate("decode", 1, 1024) == c.workspace_bytes("decode")  # unseen phase


def test_growth_is_not_learned_as_workspace():
    c = controller()
    c.observe_workspace_shape("decode", 1, 2048, 1100 * MIB - 1024 * MIB)  # peak minus growth
    assert c.workspace_estimate("decode", 1, 2048) == 76 * MIB


def test_persistent_admission_keeps_room_for_active_sessions(device):
    c = controller(margin=1000 * MIB)
    c.observe_workspace_shape("decode", 1, 2048, 500 * MIB)
    c.observe_workspace_shape("prefill", 16, 2048, 600 * MIB)
    c.note_session_step("a", "prefill", 16, 2048)              # a is resident, next step <= 600
    device["free"] = 3000 * MIB
    # 1,500 restored + 1,000 margin fits in 3,000, but leaves 500 < 600 for a's next step.
    with pytest.raises(GpuReservationRejected):
        with c.reservation(phase="restore", required_bytes=0, persistent_bytes=1500 * MIB,
                           session_id="b", own_turn_workspace=100 * MIB):
            pass
    with c.reservation(phase="restore", required_bytes=0, persistent_bytes=1300 * MIB,
                       session_id="b", own_turn_workspace=100 * MIB):
        pass                                                    # 3,000 - 1,300 - 1,000 = 700 >= 600
    c.session_released("a")
    with c.reservation(phase="restore", required_bytes=0, persistent_bytes=1500 * MIB,
                       session_id="b", own_turn_workspace=100 * MIB):
        pass                                                    # a parked: only b's own turn counts


def test_transient_steps_are_unaffected_by_the_ledger(device):
    c = controller(margin=1000 * MIB)
    c.note_session_step("a", "prefill", 2048, 2048)
    device["free"] = 1200 * MIB
    with c.reservation(phase="decode", required_bytes=150 * MIB):
        pass                                                    # 150 + 1,000 <= 1,200


def test_ledger_tracks_resident_sessions():
    c = controller()
    c.observe_workspace_shape("decode", 1, 1024, 70 * MIB)
    c.note_session_resident("x", 1000)
    assert c.max_active_turn_workspace() >= 70 * MIB
    assert c.max_active_turn_workspace(exclude="x") == 0
    c.session_released("x")
    assert c.max_active_turn_workspace() == 0
