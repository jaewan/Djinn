"""Regressions for the step-2 ledger red team (each reproduced the defect first).

1. Re-reservation ran outside the GPU guard and could grant a guarantee against
   memory an in-flight step then took; it is now queued and settled inside the
   next guarded reservation.
2. Generation requests within the forecast were not consumptions; the next turn
   is replayed with the request's generation steps and judged on KV shape.
3. A new session's guarantee leaked when its step never committed.
4. Persistent restore was admitted as transient, bypassing the ledger.
"""
import importlib.util
import pathlib
from contextlib import nullcontext

import pytest
import torch

from djinn.server import kv_append
from djinn.server.gpu_reservation import GpuReservationController, GpuReservationRejected
from djinn.server.server import _plan_step_admission, _request_private_session_kv

_spec = importlib.util.spec_from_file_location(
    "_ledger_helpers", pathlib.Path(__file__).with_name("test_admission_ledger.py"))
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)

GiB = 1024 ** 3


@pytest.fixture
def dev(monkeypatch):
    d = L.Device(8 * GiB)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (d.free, 48 * GiB))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    return d


def ctl():
    c = GpuReservationController(safety_margin_bytes=0)
    c._observe_boundary = lambda *a, **k: None
    return c


def commit_next(c, sid, ws, peak, growth):
    c._workspace_highwater["prefill"] = c._workspace_highwater["decode"] = ws
    c.commit_session_step(c.begin_session_step(sid, "prefill", 1, 10, peak, next_tokens=1,
                                               step_context=None, next_growth_bytes=growth))


def test_borrowed_patch_keeps_pending_resident_renewal_until_opener_exits(dev, monkeypatch):
    from djinn.server import gpu_reservation

    c = ctl()
    monkeypatch.setattr(gpu_reservation, "get_gpu_reservation_controller", lambda: c)
    mib = 1024**2
    workspace = 768 * mib
    commit_next(c, "carol", workspace, 0, 0)
    c.settle_reservations()
    original = c.guaranteed("carol")
    assert original[:2] == (workspace, 0)

    with c.reservation(phase="prefill", session_id="bob", required_bytes=1):
        # Another session's previous step commits outside the guard, during Bob's opening.
        commit_next(c, "carol", workspace, 0, 64 * mib)
        dev.free = 400 * mib
        with c.reservation(phase="probe", session_id="alice", required_bytes=8 * mib, borrowed_read=True):
            with gpu_reservation.device_allocation_preflight("cuda:0", mib, phase="activation_patch"):
                assert c.guaranteed("carol") == original
            with pytest.raises(GpuReservationRejected):
                with gpu_reservation.device_allocation_preflight("cuda:0", 401 * mib, phase="activation_patch"):
                    pytest.fail("oversized patch was admitted")
        assert c.guaranteed("carol") == original
        dev.free = 2000 * mib

    with c.reservation(phase="decode", session_id="carol", required_bytes=workspace,
                       persistent_bytes=64 * mib):
        assert c.guaranteed("carol")[:2] == (workspace, 64 * mib)


def test_commit_outside_the_guard_cannot_grant_against_an_inflight_step(dev):
    c = ctl()
    commit_next(c, "A", 1 * GiB, 0, 0)
    c.settle_reservations()
    assert c.guaranteed("A")[:2] == (1 * GiB, 0)
    with c.reservation(phase="prefill", required_bytes=1 * GiB, persistent_bytes=4 * GiB,
                       session_id="B", next_turn=(1 * GiB, GiB // 2), require_next=True):
        commit_next(c, "A", 1 * GiB, 4 * GiB, 1 * GiB)     # A commits mid-forward of B
        assert c.guaranteed("A")[:2] == (1 * GiB, 0)       # queued, not granted
        dev.free -= 4 * GiB                                 # B's KV lands
    c._resident_sessions["B"] = (1, 10)
    c.settle_reservations()                                 # next guarded entry
    assert L.invariant_holds(c, dev)
    assert c.guaranteed("A") is None                        # truthfully not guaranteed


def test_uncommitted_new_session_guarantee_is_dropped(dev):
    c = ctl()
    with c.reservation(phase="prefill", required_bytes=GiB, persistent_bytes=GiB,
                       session_id="X", next_turn=(3 * GiB, 2 * GiB), require_next=True):
        pass
    c.abort_session_step(c.begin_session_step("X", "prefill", 1, 10, 0))
    assert c.guaranteed("X") is None
    with c.reservation(phase="prefill", required_bytes=GiB, persistent_bytes=4 * GiB,
                       session_id="Y", next_turn=(GiB, 0), require_next=True):
        pass


def test_a_step_that_never_begins_does_not_leave_a_guarantee(dev):
    c = ctl()
    with c.reservation(phase="prefill", required_bytes=GiB, persistent_bytes=GiB,
                       session_id="X", next_turn=(3 * GiB, 2 * GiB), require_next=True):
        pass                                     # e.g. publication refused before begin
    c.drop_if_not_resident("X")                  # the server's finally
    assert c.guaranteed("X") is None


def test_persistent_restore_is_admitted_against_the_ledger(dev):
    c = ctl()
    commit_next(c, "A", 2 * GiB, 3 * GiB, 1 * GiB)     # A: (2+2, 1)
    c.settle_reservations()
    with pytest.raises(GpuReservationRejected):
        with c.reservation(phase="persistent_restore", required_bytes=0,
                           persistent_bytes=5 * GiB):
            pass                                        # would leave 3 < 4 + 1
    with c.reservation(phase="persistent_restore", required_bytes=0, persistent_bytes=3 * GiB):
        pass


def test_generation_turns_within_the_forecast_are_consumptions(dev, monkeypatch):
    monkeypatch.setenv(kv_append.ENV, "128")
    monkeypatch.setenv("DJINN_NEXT_TURN_TOKENS_DEFAULT", "64")
    dev.free = int(9.7e9)
    c = L.controller(0)
    sim = L.Sim(c, dev, L.llama7b())
    sim.step("a", 2048)
    # A generation turn: the reservation must have been made for the same shape.
    cache = sim.cache["a"]
    inputs = {"input_ids": torch.zeros(1, 16, dtype=torch.long),
              "past_key_values": _request_private_session_kv(cache),
              "_generation_params": {"max_new_tokens": 32}}
    plan = _plan_step_admission(c, sim.model, inputs, "a", "prefill", "chat", 0)
    # Make the guarantee as the server would after a generation request with the
    # same max_new_tokens, then check the next one consumes it.
    from djinn.server.server import _next_turn_kv
    nxt = _next_turn_kv(cache, plan.next_tokens, sim.model, 1, 32)
    c.commit_session_step(c.begin_session_step(
        "a", "prefill", 2048, 2048, nxt.peak, next_tokens=plan.next_tokens, step_context=0,
        next_growth_bytes=max(0, nxt.persistent), generation_steps=32))
    c.settle_reservations()
    own = c.guaranteed("a")
    kv_transient, tokens = plan.reservation_kwargs["step_shape"]
    assert (plan.reservation_kwargs["persistent_bytes"] <= own[1]
            and kv_transient <= own[2] and tokens <= own[3])
