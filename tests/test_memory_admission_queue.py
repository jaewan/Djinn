"""Admission rebuild (7 Dec): deadline-ordered memory wait, pre-launch restore of the
states a step names, and COMPUTE that defers persistent state to the step."""
import asyncio
import time

import pytest
import torch

from djinn.server import memory_wait as mw
from djinn.server.gpu_reservation import GpuReservationRejected
from djinn.server.named_restore import named_patch_states, restore_named_states
from djinn.server.persistent_state_store import PersistentStateStore
from tests.test_owned_phase_ticket_e2e import phase, rig, store_mode  # noqa: F401 - fixtures


@pytest.fixture(autouse=True)
def fresh_queue(monkeypatch):
    monkeypatch.delenv("DJINN_MEMORY_WAIT_MS", raising=False)
    monkeypatch.delenv("DJINN_COMPUTE_PERSISTENT", raising=False)
    mw.reset_memory_wait_queue_for_tests()
    yield
    mw.reset_memory_wait_queue_for_tests()


def _refusal():
    return GpuReservationRejected(phase="kv_restore", required_bytes=1 << 30, free_bytes=0,
                                  safety_margin_bytes=0)


# --- the wait queue -------------------------------------------------------------------

def test_deadline_is_off_by_default_and_bounded_by_the_offer(monkeypatch):
    assert mw.request_deadline({"_offer_deadline": 10.0}, now=1.0) is None
    monkeypatch.setenv("DJINN_MEMORY_WAIT_MS", "500")
    assert mw.request_deadline({}, now=1.0) == pytest.approx(1.5)
    assert mw.request_deadline({"_offer_deadline": 1.2}, now=1.0) == pytest.approx(1.2)
    assert mw.request_deadline({"_offer_deadline": 0.9}, now=1.0) is None     # already late: refuse
    with mw.waiting_disabled():
        assert mw.request_deadline({}, now=1.0) is None


def test_a_release_wakes_the_earliest_deadline_first():
    async def run():
        queue = mw.get_memory_wait_queue()
        mw.POLL_SECONDS, poll = 5.0, mw.POLL_SECONDS
        try:
            order = []
            now = time.monotonic()

            async def waiter(name, deadline):
                await queue.wait(deadline)
                order.append(name)

            late = asyncio.ensure_future(waiter("late", now + 4))
            early = asyncio.ensure_future(waiter("early", now + 2))
            await asyncio.sleep(0.01)
            mw.notify_memory_released()
            await asyncio.sleep(0.01)
            assert order == ["early"]
            mw.notify_memory_released()
            await asyncio.gather(late, early)
            assert order == ["early", "late"]
        finally:
            mw.POLL_SECONDS = poll
    asyncio.run(run())


def test_a_head_that_still_does_not_fit_passes_the_turn_without_ping_pong():
    """EDF without head-of-line blocking: the big head retries, fails and hands the release
    to the small request behind it, which fits; the head is not woken again for the same
    release."""
    async def run():
        mw.POLL_SECONDS, poll = 5.0, mw.POLL_SECONDS
        try:
            free = {"bytes": 0}
            tries = []

            def attempt_for(name, need):
                async def attempt():
                    tries.append(name)
                    if free["bytes"] < need:
                        raise _refusal()
                    free["bytes"] -= need
                    return name
                return attempt

            now = time.monotonic()
            big = asyncio.ensure_future(mw.retry_until_deadline(
                attempt_for("big", 10), now + 0.4, first_refusal=_refusal(),
                refused=lambda e: isinstance(e, GpuReservationRejected)))
            small = asyncio.ensure_future(mw.retry_until_deadline(
                attempt_for("small", 3), now + 3, first_refusal=_refusal(),
                refused=lambda e: isinstance(e, GpuReservationRejected)))
            await asyncio.sleep(0.01)
            free["bytes"] = 4
            mw.notify_memory_released()
            assert await small == "small"
            assert tries == ["big", "small"]
            await asyncio.sleep(0.1)
            assert tries == ["big", "small"]    # the same release does not wake the head again
            with pytest.raises(GpuReservationRejected):
                await big                       # its deadline passes with no more releases
            assert tries == ["big", "small", "big"]   # one last check at its own deadline
            assert mw.get_memory_wait_queue().stats["admitted_after_wait"] == 1
        finally:
            mw.POLL_SECONDS = poll
    asyncio.run(run())


def test_an_unsignalled_release_is_found_by_the_poll():
    async def run():
        state = {"n": 0}

        async def attempt():
            state["n"] += 1
            if state["n"] < 3:
                raise _refusal()
            return "ok"
        result = await mw.retry_until_deadline(attempt, time.monotonic() + 2, first_refusal=_refusal(),
                                               refused=lambda e: isinstance(e, GpuReservationRejected))
        assert result == "ok" and state["n"] == 3
    asyncio.run(run())


def test_other_errors_are_not_waited_on():
    async def run():
        async def attempt():
            raise ValueError("not a capacity refusal")
        with pytest.raises(ValueError):
            await mw.retry_until_deadline(attempt, time.monotonic() + 2, first_refusal=_refusal(),
                                          refused=lambda e: isinstance(e, GpuReservationRejected))
    asyncio.run(run())


# --- named restore ----------------------------------------------------------------------

def _store():
    store = PersistentStateStore(device=torch.device("cpu"), host_capacity_bytes=1 << 20)
    for i in range(3):
        store.persist(state_id=f"t-clean-{i}", session_id="t", tensor=torch.full((4,), float(i)))
    store.park_session("t")
    return store


def test_only_the_named_patch_states_of_this_session_are_selected():
    directives = {"patch": [{"state_id": "t-clean-1", "session_id": "t"},
                            {"state_id": "t-clean-1", "session_id": "t"},
                            {"state_id": "u-clean-1", "session_id": "u"},
                            {"value": "v1", "session_id": "t"}],
                  "capture": [{"state_id": "t-new", "session_id": "t"}]}
    assert named_patch_states(directives, "t") == ["t-clean-1"]
    assert named_patch_states({}, "t") == []


def test_store_restores_and_sizes_only_named_states():
    store = _store()
    assert store.get_parked_size_bytes("t") == 3 * 16
    assert store.get_parked_size_bytes("t", ["t-clean-1"]) == 16
    result = store.restore_session("t", ["t-clean-1", "missing"])
    assert result["moved_states"] == 1 and result["failed_states"] == 0
    stats = store.stats()
    assert stats["resident_states"] == 1 and stats["parked_states"] == 2
    assert store.read(state_id="t-clean-1", session_id="t").tolist() == [1.0] * 4


def test_a_borrow_of_a_parked_state_is_counted_and_a_pre_restored_one_is_not():
    store = _store()
    store.restore_session("t", ["t-clean-0"])
    with store.borrow_for_execution(state_id="t-clean-0", session_id="t"):
        pass
    assert store.stats()["borrow_restores"] == 0
    with store.borrow_for_execution(state_id="t-clean-2", session_id="t"):
        pass
    assert store.stats()["borrow_restores"] == 1


def test_named_restore_is_admitted_as_persistent_growth_before_launch(monkeypatch):
    from djinn.server import completion_safe_launch as completion, gpu_serialization as serial
    from djinn.server.gpu_serialization import gpu_execution_guard
    import djinn.server.persistent_state_store as state_module
    monkeypatch.setattr(completion, "_completion_fault", None)
    monkeypatch.setattr(serial, "_lock", None)
    monkeypatch.setattr(serial, "_owner_task", None)
    store = _store()
    monkeypatch.setattr(state_module, "get_persistent_state_store", lambda: store)
    seen = []

    class Controller:
        def __init__(self, refuse):
            self.refuse = refuse

        def reservation(self, **kw):
            seen.append(kw)
            if self.refuse:
                raise _refusal()
            from contextlib import nullcontext
            return nullcontext()

    async def run(refuse):
        monkeypatch.setattr("djinn.server.gpu_reservation.get_gpu_reservation_controller",
                            lambda: Controller(refuse))
        async with gpu_execution_guard(phase="test"):
            return await restore_named_states("t", ["t-clean-1", "t-clean-2"])

    with pytest.raises(GpuReservationRejected):
        asyncio.run(run(True))
    assert store.stats()["resident_states"] == 0          # refused before any copy
    result = asyncio.run(run(False))
    assert result["moved_states"] == 2
    assert all(kw == dict(phase="persistent_restore", required_bytes=0, persistent_bytes=32) for kw in seen)
    assert asyncio.run(run(False)) is None                # already resident: nothing to admit


# --- COMPUTE: deferred persistent restore, memory wait ------------------------------------

def test_deferred_compute_moves_only_the_kv(rig, store_mode, monkeypatch):
    if store_mode == "empty_store":
        pytest.skip("no persistent entries: the lean path is unchanged")
    monkeypatch.setenv("DJINN_COMPUTE_PERSISTENT", "deferred")
    ticket = phase(rig, "IO_WAIT")["kv_placement"]["ticket"]
    resumed = phase(rig, "COMPUTE", kv_ticket=ticket)
    assert resumed["status"] == "ok" and resumed["kv_action"] == "restored"
    assert resumed["persistent_state"]["reason"] == "deferred_to_step"
    assert rig.store_calls == ["park"]                    # IO_WAIT parked it; COMPUTE left it


def test_compute_waits_for_memory_instead_of_refusing(rig, monkeypatch):
    ticket = phase(rig, "IO_WAIT")["kv_placement"]["ticket"]
    original = rig.kv.restore_kv_from_host
    calls = {"n": 0}

    async def short_twice(*a, **kw):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise _refusal()
        return await original(*a, **kw)

    monkeypatch.setattr(rig.kv, "restore_kv_from_host", short_twice)
    monkeypatch.setenv("DJINN_MEMORY_WAIT_MS", "2000")
    resumed = phase(rig, "COMPUTE", kv_ticket=ticket)
    assert resumed["status"] == "ok" and resumed["kv_action"] == "restored", resumed
    assert resumed["memory_wait"] is True and calls["n"] == 3


def test_compute_without_the_wait_refuses_as_before(rig, monkeypatch):
    ticket = phase(rig, "IO_WAIT")["kv_placement"]["ticket"]

    async def always_short(*a, **kw):
        raise _refusal()

    monkeypatch.setattr(rig.kv, "restore_kv_from_host", always_short)
    refused = phase(rig, "COMPUTE", kv_ticket=ticket)
    assert refused["status"] == "error" and refused["code"] == "RESOURCE_EXHAUSTED"
    assert "memory_wait" not in refused.get("progress", {})
    monkeypatch.setenv("DJINN_MEMORY_WAIT_MS", "120")
    started = time.monotonic()
    refused = phase(rig, "COMPUTE", kv_ticket=ticket)
    assert refused["code"] == "RESOURCE_EXHAUSTED" and time.monotonic() - started >= 0.1
