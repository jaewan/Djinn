"""Hot-path model invocations run on the caller's thread; everything else uses the bridge."""
import asyncio
import threading

import pytest

from djinn.core import enhanced_model_manager
from djinn.frontend.core import model_loader_interceptor as mli


class _Manager:
    def __init__(self, registered=True, coordinator=True):
        self.coordinator = object() if coordinator else None
        self.registered_models = {"fp"} if registered else set()

    def _compute_fingerprint(self, model, model_id=None):
        return "fp", None


@pytest.fixture
def manager(monkeypatch):
    monkeypatch.delenv("DJINN_CLIENT_INLINE_LOOP", raising=False)
    m = _Manager()
    monkeypatch.setattr(enhanced_model_manager, "_global_manager", m)
    return m


def test_registered_hot_path_is_inline(manager):
    assert mli._inline_eligible(object(), None, None)


@pytest.mark.parametrize("change", ["unregistered", "no_coordinator", "disabled", "step_session"])
def test_everything_else_uses_the_bridge(manager, monkeypatch, change):
    hints = None
    if change == "unregistered":
        manager.registered_models = set()
    elif change == "no_coordinator":
        manager.coordinator = None
    elif change == "disabled":
        monkeypatch.setenv("DJINN_CLIENT_INLINE_LOOP", "0")
    else:
        hints = {"session_id": "s", "epoch": 0, "execution_phase": "prefill"}
    assert not mli._inline_eligible(object(), None, hints)


def test_no_manager_uses_the_bridge(monkeypatch):
    monkeypatch.setattr(enhanced_model_manager, "_global_manager", None)
    assert not mli._inline_eligible(object(), None, None)


def test_inline_runs_on_caller_thread_inside_an_application_loop():
    """As in an IPython kernel: a sync forward called while the thread's loop runs."""
    seen = {}

    async def invocation():
        seen["thread"] = threading.current_thread()
        seen["loop"] = asyncio.get_running_loop()
        await asyncio.sleep(0)
        return 42

    async def application():
        outer = asyncio.get_running_loop()
        value = mli._run_inline(invocation())            # synchronous call, as forward() makes
        assert asyncio.get_running_loop() is outer        # the application's loop is restored
        return value, outer

    value, outer = asyncio.run(application())
    assert value == 42
    assert seen["thread"] is threading.main_thread()
    assert seen["loop"] is not outer
    # The private loop is reused by the next call on this thread.
    assert mli._run_inline(invocation()) == 42


def test_failure_cancels_leftover_tasks_and_restores_the_loop():
    leftovers = []

    async def child():
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            leftovers.append("cancelled")
            raise

    async def invocation():
        asyncio.get_running_loop().create_task(child())
        await asyncio.sleep(0)
        raise KeyboardInterrupt

    async def application():
        outer = asyncio.get_running_loop()
        with pytest.raises(KeyboardInterrupt):
            mli._run_inline(invocation())
        assert asyncio.get_running_loop() is outer
        assert not mli._INLINE.driving

    asyncio.run(application())
    assert leftovers == ["cancelled"]
    assert not [t for t in asyncio.all_tasks(mli._INLINE.loop) if not t.done()]


def test_nested_call_is_not_inline(manager):
    async def invocation():
        return mli._inline_eligible(object(), None, None)

    assert mli._run_inline(invocation()) is False
