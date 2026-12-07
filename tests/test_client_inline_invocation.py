"""Hot-path model invocations run on the caller's thread; everything else uses the bridge."""
import asyncio
import contextlib
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

import djinn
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
    monkeypatch.setenv("DJINN_CLIENT_INLINE_LOOP", "1")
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
    assert not [t for t in asyncio.all_tasks(mli._INLINE.owner.loop) if not t.done()]


def test_nested_call_is_not_inline(manager):
    async def invocation():
        return mli._inline_eligible(object(), None, None)

    assert mli._run_inline(invocation()) is False


def _registered_wrapper(monkeypatch, metrics_barrier=None):
    calls = {}

    class Coordinator:
        async def execute_remote_model(self, *, inputs, semantic_hints, **kwargs):
            result = inputs["input_ids"]
            calls[result.item()] = dict(semantic_hints)
            descriptor = {"exactness_tier": semantic_hints["exactness"],
                          "payload_reduction": semantic_hints.get("logits_reduction", "full")}
            return result, {"output_descriptor": descriptor}

    class Manager(enhanced_model_manager.EnhancedModelManager):
        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if name == "_last_execution_metrics" and metrics_barrier is not None:
                # Both responses have published diagnostics before either caller can return.
                metrics_barrier.wait(timeout=5)

    manager = Manager.__new__(Manager)
    manager.coordinator = Coordinator()
    manager.registered_models = {"fp": {}}
    manager._compute_fingerprint = lambda *a, **k: ("fp", None)
    monkeypatch.setattr(enhanced_model_manager, "_global_manager", manager)
    monkeypatch.setenv("DJINN_CLIENT_INLINE_LOOP", "1")
    return mli.DjinnModelWrapper(torch.nn.Identity(), "test"), calls


def test_overlapping_task_contracts_reach_the_public_wrapper(monkeypatch):
    wrapper, calls = _registered_wrapper(monkeypatch)

    async def run():
        first, second, first_done = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def compact():
            with djinn.exactness("bitwise"), djinn.last_token_logits():
                first.set()
                await second.wait()
                try:
                    return wrapper(torch.tensor(1)).item()
                finally:
                    first_done.set()

        async def full():
            await first.wait()
            with djinn.exactness("tolerance"):
                second.set()
                await first_done.wait()
                return wrapper(torch.tensor(2)).item()

        return await asyncio.gather(compact(), full())

    assert asyncio.run(run()) == [1, 2]
    assert calls == {1: {"exactness": "bitwise", "logits_reduction": "last_token"},
                     2: {"exactness": "tolerance"}}


def test_concurrent_wrappers_return_their_own_descriptors(monkeypatch):
    wrapper, calls = _registered_wrapper(monkeypatch, threading.Barrier(2))

    def invoke(number, tier):
        reduction = djinn.last_token_logits() if number == 1 else contextlib.nullcontext()
        with djinn.exactness(tier), reduction:
            return wrapper(torch.tensor(number)).item()

    with ThreadPoolExecutor(2) as pool:
        compact = pool.submit(invoke, 1, "bitwise")
        full = pool.submit(invoke, 2, "tolerance")
        assert (compact.result(timeout=10), full.result(timeout=10)) == (1, 2)
    assert calls[1]["exactness"] == "bitwise" and calls[2]["exactness"] == "tolerance"
