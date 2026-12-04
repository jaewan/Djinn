import asyncio
import threading
import time
from types import SimpleNamespace

import pytest
import torch
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM

from djinn.server import prefill_handoff as handoff


def model():
    config = LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=9,
                         num_attention_heads=4, num_key_value_heads=2, vocab_size=128)
    config._attn_implementation = "sdpa"
    return LlamaForCausalLM(config).eval()


def test_private_layers_preserve_every_kv_and_hide_hooks_from_a_separate_read():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    original = model()
    ids = torch.randint(0, 128, (1, 27))
    seen = []
    def read(index):
        assert not any(layer._forward_hooks for layer in original.model.layers)
        seen.append((index, original(ids[:, :3]).logits))
    private = handoff.private_forward(original, read)
    with torch.no_grad():
        expected = original(ids, past_key_values=DynamicCache())
        result = private(ids, past_key_values=DynamicCache())
        replay = original(ids[:, :3]).logits
        assert expected.logits.equal(result.logits)
        for a,b in zip(expected.past_key_values, result.past_key_values):
            assert all(x.equal(y) for x,y in zip(a,b))
        assert [i for i,_ in seen] == [4,8]
        assert all(logits.equal(replay) for _,logits in seen)
        assert original.lm_head.weight is private.lm_head.head.weight


def test_one_distinct_reader_fenced_before_resume():
    async def run():
        w = handoff.Window("owner", model(), "cpu", None)
        with w.open():
            async with w.borrow("owner", time.monotonic()+1, lambda _: True) as ok:
                assert not ok
            async def read():
                async with w.borrow("peer", time.monotonic()+1, lambda _: True) as ok:
                    assert ok and handoff.is_reader() and not resumed.is_set()
                    async with w.borrow("other", time.monotonic()+1, lambda _: True) as nested:
                        assert not nested
            resumed = threading.Event()
            peer = asyncio.create_task(read())
            await asyncio.sleep(0)
            w._grant(8, resumed)
            await peer
            assert resumed.is_set() and w.used and w.finished_loan.is_set()
            assert w.record["attempts"][0]["layer"] == 8
        assert handoff.current() is None
    asyncio.run(run())


def test_denial_cancellation_and_owner_drain_never_strand_the_forward():
    async def run():
        for mode in ("size", "timeout", "cancel_before", "cancel_after", "drain"):
            w = handoff.Window("owner", model(), "cpu", None)
            resume = threading.Event()
            async def read():
                deadline = time.monotonic() + (.006 if mode == "timeout" else 1.)
                async with w.borrow("peer", deadline, lambda _: mode != "size") as ok:
                    if ok:
                        await asyncio.sleep(1)
                    return ok
            with w.open():
                task = asyncio.create_task(read())
                await asyncio.sleep(0)
                if mode in ("size", "cancel_after"):
                    w._grant(4, resume)
                if mode.startswith("cancel"):
                    task.cancel()
                if mode == "timeout":
                    assert not await task
            result = await asyncio.gather(task, return_exceptions=True)
            assert (isinstance(result[0], asyncio.CancelledError) if mode.startswith("cancel")
                    else result[0] is False)
            if mode in ("size", "cancel_after"):
                assert resume.is_set()
    asyncio.run(run())

def test_one_layer_row_rejects_other_hook_surfaces():
    assert handoff.one_layer_row({"patch":[{"module":"model.layers.7", "positions":[2]}]})
    for module, pos in (("lm_head",[2]), ("model.layers.7.mlp",[2]), ("model.layers.7",[0,1])):
        assert not handoff.one_layer_row({"patch":[{"module":module, "positions":pos}]})


@pytest.mark.asyncio
@pytest.mark.parametrize("delay", ["capacity", "telemetry", "reader_wakeup"])
async def test_expiry_during_handoff_releases_opener_without_starting_reader(monkeypatch, delay):
    from djinn.server import cuda_memory_snapshot, gpu_reservation

    now = 10.
    deadline = now + 1.
    monkeypatch.setattr(handoff, "time", SimpleNamespace(monotonic=lambda: now))

    def fits(attempt):
        nonlocal now
        attempt["free_bytes"] = 1000
        if delay == "capacity":
            now = deadline
        return True

    def counters(_):
        nonlocal now
        if delay == "telemetry":
            now = deadline
        return SimpleNamespace(peak_allocated=100)

    monkeypatch.setattr(cuda_memory_snapshot, "allocator_counters", counters)
    monkeypatch.setattr(gpu_reservation, "get_gpu_reservation_controller",
                        lambda: SimpleNamespace(observe_handoff_cut=lambda *args: None))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _: None)
    window = handoff.Window("bob", model(), "cpu", None, owner_baseline=10)
    resume = threading.Event()

    async def read():
        async with window.borrow("alice", deadline, fits) as granted:
            return granted

    with window.open():
        reader = asyncio.create_task(read())
        await asyncio.sleep(0)
        window._grant(4, resume)
        if delay == "reader_wakeup":
            now = deadline
        assert not await reader
        assert resume.is_set() and window.pending is None
        assert not window.used and not window.finished_loan.is_set()
        assert "granted" not in window.record["attempts"][0]

        async def next_read():
            async with window.borrow("carol", now + 1., lambda _: True) as granted:
                return granted

        another = asyncio.create_task(next_read())
        await asyncio.sleep(0)
        window._grant(8, threading.Event())
        assert await another


def test_borrower_owns_locked_guard_and_waiting_ordinary_work_cannot_enter(monkeypatch):
    from djinn.server import gpu_serialization as guard
    async def run():
        monkeypatch.setenv("DJINN_SERIALIZE_GPU_EXECUTION", "1")
        monkeypatch.setattr(guard, "_lock", asyncio.Lock())
        monkeypatch.setattr(guard, "_owner_task", None)
        log = []
        async with guard.gpu_execution_guard():
            w = handoff.Window("owner", model(), "cpu", None)
            async def borrow():
                async with guard.parked_reader_guard(w, "peer", time.monotonic()+2, lambda _: True,
                                                     phase="read", timeout_seconds=2):
                    assert guard.gpu_guard_owned_by_current_task()
                    assert guard.get_gpu_execution_lock().locked()
                    log.append("peer")
                    await asyncio.sleep(0)
            async def ordinary():
                async with guard.gpu_execution_guard():
                    log.append("ordinary")
            with w.open():
                peer = asyncio.create_task(borrow())
                await asyncio.sleep(0)
                resume = threading.Event()
                w._grant(8, resume)
                other = asyncio.create_task(ordinary())
                await peer
                assert guard.gpu_guard_owned_by_current_task() and resume.is_set()
                assert log == ["peer"]
        await other
        assert log == ["peer", "ordinary"]
    asyncio.run(run())

def test_window_and_its_private_aliases_release_without_cyclic_collection(monkeypatch):
    import weakref
    async def run():
        w = handoff.Window("owner", model(), "cpu", None)
        window, overlay = weakref.ref(w), weakref.ref(w.forward)
        del w
        assert window() is None and overlay() is None
    asyncio.run(run())
    for value in ("", "0", "off", "False", "no"):
        monkeypatch.setenv("DJINN_PREFILL_HANDOFF", value)
        assert handoff.configured_path() is None
    monkeypatch.setenv("DJINN_PREFILL_HANDOFF", "1")
    assert handoff.configured_path() == "1"


def test_segmented_owner_peak_excludes_peer_and_preserves_both_sides(monkeypatch):
    from types import SimpleNamespace
    from djinn.server import cuda_memory_snapshot, gpu_reservation
    async def run(before, after, fail_reset):
        counters = {"peak": before}
        snapshots = []
        def reset(_):
            if fail_reset:
                raise RuntimeError("telemetry unavailable")
            counters["peak"] = 145
        monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
        monkeypatch.setattr(cuda_memory_snapshot, "allocator_counters",
                            lambda _: SimpleNamespace(peak_allocated=counters["peak"]))
        controller = SimpleNamespace(observe_handoff_cut=lambda *args: snapshots.append(counters["peak"]))
        monkeypatch.setattr(gpu_reservation, "get_gpu_reservation_controller", lambda: controller)
        w=handoff.Window("owner", model(), "cuda:0", None, owner_baseline=100)
        def fit(attempt):
            attempt["free_bytes"] = 999
            return True
        async def peer():
            async with w.borrow("peer",time.monotonic()+2,fit) as ok:
                assert ok
                counters["peak"]=9000
        with w.open():
            task=asyncio.create_task(peer())
            await asyncio.sleep(0)
            w._grant(8, threading.Event())
            await task
            assert snapshots==[before]
            if not fail_reset:
                assert counters["peak"]==145
            counters["peak"]=after
        assert w.owner_peak_bytes == (None if fail_reset else max(before, after)-100)
    asyncio.run(run(340,250,False))
    asyncio.run(run(250,340,False))
    asyncio.run(run(250,340,True))
