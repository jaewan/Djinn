import asyncio
from contextlib import nullcontext
import threading
import time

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
