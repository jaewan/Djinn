import asyncio
import builtins
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import importlib.util
import threading
from types import SimpleNamespace

import pytest
import torch
import transformers
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.cache_utils import DynamicCache

from djinn.server import gpu_serialization as guards
from djinn.server.kv_append import lend
from djinn.server.restore_diagnostics import RestoreDiagnostics
from djinn.server.stock_llama_launch import supports_plain_launch


def test_other_transformers_versions_fall_back_before_importing_private_classes(monkeypatch):
    from djinn.server import stock_llama_launch

    original = builtins.__import__
    def checked_import(name, *args, **kwargs):
        if name.startswith(("transformers.cache_utils", "transformers.models.llama")):
            raise AssertionError("attempted to import private classes on an unsupported version")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(transformers, "__version__", "different")
    monkeypatch.setattr(builtins, "__import__", checked_import)
    spec = importlib.util.spec_from_file_location("djinn.server._stock_launch_probe", stock_llama_launch.__file__)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    assert not probe.supports_plain_launch(object(), {})


def test_stock_launch_falls_back_for_dynamic_hooks_and_cache_overrides():
    c = LlamaConfig(hidden_size=32, intermediate_size=64, num_attention_heads=4,
                    num_key_value_heads=2, num_hidden_layers=2, vocab_size=256)
    c._attn_implementation = "sdpa"
    m = LlamaForCausalLM(c).eval()
    cache = DynamicCache()
    lend(cache)
    args = dict(input_ids=torch.ones(1, 1, dtype=torch.long), past_key_values=cache, use_cache=True)
    assert supports_plain_launch(m, args)
    hook = m.model.layers[1].mlp.down_proj.register_forward_hook(lambda *x: None)
    assert not supports_plain_launch(m, args)
    hook.remove()
    cache.update = lambda *a: None
    assert not supports_plain_launch(m, args)
    args.pop("past_key_values")
    m.model.layers[0].self_attn.forward = lambda *a: None
    assert not supports_plain_launch(m, args)


@pytest.mark.parametrize("busy_on_wakeup", [False, True])
def test_park_reclaim_waits_for_cpu_before_taking_guard(monkeypatch, busy_on_wakeup):
    async def exercise():
        d = RestoreDiagnostics()
        d.park_headroom = 768
        monkeypatch.setattr(d, "current_ticket", lambda *_: True)
        monkeypatch.setattr(guards, "gpu_serialization_enabled", lambda: True)
        monkeypatch.setattr(guards, "_lock", asyncio.Lock())
        monkeypatch.setattr(guards, "_priority_waiting", 0)
        monkeypatch.setattr("djinn.server.gpu_reservation.get_gpu_reservation_controller",
                            lambda: SimpleNamespace(safety_margin_bytes=1024))
        monkeypatch.setattr(torch.cuda, "device", lambda *a: nullcontext())
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (1400, 4000))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev: 900)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev: 100)
        seen = []
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: seen.append(guards.get_gpu_execution_lock().locked()))
        pool = ThreadPoolExecutor(max_workers=1)
        loop = asyncio.get_running_loop()
        loop.set_default_executor(pool)
        release = threading.Event()
        occupied = loop.run_in_executor(pool, release.wait)
        task = asyncio.create_task(d._reclaim_after_park(None, SimpleNamespace(session_id="a",park_id="p"),0,None))
        try:
            await asyncio.sleep(.02)
            assert not task.done() and guards.guard_available_for_maintenance()
            d.foreground = int(busy_on_wakeup)
        finally:
            release.set()
        await occupied
        await asyncio.wait_for(task, 2)
        assert seen == ([] if busy_on_wakeup else [True])
        assert d.records[-1]["reason"] == ("foreground_or_changed_ticket" if busy_on_wakeup else "flushed")
    asyncio.run(exercise())
