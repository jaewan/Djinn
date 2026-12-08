"""Check the disposable layer KV path against stock, same-geometry Llama forwards."""
import weakref

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.cache_utils import DynamicCache

from djinn.server.gpu_reservation import GpuReservationController
from djinn.server.probe_kv import ProbeKV, prepare_probe_kv
from djinn.server.server import _plan_step_admission


def make_model(backend):
    torch.manual_seed(81)
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=97, hidden_size=32, intermediate_size=48, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        attn_implementation=backend,
    )).eval()


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@pytest.mark.parametrize("tokens", [1, 5])
def test_full_logits_intervention_and_live_scratch(monkeypatch, backend, tokens):
    model = make_model(backend)
    ids = torch.tensor([[2, 3, 4, 5, 9, 11, 12]])
    suffix = torch.arange(20, 20 + tokens).unsqueeze(0)
    with torch.no_grad():
        prefix = model(ids, use_cache=True).past_key_values
    originals = tuple((k.clone(), v.clone()) for k, v in prefix)
    prefix_ids = {id(t) for pair in prefix for t in pair}
    original_cat = torch.cat

    def observed_forward(past):
        live = []
        peaks = []
        def cat(parts, *args, **kwargs):
            out = original_cat(parts, *args, **kwargs)
            if id(parts[0]) in prefix_ids:
                live.append(weakref.ref(out))
                peaks.append(sum(t.nbytes for ref in live if (t := ref()) is not None))
            return out
        # A real output intervention changes what downstream layers consume.
        def patch(_layer, _args, output):
            hidden = output[0].clone()
            hidden[:, -1, 0] += 3.0
            return (hidden, *output[1:])
        hook = model.model.layers[1].register_forward_hook(patch)
        try:
            with monkeypatch.context() as m, torch.no_grad():
                m.setattr(torch, "cat", cat)
                result = model(suffix, past_key_values=past, use_cache=True)
                return result.logits, max(peaks)
        finally:
            hook.remove()

    reference, stock_peak = observed_forward(DynamicCache.from_legacy_cache(prefix))
    probe = prepare_probe_kv(model, prefix, tokens)
    assert isinstance(probe, ProbeKV)
    logits, probe_peak = observed_forward(probe)
    assert torch.equal(logits, reference)
    assert probe_peak == probe.scratch_bytes() and stock_peak == len(prefix) * probe_peak
    assert all(torch.equal(actual, old) for pair, saved in zip(prefix, originals)
               for actual, old in zip(pair, saved))


def test_probe_admission_preserves_peak_and_peer_guarantees(monkeypatch):
    model = make_model("sdpa")
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        past = model(ids, use_cache=True).past_key_values
    controller = GpuReservationController(safety_margin_bytes=0)
    def plan(cache, readonly):
        return _plan_step_admission(
            controller, model, {"input_ids": ids, "past_key_values": cache}, "s", "probe",
            read_only_probe=readonly)
    publishing = plan(past, False)
    readonly = plan(past, True)
    scratch = plan(prepare_probe_kv(model, past, 3), True)
    def physical(p):
        kw = p.reservation_kwargs
        return kw["required_bytes"] + kw["persistent_bytes"] + kw["durable_bytes"]
    assert publishing.reservation_kwargs["persistent_bytes"] > 0
    assert readonly.reservation_kwargs["persistent_bytes"] == 0
    assert "next_turn" not in readonly.reservation_kwargs
    assert physical(publishing) == physical(readonly)
    assert scratch.step_kv.peak * len(past) == readonly.step_kv.peak
    assert physical(readonly) - physical(scratch) == readonly.step_kv.peak - scratch.step_kv.peak

    # The card can cover the peer's promised next turn or this probe. Only
    # lasting growth would spend those bytes while the peer returns.
    from djinn.server.gpu_reservation import GpuReservationRejected
    free = physical(readonly)
    controller._guaranteed["peer"] = (free, 0, 0, 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (free, free))
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    with pytest.raises(GpuReservationRejected), controller.reservation(**publishing.reservation_kwargs):
        pass
    with controller.reservation(**readonly.reservation_kwargs):
        pass
    assert controller.guaranteed("peer") == (free, 0, 0, 1)


def test_backend_fallback_and_failed_updates_preserve_prefix():
    model = make_model("sdpa")
    with torch.no_grad():
        past = model(torch.tensor([[2, 3, 4]]), use_cache=True).past_key_values
    assert prepare_probe_kv(model.train(), past, 1) is past
    model.eval()
    incomplete = past[:-1]
    assert prepare_probe_kv(model, incomplete, 1) is incomplete
    wrong_heads = tuple(tuple(t[:, :1] for t in pair) for pair in past)
    assert prepare_probe_kv(model, wrong_heads, 1) is wrong_heads
    assert prepare_probe_kv(model, past, 1, device="cuda:0") is past
    hook = model.model.layers[0].register_forward_hook(lambda *_: None)
    try:
        assert prepare_probe_kv(model, past, 1) is past
    finally:
        hook.remove()
    cache = prepare_probe_kv(model, DynamicCache.from_legacy_cache(past), 1)
    saved = past[0][0].clone()
    with pytest.raises(ValueError, match="once in order"):
        cache.update(saved, saved, 1)
    with pytest.raises(ValueError, match="shape"):
        cache.update(saved, saved, 0)
    assert cache.next_layer == 0 and torch.equal(past[0][0], saved)


@pytest.mark.asyncio
async def test_v1_probe_switch_preserves_guarded_patch_and_next_publication(monkeypatch):
    import asyncio
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from djinn.server import gpu_serialization, hybrid_executor
    from djinn.server.persistent_state_store import PersistentStateStore
    import djinn.server.persistent_state_store as stores
    from tests.test_v1_probe_step import _handler, _logits

    model = make_model("sdpa")
    harness, caches, request = _handler(monkeypatch, model)
    store = PersistentStateStore(device="cpu", session_manager=harness.manager)
    monkeypatch.setattr(stores, "get_persistent_state_store", lambda: store)
    try:
        for sid in ("s", "twin"):
            assert (await request(sid, [1, 2, 3, 4]))["status"] == "success"
        original = caches._sessions["s"].content_version
        site = dict(module="model.layers.1", state_id="row", session_id="s", positions=[0])
        capture = {"capture": [dict(site, expected_version=-1)]}
        patch = {"patch": [dict(site, expected_version=0)]}
        assert (await request("s", [5, 6], probe=True, _activation_directives=capture))["status"] == "success"
        stock = await request("s", [7, 8], probe=True, _activation_directives=patch)
        assert stock["metrics"]["probe_kv_mode"] == "stock"

        # Use the native producer identity and the harness's CPU-only forward
        # implementation; this exercises V1 dispatch, binding, hooks and reply.
        worker = object.__new__(hybrid_executor.HybridExecutor)
        worker.vmu = SimpleNamespace(device="cpu")
        worker.execute_with_lazy_outputs = hybrid_executor.get_hybrid_executor().execute_with_lazy_outputs
        with monkeypatch.context() as m:
            m.setattr(hybrid_executor, "get_hybrid_executor", lambda: worker)
            m.setenv("DJINN_PROBE_LAYER_KV", "1")
            queued = asyncio.Event()
            guard = gpu_serialization.gpu_execution_guard

            @asynccontextmanager
            async def observed_guard(**options):
                queued.set()
                async with guard(**options):
                    yield

            m.setattr(gpu_serialization, "gpu_execution_guard", observed_guard)
            async with guard(phase="peer"):
                # Another request owns this hook only through its guarded forward.
                with model.model.layers[0].register_forward_hook(lambda *_: None):
                    pending = asyncio.create_task(request("s", [7, 8], probe=True, _activation_directives=patch))
                    await asyncio.wait_for(queued.wait(), 2)
            probe = await pending
            with model.model.layers[0].register_forward_hook(lambda *_: None):
                hooked = await request("s", [7, 8], probe=True, _activation_directives=patch)
                assert hooked["metrics"]["probe_kv_mode"] == "stock"
        assert probe["status"] == "success", probe
        metrics = probe["metrics"]
        assert metrics["gpu_guard_prepare_ms"] >= 0 and metrics["gpu_guard_wait_ms"] > 0
        assert metrics["gpu_guard_scope_ms"] > 0
        assert metrics["gpu_guard_queue_latency_ms"] + 1e-6 >= (
            metrics["gpu_guard_prepare_ms"] + metrics["gpu_guard_wait_ms"])
        assert probe["metrics"]["probe_kv_mode"] == "layer_scratch"
        assert probe["metrics"]["activation_reads"] == [{"state_id": "row", "version": 0}]
        assert torch.equal(_logits(probe), _logits(stock))
        assert caches._sessions["s"].content_version == original
        assert torch.equal(_logits(await request("s", [7, 8])), _logits(await request("twin", [7, 8])))
    finally:
        harness.shutdown()
