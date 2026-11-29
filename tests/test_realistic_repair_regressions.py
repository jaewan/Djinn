"""Adversarial regressions for the realistic-pressure pilot.

These cover observable safety properties, including caches the model route must
not mutate in place without an ownership proof. All tensors here are on CPU.
"""
import gc
import weakref
from contextlib import nullcontext

import pytest
import torch
from transformers.cache_utils import DynamicCache

from djinn.server import kv_append
from djinn.server.gpu_reservation import GpuReservationController, GpuReservationRejected
from djinn.server.hybrid_executor import _end_cuda_allocator_window_mb
from djinn.server.server import _request_private_session_kv

MIB = 1024 ** 2


@pytest.fixture(autouse=True)
def append_enabled(monkeypatch):
    monkeypatch.setenv(kv_append.ENV, "4")


def prefix(value=1.0):
    result = kv_append.allocate_prefix((1, 1, 4, 2), torch.float32, "cpu")
    result.fill_(value)
    return result


def cache(key, value):
    result = DynamicCache()
    result.key_cache = [key]
    result.value_cache = [value]
    result._seen_tokens = key.shape[-2]
    return result


def update(candidate, key=2.0, value=9.0):
    return candidate.update(torch.full((1, 1, 1, 2), key),
                            torch.full((1, 1, 1, 2), value), 0)


def test_unqualified_aliased_cache_never_corrupts_key_or_value():
    shared = prefix()
    original = cache(shared, shared)
    try:
        candidate = _request_private_session_kv(original)
    except (TypeError, ValueError):
        return  # A typed refusal before an in-place write is also safe.
    key, value = update(candidate)
    assert torch.equal(key[:, :, -1], torch.full((1, 1, 2), 2.0))
    assert torch.equal(value[:, :, -1], torch.full((1, 1, 2), 9.0))
    assert original.key_cache[0].shape[-2] == 4


def test_two_unqualified_private_candidates_do_not_overwrite_each_other():
    original = cache(prefix(), prefix())
    first = _request_private_session_kv(original)
    second = _request_private_session_kv(original)
    first_key, _ = update(first, key=2.0)
    update(second, key=8.0)
    assert torch.equal(first_key[:, :, -1], torch.full((1, 1, 2), 2.0))


def test_unqualified_prefix_does_not_write_through_external_alias():
    shared = torch.full((1, 1, 8, 2), 17.0)
    original = cache(shared[:, :, :4, :], prefix())
    candidate = _request_private_session_kv(original)
    update(candidate)
    assert torch.equal(shared[:, :, 4:, :], torch.full((1, 1, 4, 2), 17.0))


def test_discarded_private_wrapper_and_tensor_do_not_require_cyclic_gc():
    gc.collect()
    gc.disable()
    try:
        key = torch.ones((1, 1, 4, 2))
        original = cache(key, torch.ones_like(key))
        candidate = _request_private_session_kv(original)
        wrapper_ref, tensor_ref = weakref.ref(candidate), weakref.ref(key)
        del candidate, original, key
        assert wrapper_ref() is None
        assert tensor_ref() is None
    finally:
        gc.enable()
        gc.collect()


def test_park_removes_residency_but_keeps_known_prefill_shape():
    controller = GpuReservationController()
    controller.observe_workspace_shape("prefill", 1, 1024, 1 * MIB)
    controller.observe_workspace_shape("prefill", 17, 1024, 128 * MIB)
    controller.observe_workspace_shape("decode", 1, 1024, 2 * MIB)
    controller.note_session_step("s", "prefill", 17, 1024)
    controller.session_released("s")
    assert controller.max_active_turn_workspace() == 0
    assert controller.turn_workspace("s", 1024) >= 128 * MIB


def test_unavailable_telemetry_does_not_become_a_zero_workspace_sample():
    controller = GpuReservationController()
    assert _end_cuda_allocator_window_mb(None) is None
    controller.observe_workspace_shape("decode", 1, 1024, None)
    assert controller.workspace_estimate("decode", 1, 1024) == controller.workspace_bytes("decode")


def test_persistent_growth_reserves_own_next_shape(monkeypatch):
    state = {"free": 2050 * MIB}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (state["free"], 5000 * MIB))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    controller = GpuReservationController(safety_margin_bytes=1000 * MIB)
    controller._observe_boundary = lambda *args, **kwargs: None
    controller.observe_workspace_shape("decode", 1, 1024, 50 * MIB)
    controller.observe_workspace_shape("decode", 1, 2048, 600 * MIB)
    controller.observe_workspace_shape("prefill", 1, 2048, 50 * MIB)
    controller.note_session_step("s", "decode", 1, 1024)
    controller.settle_reservations()                 # the next guarded entry
    assert controller.guaranteed("s") is not None
    # Admission ledger (matched7b FIX_PLAN C): a step that fits is admitted
    # even if it leaves this session's next turn unaffordable; the session
    # then leaves the guaranteed set (a typed state) instead of being refused
    # now for a speculative future turn. Its next step is an ordinary
    # acquisition, refused (typed) if it does not fit.
    with controller.reservation(phase="decode", required_bytes=50 * MIB,
                                persistent_bytes=1000 * MIB,
                                session_id="s", next_context=1025):
        state["free"] -= 1000 * MIB
    controller.note_session_step("s", "decode", 1, 2048)
    controller.settle_reservations()
    assert controller.guaranteed("s") is None              # 1,050 - 1,000 margin < 600
    with pytest.raises(GpuReservationRejected):
        with controller.reservation(phase="decode", required_bytes=600 * MIB,
                                    session_id="s"):
            pass


def test_unowned_spare_capacity_reserves_new_storage():
    # Spare capacity alone (an external buffer's prefix) never licenses a write.
    key_buffer, value_buffer = torch.zeros(1, 1, 8, 2), torch.zeros(1, 1, 8, 2)
    original = cache(key_buffer[:, :, :4], value_buffer[:, :, :4])
    candidate = _request_private_session_kv(original)
    estimated = kv_append.growth_bytes(candidate, 1)
    key, value = update(candidate)
    assert key.untyped_storage()._cdata != key_buffer.untyped_storage()._cdata
    assert value.untyped_storage()._cdata != value_buffer.untyped_storage()._cdata
    assert estimated >= sum(t.untyped_storage().nbytes() for t in (key, value))


def test_owned_proved_cache_appends_in_place_with_zero_forecast():
    original = cache(prefix(), prefix())
    candidate = _request_private_session_kv(original)
    assert kv_append.growth_bytes(candidate, 1) == 0
    before = candidate.key_cache[0].untyped_storage()._cdata
    key, _ = update(candidate)
    assert key.untyped_storage()._cdata == before
    assert original.key_cache[0].shape[-2] == 4


def test_fresh_llama_prefill_reserves_the_kv_that_will_be_created():
    from transformers import LlamaConfig, LlamaForCausalLM
    from djinn.server.server import _kv_new_buffer_bytes
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
    )).eval()
    with torch.no_grad():
        output = model(input_ids=torch.tensor([[2, 3, 4, 5]]), use_cache=True,
                       return_dict=True)
    actual = _kv_new_buffer_bytes(output, None)
    predicted = kv_append.growth_bytes(None, 4, model=model)
    assert actual > 0 and predicted >= actual


@pytest.mark.parametrize('owned', [True, False])
def test_generation_budget_accounts_for_all_requested_forwards(owned):
    if owned:
        original = cache(prefix(), prefix())
    else:
        original = cache(torch.ones(1, 1, 4, 2), torch.ones(1, 1, 4, 2))
    candidate = _request_private_session_kv(original)
    forecast = kv_append.growth_bytes(candidate, 1, generation_steps=6)
    held = list(original.key_cache + original.value_cache)   # pin storages: no id reuse
    seen, allocated = {t.untyped_storage()._cdata for t in held}, 0
    for _ in range(6):
        for tensor in update(candidate):
            storage = tensor.untyped_storage()
            if storage._cdata not in seen:
                seen.add(storage._cdata)
                held.append(tensor)
                allocated += storage.nbytes()
    assert forecast == allocated > 0


def test_pending_publication_reserves_headroom_but_failure_does_not_commit_shape():
    controller = GpuReservationController()
    controller.observe_workspace_shape('prefill', 1, 1024, 1 * MIB)
    controller.observe_workspace_shape('prefill', 17, 1024, 128 * MIB)
    controller.observe_workspace_shape('decode', 1, 1024, 2 * MIB)
    controller.note_session_step('s', 'prefill', 1, 1000)
    ticket = controller.begin_session_step('s', 'prefill', 17, 1024, 3 * MIB)
    assert controller.max_active_turn_workspace() >= 128 * MIB
    controller.abort_session_step(ticket)
    assert controller._session_shapes['s'] == (1, 1000)
    assert controller.turn_workspace('s', 1024) < 128 * MIB


def test_pending_publication_commit_and_close_are_identity_safe():
    controller = GpuReservationController()
    ticket = controller.begin_session_step('s', 'prefill', 17, 1024, 3 * MIB)
    assert controller.commit_session_step(ticket)
    assert controller._session_shapes['s'] == (17, 1024)
    next_ticket = controller.begin_session_step('s', 'decode', 1, 1025, 4 * MIB)
    controller.session_closed('s')
    assert not controller.commit_session_step(next_ticket)
    assert 's' not in controller._session_shapes
    assert controller.max_active_turn_workspace() == 0


def test_next_turn_headroom_includes_copy_on_write_kv():
    controller = GpuReservationController()
    controller.observe_workspace_shape('decode', 1, 1024, 10 * MIB)
    controller.observe_workspace_shape('prefill', 1, 1024, 20 * MIB)
    ticket = controller.begin_session_step('s', 'prefill', 1, 1024, 300 * MIB)
    controller.commit_session_step(ticket)
    assert controller.turn_workspace('s', 1024) >= 320 * MIB
    controller.session_released('s')
    assert controller.turn_workspace('s', 1024) >= 320 * MIB
    controller.note_session_resident('s', 1024)
    assert controller.max_active_turn_workspace() >= 320 * MIB


def test_managed_restore_refuses_changed_strides_even_on_valid_device(monkeypatch):
    import time
    from djinn.server import host_swap_pool_v2 as pools
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(pools, '_require_restore_device', lambda *_: None)
    pool = pools.HostSwapPool(pool_size_gb=0.01)
    source = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    mapping = pools.SwapMapping('s', source, source.numel() * source.element_size(), 0,
                                time.time(), 'tensor', managed=True, park_token=object())
    pool.swapped_sessions['s'] = mapping
    token = pool.begin_managed_restore('s')
    with pytest.raises(RuntimeError, match='layout|stride'):
        pool.validate_managed_restore('s', token, source.T.clone(memory_format=torch.preserve_format))
    pool.abort_managed_restore('s', token)
    assert pool.swapped_sessions['s'] is mapping


def test_unqualified_prefix_view_is_refused_before_park():
    from djinn.server import host_swap_pool_v2 as pools
    with pytest.raises(TypeError, match='prefix|storage|layout'):
        pools._require_independent_kv_storage(((prefix(), prefix()),))


def test_real_llama_aliased_cache_matches_independent_cache():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(7)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=128,
    )).eval()
    with torch.no_grad():
        initial = model(input_ids=torch.tensor([[2, 3, 4, 5]]), use_cache=True)
        first_key = initial.past_key_values[0][0]

        def copy_prefix():
            item = kv_append.allocate_prefix(tuple(first_key.shape), first_key.dtype, 'cpu')
            item.copy_(first_key)
            return item

        independent = cache(copy_prefix(), copy_prefix())
        shared = copy_prefix()
        aliased = cache(shared, shared)
        out_a = model(input_ids=torch.tensor([[6]]),
                      past_key_values=_request_private_session_kv(independent), use_cache=True)
        out_b = model(input_ids=torch.tensor([[6]]),
                      past_key_values=_request_private_session_kv(aliased), use_cache=True)
    assert torch.equal(out_a.logits, out_b.logits)
    assert torch.equal(out_a.past_key_values.key_cache[0], out_b.past_key_values.key_cache[0])


@pytest.mark.asyncio
@pytest.mark.parametrize('publication_succeeds', [False, True, None])
async def test_real_server_keeps_publication_pending_then_commits_or_aborts(monkeypatch, publication_succeeds):
    import asyncio
    import contextlib
    from types import SimpleNamespace
    from djinn.server import gpu_reservation
    from djinn.server import hybrid_executor as executor_module
    from djinn.server import model_cache_v23 as model_cache_module
    from djinn.server import server as server_module
    from djinn.server.multi_tenant import kv_session_manager as kv_module
    from tests.request_lifetime_harness import build_harness

    harness = build_harness(monkeypatch)
    monkeypatch.setenv('DJINN_REQUEST_LIFETIME_V1', '0')
    server = harness.server
    server.capabilities = None
    server._estimate_vram_usage = lambda *_: 0.01
    manager = kv_module.KVSessionManager()
    manager._move_structure_to_device = lambda data, device: data
    monkeypatch.setattr(kv_module, '_global_kv_session_manager', manager)
    monkeypatch.setattr(kv_module, 'get_kv_session_manager', lambda: manager)
    monkeypatch.setattr(server_module, 'get_kv_session_manager', lambda: manager, raising=False)
    controller = GpuReservationController()
    monkeypatch.setattr(gpu_reservation, 'get_gpu_reservation_controller', lambda: controller)

    class ModelCache:
        def get_model(self, fingerprint):
            return object()

        @contextlib.contextmanager
        def placement_lease(self, fingerprint, expected_model=None):
            yield

    class Executor:
        async def execute_with_lazy_outputs(self, **kwargs):
            value = torch.ones(1, 2, 4, 4)
            return ({'past_key_values': ((value, value.clone()),)},
                    SimpleNamespace(memory_peak_mb=0.0, duration_ms=0.0))

    monkeypatch.setattr(model_cache_module, 'get_model_cache_v23', lambda: ModelCache())
    monkeypatch.setattr(server_module, 'get_model_cache_v23', lambda: ModelCache(), raising=False)
    monkeypatch.setattr(executor_module, 'get_hybrid_executor', lambda: Executor())
    monkeypatch.setattr(server_module, 'get_hybrid_executor', lambda: Executor(), raising=False)
    monkeypatch.setattr(server_module, 'get_vmu', lambda: SimpleNamespace(get_stats=lambda: {}), raising=False)
    entered, release = asyncio.Event(), asyncio.Event()
    original_update = manager.update_kv

    async def paused_update(*args, **kwargs):
        entered.set()
        await release.wait()
        if not publication_succeeds:
            raise RuntimeError('injected publication failure')
        return await original_update(*args, **kwargs)

    monkeypatch.setattr(manager, 'update_kv', paused_update)
    task = asyncio.create_task(server._execute_model_impl({
        'session_id': 'pending', '_session_id': 'pending', 'fingerprint': 'fp',
        'inputs': {'input_ids': torch.tensor([[1, 2, 3, 4]])},
        '_execution_phase': 'llm_prefill',
    }))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        assert 'pending' not in controller._session_shapes
        assert len(controller._pending_steps) == 1
        next_kv_bytes = next(iter(controller._pending_steps.values()))[2]
        # A same-sized follow-up prefill copies a complete eight-token image.
        assert next_kv_bytes >= 2 * 1 * 2 * 8 * 4 * 4
        assert controller.max_active_turn_workspace() > 0
        if publication_succeeds is None:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
        else:
            release.set()
            await asyncio.wait_for(task, 5)
        assert not controller._pending_steps
        if publication_succeeds is True:
            assert controller._session_shapes['pending'] == (4, 4)
        else:
            assert 'pending' not in controller._session_shapes
    finally:
        release.set()
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        harness.shutdown()


@pytest.mark.parametrize('chunk', ['0', '4'])
def test_restore_estimate_matches_actual_strided_allocation_and_context(monkeypatch, chunk):
    import time
    from djinn.server import host_swap_pool_v2 as pools
    monkeypatch.setenv(kv_append.ENV, chunk)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    pool = pools.HostSwapPool(pool_size_gb=0.01)
    key = torch.zeros(1, 2, 5, 3)
    value = torch.zeros_like(key)
    size = key.untyped_storage().nbytes() + value.untyped_storage().nbytes()
    pool.swapped_sessions['s'] = pools.SwapMapping('s', ((key, value),), size, 0,
                                                   time.time(), 'tuple')
    assert pool.restore_device_bytes('s') == (size, 5)


def test_refusal_reports_the_effective_requirement_not_a_double_count(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda *_: (499, 1000))
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda, 'device', lambda *_: nullcontext())
    controller = GpuReservationController(safety_margin_bytes=0)
    with pytest.raises(GpuReservationRejected) as captured:
        with controller.reservation(phase='restore', required_bytes=100,
                                    persistent_bytes=200, own_turn_workspace=300):
            pass
    assert captured.value.required_bytes == 500  # 200 + max(100, 300)


def test_decode_keeps_prefill_forecast_across_park_until_close():
    controller = GpuReservationController()
    controller.note_session_step('s', 'prefill', 17, 1024)
    assert controller.next_prefill_tokens('s', 'decode', 1) == 17
    controller.session_released('s')
    assert controller.next_prefill_tokens('s', 'decode', 1) == 17
    controller.session_closed('s')
    assert controller.next_prefill_tokens('s', 'decode', 1) == 1


def test_real_llama_multistep_generation_fits_the_kv_forecast():
    from transformers import LlamaConfig, LlamaForCausalLM
    from djinn.server.hybrid_executor import run_generation_loop
    torch.manual_seed(19)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=128,
    )).eval()
    with torch.no_grad():
        initial = model(input_ids=torch.tensor([[2, 3, 4, 5]]), use_cache=True)
        original = initial.past_key_values
        prediction = kv_append.growth_bytes(original, 1, generation_steps=3)
        result = run_generation_loop(model, {
            'input_ids': torch.tensor([[6]]),
            'past_key_values': _request_private_session_kv(original),
        }, {'max_new_tokens': 3})
    assert result['generated_token_count'] == 3
    assert kv_append.kv_tokens(result['past_key_values']) == 7
    assert kv_append.kv_tokens(original) == 4
    assert prediction >= kv_append.resident_bytes_of(result['past_key_values']) > 0
