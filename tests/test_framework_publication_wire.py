"""Production native forward issues a completed-state receipt over real framing."""
import asyncio
import os

import pytest
import torch

from tests.test_cohort_semantic_wire import semantic_setup, wire_call
from OSDI_Evaluation.resubmission_replay.dormancy.test_decode_cohort import fixture
from OSDI_Evaluation.resubmission_replay.dormancy.test_owned_decode_cohort import owned


@pytest.mark.asyncio
@pytest.mark.parametrize("offloop", [False, True])
async def test_native_wire_prefill_publishes_completed_exact_version(owned, monkeypatch, offloop):
    device = os.environ.get('DJINN_TEST_COHORT_DEVICE', 'cpu')
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('explicit CUDA gate unavailable')
    h, kv, model = semantic_setup(owned, monkeypatch, device)
    if offloop:
        monkeypatch.setenv('DJINN_OFFLOOP_MODEL_LAUNCH', '1')
        monkeypatch.setenv('DJINN_OFFLOOP_QWEN2_PROJECTION', '1')
        monkeypatch.setenv('DJINN_ENABLE_RING_TURNOVER', '1')
        monkeypatch.setenv('DJINN_RING_TURNOVER_ALLOWED_MODELS', 'wire-control')
        model.config._name_or_path = 'wire-control'
        model.config._commit_hash = 'a' * 40
    observed = []
    update = kv.update_kv

    async def inspect(session_id, value, **kwargs):
        receipt = kwargs.get('completed_state')
        identity = kwargs.get('expected_identity')
        assert receipt is not None and receipt.identity is identity
        assert receipt.payload is value
        assert identity.instance is kv._sessions[session_id]
        assert identity.version == kv._sessions[session_id].content_version
        observed.append(identity.version)
        return await update(session_id, value, **kwargs)

    monkeypatch.setattr(kv, 'update_kv', inspect)
    listener = await asyncio.start_server(h.server._handle_connection, '127.0.0.1', 0)
    await h.start_cleanup_loop()
    try:
        port = listener.sockets[0].getsockname()[1]
        response = await wire_call(port, 'proof', torch.tensor([[1, 5, 8, 9]]), phase='prefill',
                                   projection='qwen2_last_position_v1' if offloop else 'full')
        assert response[2] == 'success', response
        assert observed == [0]
        assert kv._sessions['proof'].content_version == 1
        closed = await h.server._handle_close_session({'session_id': 'proof', 'epoch': 1})
        assert closed['status'] == 'success', closed
        assert not kv._sessions
        assert owned[-1].snapshot()['reserved_bytes'] == 0
    finally:
        listener.close()
        await listener.wait_closed()
        for session in list(kv._sessions):
            await kv.close_session(session)
        await h.stop_cleanup_loop()


@pytest.mark.asyncio
async def test_cuda_restored_cache_survives_wire_deadline_and_retry(owned, monkeypatch):
    """Real D2H/H2D, then deadline at the first appended token, then continuation."""
    if os.environ.get('DJINN_TEST_COHORT_DEVICE') != 'cuda' or not torch.cuda.is_available():
        pytest.skip('explicit CUDA restored-cache deadline gate')
    from transformers.cache_utils import DynamicCache
    from djinn.server.host_swap_pool_v2 import HostSwapPool
    from djinn.server.hybrid_executor import run_generation_loop
    from djinn.server.multi_tenant.kv_session_manager import kv_seq_length

    h, kv, model = semantic_setup(owned, monkeypatch, 'cuda')
    monkeypatch.setenv('DJINN_CPU_DECODE_COHORT', '0')
    monkeypatch.setenv('DJINN_CUDA_DECODE_COHORT', '0')
    pool = HostSwapPool(pool_size_gb=.01, host_budget=owned[-1])
    monkeypatch.setattr('djinn.server.host_swap_pool_v2.get_swap_pool', lambda: pool)
    listener = await asyncio.start_server(h.server._handle_connection, '127.0.0.1', 0)
    await h.start_cleanup_loop()
    hook = None
    try:
        port = listener.sockets[0].getsockname()[1]
        first = await wire_call(port, 'retry', torch.tensor([[1, 5, 8, 9]]), phase='prefill')
        assert first[2] == 'success'
        assert await kv.evict_kv_to_host('retry') > 0
        assert kv._sessions['retry'].is_swapped
        assert await kv.restore_kv_from_host('retry') > 0
        state = kv._sessions['retry']
        old, history, version = state.kv_cache, state.token_ids.clone(), state.content_version
        assert type(old) is DynamicCache and kv_seq_length(old) == 6
        old_values = [(key.clone(), value.clone()) for key, value in old.to_legacy_cache()]
        suffix = torch.tensor([[first[1]['generation']['generated_ids'][-1]]])
        with torch.no_grad():
            reference = run_generation_loop(model, {'input_ids': suffix.cuda(),
                'past_key_values': old.to_legacy_cache()}, {'max_new_tokens': 3})
        revoked = []

        def deadline_after_first_forward(_model, _args, output):
            assert output.past_key_values is not old
            assert kv_seq_length(output.past_key_values) == 7
            assert kv_seq_length(old) == 6
            record = next(record for record in h.server._v1_requests.values()
                          if record.hold.lease.session_id == 'retry')
            revoked.append(record)
            # Invoke the actual deadline callback at a deterministic boundary;
            # no wall-clock race or replacement generation-loop callback.
            h.server._on_v1_deadline(record)

        hook = model.register_forward_hook(deadline_after_first_forward)
        try:
            refused = await wire_call(port, 'retry', suffix, phase='decode')
        except AssertionError as exc:
            assert 'REQUEST_DEADLINE_EXCEEDED' in str(exc)
        else:
            assert refused[2] == 'error' and 'deadline' in str(refused).lower()
        hook.remove()
        hook = None
        assert len(revoked) == 1 and revoked[0].hold.released
        assert state.kv_cache is old and state.content_version == version
        assert torch.equal(state.token_ids, history) and kv_seq_length(old) == 6
        for (key, value), (expected_key, expected_value) in zip(old.to_legacy_cache(), old_values):
            assert torch.equal(key, expected_key) and torch.equal(value, expected_value)
        retried = await wire_call(port, 'retry', suffix, phase='decode')
        assert retried[2] == 'success'
        assert retried[1]['generation']['generated_ids'] == reference['generated_ids'].reshape(-1).tolist()
        torch.testing.assert_close(retried[0], reference['logits'].cpu(), rtol=0, atol=0)
        assert state.content_version == version + 1
        assert not h.manager.sessions['retry'].resource_borrows
        closed = await h.server._handle_close_session({'session_id': 'retry', 'epoch': 1})
        assert closed['status'] == 'success'
        assert not kv._sessions and not pool.swapped_sessions
        assert owned[-1].snapshot()['reserved_bytes'] == 0
    finally:
        if hook is not None:
            hook.remove()
        listener.close()
        await listener.wait_closed()
        for session in list(kv._sessions):
            await kv.close_session(session)
        pool.clear()
        await h.stop_cleanup_loop()

@pytest.mark.asyncio
async def test_projected_offloop_close_retains_arena_until_cuda_completion(owned, monkeypatch):
    if os.environ.get('DJINN_TEST_COHORT_DEVICE') != 'cuda':
        pytest.skip('explicit CUDA lifecycle gate')
    import threading
    from tests.test_qos_batch_integration import until
    h, kv, model = semantic_setup(owned, monkeypatch, 'cuda')
    monkeypatch.setenv('DJINN_OFFLOOP_MODEL_LAUNCH', '1')
    monkeypatch.setenv('DJINN_OFFLOOP_QWEN2_PROJECTION', '1')
    monkeypatch.setenv('DJINN_ENABLE_RING_TURNOVER', '1')
    monkeypatch.setenv('DJINN_RING_TURNOVER_ALLOWED_MODELS', 'wire-control')
    monkeypatch.setenv('DJINN_CUDA_DECODE_COHORT', '0')
    model.config._name_or_path = 'wire-control'
    model.config._commit_hash = 'a' * 40
    listener = await asyncio.start_server(h.server._handle_connection, '127.0.0.1', 0)
    await h.start_cleanup_loop()
    port = listener.sockets[0].getsockname()[1]
    task = close = hook = None
    try:
        first = await wire_call(port, 'owned', torch.tensor([[1, 5, 8, 9]]),
                                phase='prefill', projection='qwen2_last_position_v1')
        assert first[2] == 'success'
        offset = h.vmu.data_segment.allocate_session_data('owned', 16)
        view = h.vmu.get_session_data_view('owned', offset, 16, torch.float32)
        view.fill_(73)
        torch.cuda.synchronize()
        arena = h.vmu.data_segment.sessions['owned']
        entered = threading.Event()
        event = torch.cuda.Event()
        reads = []

        def delay(_module, _args):
            if not entered.is_set():
                torch.cuda._sleep(500_000_000)
                reads.append(view.clone())
                event.record()
                entered.set()

        hook = model.register_forward_pre_hook(delay)
        task = asyncio.create_task(wire_call(port, 'owned',
            torch.tensor([[first[1]['generation']['generated_ids'][-1]]]),
            phase='decode', projection='qwen2_last_position_v1'))
        await until(entered.is_set)
        assert not event.query(), 'must overlap real CUDA work'
        lease = h.manager.sessions['owned']
        close = asyncio.create_task(h.server._handle_close_session({'session_id': 'owned', 'epoch': 1}))
        await until(lambda: lease.hard_revoked)
        assert not event.query() and not close.done()
        assert lease.resource_borrows and h.vmu.data_segment.sessions['owned'] is arena
        result = (await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10))[0]
        assert isinstance(result, AssertionError) or result[2] == 'error', result
        assert (await asyncio.wait_for(close, 10))['status'] == 'success'
        assert event.query() and not lease.resource_borrows
        assert 'owned' not in kv._sessions
        assert 'owned' not in h.vmu.data_segment.sessions
        assert torch.equal(reads[0].cpu(), torch.full((4,), 73.))
        assert (await h.server.tenant_resource_policy.get_current_usage('default'))['vram_used_gb'] == pytest.approx(0)
    finally:
        if hook is not None:
            hook.remove()
        await asyncio.gather(*[t for t in (task, close) if t is not None], return_exceptions=True)
        listener.close()
        await listener.wait_closed()
        for session in list(kv._sessions):
            await kv.close_session(session)
        await h.stop_cleanup_loop()
