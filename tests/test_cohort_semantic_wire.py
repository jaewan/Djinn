"""Actual loopback framing/serializer, server V1 handler and semantic KV path.

CPU defaults use a controlled VMU/registration setup. The opt-in CUDA run uses
real segmented VMU storage and real model kernels; registration is still seeded
locally, not downloaded or claimed as a model-registration qualification.
"""
import asyncio
import os
import struct
import threading
from types import SimpleNamespace

import pytest
import torch

from OSDI_Evaluation.resubmission_replay.dormancy.test_decode_cohort import fixture
from OSDI_Evaluation.resubmission_replay.dormancy.test_owned_decode_cohort import owned
from tests.test_qos_batch_integration import prepare_public
from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
from djinn.server.hybrid_executor import HybridExecutor, run_generation_loop
from djinn.server.multi_tenant.kv_session_manager import KVSessionManager, kv_seq_length


async def wire_call(port, session, ids, *, phase, projection='full', epoch=1, fingerprint='fp'):
    payload = Codec.serialize_execute_request(fingerprint, {'input_ids': ids.cpu()},
        extra_metadata={'session_id': session, 'epoch': epoch, 'execution_phase': phase,
                        'use_generate': True, 'max_new_tokens': 3,
                        'generation_response': True, 'generation_projection': projection,
                        'exactness': 'tolerance'})  # batched decode is the tolerance tier
    reader, writer = await asyncio.open_connection('127.0.0.1', port)
    try:
        writer.write(bytes([6]) + struct.pack('>Q', len(payload)) + payload)
        await writer.drain()
        kind = (await reader.readexactly(1))[0]
        length = struct.unpack('>Q', await reader.readexactly(8))[0]
        response = await reader.readexactly(length)
        if kind == 255:
            from djinn.core.secure_serializer import SecureSerializer
            raise AssertionError(SecureSerializer.deserialize_response(response))
        return Codec.deserialize_execute_response(response)
    finally:
        writer.close()
        await writer.wait_closed()


def semantic_setup(owned, monkeypatch, device):
    h, _ = prepare_public(owned, monkeypatch)
    _, cache, model, _, budget = owned
    import djinn.server.server as server_module
    import djinn.server.hybrid_executor as hybrid
    import djinn.server.multi_tenant.kv_session_manager as kv_module
    import djinn.backend.runtime.unified_vmu as vmus
    monkeypatch.setenv('DJINN_OFFLOOP_MODEL_LAUNCH', '0')
    monkeypatch.setenv('DJINN_CUDA_DECODE_COHORT', '1' if device == 'cuda' else '0')
    monkeypatch.setenv('DJINN_COHORT_WORKSPACE_BYTES', str(1024**2))
    if device == 'cuda':
        from djinn.config import VmuConfig
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        h.vmu = vmus.UnifiedVMU(vmu_config=VmuConfig(
            os_reserve_gb=total-.25, min_viable_vmu_gb=.1, default_session_arena_mb=1))
        h.manager.vmu = h.vmu
        cache.vmu = h.vmu
        model.to('cuda')
    else:
        h.vmu.device = torch.device('cpu')
        h.vmu.reset_stack = lambda: None
        h.vmu.lock = threading.RLock()
        from collections import defaultdict
        h.vmu.get_stats = lambda: defaultdict(int, vmu_total_capacity_mb=1)

    monkeypatch.setattr(vmus, 'get_vmu', lambda: h.vmu)
    monkeypatch.setattr(server_module, 'get_vmu', lambda: h.vmu)
    kv = KVSessionManager()
    monkeypatch.setattr(kv_module, '_global_kv_session_manager', kv)
    monkeypatch.setattr(kv_module, 'get_kv_session_manager', lambda: kv)
    monkeypatch.setattr(server_module, 'get_kv_session_manager', lambda: kv)
    h.kv = kv
    executor = HybridExecutor(h.vmu, None)
    monkeypatch.setattr(hybrid, 'get_hybrid_executor', lambda: executor)
    del h.server._cpu_decode_coordinator  # exercise production construction/options
    h.server.capabilities = SimpleNamespace(gpu_indices=[0])
    return h, kv, model


@pytest.mark.asyncio
@pytest.mark.parametrize('projection', ['full', 'qwen2_last_position_v1'])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16])
@pytest.mark.parametrize('suffix_length', [1, 9])
async def test_two_turns_over_wire_keep_server_kv_and_match_native(owned, monkeypatch, projection, dtype, suffix_length):
    device = os.environ.get('DJINN_TEST_COHORT_DEVICE', 'cpu')
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA hardware gate explicitly requested but unavailable')
    h, kv, model = semantic_setup(owned, monkeypatch, device)
    model.to(dtype=dtype)
    monkeypatch.setenv('DJINN_COHORT_MAX_PENDING_TOKENS', '32')
    prompts = [torch.tensor([[1,5,8,9]]), torch.tensor([[2,7,4,6]])]
    refs = [run_generation_loop(model, {'input_ids': p.to(device)}, {'max_new_tokens': 3})
            for p in prompts]
    listener = await asyncio.start_server(h.server._handle_connection, '127.0.0.1', 0)
    port = listener.sockets[0].getsockname()[1]
    await h.start_cleanup_loop()
    try:
        first = await asyncio.gather(*(wire_call(port, str(i), p, phase='prefill', projection=projection)
                                       for i,p in enumerate(prompts)))
        assert all(r[2] == 'success' for r in first), first
        assert len(kv._sessions) == 2
        for i, (response, reference) in enumerate(zip(first,refs)):
            assert response[1]['generation']['generated_ids'] == reference['generated_ids'].reshape(-1).tolist()
            assert kv_seq_length(kv._sessions[str(i)].kv_cache) == 6
        for reference in refs:
            reference['pending_suffix'] = torch.cat((reference['pending_suffix'],
                torch.full((1, suffix_length - 1), 3, dtype=torch.long, device=device)), dim=1)
        second_refs = [run_generation_loop(model,
                       {'input_ids': r['pending_suffix'], 'past_key_values': r['past_key_values']},
                       {'max_new_tokens': 3}) for r in refs]
        second = await asyncio.gather(*(wire_call(port, str(i), r['pending_suffix'],
                          phase='decode', projection=projection) for i,r in enumerate(refs)))
        assert all(r[2] == 'success' for r in second), second
        assert h.server._cpu_decode_coordinator.batch_sizes == [2]
        for i,(response, reference) in enumerate(zip(second,second_refs)):
            assert response[1]['generation']['generated_ids'] == reference['generated_ids'].reshape(-1).tolist()
            torch.testing.assert_close(response[0], reference['logits'].cpu(), rtol=1e-3 if dtype == torch.float16 else 1e-4,
                                       atol=2e-4 if dtype == torch.float16 else 1e-5)
            assert kv_seq_length(kv._sessions[str(i)].kv_cache) == 8 + suffix_length
            state = kv._sessions[str(i)]
            assert state._publication_lease is h.manager.sessions[str(i)]
            assert state.retained_charge is not None
        # No nested KV was serialized in either request or response.
        assert all(torch.is_tensor(r[0]) for r in first + second)
        assert all(not s.resource_borrows for s in h.manager.sessions.values())
        for i in range(2):
            result = await h.server._handle_close_session({'session_id': str(i), 'epoch': 1})
            assert result['status'] == 'success', result
        assert not kv._sessions
        assert (await h.server.tenant_resource_policy.get_current_usage('default'))['vram_used_gb'] == pytest.approx(0)
        assert owned[-1].snapshot()['reserved_bytes'] == 0
    finally:
        listener.close()
        await listener.wait_closed()
        for session in list(kv._sessions):
            await kv.close_session(session)
        await h.stop_cleanup_loop()


@pytest.mark.asyncio
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16])
async def test_cuda_close_waits_for_actual_outstanding_device_work(owned, monkeypatch, dtype):
    if os.environ.get('DJINN_TEST_COHORT_DEVICE') != 'cuda':
        pytest.skip('explicit CUDA lifecycle gate')
    h, kv, model = semantic_setup(owned, monkeypatch, 'cuda')
    model.to(dtype=dtype)
    listener = await asyncio.start_server(h.server._handle_connection, '127.0.0.1', 0)
    port = listener.sockets[0].getsockname()[1]
    await h.start_cleanup_loop()
    hook = None
    tasks = []
    try:
        first = await asyncio.gather(*(wire_call(port, str(i), torch.tensor([[1,5,8,9]]),
                                                phase='prefill') for i in range(2)))
        assert all(r[2] == 'success' for r in first)
        original_logits = first[0][0].clone()
        offset = h.vmu.data_segment.allocate_session_data('0', 16)
        arena_view = h.vmu.get_session_data_view('0', offset, 16, torch.float32)
        arena_view.fill_(73)
        torch.cuda.synchronize()
        observed = {}
        entered = threading.Event()
        event = torch.cuda.Event()
        def queue_delay(module, args):
            if not entered.is_set():
                torch.cuda._sleep(500_000_000)
                observed['arena_read'] = arena_view.clone()
                event.record()
                entered.set()
        hook = model.register_forward_pre_hook(queue_delay)
        tasks = [asyncio.create_task(wire_call(port, str(i),
                    torch.tensor([[first[i][1]['generation']['generated_ids'][-1]]]),
                    phase='decode')) for i in range(2)]
        from tests.test_qos_batch_integration import until
        await until(entered.is_set)
        assert not event.query(), 'gate did not overlap real outstanding CUDA work'
        lease = h.manager.sessions['0']
        arena = h.vmu.data_segment.sessions['0']
        close = asyncio.create_task(h.server._handle_close_session({'session_id': '0', 'epoch': 1}))
        await until(lambda: lease.hard_revoked)
        assert not event.query(), 'revocation missed the outstanding-work window'
        assert not close.done() and lease.resource_borrows == 1
        assert h.vmu.data_segment.sessions['0'] is arena
        responses = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 10)
        assert event.query()
        assert (await asyncio.wait_for(close, 10))['status'] == 'success'
        assert all(isinstance(r, AssertionError) or r[2] == 'error' for r in responses), responses
        assert '0' not in kv._sessions
        assert '0' not in h.vmu.data_segment.sessions
        assert kv_seq_length(kv._sessions['1'].kv_cache) == 6
        assert not lease.resource_borrows
        assert torch.equal(observed['arena_read'].cpu(), torch.full((4,), 73.))
        # Reuse the reclaimed physical range under a NEW incarnation only
        # after the outstanding read has completed. CPU responses stay owned.
        reopened = await wire_call(port, '0', torch.tensor([[1,5,8,9]]), phase='prefill', epoch=2)
        assert reopened[2] == 'success'
        assert h.vmu.data_segment.sessions['0'].base_offset == arena.base_offset
        reused = h.vmu.get_session_data_view('0', offset, 16, torch.float32)
        reused.zero_()
        torch.cuda.synchronize()
        assert torch.equal(first[0][0], original_logits)
        assert (await h.server._handle_close_session({'session_id':'0','epoch':2}))['status'] == 'success'
        await h.server._handle_close_session({'session_id': '1', 'epoch': 1})
        assert (await h.server.tenant_resource_policy.get_current_usage('default'))['vram_used_gb'] == pytest.approx(0)
        assert owned[-1].snapshot()['reserved_bytes'] == 0
    finally:
        if hook is not None:
            hook.remove()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        listener.close()
        await listener.wait_closed()
        for session in list(kv._sessions):
            await kv.close_session(session)
        await h.stop_cleanup_loop()


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['quota', 'identity'])
async def test_semantic_rejection_preserves_previous_kv(owned, monkeypatch, failure):
    h, kv, model = semantic_setup(owned, monkeypatch, 'cpu')
    listener = await asyncio.start_server(h.server._handle_connection, '127.0.0.1', 0)
    port = listener.sockets[0].getsockname()[1]
    await h.start_cleanup_loop()
    try:
        first = await wire_call(port, '0', torch.tensor([[1,5,8,9]]), phase='prefill')
        assert first[2] == 'success'
        old = kv._sessions['0'].kv_cache
        charge = kv._sessions['0'].retained_charge
        if failure == 'quota':
            from djinn.server.kv_retention_charge import KVRetentionCharge
            async def refuse(*args, **kwargs):
                raise MemoryError('injected retention quota refusal')
            monkeypatch.setattr(KVRetentionCharge, 'acquire', refuse)
        else:
            kv._sessions['0']._v1_model_owner = ('different-model', 'default')
        try:
            response = await wire_call(port, '0', torch.tensor([[first[1]['generation']['generated_ids'][-1]]]), phase='decode')
            assert response[2] == 'error', response
        except AssertionError as exc:
            assert ('KV_PUBLICATION_REFUSED' if failure == 'quota' else 'KV_OWNER_MISMATCH') in str(exc)
        assert kv._sessions['0'].kv_cache is old
        assert kv._sessions['0'].retained_charge is charge
        assert kv_seq_length(old) == 6
        await h.server._handle_close_session({'session_id':'0','epoch':1})
        assert owned[-1].snapshot()['reserved_bytes'] == 0
    finally:
        listener.close()
        await listener.wait_closed()
        for session in list(kv._sessions):
            await kv.close_session(session)
        await h.stop_cleanup_loop()
