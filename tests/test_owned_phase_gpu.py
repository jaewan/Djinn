"""Opt-in CUDA qualification of V1-owned placement transitions.

Real wire KV continuation and real persistent-state DMA; no performance claims.
"""
import asyncio
import os
import struct
import threading
import time
from contextlib import contextmanager

import pytest
import torch

from OSDI_Evaluation.resubmission_replay.dormancy.test_decode_cohort import fixture
from OSDI_Evaluation.resubmission_replay.dormancy.test_owned_decode_cohort import owned
from tests.test_cohort_semantic_wire import semantic_setup, wire_call
from tests.test_qos_batch_integration import until


pytestmark = [pytest.mark.asyncio, pytest.mark.skipif(
    os.environ.get('DJINN_TEST_COHORT_DEVICE') != 'cuda' or not torch.cuda.is_available(),
    reason='explicit CUDA owned-phase gate')]


async def phase_wire(port, session, phase):
    from djinn.core.secure_serializer import SecureSerializer
    from djinn.wire.transport.protocol import MessageType
    payload = SecureSerializer.serialize_request(dict(session_id=session, epoch=1, phase=phase))
    reader, writer = await asyncio.open_connection('127.0.0.1', port)
    try:
        writer.write(bytes([int(MessageType.SIGNAL_PHASE)]) + struct.pack('>Q', len(payload)) + payload)
        await writer.drain()
        await reader.readexactly(1)
        length = struct.unpack('>Q', await reader.readexactly(8))[0]
        return SecureSerializer.deserialize_response(await reader.readexactly(length))
    finally:
        writer.close()
        await writer.wait_closed()


def setup(owned, monkeypatch):
    from djinn.server.host_swap_pool_v2 import HostSwapPool
    from djinn.server.persistent_state_store import PersistentStateStore
    h, kv, model = semantic_setup(owned, monkeypatch, 'cuda')
    from djinn.server.flow_control import FlowController
    h.server.flow_controller = FlowController()
    monkeypatch.setattr('djinn.server.session_manager.get_session_manager', lambda: h.manager)
    monkeypatch.setenv('DJINN_CUDA_DECODE_COHORT', '0')
    pool = HostSwapPool(pool_size_gb=.01, host_budget=owned[-1])
    store = PersistentStateStore(device='cuda:0', host_capacity_bytes=1024**2,
                                 session_manager=h.manager, host_budget=owned[-1])
    monkeypatch.setattr('djinn.server.host_swap_pool_v2.get_swap_pool', lambda: pool)
    monkeypatch.setattr('djinn.server.host_swap_pool_v2._global_swap_pool', pool)
    monkeypatch.setattr('djinn.server.persistent_state_store.get_persistent_state_store', lambda: store)
    return h, kv, model, pool, store


@contextmanager
def state_request(h, store, sid):
    """Seed/inspect through the same exact-incarnation authority as V1 execution."""
    hold = h.manager.admit_request(sid, 1, 'test-state-access', time.monotonic() + 30)
    try:
        hold.grant_started()
        with store.request_scope(hold):
            yield
    finally:
        hold.release()


@pytest.mark.parametrize('refuse_host', [False, True])
async def test_wire_owned_phase_restores_kv_and_private_tensor_exactly(owned, monkeypatch, refuse_host):
    from djinn.server.hybrid_executor import run_generation_loop
    h, kv, model, pool, store = setup(owned, monkeypatch)
    listener = await asyncio.start_server(h.server._handle_connection, '127.0.0.1', 0)
    await h.start_cleanup_loop()
    try:
        port = listener.sockets[0].getsockname()[1]
        first = await wire_call(port, 'phase', torch.tensor([[1, 5, 8, 9]]), phase='prefill')
        assert first[2] == 'success'
        expected = torch.arange(128, device='cuda', dtype=torch.float32)
        with state_request(h, store, 'phase'):
            entry = store.persist(state_id='activation', session_id='phase', tensor=expected)
        state = kv._sessions['phase']
        version, history = state.content_version, state.token_ids.clone()
        suffix = torch.tensor([[first[1]['generation']['generated_ids'][-1]]], device='cuda')
        legacy = (state.kv_cache.to_legacy_cache() if hasattr(state.kv_cache, 'to_legacy_cache')
                  else state.kv_cache)
        with torch.no_grad():
            reference = run_generation_loop(model, {'input_ids': suffix,
                'past_key_values': legacy}, {'max_new_tokens': 3})
        if refuse_host:
            source = state.kv_cache
            with monkeypatch.context() as quota:
                # Exercise the real pool admission refusal, not a fake mover.
                quota.setattr(pool, 'pool_size_gb', 0)
                refused = await phase_wire(port, 'phase', 'IO_WAIT')
            assert pool.stats['swap_rejections_memory'] == 1
            assert refused['status'] == 'error' and refused['code'] == 'PHASE_TRANSITION_PARTIAL'
            assert 'action' not in refused
            assert refused['progress']['kv_action'] == 'park_refused'
            assert refused['progress']['kv_residency'] == 'resident'
            assert refused['progress']['kv_bytes'] == 0
            assert refused['progress']['persistent_state']['moved_bytes'] == expected.numel() * expected.element_size()
            assert state.kv_cache is source and not state.is_swapped
            assert state.content_version == version and torch.equal(state.token_ids, history)
            assert entry.device_tensor is None and entry.host_tensor is not None
            assert not h.manager.sessions['phase'].resource_borrows
        for phase in ('IO_WAIT', 'IO_WAIT', 'COMPUTE', 'COMPUTE'):
            result = await phase_wire(port, 'phase', phase)
            assert result['status'] == 'ok', result
            assert state.is_swapped == (phase == 'IO_WAIT')
            assert (entry.device_tensor is None) == (phase == 'IO_WAIT')
            assert state.content_version == version and torch.equal(state.token_ids, history)
            assert not h.manager.sessions['phase'].resource_borrows
        with state_request(h, store, 'phase'):
            torch.testing.assert_close(store.read(state_id='activation', session_id='phase'), expected.cpu(),
                                       rtol=0, atol=0)
        resumed = await wire_call(port, 'phase', suffix.cpu(), phase='decode')
        assert resumed[2] == 'success'
        assert resumed[1]['generation']['generated_ids'] == reference['generated_ids'].reshape(-1).tolist()
        torch.testing.assert_close(resumed[0], reference['logits'].cpu(), rtol=0, atol=0)
        closed = await h.server._handle_close_session(dict(session_id='phase', epoch=1))
        assert closed['status'] == 'success', closed
        assert not kv._sessions and not store._entries and not pool.swapped_sessions
        assert owned[-1].snapshot()['reserved_bytes'] == 0
    finally:
        listener.close()
        await listener.wait_closed()
        for sid in list(kv._sessions):
            await kv.close_session(sid)
        store.release_session('phase')
        pool.clear()
        await h.stop_cleanup_loop()


@pytest.mark.parametrize('withdrawal', ['cancel', 'close'])
async def test_owned_phase_retains_lease_until_actual_dma_completes(owned, monkeypatch, withdrawal):
    """Delay a real D2H copy; revocation may not release its source or owner."""
    h, kv, model, pool, store = setup(owned, monkeypatch)
    listener = await asyncio.start_server(h.server._handle_connection, '127.0.0.1', 0)
    await h.start_cleanup_loop()
    task = close = None
    completed = torch.cuda.Event()
    entered = threading.Event()
    copied = []
    try:
        port = listener.sockets[0].getsockname()[1]
        first = await wire_call(port, 'dma', torch.tensor([[1, 5, 8, 9]]), phase='prefill')
        assert first[2] == 'success'
        expected = torch.arange(128, device='cuda', dtype=torch.float32)
        with state_request(h, store, 'dma'):
            entry = store.persist(state_id='activation', session_id='dma', tensor=expected)
        torch.cuda.synchronize()

        def delayed_copy(source):
            # Only this leaf is instrumented. Storage, publication, phase owner,
            # cancellation and CLOSE remain their production implementations.
            host = torch.empty_like(source, device='cpu', pin_memory=True)
            stream = store._get_copy_stream()
            with torch.cuda.stream(stream):
                torch.cuda._sleep(500_000_000)
                host.copy_(source, non_blocking=True)
                source.record_stream(stream)
                completed.record(stream)
            copied.append(host)
            entered.set()
            completed.synchronize()
            return host

        monkeypatch.setattr(store, '_copy_to_host', delayed_copy)
        task = asyncio.create_task(h.server._handle_signal_phase(
            dict(session_id='dma', epoch=1, phase='IO_WAIT')))
        await until(lambda: entered.is_set() or task.done())
        assert entered.is_set(), await task
        assert not completed.query(), 'must overlap actual queued D2H work'
        lease = h.manager.sessions['dma']
        if withdrawal == 'cancel':
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
        else:
            close = asyncio.create_task(h.server._handle_close_session(dict(session_id='dma', epoch=1)))
            await until(lambda: lease.hard_revoked)
        assert not completed.query() and not task.done()
        assert lease.resource_borrows == 1 and entry.device_tensor is not None
        outcome = (await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 10))[0]
        assert completed.query()
        torch.testing.assert_close(copied[0], expected.cpu(), rtol=0, atol=0)
        if withdrawal == 'cancel':
            assert isinstance(outcome, asyncio.CancelledError), outcome
            assert not lease.resource_borrows
            close = asyncio.create_task(h.server._handle_close_session(dict(session_id='dma', epoch=1)))
        else:
            assert outcome['status'] == 'error', outcome
        assert (await asyncio.wait_for(close, 10))['status'] == 'success'
        assert not lease.resource_borrows and not store._entries and not kv._sessions
        assert not pool.swapped_sessions and owned[-1].snapshot()['reserved_bytes'] == 0
    finally:
        await asyncio.gather(*[t for t in (task, close) if t is not None], return_exceptions=True)
        listener.close()
        await listener.wait_closed()
        for sid in list(kv._sessions):
            await kv.close_session(sid)
        store.release_session('dma')
        pool.clear()
        await h.stop_cleanup_loop()


async def test_tiny_llama_public_v1_capture_phase_resume_is_exact(owned, monkeypatch):
    """One composed public lifecycle, rather than separately scoped leaf tests."""
    from transformers import LlamaConfig, LlamaForCausalLM
    from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
    from djinn.core.secure_serializer import SecureSerializer
    from djinn.server.continuation_contract import SCHEMA
    h, kv, _, pool, store = setup(owned, monkeypatch)
    cache = owned[1]
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(271)
        config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=64)
        config._attn_implementation = 'eager'
        model = LlamaForCausalLM(config).eval().cuda()
    model._djinn_placement_identity = cache._placements['fp']['identity']
    cache.models['fp'] = model
    cache._placements['fp']['model'] = model
    cache.get_model = lambda fp: model
    ids = torch.tensor([[1, 4, 9, 2, 8]])
    with torch.no_grad():
        expected = model(input_ids=ids.cuda(), use_cache=False).logits.cpu()
    listener = await asyncio.start_server(h.server._handle_connection, '127.0.0.1', 0)
    await h.start_cleanup_loop()
    port = listener.sockets[0].getsockname()[1]

    async def execute(inputs, continuation):
        payload = Codec.serialize_execute_request('fp', inputs, extra_metadata=dict(
            session_id='llama', epoch=1, execution_phase='generic',
            continuation=dict(schema=SCHEMA, **continuation)))
        reader, writer = await asyncio.open_connection('127.0.0.1', port)
        try:
            writer.write(bytes([6]) + struct.pack('>Q', len(payload)) + payload)
            await writer.drain()
            kind = (await reader.readexactly(1))[0]
            length = struct.unpack('>Q', await reader.readexactly(8))[0]
            data = await reader.readexactly(length)
            assert kind != 255, SecureSerializer.deserialize_response(data) if kind == 255 else kind
            result = Codec.deserialize_execute_response(data)
            assert result[2] == 'success', result
            return result
        finally:
            writer.close()
            await writer.wait_closed()

    try:
        captured = await execute({'input_ids': ids}, dict(op='capture', cut=0, role='recipient'))
        torch.testing.assert_close(captured[0], expected, rtol=0, atol=0)
        handle = captured[1]['continuation']['handle']
        assert store._entries and not h.manager.sessions['llama'].resource_borrows
        versions = {key: entry.version for key, entry in store._entries.items()}
        parked = await phase_wire(port, 'llama', 'IO_WAIT')
        assert parked['status'] == 'ok', parked
        assert all(entry.device_tensor is None and entry.host_tensor is not None
                   for entry in store._entries.values())
        restored = await phase_wire(port, 'llama', 'COMPUTE')
        assert restored['status'] == 'ok', restored
        resumed = await execute({}, dict(op='resume', handle=handle, update='identity'))
        torch.testing.assert_close(resumed[0], expected, rtol=0, atol=0)
        assert {key: entry.version for key, entry in store._entries.items()} == versions
        assert not h.manager.sessions['llama'].resource_borrows
        closed = await h.server._handle_close_session(dict(session_id='llama', epoch=1))
        assert closed['status'] == 'success', closed
        assert not store._entries and not store._continuation_executor._records
        assert owned[-1].snapshot()['reserved_bytes'] == 0
    finally:
        listener.close()
        await listener.wait_closed()
        executor = getattr(store, '_continuation_executor', None)
        if executor is not None:
            executor.release_session_metadata('llama')
        store.release_session('llama')
        pool.clear()
        await h.stop_cleanup_loop()
