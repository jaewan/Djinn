"""Bounded continuation admission and request-owned capture rollback.

Uses actual tiny Llama capture/store with the real V1 parent. GPU completion and
real HybridExecutor binding are qualified separately by the hardware packet.
"""
import asyncio
import time

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

import djinn.server.continuation_executor as continuation_module
from djinn.server.continuation_contract import SCHEMA
from djinn.server.continuation_executor import ContinuationExecutor
from djinn.server.persistent_state_store import PersistentStateStore
from tests.request_lifetime_harness import build_harness


def request(op='capture'):
    operation = {'schema': SCHEMA, 'op': op}
    if op == 'capture':
        operation.update(cut=0, role='recipient')
    elif op == 'resume':
        operation.update(handle={'schema': SCHEMA, 'id': 'saved'}, update='identity')
    return {'session_id': 's', 'epoch': 1, 'fingerprint': 'fp', 'inputs': {},
            '_continuation': operation, '_request_id': 'capture'}


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.setenv('DJINN_OFFLOOP_MODEL_LAUNCH', '0')
    value = build_harness(monkeypatch)
    yield value
    value.shutdown()


@pytest.mark.parametrize('op', ['forward', 'capture', 'resume'])
def test_v1_accepts_bounded_continuation(harness, op):
    assert harness.server._validate_v1_request(request(op)) == ('s', 1, None)


@pytest.mark.parametrize('field,value', [('_stage', 'encoder'),
    ('_activation_directives', {}), ('_execution_phase', 'decode'),
    ('use_generate', True), ('_generation_params', {'max_new_tokens': 2})])
def test_v1_refuses_mixed_protocol_before_admission(harness, field, value):
    payload = request()
    payload[field] = value
    assert harness.server._validate_v1_request(payload)[2]['code'] == 'REQUEST_LIFETIME_UNSUPPORTED'
    assert not harness.manager.sessions


def test_v1_refuses_advanced_head_capture(harness):
    payload = request()
    payload['_continuation'] = {'schema': SCHEMA, 'op': 'capture_heads',
                                'role': 'recipient', 'layers': [0]}
    assert harness.server._validate_v1_request(payload)[2]['code'] == 'REQUEST_LIFETIME_UNSUPPORTED'


@pytest.mark.asyncio
@pytest.mark.parametrize('outcome', ['success', 'deadline', 'cancel', 'output_refused', 'repeated_cancel'])
async def test_new_capture_custody_survives_until_request_outcome(harness, monkeypatch, outcome):
    config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1)
    config._attn_implementation = 'eager'
    model = LlamaForCausalLM(config).eval()
    store = PersistentStateStore(device='cpu', host_capacity_bytes=1024**2,
                                 session_manager=harness.manager)
    executor = ContinuationExecutor(store)
    monkeypatch.setattr(continuation_module, 'get_continuation_executor', lambda: executor)
    captures = []
    captured = asyncio.Event()

    async def execute(payload):
        with torch.no_grad():
            output, meta = executor.execute(model, {'input_ids': torch.tensor([[1, 2, 3]])},
                owner='s', fingerprint='fp', request=payload['_continuation'],
                request_hold=payload['_v1_hold'])
        captures.append(meta['handle'])
        payload['_v1_pending_capture'] = meta['handle']
        assert store._entries
        captured.set()
        if outcome == 'deadline':
            payload['_v1_hold'].deadline_monotonic = time.monotonic() - 1
        if outcome in {'cancel', 'repeated_cancel'}:
            raise asyncio.CancelledError()
        if outcome == 'output_refused':
            return {'status': 'error', 'code': 'V1_OUTPUT_ADMISSION_REFUSED'}
        return {'status': 'success', 'result': output.logits}

    harness.server._execute_model_impl = execute
    try:
        if outcome == 'repeated_cancel':
            from djinn.server.gpu_serialization import gpu_execution_guard
            async with gpu_execution_guard(phase='test_rollback_blocker'):
                task = asyncio.create_task(harness.server._handle_execute_model(request()))
                await asyncio.wait_for(captured.wait(), 2)
                for _ in range(10):
                    await asyncio.sleep(0)
                record = next(iter(harness.server._v1_requests.values()))
                for _ in range(3):
                    record.owner.cancel()
                    await asyncio.sleep(0)
                assert record.hold.lease.resource_borrows == 1
                assert store._entries
            result = await asyncio.wait_for(task, 2)
        else:
            result = await harness.server._handle_execute_model(request())
        assert captures
        assert (result.get('status') == 'success') == (outcome == 'success')
        assert bool(store._entries) == (outcome == 'success')
        assert bool(executor._records) == (outcome == 'success')
        assert harness.manager.sessions['s'].resource_borrows == 0
        assert not harness.manager.sessions['s'].terminal_obligations
    finally:
        executor.release_session_metadata('s')
        store.release_session('s')


@pytest.mark.asyncio
@pytest.mark.parametrize('outcome', ['success', 'deadline', 'cancel', 'output_refused'])
async def test_handle_only_capture_uses_same_request_custody(harness, monkeypatch, outcome):
    from transformers import GPT2Config, GPT2LMHeadModel

    config = GPT2Config(vocab_size=32, n_embd=16, n_layer=2, n_head=2, n_positions=16,
                        _attn_implementation='eager')
    model = GPT2LMHeadModel(config).eval()
    store = PersistentStateStore(device='cpu', host_capacity_bytes=1024**2,
                                 session_manager=harness.manager)
    executor = ContinuationExecutor(store)
    monkeypatch.setattr(continuation_module, 'get_continuation_executor', lambda: executor)
    monkeypatch.setenv('DJINN_DONOR_PREFIX_ENABLED', '1')
    payload = request()
    payload['_continuation'].update(role='donor', output='handle_only')
    captures = []

    async def execute(value):
        with torch.no_grad():
            output, meta = executor.execute(model, {'input_ids': torch.tensor([[1, 2, 3]])},
                owner='s', fingerprint='fp', request=value['_continuation'], request_hold=value['_v1_hold'])
        assert output is None
        captures.append(meta['handle'])
        value['_v1_pending_capture'] = meta['handle']
        if outcome == 'deadline':
            value['_v1_hold'].deadline_monotonic = time.monotonic() - 1
        if outcome == 'cancel':
            raise asyncio.CancelledError()
        if outcome == 'output_refused':
            return {'status': 'error', 'code': 'V1_OUTPUT_ADMISSION_REFUSED'}
        return {'status': 'success', 'result': output}

    harness.server._execute_model_impl = execute
    try:
        result = await harness.server._handle_execute_model(payload)
        assert captures
        assert (result.get('status') == 'success') == (outcome == 'success')
        assert bool(store._entries) == (outcome == 'success')
        assert bool(executor._records) == (outcome == 'success')
        assert harness.manager.sessions['s'].resource_borrows == 0
        assert not harness.manager.sessions['s'].terminal_obligations
    finally:
        executor.release_session_metadata('s')
        store.release_session('s')


@pytest.mark.asyncio
@pytest.mark.parametrize('revoke', [False, True])
async def test_hybrid_capture_checks_exact_request_authority_and_aborts(harness, monkeypatch, revoke):
    from types import SimpleNamespace
    import threading
    from djinn.server.hybrid_executor import HybridExecutor
    from djinn.server.session_manager import SessionLeaseInvalid

    config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1)
    config._attn_implementation = 'eager'
    model = LlamaForCausalLM(config).eval()
    store = PersistentStateStore(device='cpu', host_capacity_bytes=1024**2,
                                 session_manager=harness.manager)
    captures = ContinuationExecutor(store)
    monkeypatch.setattr(continuation_module, 'get_continuation_executor', lambda: captures)
    executor = HybridExecutor.__new__(HybridExecutor)
    executor.meta_simulator = executor.phase_executor = executor.stream_compute = None
    executor.vmu = SimpleNamespace(lock=threading.RLock(), reset_stack=lambda: None,
        get_stats=lambda: {'vmu_utilization_percent': 0, 'persistent_allocated_mb': 0,
                          'volatile_allocated_mb': 0, 'vmu_total_allocated_mb': 0,
                          'vmu_total_capacity_mb': 1})
    executor._ensure_model_on_gpu = lambda model: model
    executor._move_inputs_to_gpu = lambda inputs: inputs
    hold = harness.manager.admit_request('s', 1, 'capture', time.monotonic() + 60)
    hold.grant_started()
    observed = []

    def observe(handle):
        observed.append(handle)
        if revoke:
            hold.deadline_monotonic = time.monotonic() - 1

    payload = {'input_ids': torch.tensor([[1, 2, 3]]),
               '_continuation': request()['_continuation'],
               '_continuation_fingerprint': 'fp',
               '_continuation_request_hold': hold,
               '_continuation_capture_observer': observe,
               '_continuation_publication_guard': lambda: harness.manager.request_publication_guard(hold)}
    try:
        if revoke:
            with pytest.raises(SessionLeaseInvalid):
                await executor.execute_with_lazy_outputs(model, payload, 's', return_lazy=False)
            assert observed and not store._entries and not captures._records
        else:
            output, metrics = await executor.execute_with_lazy_outputs(model, payload, 's', return_lazy=False)
            assert metrics.success and observed and store._entries
            assert metrics.continuation['handle'] == observed[0]
            with torch.no_grad():
                expected = model(input_ids=payload['input_ids'], use_cache=False).logits
            torch.testing.assert_close(output['logits'], expected, rtol=0, atol=0)
    finally:
        captures.release_session_metadata('s')
        store.release_session('s')
        hold.release()
        harness.manager.discharge_terminal_obligation(hold)


@pytest.mark.asyncio
async def test_store_request_scope_preserves_started_authority_across_soft_expiry(harness):
    from djinn.server.session_manager import SessionState, SessionLeaseInvalid
    from djinn.server.persistent_state_store import StateOwnershipViolation
    store = PersistentStateStore(device='cpu', host_capacity_bytes=1024**2,
                                 session_manager=harness.manager)
    hold = harness.manager.admit_request('s', 1, 'capture', time.monotonic() + 60)
    hold.grant_started()
    try:
        with pytest.raises(RuntimeError):
            store.persist(state_id='unowned', session_id='s', tensor=torch.ones(2))
        assert not store._entries
        harness.expire('s')
        # The started request remains authoritative while expiry waits for its
        # borrow. Mark the state under the real manager lock without spawning a
        # cleanup thread; other tests exercise actual monitor/cleanup ordering.
        with harness.manager.lock:
            hold.lease.state = SessionState.EXPIRY_DRAINING
        with store.request_scope(hold):
            store.persist(state_id='owned', session_id='s', tensor=torch.ones(2))
            with store.borrow_for_execution(state_id='owned', session_id='s') as tensor:
                assert tensor.tolist() == [1, 1]
            with pytest.raises(StateOwnershipViolation):
                store.persist(state_id='foreign', session_id='other', tensor=torch.ones(2))
        hold.deadline_monotonic = time.monotonic() - 1
        with pytest.raises(SessionLeaseInvalid):
            with store.request_scope(hold):
                pass
        assert set(store._entries) == {'owned'}
    finally:
        store.release_session('s')
        hold.release()
        harness.manager.discharge_terminal_obligation(hold)
