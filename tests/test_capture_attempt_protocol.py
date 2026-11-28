"""Replayable generic capture through the real request/close authority."""
import asyncio
import hashlib
from types import SimpleNamespace

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
import djinn.server.continuation_executor as continuation_module
import djinn.server.persistent_state_store as store_module
from djinn.server.continuation_contract import SCHEMA
from djinn.server.continuation_executor import ContinuationExecutor
from djinn.server.persistent_state_store import PersistentStateStore
from tests.request_lifetime_harness import build_harness


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setenv('DJINN_OFFLOOP_MODEL_LAUNCH', '0')
    monkeypatch.setenv('DJINN_DONOR_PREFIX_ENABLED', '1')
    torch.set_num_threads(1)
    harness = build_harness(monkeypatch, retention_seconds=30.0)
    harness.server._resource_reporter = SimpleNamespace(process_epoch='worker-a')
    harness.server._deployment_profile = SimpleNamespace(name='model-v1')
    model = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_embd=16, n_layer=2, n_head=2,
        n_positions=16, _attn_implementation='eager')).eval()
    store = PersistentStateStore(device='cpu', host_capacity_bytes=1024**2,
                                 session_manager=harness.manager)
    captures = ContinuationExecutor(store)
    store._continuation_executor = captures
    monkeypatch.setattr(store_module, '_store', store)
    monkeypatch.setattr(continuation_module, 'get_continuation_executor', lambda: captures)
    calls = []

    async def execute(payload):
        with torch.no_grad():
            output, metadata = captures.execute(model, payload['inputs'], owner=payload['session_id'],
                fingerprint='fp', request=payload['_continuation'], request_hold=payload['_v1_hold'])
        calls.append(metadata['handle'])
        payload['_v1_pending_capture'] = metadata['handle']
        return {'status':'success', 'result':None if output is None else output.logits,
                'metrics':{'continuation':metadata}}
    harness.server._execute_model_impl = execute

    def request(values=(1,2,3), sequence=1, base=0, *, sid='s', epoch=1,
                worker='worker-a', role='donor', output='handle_only'):
        inputs = {'input_ids':torch.tensor([values],dtype=torch.long)}
        operation = {'schema':SCHEMA, 'op':'capture', 'cut':0, 'role':role}
        if output is not None: operation['output'] = output
        attempt = {'schema':'djinn.capture-attempt/1', 'worker_epoch':worker, 'sequence':sequence,
                   'base_version':base, 'acknowledged':sequence-1}
        metadata = {'session_id':sid, 'epoch':epoch, 'execution_phase':'generic',
                    'continuation':operation, 'capture_attempt':attempt}
        encoded = Codec.serialize_execute_request('fp', inputs, extra_metadata=metadata)
        return {'session_id':sid, '_session_id':sid, 'epoch':epoch, 'fingerprint':'fp',
                'inputs':inputs, '_execution_phase':'generic', '_binary_protocol':True,
                '_continuation':operation, '_capture_attempt':attempt,
                '_capture_attempt_digest':hashlib.sha256(encoded).hexdigest()}

    yield harness, store, captures, calls, request

    for record in harness.server._capture_attempt_ledger().records():
        if record.expiry is not None: record.expiry.cancel()
        harness.server._retire_capture_attempt(record)
    for sid in list(harness.manager.sessions):
        captures.release_session_metadata(sid)
        store.release_session(sid)
    harness.shutdown()


@pytest.mark.asyncio
async def test_completed_retry_replays_and_changed_bytes_conflict(setup):
    harness, store, captures, calls, request = setup
    first = await harness.server._handle_execute_model(request())
    replay = await harness.server._handle_execute_model(request())
    assert first['status'] == replay['status'] == 'success'
    assert first['metrics']['continuation']['handle'] == replay['metrics']['continuation']['handle']
    assert first['metrics']['capture_attempt']['effect'] == 'committed'
    assert first['metrics']['capture_attempt']['version'] == 1
    assert len(calls) == len(store._entries) == len(captures._records) == 1
    changed = await harness.server._handle_execute_model(request(values=(1,2,4)))
    assert changed['code'] == 'CAPTURE_ATTEMPT_ID_CONFLICT' and len(calls) == 1
    second = await harness.server._handle_execute_model(request(sequence=2, base=1))
    assert second['status'] == 'success' and second['metrics']['capture_attempt']['version'] == 2
    assert len(calls) == 2
    assert (await harness.server._handle_execute_model(request()))['code'] == 'CAPTURE_ATTEMPT_STALE'


@pytest.mark.asyncio
async def test_pending_duplicate_and_changed_request_do_not_launch(setup):
    harness, _store, _captures, calls, request = setup
    original = harness.server._execute_model_impl
    entered, release = asyncio.Event(), asyncio.Event()
    async def delayed(payload):
        entered.set()
        await release.wait()
        return await original(payload)
    harness.server._execute_model_impl = delayed
    task = asyncio.create_task(harness.server._handle_execute_model(request()))
    await asyncio.wait_for(entered.wait(), 2)
    assert (await harness.server._handle_execute_model(request()))['code'] == 'CAPTURE_ATTEMPT_PENDING'
    assert (await harness.server._handle_execute_model(request(values=(5,))))['code'] == 'CAPTURE_ATTEMPT_ID_CONFLICT'
    release.set()
    assert (await task)['status'] == 'success' and len(calls) == 1


@pytest.mark.asyncio
async def test_failure_before_commit_rolls_back_and_replays_refusal(setup):
    harness, store, captures, calls, request = setup
    original = harness.server._execute_model_impl
    async def refuse(payload):
        await original(payload)
        return {'status':'error', 'code':'INJECTED_OUTPUT_REFUSAL'}
    harness.server._execute_model_impl = refuse
    failed = await harness.server._handle_execute_model(request())
    assert failed['code'] == 'INJECTED_OUTPUT_REFUSAL'
    assert failed['metrics']['capture_attempt']['effect'] == 'not_committed'
    assert not store._entries and not captures._records
    replay = await harness.server._handle_execute_model(request())
    assert replay['code'] == failed['code'] and len(calls) == 1
    harness.server._execute_model_impl = original
    next_attempt = await harness.server._handle_execute_model(request(sequence=2,base=0))
    assert next_attempt['status'] == 'success' and len(calls) == 2


@pytest.mark.asyncio
async def test_serialization_failure_reports_committed_and_never_reexecutes(setup, monkeypatch):
    harness, store, _captures, calls, request = setup
    def broken(*_args,**_kwargs): raise ValueError('injected serialization failure')
    with monkeypatch.context() as patch:
        patch.setattr(Codec, 'serialize_execute_response_segments', broken)
        failed = await harness.server._handle_execute_model(request())
    assert failed['code'] == 'CAPTURE_ATTEMPT_OUTPUT_UNAVAILABLE'
    assert failed['metrics']['capture_attempt']['effect'] == 'committed'
    assert len(store._entries) == len(calls) == 1
    replay = await harness.server._handle_execute_model(request())
    assert replay['code'] == 'CAPTURE_ATTEMPT_RESULT_EXPIRED'
    assert replay['metrics']['capture_attempt']['effect'] == 'committed' and len(calls) == 1


@pytest.mark.asyncio
async def test_expiry_and_close_do_not_reexecute_or_replay_a_dead_handle(setup):
    harness, store, captures, calls, request = setup
    original_request = request()
    assert (await harness.server._handle_execute_model(original_request))['status'] == 'success'
    attempt = original_request['_capture_attempt_record']
    harness.server._retire_capture_attempt(attempt)
    expired = await harness.server._handle_execute_model(request())
    assert expired['code'] == 'CAPTURE_ATTEMPT_RESULT_EXPIRED'
    assert expired['metrics']['capture_attempt']['effect'] == 'committed'
    assert len(calls) == 1 and len(store._entries) == 1
    closed = await harness.server._handle_close_session({'session_id':'s','epoch':1})
    assert closed['status'] == 'success'
    assert not store._entries and not captures._records
    assert (await harness.server._handle_execute_model(request()))['code'] == 'CAPTURE_ATTEMPT_SESSION_CLOSED'
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_close_preserves_active_transport_owner_but_retires_reply(setup):
    harness, store, _captures, calls, request = setup
    payload = request()
    payload['_v1_transport_owned'] = True
    assert (await harness.server._handle_execute_model(payload))['status'] == 'success'
    attempt = payload['_capture_attempt_send']
    assert attempt.senders == 1 and attempt.response is not None
    assert (await harness.server._handle_close_session({'session_id':'s','epoch':1}))['status'] == 'success'
    assert attempt.retired and attempt.response is not None and not store._entries
    harness.server._release_capture_attempt_borrow(attempt)
    assert attempt.response is None and attempt.senders == 0
    assert (await harness.server._handle_execute_model(request()))['code'] == 'CAPTURE_ATTEMPT_SESSION_CLOSED'
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_cancellation_after_capture_unwinds_and_retry_is_not_reexecuted(setup):
    harness, store, captures, calls, request = setup
    original = harness.server._execute_model_impl
    async def cancel(payload):
        await original(payload)
        raise asyncio.CancelledError()
    harness.server._execute_model_impl = cancel
    failed = await harness.server._handle_execute_model(request())
    assert failed['code'] == 'REQUEST_CANCELLED'
    assert failed['metrics']['capture_attempt']['effect'] == 'not_committed'
    assert not store._entries and not captures._records
    assert (await harness.server._handle_execute_model(request()))['code'] == 'REQUEST_CANCELLED'
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_old_worker_and_unsupported_mixed_protocol_refuse_before_capture(setup):
    harness, store, _captures, calls, request = setup
    wrong = await harness.server._handle_execute_model(request(worker='worker-old'))
    assert wrong['code'] == 'CAPTURE_ATTEMPT_WORKER_CHANGED'
    mixed = request()
    mixed['_model_step'] = {}
    assert (await harness.server._handle_execute_model(mixed))['code'] == 'CAPTURE_ATTEMPT_UNSUPPORTED'
    assert not calls and not store._entries


@pytest.mark.asyncio
async def test_oversized_session_and_counter_are_refused_before_admission(setup):
    harness, store, _captures, calls, request = setup
    assert (await harness.server._handle_execute_model(request(sid='x'*257)))['code'] == 'CAPTURE_ATTEMPT_INVALID'
    bad = request()
    bad['_capture_attempt']['sequence'] = 1 << 63
    assert (await harness.server._handle_execute_model(bad))['code'] == 'CAPTURE_ATTEMPT_INVALID'
    assert not harness.manager.sessions and not store._entries and not calls


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['json','async','noncapture','finalize','wrong_phase'])
async def test_attempt_requires_the_qualified_binary_capture_route(setup, case):
    harness, store, _captures, calls, request = setup
    value = request()
    if case == 'json': value['_binary_protocol'] = False
    if case == 'async': value['_async_mode'] = True
    if case == 'noncapture': value['_continuation'] = {'schema':SCHEMA,'op':'forward'}
    if case == 'finalize': value['_session_finalize'] = True
    if case == 'wrong_phase': value['_execution_phase'] = 'custom'
    result = await harness.server._handle_execute_model(value)
    assert result['code'] == 'CAPTURE_ATTEMPT_UNSUPPORTED'
    assert not harness.manager.sessions and not store._entries and not calls


@pytest.mark.asyncio
async def test_expiry_keeps_an_inflight_sender_alive_but_fences_new_replay(setup):
    harness, store, _captures, calls, request = setup
    payload = request(); payload['_v1_transport_owned'] = True
    assert (await harness.server._handle_execute_model(payload))['status'] == 'success'
    attempt = payload['_capture_attempt_send']
    harness.server._retire_capture_attempt(attempt)
    assert attempt.retired and attempt.response is not None and attempt.senders == 1
    assert (await harness.server._handle_execute_model(request()))['code'] == 'CAPTURE_ATTEMPT_RESULT_EXPIRED'
    harness.server._release_capture_attempt_borrow(attempt)
    assert attempt.response is None and len(calls) == len(store._entries) == 1


@pytest.mark.asyncio
async def test_live_capture_session_cannot_advance_epoch_without_close(setup):
    harness, store, _captures, calls, request = setup
    assert (await harness.server._handle_execute_model(request()))['status'] == 'success'
    refused = await harness.server._handle_fence({'session_id':'s', 'epoch':2})
    assert refused['code'] == 'CAPTURE_ATTEMPT_FENCE_UNSUPPORTED'
    assert harness.manager.sessions['s'].epoch == 1
    assert (await harness.server._handle_execute_model(request()))['status'] == 'success'
    assert len(calls) == len(store._entries) == 1
    assert (await harness.server._handle_close_session({'session_id':'s','epoch':1}))['status'] == 'success'
    reopened = await harness.server._handle_execute_model(request(epoch=2))
    assert reopened['status'] == 'success' and len(calls) == 2


@pytest.mark.asyncio
async def test_recipient_logits_replay_stays_owned_until_last_sender(setup):
    harness, store, _captures, calls, request = setup
    first = request(role='recipient', output=None)
    first['_v1_transport_owned'] = True
    result = await harness.server._handle_execute_model(first)
    assert result['status'] == 'success' and torch.is_tensor(result['result'])
    attempt = first['_capture_attempt_send']
    assert attempt.charge_key in harness.server._v1_output_charges
    replay = request(role='recipient', output=None)
    replay['_v1_transport_owned'] = True
    repeated = await harness.server._handle_execute_model(replay)
    assert repeated['status'] == 'success' and replay['_capture_attempt_send'] is attempt
    torch.testing.assert_close(repeated['result'],result['result'],atol=0,rtol=0)
    assert attempt.senders == 2 and len(calls) == 1
    assert (await harness.server._handle_close_session({'session_id':'s','epoch':1}))['status'] == 'success'
    assert attempt.retired and attempt.response is not None and not store._entries
    charge = attempt.charge_key
    harness.server._release_capture_attempt_borrow(attempt)
    assert attempt.response is not None and charge in harness.server._v1_output_charges
    harness.server._release_capture_attempt_borrow(attempt)
    await asyncio.sleep(0)
    assert attempt.response is None and charge not in harness.server._v1_output_charges


@pytest.mark.asyncio
async def test_metadata_budget_refusal_preserves_committed_outcome(setup, monkeypatch):
    from djinn.backend.runtime import host_memory
    harness, store, _captures, calls, request = setup
    class Refuse:
        def reserve(self,*_args,**_kwargs):
            raise host_memory.HostMemoryRejected('injected budget refusal')
    with monkeypatch.context() as patch:
        patch.setattr(host_memory, 'get_host_memory_budget', lambda:Refuse())
        failed = await harness.server._handle_execute_model(request())
    assert failed['code'] == 'CAPTURE_ATTEMPT_OUTPUT_UNAVAILABLE'
    assert failed['metrics']['capture_attempt']['effect'] == 'committed'
    assert len(calls) == len(store._entries) == 1
    repeated = await harness.server._handle_execute_model(request())
    assert repeated['code'] == 'CAPTURE_ATTEMPT_RESULT_EXPIRED' and len(calls) == 1


@pytest.mark.asyncio
async def test_started_owner_has_terminal_attempt_if_parent_publication_fails(setup):
    harness, _store, _captures, _calls, request = setup
    class FaultLock:
        def __init__(self): self.lock = asyncio.Lock(); self.entries = 0
        async def __aenter__(self):
            await self.lock.acquire()
            self.entries += 1
            return self
        async def __aexit__(self,*_args):
            self.lock.release()
            if self.entries == 2:
                await asyncio.sleep(0)  # let the newly published owner enter
                raise RuntimeError('injected parent publication failure')
    harness.server._task_lock = FaultLock()
    with pytest.raises(RuntimeError, match='parent publication failure'):
        await harness.server._handle_execute_model(request())
    record = harness.server._capture_attempt_ledger().current_for('s',1)
    assert record is not None and record.terminal
    assert not harness.manager.sessions['s'].terminal_obligations
    repeated = await harness.server._handle_execute_model(request())
    assert repeated['metrics']['capture_attempt']['effect'] == (
        'committed' if record.committed else 'not_committed')
