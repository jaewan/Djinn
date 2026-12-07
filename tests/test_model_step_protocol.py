"""Semantic model-step identities against the real V1 handler and KV manager."""
import asyncio
from contextlib import nullcontext
import hashlib
import time
from types import SimpleNamespace

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from djinn.core.model_execution_serializer import ModelExecutionSerializer
from djinn.server import server as server_module
from tests.request_lifetime_harness import build_harness


@pytest.fixture
def model_step_fixture(monkeypatch):
    import djinn.server.hybrid_executor as executor_module
    import djinn.server.model_cache_v23 as cache_module
    import djinn.server.multi_tenant.kv_session_manager as kv_module

    torch.set_num_threads(1)
    torch.manual_seed(482)
    model = GPT2LMHeadModel(GPT2Config(
        vocab_size=97, n_positions=64, n_ctx=64, n_embd=16, n_layer=2,
        n_head=2, attn_pdrop=0.0, embd_pdrop=0.0, resid_pdrop=0.0,
    )).eval()
    harness = build_harness(monkeypatch, retention_seconds=30.0)
    harness.vmu.device = torch.device('cpu')
    harness.server.capabilities = None
    harness.server._resource_reporter = SimpleNamespace(process_epoch='worker-a')
    harness.server._deployment_profile = SimpleNamespace(name='model-v1')
    caches = kv_module.KVSessionManager()
    monkeypatch.setattr(kv_module, '_global_kv_session_manager', caches)
    monkeypatch.setattr(kv_module, 'get_kv_session_manager', lambda: caches)
    monkeypatch.setattr(server_module, 'get_kv_session_manager', lambda: caches, raising=False)
    monkeypatch.setattr(server_module, 'get_vmu', lambda: SimpleNamespace(get_stats=lambda: {}), raising=False)
    calls = []

    class Cache:
        def get_model(self, fingerprint):
            return model

        def placement_lease(self, fingerprint, expected_model=None):
            return nullcontext()

    from tests.test_generation_projection_plumbing import executor
    cpu_executor = executor(monkeypatch)
    original_execute = cpu_executor.execute_with_lazy_outputs
    async def counted_execute(*args, **kwargs):
        calls.append(1)
        return await original_execute(*args, **kwargs)
    cpu_executor.execute_with_lazy_outputs = counted_execute

    monkeypatch.setattr(cache_module, 'get_model_cache_v23', lambda: Cache())
    monkeypatch.setattr(executor_module, 'get_hybrid_executor', lambda: cpu_executor)

    def request(values, sequence, base, *, sid='owner', worker='worker-a', mask=None):
        inputs = {'input_ids': torch.tensor([values], dtype=torch.long)}
        if mask is not None:
            inputs['attention_mask'] = torch.tensor([mask], dtype=torch.long)
        step = {'worker_epoch': worker, 'sequence': sequence,
                'base_version': base, 'acknowledged': sequence - 1}
        metadata = {'session_id': sid, 'epoch': 1, 'session_prompt': 'delta',
                    'execution_phase': 'prefill', 'model_step': step}
        encoded = ModelExecutionSerializer.serialize_execute_request('fp', inputs, extra_metadata=metadata)
        return {'session_id': sid, '_session_id': sid, 'epoch': 1,
                'fingerprint': 'fp', 'inputs': inputs, '_execution_phase': 'prefill',
                '_session_prompt': 'delta', '_binary_protocol': True,
                '_model_step': step, '_model_step_digest': hashlib.sha256(encoded).hexdigest()}

    yield harness, caches, model, calls, request

    harness.shutdown()


def test_prepared_prefix_waits_before_lease_and_replay_uses_no_slot(model_step_fixture):
    from djinn.server.preparation import PreparationWindow
    harness, _, _, calls, request = model_step_fixture
    server = harness.server
    server._deployment_profile.placement_reads = True
    window = server._preparations = PreparationWindow(slots=1)

    def prefix(sid):
        return dict(request([1, 2, 3], 1, 0, sid=sid), _prepare_capture=True)

    async def run():
        first = await server._handle_execute_model(prefix('a'))
        assert first['status'] == 'success' and window.active == 1
        assert (await server._handle_execute_model(prefix('a')))['status'] == 'success'
        assert window.admitted == 1 and len(calls) == 1
        short = dict(prefix('b'), _deadline_ms=5, _offer_deadline=time.monotonic() + .005)
        expired = await asyncio.wait_for(server._handle_execute_model(short), .5)
        assert expired['code'] == 'REQUEST_DEADLINE_EXCEEDED'
        assert window.admitted == 1 and not window.waiters and 'b' not in harness.manager.sessions
        peer = asyncio.create_task(server._handle_execute_model(prefix('b')))
        await asyncio.sleep(0)
        assert window.waiters and 'b' not in harness.manager.sessions
        # A different use of the prepared prefix completes its scheduling turn.
        assert (await server._handle_execute_model(request([4], 2, 1, sid='a')))['status'] == 'success'
        assert (await peer)['status'] == 'success'
        assert window.peak == 1 and window.admitted == 2
        assert 'a' not in window.sessions and window.sessions['b'].lease is harness.manager.sessions['b']
        stale = await server._handle_close_session(dict(session_id='b', epoch=0))
        assert stale['code'] == 'STALE_EPOCH' and window.active == 1
        closed = await server._handle_close_session(dict(session_id='b', epoch=1))
        assert closed['status'] == 'success' and not window.sessions and window.active == 0
    asyncio.run(run())


def test_committed_output_failure_and_retry_do_not_double_append(model_step_fixture):
    harness, caches, model, calls, request = model_step_fixture

    async def run():
        first = await harness.server._handle_execute_model(request([1, 2, 3], 1, 0))
        assert first['status'] == 'success'
        assert first['metrics']['model_step']['effect'] == 'committed'
        replay = await harness.server._handle_execute_model(request([1, 2, 3], 1, 0))
        assert replay['status'] == 'success' and len(calls) == 1
        torch.testing.assert_close(replay['result'], first['result'], atol=0, rtol=0)

        reserve = harness.server._reserve_v1_output_charge
        async def refuse(*_args):
            raise server_module.V1OutputAdmissionRefused('injected refusal')
        harness.server._reserve_v1_output_charge = refuse
        failed = await harness.server._handle_execute_model(request([4], 2, 1))
        assert failed['code'] == 'V1_OUTPUT_ADMISSION_REFUSED'
        assert failed['metrics']['model_step']['effect'] == 'committed'
        assert failed['metrics']['model_step']['version'] == 2
        harness.server._reserve_v1_output_charge = reserve
        repeated = await harness.server._handle_execute_model(request([4], 2, 1))
        assert repeated['code'] == 'V1_OUTPUT_ADMISSION_REFUSED' and len(calls) == 2
        changed = await harness.server._handle_execute_model(request([9], 2, 1))
        assert changed['code'] == 'MODEL_STEP_ID_CONFLICT' and len(calls) == 2
        assert caches._sessions['owner'].token_ids.tolist() == [1, 2, 3, 4]

        third = await harness.server._handle_execute_model(request([5], 3, 2))
        assert third['status'] == 'success' and len(calls) == 3
        with torch.inference_mode():
            expected = model(input_ids=torch.tensor([[1, 2, 3, 4, 5]])).logits[:, -1:, :]
        torch.testing.assert_close(third['result'], expected, atol=1e-6, rtol=1e-5)
        old = await harness.server._handle_execute_model(request([4], 2, 1))
        assert old['code'] == 'MODEL_STEP_STALE' and len(calls) == 3
        await caches.close_session('owner')
        for item in harness.server._model_steps.records():
            if item.expiry is not None:
                item.expiry.cancel()
            harness.server._retire_model_step(item)
        await harness.server._drain_v1_output_charges()

    asyncio.run(run())


def test_uncommitted_attempt_has_distinct_sequence_and_fences_legacy(model_step_fixture, monkeypatch):
    harness, caches, _model, calls, request = model_step_fixture

    async def run():
        bad = await harness.server._handle_execute_model(request([1, 2], 1, 0, mask=[1, 0]))
        assert bad['code'] == 'SESSION_CONTEXT_UNSUPPORTED'
        assert bad['metrics']['model_step']['effect'] == 'not_committed'
        assert not calls
        again = await harness.server._handle_execute_model(request([1, 2], 1, 0, mask=[1, 0]))
        assert again['code'] == bad['code'] and not calls
        next_result = await harness.server._handle_execute_model(request([1, 2], 2, 0))
        assert next_result['status'] == 'success' and len(calls) == 1
        assert (await harness.server._handle_execute_model(request([1, 2], 1, 0, mask=[1, 0])))['code'] == 'MODEL_STEP_STALE'
        legacy = request([3], 3, 1)
        legacy.pop('_model_step')
        legacy.pop('_model_step_digest')
        assert (await harness.server._handle_execute_model(legacy))['code'] == 'MODEL_STEP_REQUIRED'
        monkeypatch.setenv('DJINN_MODEL_STEP_REQUIRED', '0')
        assert (await harness.server._handle_execute_model(legacy))['code'] == 'REQUEST_ADMISSION_REFUSED'
        wrong_worker = await harness.server._handle_execute_model(request([3], 3, 1, worker='worker-b'))
        assert wrong_worker['code'] == 'MODEL_STEP_WORKER_CHANGED'
        wrong_version = await harness.server._handle_execute_model(request([3], 3, 0))
        assert wrong_version['code'] == 'MODEL_STEP_VERSION_CONFLICT'
        assert len(calls) == 1
        await caches.close_session('owner')
        for item in harness.server._model_steps.records():
            if item.expiry is not None:
                item.expiry.cancel()
            harness.server._retire_model_step(item)
        await harness.server._drain_v1_output_charges()

    asyncio.run(run())


def test_malformed_choice_is_refused_before_admission_then_real_append_succeeds(model_step_fixture):
    harness, caches, _model, calls, request = model_step_fixture
    harness.server._deployment_profile.check_configuration = lambda: None

    async def run():
        assert (await harness.server._handle_execute_model(request([1, 2], 1, 0)))['status'] == 'success'
        malformed = request([3], 2, 1)
        malformed.update(_choice_ids=[-1], _logits_reduction='last_token')
        refusal = await harness.server._handle_execute_model(malformed)
        assert refusal['code'] == 'KV_CHOICE_INVALID'
        assert refusal['metrics']['model_step_pre_admission'] == {
            'worker_epoch': 'worker-a', 'sequence': 2, 'base_version': 1}
        assert len(calls) == 1
        appended = await harness.server._handle_execute_model(request([3], 2, 1))
        assert appended['status'] == 'success' and appended['metrics']['model_step']['version'] == 2
        assert caches._sessions['owner'].token_ids.tolist() == [1, 2, 3]
        for item in harness.server._model_steps.records():
            if item.expiry is not None:
                item.expiry.cancel()
            harness.server._retire_model_step(item)
        await caches.close_session('owner')
        await harness.server._drain_v1_output_charges()
    asyncio.run(run())


def test_gathered_choice_commits_and_allows_a_following_real_append(model_step_fixture):
    harness, caches, model, _calls, request = model_step_fixture
    harness.server._deployment_profile.check_configuration = lambda: None

    async def run():
        first = await harness.server._handle_execute_model(request([1, 2], 1, 0))
        assert first['status'] == 'success'
        packet = request([3, 4], 2, 1)
        packet.update(_choice_ids=[9, 4, 2, 7], _logits_reduction='last_token')
        answer = await harness.server._handle_execute_model(packet)
        assert answer['status'] == 'success' and answer['metrics']['model_step']['version'] == 2
        assert answer['metrics']['logits_d2h_bytes'] == 0
        with torch.inference_mode():
            scores = model(torch.tensor([[1, 2, 3, 4]])).logits[0, -1, [9, 4, 2, 7]]
        assert answer['result'].item() == [9, 4, 2, 7][scores.argmax().item()]
        appended = await harness.server._handle_execute_model(request([5], 3, 2))
        assert appended['status'] == 'success' and appended['metrics']['model_step']['version'] == 3
        assert caches._sessions['owner'].token_ids.tolist() == [1, 2, 3, 4, 5]
        for item in harness.server._model_steps.records():
            if item.expiry is not None:
                item.expiry.cancel()
            harness.server._retire_model_step(item)
        await caches.close_session('owner')
        await harness.server._drain_v1_output_charges()
    asyncio.run(run())


def test_version_only_open_is_replayable_and_next_append_is_real(model_step_fixture):
    harness, caches, _model, calls, request = model_step_fixture
    harness.server._deployment_profile.check_configuration = lambda: None

    async def run():
        packet = request([1, 2], 1, 0)
        packet.update(_model_step_receipt='version_only', _logits_reduction='last_token')
        first = await harness.server._handle_execute_model(packet)
        assert first['status'] == 'success' and first['result'] is None
        assert first['metrics']['model_step_receipt'] == 'version_only'
        again = await harness.server._handle_execute_model(dict(packet))
        assert again['result'] is None and again['metrics']['model_step']['version'] == 1
        assert len(calls) == 1
        appended = await harness.server._handle_execute_model(request([3], 2, 1))
        assert appended['status'] == 'success' and appended['metrics']['model_step']['version'] == 2
        assert caches._sessions['owner'].token_ids.tolist() == [1, 2, 3]
        for item in harness.server._model_steps.records():
            if item.expiry is not None:
                item.expiry.cancel()
            harness.server._retire_model_step(item)
        await caches.close_session('owner')
        await harness.server._drain_v1_output_charges()
    asyncio.run(run())


def test_ack_and_expiry_preserve_inflight_transport_ownership(model_step_fixture):
    harness, caches, _model, calls, request = model_step_fixture

    async def run():
        first = request([1, 2, 3], 1, 0)
        first['_v1_transport_owned'] = True
        result = await harness.server._handle_execute_model(first)
        assert result['status'] == 'success'
        old = first['_model_step_send']
        old_charge = old.charge_key
        assert old.senders == 1 and old_charge in harness.server._v1_output_charges
        next_request = request([4], 2, 1)
        second = await harness.server._handle_execute_model(next_request)
        assert second['status'] == 'success' and len(calls) == 2
        assert old.retired and old.response is not None
        assert old_charge in harness.server._v1_output_charges
        harness.server._release_model_step_borrow(old)
        await asyncio.sleep(0)
        assert old.response is None and old_charge not in harness.server._v1_output_charges
        current = next_request['_model_step_record']
        harness.server._retire_model_step(current)
        expired = await harness.server._handle_execute_model(request([4], 2, 1))
        assert expired['code'] == 'MODEL_STEP_RESULT_EXPIRED'
        assert expired['metrics']['model_step']['effect'] == 'committed'
        assert len(calls) == 2
        if current.expiry is not None:
            current.expiry.cancel()
        await caches.close_session('owner')
        await harness.server._drain_v1_output_charges()

    asyncio.run(run())


def test_cancellation_after_kv_commit_is_never_reported_uncommitted(model_step_fixture):
    harness, caches, _model, calls, request = model_step_fixture

    async def run():
        reserve = harness.server._reserve_v1_output_charge
        async def cancel(*_args):
            raise asyncio.CancelledError()
        harness.server._reserve_v1_output_charge = cancel
        failed = await harness.server._handle_execute_model(request([1, 2], 1, 0))
        assert failed['code'] == 'REQUEST_CANCELLED'
        assert failed['metrics']['model_step']['effect'] == 'committed'
        harness.server._reserve_v1_output_charge = reserve
        replay = await harness.server._handle_execute_model(request([1, 2], 1, 0))
        assert replay['code'] == 'REQUEST_CANCELLED' and len(calls) == 1
        assert caches._sessions['owner'].token_ids.tolist() == [1, 2]
        for item in harness.server._model_steps.records():
            if item.expiry is not None:
                item.expiry.cancel()
            harness.server._retire_model_step(item)
        await caches.close_session('owner')
        await harness.server._drain_v1_output_charges()

    asyncio.run(run())


def test_pending_duplicate_is_not_executed_twice(model_step_fixture, monkeypatch):
    import djinn.server.hybrid_executor as executor_module
    harness, caches, _model, calls, request = model_step_fixture

    async def run():
        executor = executor_module.get_hybrid_executor()
        original = executor.execute_with_lazy_outputs
        entered, release = asyncio.Event(), asyncio.Event()
        async def delayed(*args, **kwargs):
            entered.set()
            await release.wait()
            return await original(*args, **kwargs)
        monkeypatch.setattr(executor, 'execute_with_lazy_outputs', delayed)
        first = asyncio.create_task(harness.server._handle_execute_model(request([1, 2], 1, 0)))
        await entered.wait()
        pending = await harness.server._handle_execute_model(request([1, 2], 1, 0))
        conflict = await harness.server._handle_execute_model(request([1, 3], 1, 0))
        assert pending['code'] == 'MODEL_STEP_PENDING'
        assert conflict['code'] == 'MODEL_STEP_ID_CONFLICT'
        release.set()
        assert (await first)['status'] == 'success' and len(calls) == 1
        for item in harness.server._model_steps.records():
            if item.expiry is not None:
                item.expiry.cancel()
            harness.server._retire_model_step(item)
        await caches.close_session('owner')
        await harness.server._drain_v1_output_charges()

    asyncio.run(run())


def test_serializer_failure_preserves_commit_and_releases_terminal_obligation(model_step_fixture, monkeypatch):
    harness, caches, _model, calls, request = model_step_fixture

    async def run():
        def broken(*_args, **_kwargs):
            raise ValueError('injected serializer failure')
        with monkeypatch.context() as patch:
            patch.setattr(ModelExecutionSerializer, 'serialize_execute_response_segments', broken)
            result = await harness.server._handle_execute_model(request([1, 2], 1, 0))
        assert result['code'] == 'MODEL_STEP_OUTPUT_UNAVAILABLE'
        assert result['metrics']['model_step']['effect'] == 'committed'
        assert not harness.manager.sessions['owner'].terminal_obligations
        repeated = await harness.server._handle_execute_model(request([1, 2], 1, 0))
        assert repeated['code'] == 'MODEL_STEP_RESULT_EXPIRED' and len(calls) == 1
        for item in harness.server._model_steps.records():
            if item.expiry is not None:
                item.expiry.cancel()
            harness.server._retire_model_step(item)
        await caches.close_session('owner')
        await harness.server._drain_v1_output_charges()

    asyncio.run(run())


def test_error_reply_with_tensor_retains_its_output_charge(model_step_fixture, monkeypatch):
    harness, caches, _model, _calls, request = model_step_fixture

    async def run():
        original = harness.server._run_v1_owned
        async def with_error(*args, **kwargs):
            result = await original(*args, **kwargs)
            result['status'] = 'error'
            result['code'] = 'TEST_PARTIAL_RESULT'
            return result
        monkeypatch.setattr(harness.server, '_run_v1_owned', with_error)
        body = request([1, 2], 1, 0)
        result = await harness.server._handle_execute_model(body)
        assert result['code'] == 'TEST_PARTIAL_RESULT' and torch.is_tensor(result['result'])
        step = body['_model_step_record']
        assert step.charge_key in harness.server._v1_output_charges
        replay = await harness.server._handle_execute_model(request([1, 2], 1, 0))
        torch.testing.assert_close(replay['result'], result['result'], rtol=0, atol=0)
        if step.expiry is not None:
            step.expiry.cancel()
        harness.server._retire_model_step(step)
        await caches.close_session('owner')
        await harness.server._drain_v1_output_charges()

    asyncio.run(run())


def test_real_host_budget_refuses_compact_output_before_kv_publication(model_step_fixture, monkeypatch):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    import djinn.backend.runtime.host_memory as host_memory
    harness, caches, _model, calls, request = model_step_fixture
    budget = HostMemoryBudget(1)
    monkeypatch.setattr(host_memory, 'get_host_memory_budget', lambda: budget)

    async def run():
        body = request([1, 2], 1, 0)
        body['_logits_reduction'] = 'last_token'
        failed = await harness.server._handle_execute_model(body)
        # At a one-byte total host limit, even the compact error receipt
        # cannot be retained; its wire error still reports the true effect.
        assert failed['code'] == 'MODEL_STEP_OUTPUT_UNAVAILABLE'
        assert failed['metrics']['model_step']['effect'] == 'not_committed'
        assert caches._sessions['owner'].content_version == 0
        assert budget.snapshot()['reserved_bytes'] == 0
        for item in harness.server._model_steps.records():
            if item.expiry is not None:
                item.expiry.cancel()
            harness.server._retire_model_step(item)
        await caches.close_session('owner')
        await harness.server._drain_v1_output_charges()

    asyncio.run(run())


def test_metadata_quota_failure_keeps_committed_version_and_fences_retry(model_step_fixture, monkeypatch):
    from djinn.backend.runtime.host_memory import HostMemoryBudget
    import djinn.backend.runtime.host_memory as host_memory
    harness, caches, _model, calls, request = model_step_fixture
    budget = HostMemoryBudget(64 * 1024**2)
    monkeypatch.setattr(host_memory, 'get_host_memory_budget', lambda: budget)

    async def run():
        original = harness.server._commit_v1_output_charge
        async def fill_budget(*args, **kwargs):
            await original(*args, **kwargs)
            budget.limit_bytes = budget.snapshot()['reserved_bytes']
        monkeypatch.setattr(harness.server, '_commit_v1_output_charge', fill_budget)
        failed = await harness.server._handle_execute_model(request([1, 2], 1, 0))
        assert failed['code'] == 'MODEL_STEP_OUTPUT_UNAVAILABLE'
        assert failed['metrics']['model_step']['effect'] == 'committed'
        repeated = await harness.server._handle_execute_model(request([1, 2], 1, 0))
        assert repeated['code'] == 'MODEL_STEP_RESULT_EXPIRED' and len(calls) == 1
        assert caches._sessions['owner'].content_version == 1
        for item in harness.server._model_steps.records():
            if item.expiry is not None:
                item.expiry.cancel()
            harness.server._retire_model_step(item)
        await caches.close_session('owner')
        await harness.server._drain_v1_output_charges()
        assert budget.snapshot()['reserved_bytes'] == 0

    asyncio.run(run())



def _state(sequence, version, sid='owner'):
    return {'worker_epoch': 'worker-a', 'session_id': sid, 'session_epoch': 1,
            'sequence': sequence, 'version': version}


def test_refused_racer_learns_its_step_never_ran_and_the_session_state(model_step_fixture, monkeypatch):
    """contract_20261201 F2: a second writer at the same sequence was left with an
    unresolvable pending step. A refusal that proves this exact attempt never ran
    now says so (not_committed) and reports the session's current state."""
    import djinn.server.hybrid_executor as executor_module
    harness, caches, _model, calls, request = model_step_fixture

    def never_ran(reply, sequence, base):
        return reply['metrics']['model_step'] == {
            'worker_epoch': 'worker-a', 'sequence': sequence, 'base_version': base,
            'version': base, 'effect': 'not_committed'}

    async def run():
        executor = executor_module.get_hybrid_executor()
        original = executor.execute_with_lazy_outputs
        entered, release = asyncio.Event(), asyncio.Event()
        async def delayed(*args, **kwargs):
            entered.set()
            await release.wait()
            return await original(*args, **kwargs)
        monkeypatch.setattr(executor, 'execute_with_lazy_outputs', delayed)
        first = asyncio.create_task(harness.server._handle_execute_model(request([1, 2], 1, 0)))
        await entered.wait()
        conflict = await harness.server._handle_execute_model(request([1, 3], 1, 0))
        assert conflict['code'] == 'MODEL_STEP_ID_CONFLICT' and never_ran(conflict, 1, 0)
        assert conflict['metrics']['model_step_state'] == _state(1, 0)
        busy = await harness.server._handle_execute_model(request([5], 2, 1))
        assert busy['code'] == 'MODEL_STEP_BUSY' and never_ran(busy, 2, 1)
        pending = await harness.server._handle_execute_model(request([1, 2], 1, 0))
        assert pending['code'] == 'MODEL_STEP_PENDING' and 'model_step' not in (pending.get('metrics') or {})
        release.set()
        assert (await first)['status'] == 'success' and len(calls) == 1
        stale_base = await harness.server._handle_execute_model(request([7], 2, 0))
        assert stale_base['code'] == 'MODEL_STEP_VERSION_CONFLICT' and never_ran(stale_base, 2, 0)
        assert stale_base['metrics']['model_step_state'] == _state(1, 1)
        gap = await harness.server._handle_execute_model(request([7], 4, 1))
        assert gap['code'] == 'MODEL_STEP_SEQUENCE' and never_ran(gap, 4, 1)
        fresh = await harness.server._handle_execute_model(request([7], 2, 0, sid='other'))
        assert fresh['code'] == 'MODEL_STEP_VERSION_CONFLICT' and never_ran(fresh, 2, 0)
        assert 'model_step_state' not in fresh['metrics']            # no such session yet
        # A step older than the retained sequence may be this client's own
        # committed attempt: its outcome is unknown, so no effect is claimed.
        second = await harness.server._handle_execute_model(request([4], 2, 1))
        assert second['status'] == 'success'
        stale = await harness.server._handle_execute_model(request([9], 1, 0))
        assert stale['code'] == 'MODEL_STEP_STALE'
        assert 'model_step' not in stale['metrics']
        assert stale['metrics']['model_step_state'] == _state(2, 2)
        assert caches._sessions['owner'].token_ids.tolist() == [1, 2, 4] and len(calls) == 2
        for item in harness.server._model_steps.records():
            if item.expiry is not None:
                item.expiry.cancel()
            harness.server._retire_model_step(item)
        await caches.close_session('owner')
        await harness.server._drain_v1_output_charges()

    asyncio.run(run())


def test_refusals_whose_attempt_may_still_run_claim_nothing():
    """CAPACITY can clear before an identical copy waiting in admission reaches
    begin; an older incarnation's attempt may have committed. Neither may say
    not_committed, and state is reported only for the same incarnation."""
    from djinn.server.model_step import ModelStepError, ModelStepIdentity, ModelStepLedger
    ledger = ModelStepLedger(max_sessions=1)
    ident = lambda sid, seq, base, epoch=1: ModelStepIdentity('w', sid, epoch, seq, base, seq - 1)
    record, _ = ledger.begin(ident('a', 1, 0), 'd1')
    for attempt in (ident('b', 1, 0),):                     # records full: CAPACITY
        with pytest.raises(ModelStepError) as error:
            ledger.inspect(attempt, 'd2')
        assert error.value.code == 'MODEL_STEP_CAPACITY'
        assert 'model_step' not in ledger.refusal_metrics(attempt, error.value.code)
    record.committed = record.terminal = True
    ledger.begin(ident('a', 1, 0, epoch=2), 'd3')           # new incarnation of 'a'
    old = ident('a', 2, 1)
    with pytest.raises(ModelStepError) as error:
        ledger.inspect(old, 'd4')
    assert error.value.code == 'MODEL_STEP_SESSION_RETIRED'
    assert ledger.refusal_metrics(old, error.value.code) == {}   # nothing claimed, no state across incarnations
