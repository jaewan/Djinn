import asyncio
from types import SimpleNamespace

import pytest
import torch

from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
from djinn.core.model_step_client import ModelStepClient, ModelStepClientError
from djinn.wire.transport.protocol import MessageType


class Coordinator:
    def __init__(self):
        self.workers = SimpleNamespace(
            resolve=lambda _id: SimpleNamespace(worker_id='default'),
            endpoints=lambda: ['default'])
        self.requests = []
        self.responses = []
        self.send_options = []

    def _address_for(self, _worker):
        return 'unused:1'

    async def _send_tcp_request(self, _address, kind, data, **_options):
        self.requests.append(data)
        self.send_options.append(_options)
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return kind, response


def response(*, sequence=1, base=0, effect='committed', status='success', code=None):
    metrics = {'model_step': {'worker_epoch': 'worker-a', 'sequence': sequence,
                              'base_version': base, 'version': base + (effect == 'committed'),
                              'effect': effect}}
    if code:
        metrics['error_code'] = code
    return Codec.serialize_execute_response(
        torch.tensor([[3.]]) if status == 'success' else None,
        metrics=metrics, status=status, message='test' if status != 'success' else None)


def test_retry_reuses_exact_serialized_request_after_lost_reply():
    async def run():
        coordinator = Coordinator()
        client = ModelStepClient(coordinator, 's', 1, 'worker-a')
        coordinator.responses = [ConnectionResetError('lost'), response()]
        tokens = torch.tensor([[1, 2]])
        with pytest.raises(ConnectionResetError):
            await client.execute('fp', {'input_ids': tokens}, phase='prefill')
        assert client.has_pending_step
        tokens[0, 0] = 42
        result, metrics = await client.retry()
        assert torch.equal(result, torch.tensor([[3.]]))
        assert coordinator.requests[0] == coordinator.requests[1]
        assert metrics['model_step']['version'] == 1
        assert client.version == 1 and client.sequence == 2 and not client.has_pending_step

    asyncio.run(run())


def test_choice_read_retry_keeps_the_write_version_and_sequence():
    async def run():
        coordinator = Coordinator()
        client = ModelStepClient(coordinator, 's', 1, 'worker-a')
        identity = {'worker_epoch': 'worker-a', 'version': 1}
        coordinator.responses = [response(), ConnectionResetError('lost'),
                                 Codec.serialize_execute_response(torch.tensor([9]), {'kv_read': identity}),
                                 response(sequence=2, base=1)]
        await client.execute('fp', {'input_ids': torch.tensor([[1]])}, phase='prefill')
        with pytest.raises(ConnectionResetError):
            await client.read_choice('fp', 1, [2], [9, 8])
        with pytest.raises(ModelStepClientError):
            await client.execute('fp', {'input_ids': torch.tensor([[3]])}, phase='prefill')
        token, metrics = await client.retry()
        assert token == 9 and metrics['kv_read'] == identity
        assert coordinator.requests[1] == coordinator.requests[2]
        _, _, _, metadata = Codec.deserialize_execute_request(coordinator.requests[1])
        assert metadata['kv_probe'] is True and metadata['kv_read'] == identity
        assert metadata['choice_ids'] == [9, 8]
        assert (client.version, client.sequence) == (1, 2)
        await client.execute('fp', {'input_ids': torch.tensor([[3]])}, phase='prefill')
        assert (client.version, client.sequence) == (2, 3)

    asyncio.run(run())


def test_invalid_compact_write_and_definitive_refusal_leave_sequence_available():
    async def run():
        coordinator = Coordinator()
        client = ModelStepClient(coordinator, 's', 1, 'worker-a')
        inputs = {'input_ids': torch.tensor([[1]])}
        with pytest.raises(ValueError):
            await client.execute('fp', inputs, phase='prefill',
                                 options={'choice_ids': [-1], 'logits_reduction': 'last_token'})
        assert not coordinator.requests and not client.has_pending_step
        marker = {'worker_epoch': 'worker-a', 'sequence': 1, 'base_version': 0}
        coordinator.responses = [Codec.serialize_execute_response(
            None, metrics={'error_code': 'KV_CHOICE_INVALID', 'model_step_pre_admission': marker},
            status='error', message='invalid'), response()]
        with pytest.raises(ModelStepClientError):
            await client.execute('fp', inputs, phase='prefill',
                                 options={'choice_ids': [1, 2], 'logits_reduction': 'last_token'})
        assert not client.has_pending_step and (client.sequence, client.version) == (1, 0)
        await client.execute('fp', inputs, phase='prefill')
        assert _sent_step(coordinator)['sequence'] == 1 and client.version == 1
    asyncio.run(run())


def test_full_read_refuses_an_unidentified_hidden_state():
    async def run():
        coordinator = Coordinator()
        client = ModelStepClient(coordinator, 's', 1, 'worker-a')
        identity = {'worker_epoch': 'worker-a', 'version': 1}
        coordinator.responses = [Codec.serialize_execute_response(
            torch.zeros(1, 2, 16), metrics={'kv_read': identity})]
        with pytest.raises(ModelStepClientError, match='invalid vocabulary logits'):
            await client.read_logits('fp', 1, [3, 4])
        assert not client.has_pending_step
    asyncio.run(run())


@pytest.mark.asyncio
async def test_neutral_patch_read_rechecks_receipts_and_retries_identical_payload():
    coordinator = Coordinator()
    client = ModelStepClient(coordinator, 's', 1, 'worker-a')
    patches = [dict(session_id='s', state_id='donor', expected_version=2, module='layer')]
    metrics = dict(kv_read=dict(worker_epoch='worker-a', version=1),
                   output_descriptor=dict(payload_field='logits', payload_reduction='last_token'),
                   activation_reads=[dict(state_id='donor', version=2)])
    row = torch.ones(1, 1, 4)
    coordinator.responses = [ConnectionResetError('lost'), Codec.serialize_execute_response(row, metrics),
                             Codec.serialize_execute_response(row, dict(metrics, activation_reads=[]))]
    with pytest.raises(ConnectionResetError):
        await client.read_logits('fp', 1, [3], patches=patches)
    value, _ = await client.retry()
    assert torch.equal(value, row) and coordinator.requests[1] == coordinator.requests[0]
    with pytest.raises(ModelStepClientError, match='inconsistent patch versions'):
        await client.read_logits('fp', 1, [3], patches=patches)
    with pytest.raises(ValueError, match='exact stored versions'):
        await client.read_logits('fp', 1, [3], patches=[dict(patches[0], session_id='other')])


def test_version_only_open_replays_lost_reply_and_preserves_the_next_append():
    async def run():
        coordinator = Coordinator()
        client = ModelStepClient(coordinator, 's', 1, 'worker-a')
        metrics = {'model_step': {'worker_epoch': 'worker-a', 'sequence': 1, 'base_version': 0,
                                  'version': 1, 'effect': 'committed'},
                   'model_step_receipt': 'version_only'}
        coordinator.responses = [ConnectionResetError('lost'),
                                 Codec.serialize_execute_response(None, metrics=metrics),
                                 response(sequence=2, base=1)]
        with pytest.raises(ConnectionResetError):
            await client.execute('fp', {'input_ids': torch.tensor([[1, 2]])}, phase='prefill',
                                 options={'logits_reduction': 'last_token'}, version_only=True)
        result, receipt = await client.retry()
        assert result is None and receipt['model_step']['version'] == 1
        assert coordinator.requests[0] == coordinator.requests[1]
        assert Codec.deserialize_execute_request(coordinator.requests[0])[3]['model_step_receipt'] == 'version_only'
        await client.execute('fp', {'input_ids': torch.tensor([[3]])}, phase='prefill')
        assert (client.version, client.sequence) == (2, 3)
    asyncio.run(run())


def test_committed_missing_answer_needs_explicit_acknowledgment():
    async def run():
        coordinator = Coordinator()
        client = ModelStepClient(coordinator, 's', 1, 'worker-a')
        coordinator.responses = [response(status='error', code='V1_OUTPUT_ADMISSION_REFUSED')]
        with pytest.raises(ModelStepClientError) as error:
            await client.execute('fp', {'input_ids': torch.tensor([[1]])}, phase='prefill')
        assert error.value.metrics['model_step']['effect'] == 'committed'
        assert client.has_pending_step and client.version == 0
        with pytest.raises(ModelStepClientError):
            await client.execute('fp', {'input_ids': torch.tensor([[2]])}, phase='decode')
        await client.acknowledge_unavailable()
        assert client.version == 1 and client.sequence == 2 and not client.has_pending_step

    asyncio.run(run())


def test_uncommitted_error_advances_attempt_but_not_version():
    async def run():
        coordinator = Coordinator()
        client = ModelStepClient(coordinator, 's', 1, 'worker-a')
        coordinator.responses = [response(effect='not_committed', status='error', code='REFUSED')]
        with pytest.raises(ModelStepClientError):
            await client.execute('fp', {'input_ids': torch.tensor([[1]])}, phase='prefill')
        assert client.version == 0 and client.sequence == 2 and not client.has_pending_step

    asyncio.run(run())


def test_model_step_preserves_the_configured_execution_timeout(monkeypatch):
    monkeypatch.setenv('DJINN_MODEL_EXECUTION_TIMEOUT_S', '777')
    async def run():
        coordinator = Coordinator()
        coordinator.responses = [response()]
        client = ModelStepClient(coordinator, 's', 1, 'worker-a')
        await client.execute('fp', {'input_ids': torch.tensor([[1]])}, phase='prefill')
        assert coordinator.send_options == [{'execution_timeout': 777.0}]
    asyncio.run(run())


def test_public_notebook_retry_reconstructs_the_original_output(monkeypatch):
    import djinn
    import djinn.core.enhanced_model_manager as manager_module
    calls = []

    class Manager:
        def pending_model_step_reduction(self, session_id, epoch):
            calls.append(('pending', session_id, epoch))
            return 'last_token'

        async def retry_model_step(self, session_id, epoch):
            calls.append(('retry', session_id, epoch))
            return torch.tensor([[[2.0]]]), {'output_descriptor': {
                'output_module': 'transformers.modeling_outputs',
                'output_class': 'CausalLMOutputWithCrossAttentions',
                'payload_field': 'logits', 'payload_reduction': 'last_token'}}

        async def acknowledge_model_step_unavailable(self, session_id, epoch):
            calls.append(('ack', session_id, epoch))

        async def forget_model_step_session(self, session_id, epoch):
            calls.append(('forget', session_id, epoch))

    monkeypatch.setattr(manager_module, 'get_model_manager', lambda: Manager())
    output = djinn.retry_model_step('s', 1)
    assert output.logits.item() == 2.0
    djinn.acknowledge_model_step_unavailable('s', 1)
    djinn.forget_model_step_session('s', 1)
    assert calls == [('pending', 's', 1), ('retry', 's', 1), ('ack', 's', 1), ('forget', 's', 1)]



def _refusal(code, *, sequence, base, state):
    metrics = {'model_step': {'worker_epoch': 'worker-a', 'sequence': sequence, 'base_version': base,
                              'version': base, 'effect': 'not_committed'},
               'error_code': code, 'model_step_state': state}
    return Codec.serialize_execute_response(None, metrics=metrics, status='error', message='refused')


def _state(sequence, version, **over):
    return {'worker_epoch': 'worker-a', 'session_id': 's', 'session_epoch': 1,
            'sequence': sequence, 'version': version, **over}


def _sent_step(coordinator):
    metadata = Codec.deserialize_execute_request(coordinator.requests[-1])[3]
    return metadata['model_step']


def test_refused_racer_settles_and_can_explicitly_adopt_the_session_state():
    async def run():
        coordinator = Coordinator()
        client = ModelStepClient(coordinator, 's', 1, 'worker-a')
        coordinator.responses = [_refusal('MODEL_STEP_ID_CONFLICT', sequence=1, base=0, state=_state(1, 1)),
                                 response(sequence=2, base=1)]
        with pytest.raises(ModelStepClientError) as error:
            await client.execute('fp', {'input_ids': torch.tensor([[1]])}, phase='prefill')
        assert not client.has_pending_step and client.version == 0 and client.sequence == 2
        state = error.value.metrics['model_step_state']
        # History is only adopted when the caller says so ...
        client.adopt_session_state(state)
        assert client.sequence == 2 and client.version == 1
        # ... and the next step is sent from it.
        await client.execute('fp', {'input_ids': torch.tensor([[2]])}, phase='decode')
        assert _sent_step(coordinator) == {'worker_epoch': 'worker-a', 'sequence': 2,
                                           'base_version': 1, 'acknowledged': 1}
        assert client.sequence == 3 and client.version == 2

    asyncio.run(run())


def test_a_refused_next_attempt_does_not_drift_ahead_of_the_session():
    async def run():
        coordinator = Coordinator()
        client = ModelStepClient(coordinator, 's', 1, 'worker-a')
        client.sequence, client.version = 5, 4
        coordinator.responses = [_refusal('MODEL_STEP_BUSY', sequence=5, base=4, state=_state(4, 4)),
                                 response(sequence=5, base=4)]
        with pytest.raises(ModelStepClientError):
            await client.execute('fp', {'input_ids': torch.tensor([[1]])}, phase='decode')
        assert client.sequence == 5 and client.version == 4     # reuses the never-installed slot
        await client.execute('fp', {'input_ids': torch.tensor([[1]])}, phase='decode')
        assert _sent_step(coordinator)['sequence'] == 5 and client.version == 5

    asyncio.run(run())


def test_adopting_state_is_refused_when_unresolved_foreign_or_older():
    async def run():
        coordinator = Coordinator()
        client = ModelStepClient(coordinator, 's', 1, 'worker-a')
        coordinator.responses = [ConnectionResetError('lost')]
        with pytest.raises(ConnectionResetError):
            await client.execute('fp', {'input_ids': torch.tensor([[1]])}, phase='prefill')
        with pytest.raises(ModelStepClientError):
            client.adopt_session_state(_state(1, 1))
        fresh = ModelStepClient(coordinator, 's', 1, 'worker-a')
        fresh.sequence = 6
        for foreign in (_state(7, 1, session_id='t'), _state(7, 1, session_epoch=2),
                        _state(7, 1, worker_epoch='worker-b'), _state(7, True), {'sequence': 7}):
            with pytest.raises(ValueError):
                fresh.adopt_session_state(foreign)
        with pytest.raises(ValueError):
            fresh.adopt_session_state(_state(3, 1))            # would move the sequence backwards
        assert fresh.sequence == 6 and fresh.version == 0

    asyncio.run(run())
