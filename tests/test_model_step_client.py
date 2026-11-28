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
