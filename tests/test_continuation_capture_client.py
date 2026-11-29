"""Public capture client keeps the original request through ambiguity."""
import asyncio
from types import SimpleNamespace

import pytest
import torch

from djinn.core.continuation_capture_client import ContinuationCaptureClient, ContinuationCaptureError
from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
from djinn.wire.transport.protocol import MessageType


class Coordinator:
    def __init__(self):
        self.workers = SimpleNamespace(resolve=lambda _id:SimpleNamespace(worker_id='default'),
                                       endpoints=lambda:['default'])
        self.requests, self.responses = [], []

    def _address_for(self, _worker): return 'unused:1'

    async def _query_remote_capabilities(self, _worker):
        return {'worker_process_epoch':'worker-a', 'deployment_profile':{'continuation':{
            'capture_attempt':{'schema':'djinn.capture-attempt/1'}}}}

    async def _send_tcp_request(self, _address, kind, data, **_options):
        self.requests.append(data)
        response = self.responses.pop(0)
        if isinstance(response, BaseException): raise response
        return kind, response


def response(*, sequence=1, base=0, effect='committed', status='success',
             code=None, cut=0, role='donor', result=None, handle=True):
    metrics = {'capture_attempt':{'worker_epoch':'worker-a', 'sequence':sequence,
        'base_version':base, 'version':base+(effect=='committed'), 'effect':effect}}
    if status == 'success':
        metrics['continuation'] = {'schema':'recipient-continuation/1', 'op':'capture',
            'cut':cut, 'role':role, 'handle':{'schema':'recipient-continuation/1','id':'saved'} if handle else None}
    if code: metrics['error_code'] = code
    return Codec.serialize_execute_response(result, metrics=metrics, status=status,
                                             message='test' if status != 'success' else None)


def test_public_client_retries_exact_bytes_after_lost_reply():
    async def run():
        coordinator = Coordinator()
        client = await ContinuationCaptureClient.connect(coordinator,'s',1)
        coordinator.responses = [ConnectionResetError('lost'), response()]
        tokens = torch.tensor([[1,2]])
        with pytest.raises(ConnectionResetError):
            await client.capture('fp', {'input_ids':tokens}, cut=0, role='donor', handle_only=True)
        assert client.has_pending_capture
        tokens[0,0] = 7
        value, metrics = await client.retry()
        assert value is None and metrics['continuation']['handle']['id'] == 'saved'
        assert coordinator.requests[0] == coordinator.requests[1]
        _, decoded, _, extras = Codec.deserialize_execute_request(coordinator.requests[0])
        assert decoded['input_ids'].tolist() == [[1,2]]
        assert extras['capture_attempt']['schema'] == 'djinn.capture-attempt/1'
        assert (client.sequence,client.version,client.has_pending_capture) == (2,1,False)
    asyncio.run(run())


def test_committed_missing_handle_needs_explicit_acknowledgment():
    async def run():
        coordinator = Coordinator(); client = ContinuationCaptureClient(coordinator,'s',1,'worker-a')
        coordinator.responses = [response(status='error',code='CAPTURE_ATTEMPT_RESULT_EXPIRED')]
        with pytest.raises(ContinuationCaptureError) as error:
            await client.capture('fp',{'input_ids':torch.tensor([[1]])},cut=0,role='donor',handle_only=True)
        assert error.value.metrics['capture_attempt']['effect'] == 'committed'
        assert client.has_pending_capture and client.version == 0
        with pytest.raises(ContinuationCaptureError):
            await client.capture('fp',{'input_ids':torch.tensor([[2]])},cut=0,role='donor',handle_only=True)
        await client.acknowledge_unavailable()
        assert (client.sequence,client.version,client.has_pending_capture) == (2,1,False)
    asyncio.run(run())


def test_uncommitted_refusal_advances_only_attempt_sequence():
    async def run():
        coordinator = Coordinator(); client = ContinuationCaptureClient(coordinator,'s',1,'worker-a')
        coordinator.responses = [response(effect='not_committed',status='error',code='REFUSED')]
        with pytest.raises(ContinuationCaptureError):
            await client.capture('fp',{'input_ids':torch.tensor([[1]])},cut=0,role='donor',handle_only=True)
        assert (client.sequence,client.version,client.has_pending_capture) == (2,0,False)
    asyncio.run(run())


def test_malformed_success_does_not_discard_pending_request():
    async def run():
        coordinator = Coordinator(); client = ContinuationCaptureClient(coordinator,'s',1,'worker-a')
        coordinator.responses = [response(handle=False), response()]
        with pytest.raises(ContinuationCaptureError, match='inconsistent capture result'):
            await client.capture('fp',{'input_ids':torch.tensor([[1]])},cut=0,role='donor',handle_only=True)
        assert client.has_pending_capture
        await client.retry()
        assert coordinator.requests[0] == coordinator.requests[1] and not client.has_pending_capture
    asyncio.run(run())


def test_recipient_can_keep_its_full_output_and_authority_fields_are_reserved():
    async def run():
        coordinator = Coordinator(); client = ContinuationCaptureClient(coordinator,'s',1,'worker-a')
        with pytest.raises(ValueError):
            await client.capture('fp',{},cut=0,role='recipient',handle_only=True)
        with pytest.raises(ValueError):
            await client.capture('fp',{},cut=0,role='recipient',options={'capture_attempt':{}})
        expected = torch.tensor([[[3.0,4.0]]])
        coordinator.responses = [response(role='recipient', result=expected)]
        value, _ = await client.capture('fp',{'input_ids':torch.tensor([[1]])},cut=0,role='recipient')
        assert torch.equal(value,expected)
    asyncio.run(run())
