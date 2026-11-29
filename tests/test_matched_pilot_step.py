"""Pilot replay behavior over the real TCP transport with a CPU test owner."""
import asyncio
from contextlib import asynccontextmanager
import struct

import pytest
import torch

from djinn.core.coordinator import CoordinatorConfig, DjinnCoordinator
from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
from djinn.core.model_step_client import ModelStepClient
from djinn.core.secure_serializer import SecureSerializer
from djinn.evaluation.matched_pilot_step import StepFailure, run_model_step
from djinn.wire.transport.protocol import MessageType, WIRE_PROTOCOL_VERSION


async def no_delay(_):
    pass


class CPUOwner:
    """Replay-ledger double; it exercises TCP, not real model execution."""
    def __init__(self, fault):
        self.fault = fault
        self.requests = []
        self.cached = {}
        self.executions = 0
        self.replays = 0
        self.errors = []
        self.handlers = set()

    async def handle(self, reader, writer):
        self.handlers.add(asyncio.current_task())
        try:
            kind, size = struct.unpack('>BQ', await reader.readexactly(9))
            if size > 1024 * 1024:
                raise ValueError('unexpected test request size')
            body = await reader.readexactly(size)
            if kind == MessageType.GET_CAPABILITIES:
                SecureSerializer.deserialize_request(body)
                reply = SecureSerializer.serialize_response({
                    'status': 'success', 'protocol_version': WIRE_PROTOCOL_VERSION,
                    'node_id': 'default', 'worker_process_epoch': 'test-owner',
                    'deployment_profile': {'model_step': {'schema': 'djinn.model-step/1'}},
                })
            elif kind == MessageType.EXECUTE_MODEL:
                fingerprint, inputs, _, metadata = Codec.deserialize_execute_request(body)
                assert fingerprint == 'cpu-model'
                step = metadata['model_step']
                identity = (metadata['session_id'], step['sequence'])
                self.requests.append(body)
                if self.fault == 'before_commit' and len(self.requests) == 1:
                    return
                if identity in self.cached:
                    original, reply = self.cached[identity]
                    if original != body:
                        raise ValueError('pending step changed across retry')
                    self.replays += 1
                else:
                    self.executions += 1
                    metrics = {'model_step': {'worker_epoch': 'test-owner',
                        'sequence': step['sequence'], 'base_version': step['base_version'],
                        'version': step['base_version'] + 1, 'effect': 'committed'}}
                    logits = torch.zeros(1, 1, 8)
                    logits[0, 0, int(inputs['input_ids'].sum().item()) % 8] = 1
                    reply = Codec.serialize_execute_response(logits, metrics=metrics)
                    self.cached[identity] = (body, reply)
                if (self.fault in ('drop_header', 'unavailable') and len(self.requests) == 1
                        or self.fault == 'drop_always'):
                    return
                if self.fault == 'drop_body' and len(self.requests) == 1:
                    writer.write(struct.pack('>BQ', kind, len(reply)) + reply[:18])
                    await writer.drain()
                    return
                if self.fault == 'corrupt':
                    reply = b'\x03' + reply[1:]
                if self.fault == 'unavailable' and len(self.requests) > 1:
                    metrics = {'error_code': 'OUTPUT_UNAVAILABLE', 'model_step': {
                        'worker_epoch': 'test-owner', 'sequence': step['sequence'],
                        'base_version': step['base_version'], 'version': step['base_version'] + 1,
                        'effect': 'committed'}}
                    reply = Codec.serialize_execute_response(None, metrics=metrics,
                        status='error', message='stored output unavailable')
            else:
                raise ValueError('unexpected test message type')
            writer.write(struct.pack('>BQ', kind, len(reply)) + reply)
            await writer.drain()
        except BaseException as exc:
            if not isinstance(exc, asyncio.CancelledError):
                self.errors.append(exc)
        finally:
            writer.close()
            await writer.wait_closed()
            self.handlers.discard(asyncio.current_task())


@asynccontextmanager
async def owner_context(fault):
    owner = CPUOwner(fault)
    server = await asyncio.start_server(owner.handle, '127.0.0.1', 0)
    address = f"127.0.0.1:{server.sockets[0].getsockname()[1]}"
    coordinator = DjinnCoordinator(CoordinatorConfig(node_id='cpu-test', server_address=address))
    try:
        yield owner, coordinator
    finally:
        server.close()
        await server.wait_closed()
        if owner.handlers:
            await asyncio.gather(*list(owner.handlers), return_exceptions=True)
        assert not owner.errors, owner.errors


async def attempt(coordinator, events, **options):
    client = await ModelStepClient.connect(coordinator, 's', 1)
    result = await run_model_step(client, 's', 'cpu-model', torch.tensor([[2, 3]]),
        'prefill', 0, events.append, call_index=0, sleep=no_delay, **options)
    return client, result


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', ['drop_header', 'drop_body', 'before_commit'])
async def test_incomplete_reply_retries_only_identical_pending_request(fault):
    async with owner_context(fault) as (owner, coordinator):
        events = []
        client, result = await attempt(coordinator, events)
        assert len(owner.requests) == 2 and owner.requests[0] == owner.requests[1]
        assert owner.executions == 1 and owner.replays == (fault != 'before_commit')
        assert [event['send_mode'] for event in events] == ['execute', 'retry']
        assert [event['pending'] for event in events] == [True, False]
        assert result['output'].argmax().item() == 5 and not client.has_pending_step


@pytest.mark.asyncio
@pytest.mark.parametrize('fault,reason,attempts', [
    ('corrupt', 'unretryable_or_inconsistent', 1),
    ('unavailable', 'committed_error', 2),
    ('drop_always', 'retry_limit', 3),
])
async def test_incomplete_or_invalid_outcome_cannot_create_a_new_step(fault, reason, attempts):
    async with owner_context(fault) as (owner, coordinator):
        client = await ModelStepClient.connect(coordinator, 's', 1)
        events = []
        with pytest.raises(StepFailure, match=reason):
            await run_model_step(client, 's', 'cpu-model', torch.tensor([[2, 3]]),
                'prefill', 0, events.append, call_index=0, sleep=no_delay, max_attempts=3)
        assert len(owner.requests) == attempts and len(set(owner.requests)) == 1
        assert owner.executions == 1 and client.has_pending_step
        assert all(event['pending'] for event in events)


@pytest.mark.asyncio
async def test_eof_without_pending_request_is_not_retried():
    class Client:
        has_pending_step = False
        calls = 0
        async def execute(self, *_args, **_kwargs):
            self.calls += 1
            raise EOFError('failure before a request became pending')
        async def retry(self):
            pytest.fail('a nonexistent pending request must not be retried')

    client, events = Client(), []
    with pytest.raises(StepFailure, match='unretryable_or_inconsistent'):
        await run_model_step(client, 's', 'cpu-model', torch.tensor([[1]]),
            'prefill', 0, events.append, call_index=0, sleep=no_delay)
    assert client.calls == 1 and not events[0]['pending']
