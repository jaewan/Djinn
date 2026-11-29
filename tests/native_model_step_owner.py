"""Single-GPU native PyTorch owner for a bounded model-step comparison.

This is a sequential, one-model research control. It supports the compared
literal-delta/last-row/stop-and-wait contract, same wire codec, cached replies,
two-second payload expiry, and explicit close. It is not a general multi-tenant
native serving framework or a substitute for Djinn's scheduling and quotas.
"""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from transformers import GPT2LMHeadModel
from djinn.backend.runtime.host_memory import HostMemoryBudget
from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
from djinn.core.secure_serializer import SecureSerializer
from djinn.wire.response_framing import write_bounded_response
from djinn.wire.transport.protocol import MessageType


class Reply:
    def __init__(self, sequence, base, digest, segments, output_lease, metadata_lease):
        self.sequence, self.base, self.digest = sequence, base, digest
        self.segments, self.output_lease, self.metadata_lease = segments, output_lease, metadata_lease
        self.senders, self.retired = 0, False

    def retire(self):
        self.retired = True
        if not self.senders:
            self.segments = None
            if self.output_lease is not None:
                self.output_lease.release()
                self.output_lease = None
            if self.metadata_lease is not None:
                self.metadata_lease.release()
                self.metadata_lease = None


class NativeOwner:
    def __init__(self, checkpoint):
        torch.cuda.set_device(0)
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, 1.5 * 1024**3 / total), 0)
        self.model = GPT2LMHeadModel.from_pretrained(checkpoint).eval().to('cuda:0')
        self.epoch = uuid.uuid4().hex
        self.sessions = {}
        self.budget = HostMemoryBudget(512 * 1024**2)
        self.forwards = 0

    def error(self, code, message, *, outcome=None):
        metrics = {'error_code': code, 'error_reason': code.lower()}
        if outcome is not None:
            metrics['model_step'] = outcome
        return Codec.serialize_execute_response_segments(None, metrics=metrics, status='error', message=message), None

    def execute(self, body):
        fingerprint, inputs, _profile, extras = Codec.deserialize_execute_request(body)
        sid, epoch, step = extras.get('session_id'), extras.get('epoch'), extras.get('model_step')
        if (fingerprint != 'perf-model' or not isinstance(sid, str) or not sid
                or type(epoch) is not int or epoch < 0 or type(step) is not dict
                or set(step) != {'worker_epoch', 'sequence', 'base_version', 'acknowledged'}
                or step.get('worker_epoch') != self.epoch
                or extras.get('session_prompt') != 'delta'
                or extras.get('execution_phase') not in {'prefill', 'decode'}
                or extras.get('logits_reduction') != 'last_token'
                or set(inputs) != {'input_ids'}):
            return self.error('MODEL_STEP_UNSUPPORTED', 'unsupported native-control request')
        seq, base, ack = step['sequence'], step['base_version'], step['acknowledged']
        if (type(seq) is not int or seq < 1 or type(base) is not int or base < 0
                or type(ack) is not int or ack != seq - 1):
            return self.error('MODEL_STEP_INVALID', 'invalid attempt identity')
        ids = inputs['input_ids']
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0 or ids.dtype not in (torch.int32, torch.int64):
            return self.error('SESSION_CONTEXT_UNSUPPORTED', 'single nonempty token row required')
        digest = hashlib.sha256(body).hexdigest()
        state = self.sessions.get(sid)
        if state is None:
            if seq != 1 or base != 0 or len(self.sessions) >= 4096:
                return self.error('MODEL_STEP_VERSION_CONFLICT', 'invalid initial state')
            state = {'epoch': epoch, 'version': 0, 'sequence': 0, 'cache': None,
                     'reply': None, 'closed': False}
            self.sessions[sid] = state
        if state['epoch'] != epoch:
            return self.error('MODEL_STEP_SESSION_RETIRED', 'session epoch differs')
        prior = state['reply']
        if prior is not None and seq == state['sequence']:
            if prior.base != base or prior.digest != digest:
                return self.error('MODEL_STEP_ID_CONFLICT', 'retry differs from original')
            if prior.retired or prior.segments is None:
                return self.error('MODEL_STEP_RESULT_EXPIRED', 'response expired', outcome={
                    'worker_epoch': self.epoch, 'sequence': seq, 'base_version': base,
                    'version': state['version'], 'effect': 'committed'})
            return prior.segments, prior
        if state['closed'] or seq != state['sequence'] + 1 or base != state['version']:
            return self.error('MODEL_STEP_VERSION_CONFLICT', 'stale sequence or version')

        # This producer returns a private tuple cache. Keep the old cache until
        # the new result and its exact output have been admitted.
        with torch.inference_mode():
            gpu_ids = ids.to('cuda:0')
            output = self.model(input_ids=gpu_ids, past_key_values=state['cache'], use_cache=True)
            self.forwards += 1
            logits = output.logits[:, -1:, :]
            lease = self.budget.reserve('native_model_step', 'native_retained_output',
                                        logits.numel() * logits.element_size())
            try:
                row = logits.to('cpu')
                lease.commit([row])
                metrics = {'model_step': {'worker_epoch': self.epoch, 'sequence': seq,
                            'base_version': base, 'version': base + 1, 'effect': 'committed'},
                           'output_descriptor': {'payload_field': 'logits',
                            'payload_reduction': 'last_token',
                            'original_sequence_length': int(output.logits.shape[1])}}
                segments = Codec.serialize_execute_response_segments(row, metrics=metrics)
                metadata_lease = self.budget.reserve('native_model_step', 'native_wire_metadata',
                    sum(len(part) for part in segments.parts if isinstance(part, bytes)))
            except BaseException:
                lease.release()
                raise
        reply = Reply(seq, base, digest, segments, lease, metadata_lease)
        state.update(version=base + 1, sequence=seq, cache=output.past_key_values, reply=reply)
        if prior is not None:
            prior.retire()

        async def expire():
            await asyncio.sleep(2)
            reply.retire()
        asyncio.create_task(expire())
        return segments, reply

    async def handle(self, reader, writer):
        reply = None
        try:
            kind = (await reader.readexactly(1))[0]
            length = int.from_bytes(await reader.readexactly(8), 'big')
            if length > 4 * 1024 * 1024:
                raise ValueError('request exceeds control bound')
            body = await reader.readexactly(length)
            if kind == MessageType.EXECUTE_MODEL:
                response, reply = self.execute(body)
            else:
                request = SecureSerializer.deserialize_request(body)
                if kind == MessageType.GET_CAPABILITIES:
                    value = {'status': 'success', 'worker_process_epoch': self.epoch,
                             'deployment_profile': {'model_step': {'schema': 'djinn.model-step/1'}}}
                elif kind == MessageType.REGISTER_MODEL:
                    value = {'status': 'success', 'fingerprint': request.get('fingerprint')}
                elif kind == MessageType.RESOURCE_REPORT:
                    value = {'status': 'success', 'host_payload_budget': self.budget.snapshot(),
                             'native_forwards': self.forwards}
                elif kind == MessageType.CLOSE_SESSION:
                    state = self.sessions.get(request.get('session_id'))
                    if state is None or state['epoch'] != request.get('epoch'):
                        value = {'status': 'error', 'code': 'STALE_EPOCH'}
                    else:
                        state['closed'], state['cache'] = True, None
                        value = {'status': 'success'}
                else:
                    value = {'status': 'error', 'code': 'UNSUPPORTED'}
                response = SecureSerializer.serialize_response(value)
            if reply is not None:
                reply.senders += 1
            try:
                await write_bounded_response(writer, kind, response)
            finally:
                if reply is not None:
                    reply.senders -= 1
                    if reply.retired:
                        reply.retire()
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, OSError):
                pass


async def main():
    checkpoint, port = sys.argv[1], int(sys.argv[2])
    torch.set_num_threads(1)
    owner = NativeOwner(checkpoint)
    server = await asyncio.start_server(owner.handle, '127.0.0.1', port)
    async with server:
        await server.serve_forever()


if __name__ == '__main__':
    asyncio.run(main())
