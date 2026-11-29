"""Supervisor inspects response metadata without reconstructing tensor payloads.

The wire receiver still buffers the complete reply before publishing any bytes.
These controls intentionally do not claim to validate the tensor body itself.
"""
import asyncio
import json
import struct

import pytest

from djinn.core.model_execution_serializer import ModelExecutionSerializer
from djinn.server.worker_supervisor import WorkerSupervisor
from djinn.wire.transport.protocol import MessageType


def frame(metadata, *, result_type=4, payload=b'', version=2):
    encoded = json.dumps(metadata).encode()
    body = bytes([version]) + struct.pack('>I', len(encoded)) + bytes([result_type]) + encoded + payload
    return bytes([MessageType.EXECUTE_MODEL]) + struct.pack('>Q', len(body)) + body


@pytest.mark.parametrize('field,value', [
    ('message', 'CUDA error: device-side assert triggered'),
    ('error_code', 'CUDA_CONTEXT_DESTROYED'),
    ('error_reason', 'an illegal memory access was encountered'),
    ('message', 'context has been destroyed'),
    ('message', 'unspecified launch failure'),
    ('message', 'misaligned address'),
])
def test_existing_fatal_markers_are_classified_from_metadata(field, value):
    metadata = {'status': 'error', 'metrics': {}}
    if field == 'message':
        metadata[field] = value
    else:
        metadata['metrics'][field] = value
    assert WorkerSupervisor._fatal_cuda_response(frame(metadata))


@pytest.mark.parametrize('metadata', [
    {'status': 'success', 'message': 'device-side assert', 'metrics': {}},
    {'status': 'error', 'message': 'CUDA out of memory', 'metrics': {'error_code': 'RESOURCE_EXHAUSTED'}},
    {'status': 'error', 'message': 'ordinary application failure', 'metrics': {}},
])
def test_ordinary_errors_and_success_text_do_not_poison(metadata):
    assert not WorkerSupervisor._fatal_cuda_response(frame(metadata))


@pytest.mark.parametrize('result_type', [1, 2, 3, 4])
def test_tensor_decoder_is_never_needed_for_error_inspection(monkeypatch, result_type):
    calls = []

    def fail(*args, **kwargs):
        calls.append(True)
        raise AssertionError('supervisor may not deserialize result tensors')

    monkeypatch.setattr(ModelExecutionSerializer, 'deserialize_execute_response', fail)
    response = frame({'status': 'error', 'metrics': {'error_code': 'CUDA_CONTEXT_DESTROYED'}},
                     result_type=result_type)
    assert WorkerSupervisor._fatal_cuda_response(response)
    assert not calls


class MetadataOnlyBytes(bytes):
    """Expose accidental full-body/payload slicing without a huge allocation."""
    def __new__(cls, value, metadata_end):
        instance = super().__new__(cls, value)
        instance.metadata_end = metadata_end
        instance.payload_slices = []
        return instance

    def __getitem__(self, item):
        if isinstance(item, slice):
            start, stop, _ = item.indices(len(self))
            if stop > self.metadata_end:
                self.payload_slices.append((start, stop))
                raise AssertionError('inspector copied the tensor payload')
        return super().__getitem__(item)


def test_large_result_payload_is_not_sliced_or_decoded(monkeypatch):
    shape = b'[16384]'
    dtype = b'torch.float32'
    payload = (struct.pack('>I', len(shape)) + shape + struct.pack('>I', len(dtype))
               + dtype + struct.pack('>Q', 65536) + bytes(65536))
    response = frame({'status': 'error', 'message': 'illegal memory access', 'metrics': {}},
                     result_type=1, payload=payload)
    metadata_end = 15 + struct.unpack_from('>I', response, 10)[0]
    guarded = MetadataOnlyBytes(response, metadata_end)
    assert WorkerSupervisor._fatal_cuda_response(guarded)
    assert guarded.payload_slices == []


def test_poison_marker_in_payload_is_inert():
    response = frame({'status': 'error', 'message': 'ordinary failure', 'metrics': {}},
                     payload=b'illegal memory access')
    assert not WorkerSupervisor._fatal_cuda_response(response)


def malformed_frames():
    valid = frame({'status': 'error', 'message': 'illegal memory access', 'metrics': {}})
    yield b''
    yield valid[:8]
    yield valid[:14]
    yield valid[:1] + struct.pack('>Q', len(valid)) + valid[9:]
    yield valid[:9] + bytes([99]) + valid[10:]
    yield valid[:10] + struct.pack('>I', len(valid) + 1) + valid[14:]
    yield valid[:14] + bytes([99]) + valid[15:]
    yield valid[:15] + b'!' * (len(valid) - 15)
    for metadata in [None, [], 'error', 3,
                     {'status': 'error', 'metrics': [], 'message': 'illegal memory access'},
                     {'status': 'error', 'metrics': None, 'message': 'illegal memory access'}]:
        yield frame(metadata)


@pytest.mark.parametrize('response', list(malformed_frames()))
def test_malformed_metadata_or_envelope_never_fences(response):
    assert WorkerSupervisor._fatal_cuda_response(response) is False


@pytest.mark.asyncio
async def test_standard_reply_is_not_available_before_complete_payload():
    response = frame({'status': 'success', 'metrics': {}}, payload=bytes(4096))
    reader = asyncio.StreamReader()
    supervisor = WorkerSupervisor.__new__(WorkerSupervisor)
    task = asyncio.create_task(supervisor._read_standard_reply(reader))
    reader.feed_data(response[:128])
    await asyncio.sleep(0)
    assert not task.done()
    reader.feed_data(response[128:])
    assert await task == response


@pytest.mark.asyncio
async def test_incomplete_reply_raises_instead_of_returning_partial_success():
    response = frame({'status': 'success', 'metrics': {}}, payload=bytes(4096))
    reader = asyncio.StreamReader()
    reader.feed_data(response[:-1])
    reader.feed_eof()
    supervisor = WorkerSupervisor.__new__(WorkerSupervisor)
    with pytest.raises(asyncio.IncompleteReadError):
        await supervisor._read_standard_reply(reader)
