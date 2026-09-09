import asyncio
import struct
import sys
import textwrap

import pytest

from djinn.core.secure_serializer import SecureSerializer
from djinn.core.model_execution_serializer import ModelExecutionSerializer
from djinn.server.worker_supervisor import WorkerSupervisor
from djinn.wire.transport.protocol import MessageType


FAKE_WORKER = r"""
import asyncio
import os
import struct

async def handle(reader, writer):
    header = await reader.readexactly(9)
    length = struct.unpack('>Q', header[1:])[0]
    payload = await reader.readexactly(length)
    if payload == b'die':
        os._exit(17)
    response = b'ok:' + payload
    writer.write(bytes([header[0]]) + struct.pack('>Q', len(response)) + response)
    await writer.drain()
    writer.close()

async def main():
    server = await asyncio.start_server(
        handle, '127.0.0.1', int(os.environ['GENIE_DATA_PORT'])
    )
    await server.serve_forever()

asyncio.run(main())
"""


async def _request(port: int, payload: bytes):
    reader, writer = await asyncio.open_connection('127.0.0.1', port)
    writer.write(
        bytes([MessageType.GET_CAPABILITIES])
        + struct.pack('>Q', len(payload))
        + payload
    )
    await writer.drain()
    kind = (await reader.readexactly(1))[0]
    length = struct.unpack('>Q', await reader.readexactly(8))[0]
    body = await reader.readexactly(length)
    writer.close()
    await writer.wait_closed()
    return kind, body


@pytest.mark.asyncio
async def test_worker_exit_is_typed_fenced_and_restarted(tmp_path):
    script = tmp_path / 'fake_worker.py'
    script.write_text(textwrap.dedent(FAKE_WORKER))
    supervisor = WorkerSupervisor(
        public_host='127.0.0.1',
        public_port=0,
        child_arguments=[],
        child_command=[sys.executable, str(script)],
        startup_timeout=5,
        request_timeout=5,
    )
    await supervisor.start()
    assert supervisor._server is not None
    public_port = supervisor._server.sockets[0].getsockname()[1]
    first = supervisor.generation
    assert first is not None
    try:
        kind, body = await _request(public_port, b'die')
        failure = SecureSerializer.deserialize_response(body)
        assert kind == MessageType.ERROR
        assert failure['code'] == 'WORKER_GENERATION_FAILED'
        assert failure['worker_generation'] == first.number
        assert failure['worker_process_epoch'] == first.epoch
        assert failure['session_survived'] is False
        assert first.process.returncode == 17

        kind, body = await _request(public_port, b'next')
        assert kind == MessageType.GET_CAPABILITIES
        assert body == b'ok:next'
        assert supervisor.generation is not None
        assert supervisor.generation.number == first.number + 1
        assert supervisor.generation.epoch != first.epoch
    finally:
        await supervisor.close()

    assert supervisor.generation is None
    assert supervisor._server is None


def test_only_context_poisoning_errors_fence_a_generation():
    def framed(response):
        body = SecureSerializer.serialize_response(response)
        return bytes([MessageType.ERROR]) + struct.pack('>Q', len(body)) + body

    assert WorkerSupervisor._fatal_cuda_response(framed({
        'status': 'error',
        'message': 'CUDA error: device-side assert triggered',
    }))
    assert WorkerSupervisor._fatal_cuda_response(framed({
        'status': 'error',
        'code': 'CUDA_CONTEXT_DESTROYED',
    }))
    assert not WorkerSupervisor._fatal_cuda_response(framed({
        'status': 'error',
        'code': 'RESOURCE_EXHAUSTED',
        'message': 'CUDA out of memory',
    }))
    assert not WorkerSupervisor._fatal_cuda_response(framed({
        'status': 'success',
        'message': 'device-side assert appears only as inert output text',
    }))

    model_body = ModelExecutionSerializer.serialize_execute_response(
        result=None,
        metrics={},
        status='error',
        message='CUDA error: an illegal memory access was encountered',
    )
    model_frame = (
        bytes([MessageType.EXECUTE_MODEL])
        + struct.pack('>Q', len(model_body))
        + model_body
    )
    assert WorkerSupervisor._fatal_cuda_response(model_frame)
