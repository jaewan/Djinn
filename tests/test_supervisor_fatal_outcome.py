"""Fatal health crosses remote and model envelopes and fences before delivery."""
import struct

import pytest

from djinn.core.secure_serializer import SecureSerializer
from djinn.server.worker_supervisor import WorkerSupervisor
from tests.test_response_framing import Writer
from tests.test_supervisor_bounded_delivery import frame, rig
from tests.test_supervisor_metadata_inspection import frame as model_frame


def remote_frame(outcome):
    return frame(SecureSerializer.serialize_response(outcome), kind=0x20)


FATAL = [
    {'worker_health': 'restart_required', 'commit_state': 'uncommitted'},
    {'status': 'success', 'worker_health': 'restart_required'},
    {'error_type': 'GpuCompletionUnknown', 'error': 'terminal fence failed'},
    {'error': 'GPU_COMPLETION_UNKNOWN: failed to join'},
    {'status': 'error', 'code': 'GPU_COMPLETION_UNKNOWN'},
    {'error': 'CUDA error: an illegal memory access was encountered'},
]


@pytest.mark.parametrize('outcome', FATAL)
def test_fatal_remote_outcomes_do_not_require_status(outcome):
    assert WorkerSupervisor._fatal_cuda_response(remote_frame(outcome))


@pytest.mark.parametrize('outcome', [
    {'error': 'CUDA out of memory', 'error_type': 'OutOfMemoryError'},
    {'status': 'error', 'error': 'request quota exceeded'},
    {'error': 'bad tensor geometry', 'error_type': 'ValueError'},
    {'status': 'success', 'message': 'GPU_COMPLETION_UNKNOWN'},
    {'commit_state': 'unknown', 'worker_health': 'usable'},
])
def test_local_errors_and_commit_ambiguity_do_not_poison_worker(outcome):
    assert not WorkerSupervisor._fatal_cuda_response(remote_frame(outcome))


@pytest.mark.parametrize('field,value', [
    ('worker_health', 'restart_required'), ('error_type', 'GpuCompletionUnknown'),
])
@pytest.mark.parametrize('in_metrics', [False, True])
def test_model_control_metadata_understands_typed_health(field, value, in_metrics):
    fields = {field: value}
    metadata = {'metrics': fields} if in_metrics else fields
    assert WorkerSupervisor._fatal_cuda_response(model_frame(metadata))


@pytest.mark.parametrize('outcome', FATAL)
@pytest.mark.asyncio
async def test_real_handler_fences_exact_generation_before_delivering_failure(monkeypatch, outcome):
    response = remote_frame(outcome)
    h = rig(monkeypatch, response, request_kind=0x20)
    writer = Writer()
    await h.supervisor._handle_connection(h.reader, writer)
    assert h.fences == ['poisoned_cuda_context']
    assert h.supervisor._generation is None
    delivered = writer.transport.delivered
    assert len(delivered) == 9 + struct.unpack_from('>Q', delivered, 1)[0]
    result = SecureSerializer.deserialize_response(delivered[9:])
    assert result['code'] == 'WORKER_GENERATION_FAILED'
    assert result['worker_generation'] == h.generation.number
    assert result['worker_process_epoch'] == h.generation.epoch
    assert result['session_survived'] is False
    assert delivered != response


@pytest.mark.asyncio
async def test_real_handler_preserves_worker_for_ordinary_oom(monkeypatch):
    response = remote_frame({'error': 'CUDA out of memory', 'error_type': 'OutOfMemoryError'})
    h = rig(monkeypatch, response, request_kind=0x20)
    writer = Writer()
    await h.supervisor._handle_connection(h.reader, writer)
    assert h.fences == []
    assert h.supervisor._generation is h.generation
    assert writer.transport.delivered == response


def test_malformed_outer_frame_is_not_a_fatal_health_receipt():
    frame_bytes = remote_frame({'worker_health': 'restart_required'})
    assert not WorkerSupervisor._fatal_cuda_response(frame_bytes[:-1])


def test_large_success_health_check_never_deserializes_binary_payload(monkeypatch):
    response = remote_frame({'status': 'success', 'data': b'x' * (2 * 1024**2)})

    def forbidden(*args, **kwargs):
        pytest.fail('health inspection reconstructed a binary response')

    monkeypatch.setattr(SecureSerializer, 'deserialize_response', forbidden)
    assert not WorkerSupervisor._fatal_cuda_response(response)
