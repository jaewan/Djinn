"""Bounded public model-v1 gate using stock Linear, with no hub or CUDA client.

Opt in with DJINN_TEST_PUBLIC_PROFILE_GPU=1 on a reserved CUDA device. This
qualifies binary registration only: chunked ingress must remain refused.
"""
import json

import pytest

from tests.test_deployment_profile_public_gpu import (
    GPU_OPT_IN, public_profile_worker, run_gpu_free_client,
)


MODEL_PROFILE_CLIENT = r'''
import json, pathlib, socket, struct, sys, torch
def forbidden(*args, **kwargs):
    raise AssertionError('GPU-free model client initialized CUDA')
torch.cuda._lazy_init = forbidden
from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
from djinn.core.secure_serializer import SecureSerializer
from djinn.core.weight_serializer import serialize_weights_binary
from djinn.wire.transport.protocol import MessageType
host, port = sys.argv[1].rsplit(':', 1)

def exact(sock, size):
    data = bytearray()
    while len(data) < size:
        part = sock.recv(size - len(data))
        if not part:
            raise EOFError('incomplete public model response')
        data.extend(part)
    return bytes(data)

def request(opcode, payload=None, *, profile_refused=False):
    if payload is None:
        payload = SecureSerializer.serialize_request({})
    with socket.create_connection((host, int(port)), timeout=15) as sock:
        # No body is sent for a refused remote route. Its declared size proves
        # refusal happens before request allocation or serializer dispatch.
        length = 1 << 40 if profile_refused else len(payload)
        sock.sendall(bytes([opcode]) + struct.pack('>Q', length))
        if not profile_refused:
            sock.sendall(payload)
        kind = exact(sock, 1)[0]
        response_length = struct.unpack('>Q', exact(sock, 8))[0]
        assert response_length < 4 << 20
        body = exact(sock, response_length)
    if kind == MessageType.ERROR:
        response = SecureSerializer.deserialize_response(body)
        assert profile_refused, response
        assert response['code'] == 'PROFILE_UNSUPPORTED', response
        return response
    assert not profile_refused and kind == opcode, (kind, opcode)
    if opcode == MessageType.EXECUTE_MODEL:
        return Codec.deserialize_execute_response(body)
    return SecureSerializer.deserialize_response(body)

capabilities = request(MessageType.GET_CAPABILITIES)
assert capabilities['status'] == 'success', capabilities
manifest = capabilities['deployment_profile']
assert manifest['schema'] == 'djinn.deployment-profile/1'
assert manifest['name'] == 'model-v1'
assert manifest['request_lifetime_v1'] is True and manifest['serialized_gpu'] is True
assert manifest['model_execution'] == 'synchronous_only'
for opcode in (MessageType.REGISTER_MODEL, MessageType.EXECUTE_MODEL,
               MessageType.CLOSE_SESSION):
    assert manifest['routes'][opcode.name]['disposition'] == 'enabled'
for opcode in (MessageType.REMOTE_TENSOR, MessageType.REMOTE_TENSOR_RENEW):
    assert manifest['routes'][opcode.name]['disposition'] == 'profile_refused'
    request(opcode, profile_refused=True)

# The named model profile preserves the existing public refusal of retained
# chunk staging. Direct-handler convergence tests are a separate CPU contract.
for opcode in (MessageType.REGISTER_MODEL_CHUNKED, MessageType.REGISTER_MODEL_CHUNK,
               MessageType.REGISTER_MODEL_FINALIZE):
    assert manifest['routes'][opcode.name]['disposition'] == 'ingress_refused'
    refusal = request(opcode, SecureSerializer.serialize_request({
        'fingerprint': 'public-linear-2x2', 'type': opcode.name}))
    assert refusal['status'] == 'error', refusal
    assert refusal['code'] == 'UNSUPPORTED_CHUNKED_REGISTRATION', refusal

model = torch.nn.Linear(2, 2, bias=False).eval()
with torch.no_grad():
    model.weight.copy_(torch.eye(2))
configuration = {'in_features': 2, 'out_features': 2, 'bias': False}
fingerprint = 'public-linear-2x2'
registration = {
    'type': 'REGISTER_MODEL', 'fingerprint': fingerprint,
    'model_id': 'smoke/linear', 'model_class': 'torch.nn.Linear',
    'config': configuration,
    'descriptor': {'framework': 'torch', 'model_class': 'torch.nn.Linear',
                   'config': configuration},
    'weight_ids': ['weight'],
    'architecture_data': json.dumps({
        'type': 'structure', 'class_module': 'torch.nn', 'class_name': 'Linear',
    }).encode(),
    'weights_binary': serialize_weights_binary(model.state_dict()),
}
registered = request(MessageType.REGISTER_MODEL,
                     SecureSerializer.serialize_request(registration))
assert registered['status'] == 'success', registered
assert registered['fingerprint'] == fingerprint and registered['placement_identity']
repeated = request(MessageType.REGISTER_MODEL,
                   SecureSerializer.serialize_request(registration))
assert repeated['status'] == 'success' and repeated['message'] == 'already_registered', repeated
assert repeated['placement_identity'] == registered['placement_identity']

# A conflicting offered value must not replace the registered executable.
conflicting = dict(registration, weights_binary=serialize_weights_binary({
    'weight': torch.full((2, 2), 7.0)}))
conflict = request(MessageType.REGISTER_MODEL,
                   SecureSerializer.serialize_request(conflicting))
assert conflict['status'] == 'error' and conflict['code'] == 'MODEL_IDENTITY_CONFLICT', conflict

session_id = 'public-model-owner'
inputs = {'input': torch.tensor([[1.0, 2.0], [-3.0, 4.0]])}
expected = model(**inputs).detach()
execute = Codec.serialize_execute_request(fingerprint, inputs,
    extra_metadata={'session_id': session_id, 'epoch': 1,
                    'execution_id': 'public-model-forward',
                    'request_timeout_ms': 10000})
result, metrics, status, message = request(MessageType.EXECUTE_MODEL, execute)
assert status == 'success', (status, message, metrics)
assert result.device.type == 'cpu' and torch.equal(result, expected), result
assert metrics['executor'] == 'hybrid_v23' and metrics['session_id'] == session_id, metrics
closed = request(MessageType.CLOSE_SESSION, SecureSerializer.serialize_request({
    'session_id': session_id, 'epoch': 1}))
assert closed['status'] == 'success' and closed['session_id'] == session_id, closed

after = request(MessageType.GET_CAPABILITIES)
assert after['worker_process_epoch'] == capabilities['worker_process_epoch']
assert after['deployment_profile'] == manifest
assert not torch.cuda.is_initialized()
assert not any(name == 'djinn.server' or name.startswith('djinn.server.') for name in sys.modules)
checks = dict(profile=manifest['name'], cuda_initialized=False,
              source='public_supervisor_worker', binary_registered=True,
              chunked_public_registration=False, remote_refused=True,
              placement_identity=registered['placement_identity'],
              output=result.tolist(), metrics=metrics, closed=closed)
pathlib.Path('qualification.json').write_text(json.dumps(checks, indent=2) + '\n')
print(json.dumps({'profile': manifest['name'], 'binary_registered': True,
                  'cuda_initialized': False, 'model_session_closed': True}))
'''


@pytest.mark.gpu
@pytest.mark.skipif(not GPU_OPT_IN, reason='set DJINN_TEST_PUBLIC_PROFILE_GPU=1 for the public CUDA gate')
def test_model_profile_public_binary_registration_execution_close(tmp_path):
    import torch
    if not torch.cuda.is_available():
        pytest.skip('public model profile gate requires a real CUDA worker')
    with public_profile_worker(tmp_path, 'model-v1', extra_env={
        'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
        'GENIE_ENABLE_QOS': 'false', 'GENIE_VMU_SESSION_ARENA_MB': '1',
        # Threaded launch is a separate pinned-checkpoint turnover profile;
        # stock binary Linear uses the ordinary guarded V1 execution path.
        'DJINN_OFFLOOP_MODEL_LAUNCH': '0', 'DJINN_REMOTE_REGION_EXECUTOR': 'off',
        'DJINN_REQUEST_TIMEOUT_DEFAULT_MS': '10000',
        'DJINN_REQUEST_TIMEOUT_MAX_MS': '10000',
    }) as worker:
        result = run_gpu_free_client(worker, MODEL_PROFILE_CLIENT, timeout=30)
        assert json.loads(result.stdout.strip().splitlines()[-1])['model_session_closed']
