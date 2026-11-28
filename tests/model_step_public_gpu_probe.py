"""Bounded public TCP/real-CUDA semantic-step and compact-output probe.

Run under resource_bounded.py; the client is CUDA-hidden. The worker entry
injects one lost reply and one post-KV output-admission refusal, and records
actual native executor calls. The random tiny model is a correctness fixture.
"""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from djinn.core.coordinator import CoordinatorConfig, DjinnCoordinator
from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
from djinn.core.model_step_client import ModelStepClient, ModelStepClientError
from djinn.core.enhanced_model_manager import EnhancedModelManager
from djinn.core.secure_serializer import SecureSerializer
from djinn.wire.transport.protocol import MessageType

torch.set_num_threads(1)


def exact(sock, count):
    data = bytearray()
    while len(data) < count:
        part = sock.recv(count - len(data))
        if not part:
            raise EOFError('response ended early')
        data.extend(part)
    return bytes(data)


def raw_request(port, kind, body):
    with socket.create_connection(('127.0.0.1', port), timeout=30) as sock:
        sock.sendall(bytes([kind]) + struct.pack('>Q', len(body)) + body)
        opcode = exact(sock, 1)[0]
        length = struct.unpack('>Q', exact(sock, 8))[0]
        if length > 4 * 1024 * 1024:
            raise RuntimeError('unexpected response size')
        payload = exact(sock, length)
    if opcode == MessageType.ERROR:
        raise RuntimeError(str(SecureSerializer.deserialize_response(payload)))
    assert opcode == kind, (opcode, kind)
    if kind == MessageType.EXECUTE_MODEL:
        return Codec.deserialize_execute_response(payload)
    return SecureSerializer.deserialize_response(payload)


def make_step(worker_epoch, sid, sequence, base, values, *, logits=True):
    metadata = {'session_id': sid, 'epoch': 1, 'session_prompt': 'delta',
                'execution_phase': 'prefill',
                'model_step': {'worker_epoch': worker_epoch, 'sequence': sequence,
                               'base_version': base, 'acknowledged': sequence - 1}}
    if logits:
        metadata['logits_reduction'] = 'last_token'
    return Codec.serialize_execute_request(
        'probe-model', {'input_ids': torch.tensor([values], dtype=torch.long)},
        extra_metadata=metadata)


async def probe(run_dir, port, model):
    coordinator = DjinnCoordinator(CoordinatorConfig(node_id='cpu-probe',
        server_address=f'127.0.0.1:{port}'))
    client = await ModelStepClient.connect(coordinator, 'lost-reply', 1)
    assert not torch.cuda.is_initialized()

    try:
        await client.execute('probe-model', {'input_ids': torch.tensor([[1, 2, 3]])},
                             phase='prefill', options={'logits_reduction': 'last_token'})
        raise AssertionError('the injected lost reply was not observed')
    except (EOFError, ConnectionError, OSError, asyncio.IncompleteReadError):
        pass
    assert client.has_pending_step
    first, first_metrics = await client.retry()
    with torch.inference_mode():
        expected = model(torch.tensor([[1, 2, 3]])).logits[:, -1:, :]
    torch.testing.assert_close(first, expected, atol=2e-5, rtol=2e-5)
    assert first_metrics['model_step']['version'] == 1
    assert first_metrics['output_descriptor']['original_sequence_length'] == 3

    changed = make_step(client.worker_epoch, 'lost-reply', 1, 0, [9, 2, 3])
    _, metrics, status, _ = raw_request(port, MessageType.EXECUTE_MODEL, changed)
    assert status == 'error' and metrics['error_code'] == 'MODEL_STEP_ID_CONFLICT'
    phase_observations = []
    for phase in ('IO_WAIT', 'COMPUTE'):
        observed = raw_request(port, MessageType.SIGNAL_PHASE,
            SecureSerializer.serialize_request({'session_id': 'lost-reply', 'epoch': 1, 'phase': phase}))
        assert observed['status'] == 'ok', observed
        phase_observations.append(observed)
    assert phase_observations[0]['kv_residency'] == 'swapped'
    assert phase_observations[1]['kv_residency'] == 'resident'
    follow, _ = await client.execute('probe-model', {'input_ids': torch.tensor([[4]])},
                                     phase='decode', options={'logits_reduction': 'last_token'})
    with torch.inference_mode():
        expected_follow = model(torch.tensor([[1, 2, 3, 4]])).logits[:, -1:, :]
    torch.testing.assert_close(follow, expected_follow, atol=2e-5, rtol=2e-5)

    failing = await ModelStepClient.connect(coordinator, 'fail-after-commit', 1)
    await failing.execute('probe-model', {'input_ids': torch.tensor([[10, 11]])},
                          phase='prefill', options={'logits_reduction': 'last_token'})
    for retry in (False, True):
        try:
            if retry:
                await failing.retry()
            else:
                await failing.execute('probe-model', {'input_ids': torch.tensor([[12]])},
                                      phase='decode', options={'logits_reduction': 'last_token'})
        except ModelStepClientError as exc:
            assert exc.code == 'V1_OUTPUT_ADMISSION_REFUSED', (exc.code, exc.metrics)
            assert exc.metrics['model_step']['effect'] == 'committed'
        else:
            raise AssertionError('post-commit refusal was not surfaced')
    await failing.acknowledge_unavailable()
    continued, _ = await failing.execute('probe-model', {'input_ids': torch.tensor([[13]])},
                                         phase='decode', options={'logits_reduction': 'last_token'})
    with torch.inference_mode():
        expected_continued = model(torch.tensor([[10, 11, 12, 13]])).logits[:, -1:, :]
    torch.testing.assert_close(continued, expected_continued, atol=2e-5, rtol=2e-5)

    long_tokens = [((i * 31) % 16000) for i in range(256)]
    long_client = await ModelStepClient.connect(coordinator, 'long-prefill', 1)
    row, row_metrics = await long_client.execute(
        'probe-model', {'input_ids': torch.tensor([long_tokens])}, phase='prefill',
        options={'logits_reduction': 'last_token'})
    with torch.inference_mode():
        expected_row = model(torch.tensor([long_tokens])).logits[:, -1:, :]
    torch.testing.assert_close(row, expected_row, atol=2e-5, rtol=2e-5)
    assert row_metrics['output_descriptor']['original_sequence_length'] == 256
    full_client = await ModelStepClient.connect(coordinator, 'full-logits-oracle', 1)
    full_logits, full_metrics = await full_client.execute(
        'probe-model', {'input_ids': torch.tensor([long_tokens])}, phase='prefill')
    assert full_logits.shape == (1, 256, 16384)
    assert torch.equal(row, full_logits[:, -1:, :])
    assert full_metrics['output_descriptor'].get('payload_reduction') in (None, 'full')

    expiry = make_step(client.worker_epoch, 'expired', 1, 0, [18, 19])
    expiry_first, _, status, _ = raw_request(port, MessageType.EXECUTE_MODEL, expiry)
    assert status == 'success'
    closed = raw_request(port, MessageType.CLOSE_SESSION,
        SecureSerializer.serialize_request({'session_id': 'expired', 'epoch': 1}))
    assert closed['status'] == 'success', closed
    expiry_replay, _, status, _ = raw_request(port, MessageType.EXECUTE_MODEL, expiry)
    assert status == 'success' and torch.equal(expiry_first, expiry_replay)
    await asyncio.sleep(1.5)
    _, expired_metrics, status, _ = raw_request(port, MessageType.EXECUTE_MODEL, expiry)
    assert status == 'error' and expired_metrics['error_code'] == 'MODEL_STEP_RESULT_EXPIRED'
    assert expired_metrics['model_step']['effect'] == 'committed'

    legacy = Codec.serialize_execute_request('probe-model',
        {'input_ids': torch.tensor([[20, 21]])}, extra_metadata={
            'session_id': 'legacy-refused', 'epoch': 1, 'session_prompt': 'delta',
            'execution_phase': 'prefill'})
    _, legacy_metrics, status, _ = raw_request(port, MessageType.EXECUTE_MODEL, legacy)
    assert status == 'error' and legacy_metrics['error_code'] == 'MODEL_STEP_REQUIRED'

    manager = EnhancedModelManager(coordinator=coordinator)
    manager.registered_models['probe-model'] = {}
    natural_hints = {'session_id': 'natural-manager', 'epoch': 1,
                     'execution_phase': 'prefill', 'logits_reduction': 'last_token'}
    (run_dir / 'drop-next-manager').write_text('inject after manager step')
    try:
        await manager._execute_via_cache('probe-model',
            {'input_ids': torch.tensor([[25, 26]])}, hints=natural_hints, return_metrics=True)
    except (EOFError, ConnectionError, OSError, asyncio.IncompleteReadError):
        pass
    else:
        raise AssertionError('manager lost-reply injection did not fire')
    natural, _ = await manager.retry_model_step('natural-manager', 1)
    assert (run_dir / 'dropped-manager-reply').exists()
    natural_hints['execution_phase'] = 'decode'
    natural_next, natural_metrics = await manager._execute_via_cache('probe-model',
        {'input_ids': torch.tensor([[27]])}, hints=natural_hints, return_metrics=True)
    with torch.inference_mode():
        native_natural = model(torch.tensor([[25, 26, 27]])).logits[:, -1:, :]
    torch.testing.assert_close(natural_next, native_natural, atol=2e-5, rtol=2e-5)
    assert natural_metrics['model_step']['version'] == 2

    # Exercise the synchronous notebook wrapper and public recovery helper.
    # Model registration/fingerprint are fixed to the independently registered
    # local fixture; the ghost loader itself is outside this probe.
    import djinn
    import djinn.core.enhanced_model_manager as manager_module
    from djinn.frontend.core.model_loader_interceptor import DjinnModelWrapper
    wrapper_manager = EnhancedModelManager(coordinator=coordinator)
    wrapper_manager.registered_models['probe-model'] = {}
    wrapper_manager._compute_fingerprint = lambda *_args, **_kwargs: ('probe-model', {})
    manager_module._global_manager = wrapper_manager
    wrapper = DjinnModelWrapper(torch.nn.Identity(), 'fixture')
    (run_dir / 'drop-next-manager').write_text('inject after wrapper step')
    with djinn.session(session_id='notebook-wrapper', epoch=1):
        with djinn.last_token_logits():
            try:
                wrapper(input_ids=torch.tensor([[31, 32]]))
            except (EOFError, ConnectionError, OSError, asyncio.IncompleteReadError):
                pass
            else:
                raise AssertionError('wrapper lost-reply injection did not fire')
            restored = djinn.retry_model_step('notebook-wrapper', 1)
            next_output = wrapper(input_ids=torch.tensor([[33]]))
    with torch.inference_mode():
        native_wrapper = model(torch.tensor([[31, 32, 33]])).logits[:, -1:, :]
    torch.testing.assert_close(next_output.logits, native_wrapper, atol=2e-5, rtol=2e-5)
    assert restored.logits.shape == (1, 1, 16384)

    # A generated final token is client-owned and absent from the committed KV.
    # Recover the entire promised generation reply after a dropped socket, then
    # feed that exact pending suffix once with a simulated tool result.
    generation = await ModelStepClient.connect(coordinator, 'generation-recovery', 1)
    generation_prompt = [41, 42]
    (run_dir / 'drop-next-manager').write_text('inject after generation step')
    try:
        await generation.execute('probe-model',
            {'input_ids': torch.tensor([generation_prompt])}, phase='prefill',
            options={'logits_reduction': 'last_token', 'use_generate': True,
                     'max_new_tokens': 3, 'do_sample': False,
                     'stop_on_eos': False, 'generation_response': True})
    except (EOFError, ConnectionError, OSError, asyncio.IncompleteReadError):
        pass
    else:
        raise AssertionError('generation lost-reply injection did not fire')
    generated_logits, generation_metrics = await generation.retry()
    generated = generation_metrics['generation']['generated_ids']
    pending = generation_metrics['generation']['pending_suffix']
    native_history = list(generation_prompt)
    with torch.inference_mode():
        for _ in range(3):
            token = int(model(torch.tensor([native_history])).logits[:, -1, :].argmax(-1).item())
            native_history.append(token)
    assert generated == native_history[-3:] and pending == generated[-1:]
    assert generated_logits.shape == (1, 1, 16384)
    tool = [70, 71]
    resumed_generation, _ = await generation.execute('probe-model',
        {'input_ids': torch.tensor([pending + tool])}, phase='prefill',
        options={'logits_reduction': 'last_token'})
    with torch.inference_mode():
        native_resumed = model(torch.tensor([native_history + tool])).logits[:, -1:, :]
    torch.testing.assert_close(resumed_generation, native_resumed, atol=2e-5, rtol=2e-5)

    traces = [json.loads(line) for line in (run_dir / 'executions.jsonl').read_text().splitlines()]
    assert len(traces) == 14, traces
    long_trace = next(row for row in traces if row['session_id'] == 'long-prefill')
    assert long_trace['original_sequence_length'] == 256
    assert long_trace['logical_bytes'] == long_trace['storage_bytes'] == 16384 * 4
    assert (run_dir / 'dropped-reply').exists()
    assert not torch.cuda.is_initialized()
    return {'status': 'passed', 'actual_executor_calls': len(traces),
            'lost_reply_replayed_without_forward': True,
            'post_commit_refusal_replayed_without_forward': True,
            'phase_observations': phase_observations,
            'legacy_semantic_request_refused': True,
            'natural_manager_step_version': natural_metrics['model_step']['version'],
            'natural_manager_lost_reply_recovered': True,
            'notebook_wrapper_lost_reply_recovered': True,
            'compact_row_bitwise_equal_to_full_gpu_logits': True,
            'generation_lost_reply_recovered': True,
            'generated_ids': generated, 'generation_pending_suffix': pending,
            'max_abs_error_generation_tool_continuation': float((resumed_generation - native_resumed).abs().max()),
            'expired_reply_effect': expired_metrics['model_step']['effect'],
            'retained_reply_survived_session_close': True,
            'long_prefill_row': long_trace,
            'max_abs_error_after_lost_reply': float((first - expected).abs().max()),
            'max_abs_error_after_refusal': float((continued - expected_continued).abs().max()),
            'max_abs_error_long_prefill': float((row - expected_row).abs().max()),
            'client_cuda_initialized': torch.cuda.is_initialized()}


def main():
    run_dir = Path(sys.argv[1]).resolve()
    checkpoint = run_dir / 'scratch' / 'tiny-model'
    checkpoint.mkdir()
    torch.manual_seed(928)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=16384, n_positions=512, n_ctx=512,
        n_embd=16, n_layer=1, n_head=2, attn_pdrop=0, embd_pdrop=0, resid_pdrop=0)).eval()
    model.save_pretrained(checkpoint)
    with socket.socket() as reserved:
        reserved.bind(('127.0.0.1', 0))
        port = reserved.getsockname()[1]
    worker_entry = run_dir / 'scratch' / 'worker-entry.py'
    worker_entry.write_text('''\
import asyncio, json, os
from pathlib import Path
from djinn.server.server import DjinnServer, V1OutputAdmissionRefused
from djinn.server.hybrid_executor import HybridExecutor
from djinn.wire.transport.protocol import MessageType
from djinn.wire.response_framing import abort_response
out = Path(os.environ['DJINN_PROBE_DIR'])
original_send = DjinnServer._write_ingress_response
async def drop_once(self, writer, kind, body):
    marker = out / 'dropped-reply'
    if kind == MessageType.EXECUTE_MODEL and not marker.exists():
        marker.write_text('dropped after response preparation')
        abort_response(writer)
        return
    trigger = out / 'drop-next-manager'
    if kind == MessageType.EXECUTE_MODEL and trigger.exists():
        trigger.unlink()
        (out / 'dropped-manager-reply').write_text('dropped after response preparation')
        abort_response(writer)
        return
    return await original_send(self, writer, kind, body)
DjinnServer._write_ingress_response = drop_once
original_reserve = DjinnServer._reserve_v1_output_charge
async def refuse_once(self, request, plan, tenant_id):
    step = request.get('_model_step_record')
    if (step is not None and step.identity.session_id == 'fail-after-commit'
            and step.identity.sequence == 2):
        raise V1OutputAdmissionRefused('injected post-commit output refusal')
    return await original_reserve(self, request, plan, tenant_id)
DjinnServer._reserve_v1_output_charge = refuse_once
original_execute = HybridExecutor.execute_with_lazy_outputs
async def trace(self, *args, **kwargs):
    result, metrics = await original_execute(self, *args, **kwargs)
    logits = result.get('logits') if isinstance(result, dict) else None
    row = {'session_id': kwargs.get('session_id'),
           'original_sequence_length': getattr(metrics, '_compact_original_sequence_length', None),
           'logical_bytes': logits.numel() * logits.element_size() if logits is not None else None,
           'storage_bytes': logits.untyped_storage().nbytes() if logits is not None else None}
    with (out / 'executions.jsonl').open('a') as stream:
        stream.write(json.dumps(row) + '\\n')
    return result, metrics
HybridExecutor.execute_with_lazy_outputs = trace
from djinn.server.server_main import main
asyncio.run(main())
''')
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES='0',
        DJINN_PROBE_DIR=str(run_dir), DJINN_REQUEST_LIFETIME_V1='1',
        DJINN_DEPLOYMENT_PROFILE='model-v1', DJINN_SERIALIZE_GPU_EXECUTION='1',
        DJINN_REMOTE_TENSOR='0', DJINN_OFFLOOP_MODEL_LAUNCH='0', GENIE_ENABLE_QOS='false',
        GENIE_VMU_LAZY_TEXT_BACKING='true', GENIE_VMU_TEXT_CAP_GB='0.25',
        GENIE_VMU_TEXT_RATIO='0.99', GENIE_VMU_DATA_RATIO='0.005',
        GENIE_VMU_STACK_RATIO='0.005', GENIE_VMU_SESSION_ARENA_MB='1',
        DJINN_EVAL_ALLOCATOR_BUDGET_GIB='1.5',
        DJINN_EVAL_ALLOCATOR_BUDGET_PATH=str(run_dir / 'allocator-budget.json'),
        DJINN_EXECUTION_RESULT_RETENTION_SECONDS='1', DJINN_SESSION_LEASE_TIMEOUT_SECONDS='180',
        DJINN_KV_HOST_POOL_GB='0.01', DJINN_PERSISTENT_HOST_CAPACITY_GB='0.01',
        DJINN_HOST_PAYLOAD_LIMIT_BYTES=str(64 * 1024**2),
        DJINN_REQUEST_TIMEOUT_DEFAULT_MS='15000', DJINN_REQUEST_TIMEOUT_MAX_MS='15000',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    command = [sys.executable, '-B', str(worker_entry), '--profile', 'model-v1',
               '--worker-child', '--host', '127.0.0.1', '--port', str(port), '--gpu', '0',
               '--registration-dtype', 'float32', '--registration-attention', 'eager',
               '--log-level', 'warning']
    process = None
    try:
        with (run_dir / 'worker.log').open('w') as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 60
        while True:
            if process.poll() is not None:
                raise RuntimeError('worker exited during startup')
            try:
                with socket.create_connection(('127.0.0.1', port), timeout=.2):
                    break
            except OSError:
                if time.monotonic() > deadline:
                    raise TimeoutError('worker startup timed out')
                time.sleep(.1)
        registration = raw_request(port, MessageType.REGISTER_MODEL,
            SecureSerializer.serialize_request({'fingerprint': 'probe-model',
                'model_id': str(checkpoint),
                'model_class': 'transformers.models.gpt2.modeling_gpt2.GPT2LMHeadModel'}))
        assert registration['status'] == 'success', registration
        outcome = asyncio.run(probe(run_dir, port, model))
        sources = ['djinn/__init__.py', 'djinn/core/enhanced_model_manager.py',
                   'djinn/server/owned_phase.py', 'djinn/server/session_manager.py',
                   'djinn/core/deployment_profile.py', 'djinn/core/model_execution_serializer.py',
                   'djinn/server/server.py', 'djinn/server/hybrid_executor.py',
                   'djinn/server/model_step.py', 'djinn/core/model_step_client.py',
                   'djinn/server/multi_tenant/kv_session_manager.py', __file__]
        outcome['source_sha256'] = {str(path): hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
                                    for path in sources}
        (run_dir / 'result.json').write_text(json.dumps(outcome, indent=2, sort_keys=True) + '\n')
        print(json.dumps(outcome, sort_keys=True), flush=True)
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


if __name__ == '__main__':
    main()
