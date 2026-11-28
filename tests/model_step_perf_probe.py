"""A40 loopback microbenchmark for semantic-step and compact-output costs.

The baseline is deliberately the legacy no-recovery path: it isolates overhead,
not an equivalent retry contract. All arms request the same last-logit row.
Run one fresh worker per acquisition through resource_bounded.py.
"""
import hashlib
import json
import os
from pathlib import Path
import random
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
from djinn.core.model_execution_serializer import ModelExecutionSerializer as Codec
from djinn.core.secure_serializer import SecureSerializer
from djinn.wire.transport.protocol import MessageType

torch.set_num_threads(1)


def exact(sock, n):
    data = bytearray()
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk:
            raise EOFError('truncated worker response')
        data.extend(chunk)
    return bytes(data)


def rpc(port, kind, payload):
    with socket.create_connection(('127.0.0.1', port), timeout=30) as sock:
        sock.sendall(bytes([kind]) + struct.pack('>Q', len(payload)) + payload)
        opcode, length = exact(sock, 1)[0], struct.unpack('>Q', exact(sock, 8))[0]
        if length > 4 * 1024 * 1024:
            raise RuntimeError('unexpected response size')
        body = exact(sock, length)
    if opcode == MessageType.ERROR:
        raise RuntimeError(str(SecureSerializer.deserialize_response(body)))
    if opcode != kind:
        raise RuntimeError('unexpected response opcode')
    if kind == MessageType.EXECUTE_MODEL:
        return Codec.deserialize_execute_response(body)
    return SecureSerializer.deserialize_response(body)


def main():
    run_dir, compact, seed, samples = Path(sys.argv[1]).resolve(), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    if compact not in (0, 1) or not 4 <= samples <= 30:
        raise ValueError('invalid bounded benchmark configuration')
    checkpoint = run_dir / 'scratch' / 'tiny-model'
    checkpoint.mkdir()
    torch.manual_seed(929)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=16384, n_positions=512, n_ctx=512,
        n_embd=16, n_layer=1, n_head=2, attn_pdrop=0, embd_pdrop=0, resid_pdrop=0)).eval()
    model.save_pretrained(checkpoint)
    long_tokens = [((i * 31) % 16000) for i in range(512)]
    prefix, next_token = list(range(101, 109)), [109]
    long_tensor = torch.tensor([long_tokens], dtype=torch.long)
    prefix_tensor = torch.tensor([prefix], dtype=torch.long)
    next_tensor = torch.tensor([next_token], dtype=torch.long)
    with torch.inference_mode():
        oracle_long = model(long_tensor).logits[:, -1:, :].clone()
        oracle_decode = model(torch.tensor([prefix + next_token])).logits[:, -1:, :].clone()
    with socket.socket() as reservation:
        reservation.bind(('127.0.0.1', 0))
        port = reservation.getsockname()[1]
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES='0',
        DJINN_REQUEST_LIFETIME_V1='1', DJINN_DEPLOYMENT_PROFILE='model-v1',
        DJINN_MODEL_STEP_REQUIRED='0', DJINN_COMPACT_LAST_LOGITS=str(compact),
        DJINN_SERIALIZE_GPU_EXECUTION='1', DJINN_REMOTE_TENSOR='0',
        DJINN_OFFLOOP_MODEL_LAUNCH='0', GENIE_ENABLE_QOS='false',
        GENIE_VMU_LAZY_TEXT_BACKING='true', GENIE_VMU_TEXT_CAP_GB='0.25',
        GENIE_VMU_TEXT_RATIO='0.99', GENIE_VMU_DATA_RATIO='0.005',
        GENIE_VMU_STACK_RATIO='0.005', GENIE_VMU_SESSION_ARENA_MB='1',
        DJINN_EVAL_ALLOCATOR_BUDGET_GIB='1.5',
        DJINN_EVAL_ALLOCATOR_BUDGET_PATH=str(run_dir / 'allocator-budget.json'),
        DJINN_EXECUTION_RESULT_RETENTION_SECONDS='2',
        DJINN_HOST_PAYLOAD_LIMIT_BYTES=str(512 * 1024**2),
        DJINN_KV_HOST_POOL_GB='0.01', DJINN_PERSISTENT_HOST_CAPACITY_GB='0.01',
        DJINN_SESSION_LEASE_TIMEOUT_SECONDS='180',
        DJINN_REQUEST_TIMEOUT_DEFAULT_MS='15000', DJINN_REQUEST_TIMEOUT_MAX_MS='15000',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    command = [sys.executable, '-B', '-m', 'djinn.server.server_main', '--profile', 'model-v1',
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
        caps = rpc(port, MessageType.GET_CAPABILITIES, SecureSerializer.serialize_request({}))
        worker_epoch = caps['worker_process_epoch']
        registration = rpc(port, MessageType.REGISTER_MODEL, SecureSerializer.serialize_request({
            'fingerprint': 'perf-model', 'model_id': str(checkpoint),
            'model_class': 'transformers.models.gpt2.modeling_gpt2.GPT2LMHeadModel'}))
        assert registration['status'] == 'success', registration

        def execute(sid, mode, case, values, sequence, base, phase, *, measured):
            metadata = {'session_id': sid, 'epoch': 1, 'session_prompt': 'delta',
                        'execution_phase': phase, 'logits_reduction': 'last_token'}
            if mode == 'fenced':
                metadata['model_step'] = {'worker_epoch': worker_epoch, 'sequence': sequence,
                                          'base_version': base, 'acknowledged': sequence - 1}
            started = time.perf_counter_ns()
            encoded = Codec.serialize_execute_request('perf-model', {'input_ids': values},
                                                       extra_metadata=metadata)
            result, metrics, status, message = rpc(port, MessageType.EXECUTE_MODEL, encoded)
            elapsed_ms = (time.perf_counter_ns() - started) / 1e6
            if status != 'success':
                raise RuntimeError(f'{mode}/{case}: {status}, {message}, {metrics}')
            if mode == 'fenced' and metrics['model_step']['effect'] != 'committed':
                raise RuntimeError('step did not commit')
            expected = oracle_long if case == 'prefill' else oracle_decode
            if measured:
                torch.testing.assert_close(result, expected, atol=2e-5, rtol=2e-5)
            descriptor = metrics.get('output_descriptor') or {}
            expected_length = 512 if case == 'prefill' else (1 if measured else len(prefix))
            assert descriptor.get('payload_reduction') == 'last_token'
            assert descriptor.get('original_sequence_length') == expected_length, descriptor
            return {'latency_ms': elapsed_ms,
                    'executor_ms': metrics.get('duration_ms'),
                    'materialize_ms': (metrics.get('timing_breakdown_ms') or {}).get('skeletonization')}

        def close(sid):
            result = rpc(port, MessageType.CLOSE_SESSION,
                         SecureSerializer.serialize_request({'session_id': sid, 'epoch': 1}))
            if result.get('status') != 'success':
                raise RuntimeError(f'session close failed: {result}')

        before = rpc(port, MessageType.RESOURCE_REPORT, SecureSerializer.serialize_request({}))
        execute('retention-probe', 'fenced', 'prefill', long_tensor, 1, 0, 'prefill', measured=True)
        after = rpc(port, MessageType.RESOURCE_REPORT, SecureSerializer.serialize_request({}))
        close('retention-probe')
        time.sleep(2.2)
        rows = []
        for repetition in range(samples + 2):
            order = [('legacy', 'prefill'), ('fenced', 'prefill'),
                     ('legacy', 'decode'), ('fenced', 'decode')]
            random.Random(seed * 1000 + repetition).shuffle(order)
            for mode, case in order:
                sid = f'{mode}-{case}-{repetition}'
                if case == 'decode':
                    execute(sid, mode, case, prefix_tensor, 1, 0, 'prefill', measured=False)
                    values, sequence, base, phase = next_tensor, 2, 1, 'decode'
                else:
                    values, sequence, base, phase = long_tensor, 1, 0, 'prefill'
                measurement = execute(sid, mode, case, values, sequence, base, phase, measured=True)
                measurement.update(mode=mode, case=case, warmup=repetition < 2, repetition=repetition)
                rows.append(measurement)
                close(sid)
        source_names = ['djinn/__init__.py', 'djinn/core/enhanced_model_manager.py',
                        'djinn/server/server.py', 'djinn/server/hybrid_executor.py',
                        'djinn/server/model_step.py', 'djinn/core/model_step_client.py',
                        'djinn/server/owned_phase.py',
                        'djinn/server/multi_tenant/kv_session_manager.py', 'djinn/server/session_manager.py',
                        'djinn/core/model_execution_serializer.py', 'djinn/core/deployment_profile.py',
                        str(Path(__file__).resolve())]
        result = {'compact': compact, 'seed': seed, 'samples_per_arm': samples,
                  'mode': 'legacy is a no-recovery control, not an equivalent reliability baseline',
                  'scope': 'single tiny random GPT-2, A40, CPU client, loopback, sequential offers',
                  'prefill_tokens': 512, 'vocab': 16384, 'dtype': 'float32',
                  'retention_seconds': 2, 'rows': rows,
                  'host_budget_before': before.get('host_payload_budget'),
                  'host_budget_after_one_fenced_prefill': after.get('host_payload_budget'),
                  'client_cuda_initialized': torch.cuda.is_initialized(),
                  'sources': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                              for name in source_names}}
        (run_dir / 'result.json').write_text(json.dumps(result, sort_keys=True, indent=2) + '\n')
        print(json.dumps({'status': 'passed', 'compact': compact, 'rows': len(rows)}, sort_keys=True), flush=True)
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
