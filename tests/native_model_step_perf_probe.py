"""CPU client benchmark for the same-output native model-step owner."""
import hashlib
import json
import os
from pathlib import Path
import random
import socket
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
from tests.model_step_perf_probe import rpc

torch.set_num_threads(1)


def main():
    run_dir, seed, samples = Path(sys.argv[1]).resolve(), int(sys.argv[2]), int(sys.argv[3])
    if not 4 <= samples <= 30:
        raise ValueError('invalid bounded benchmark configuration')
    checkpoint = run_dir / 'scratch' / 'tiny-model'
    checkpoint.mkdir()
    torch.manual_seed(929)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=16384, n_positions=512, n_ctx=512,
        n_embd=16, n_layer=1, n_head=2, attn_pdrop=0, embd_pdrop=0, resid_pdrop=0)).eval()
    model.save_pretrained(checkpoint)
    long_tensor = torch.tensor([[((i * 31) % 16000) for i in range(512)]], dtype=torch.long)
    prefix, next_token = list(range(101, 109)), [109]
    prefix_tensor, next_tensor = torch.tensor([prefix]), torch.tensor([next_token])
    with torch.inference_mode():
        oracle_long = model(long_tensor).logits[:, -1:, :].clone()
        oracle_decode = model(torch.tensor([prefix + next_token])).logits[:, -1:, :].clone()
    with socket.socket() as reservation:
        reservation.bind(('127.0.0.1', 0))
        port = reservation.getsockname()[1]
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES='0',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    owner = ROOT / 'tests' / 'native_model_step_owner.py'
    process = None
    try:
        with (run_dir / 'worker.log').open('w') as log:
            process = subprocess.Popen([sys.executable, '-B', str(owner), str(checkpoint), str(port)],
                                       cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 60
        while True:
            if process.poll() is not None:
                raise RuntimeError('native owner exited during startup')
            try:
                with socket.create_connection(('127.0.0.1', port), timeout=.2):
                    break
            except OSError:
                if time.monotonic() > deadline:
                    raise TimeoutError('native owner startup timed out')
                time.sleep(.1)
        caps = rpc(port, MessageType.GET_CAPABILITIES, SecureSerializer.serialize_request({}))
        worker_epoch = caps['worker_process_epoch']

        def encode(sid, values, sequence, base, phase):
            metadata = {'session_id': sid, 'epoch': 1, 'session_prompt': 'delta',
                'execution_phase': phase, 'logits_reduction': 'last_token',
                'model_step': {'worker_epoch': worker_epoch, 'sequence': sequence,
                               'base_version': base, 'acknowledged': sequence - 1}}
            return Codec.serialize_execute_request('perf-model', {'input_ids': values},
                                                   extra_metadata=metadata)

        def close(sid):
            value = rpc(port, MessageType.CLOSE_SESSION,
                        SecureSerializer.serialize_request({'session_id': sid, 'epoch': 1}))
            if value.get('status') != 'success':
                raise RuntimeError(f'native session close failed: {value}')

        before = rpc(port, MessageType.RESOURCE_REPORT, SecureSerializer.serialize_request({}))
        retry_body = encode('retry-control', long_tensor, 1, 0, 'prefill')
        first, first_metrics, status, message = rpc(port, MessageType.EXECUTE_MODEL, retry_body)
        assert status == 'success', (status, message, first_metrics)
        replay, replay_metrics, status, message = rpc(port, MessageType.EXECUTE_MODEL, retry_body)
        assert status == 'success', (status, message, replay_metrics)
        torch.testing.assert_close(first, oracle_long, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(replay, first, atol=0, rtol=0)
        after = rpc(port, MessageType.RESOURCE_REPORT, SecureSerializer.serialize_request({}))
        assert after['native_forwards'] - before['native_forwards'] == 1
        altered = encode('retry-control', torch.tensor([[3, 4]]), 1, 0, 'prefill')
        _, metrics, status, _ = rpc(port, MessageType.EXECUTE_MODEL, altered)
        assert status == 'error' and metrics['error_code'] == 'MODEL_STEP_ID_CONFLICT'
        close('retry-control')
        time.sleep(2.2)
        _, metrics, status, _ = rpc(port, MessageType.EXECUTE_MODEL, retry_body)
        assert status == 'error' and metrics['error_code'] == 'MODEL_STEP_RESULT_EXPIRED'
        assert metrics['model_step']['effect'] == 'committed'

        rows = []
        for repetition in range(samples + 2):
            # Match the positions of the fenced arms in the Djinn probe, so a
            # common seed gives the two owners the same per-round order.
            order = [('extra', 'prefill'), ('native', 'prefill'),
                     ('extra', 'decode'), ('native', 'decode')]
            random.Random(seed * 1000 + repetition).shuffle(order)
            for mode, case in order:
                sid = f'{mode}-{case}-{repetition}'
                if case == 'decode':
                    initial = encode(sid, prefix_tensor, 1, 0, 'prefill')
                    _, _, status, message = rpc(port, MessageType.EXECUTE_MODEL, initial)
                    assert status == 'success', message
                    values, sequence, base, phase = next_tensor, 2, 1, 'decode'
                else:
                    values, sequence, base, phase = long_tensor, 1, 0, 'prefill'
                started = time.perf_counter_ns()
                payload = encode(sid, values, sequence, base, phase)
                result, metrics, status, message = rpc(port, MessageType.EXECUTE_MODEL, payload)
                elapsed = (time.perf_counter_ns() - started) / 1e6
                if status != 'success':
                    raise RuntimeError(f'{case}: {message}, {metrics}')
                torch.testing.assert_close(result, oracle_long if case == 'prefill' else oracle_decode,
                                           atol=2e-5, rtol=2e-5)
                descriptor = metrics['output_descriptor']
                assert descriptor['original_sequence_length'] == (512 if case == 'prefill' else 1)
                rows.append({'mode': mode, 'case': case, 'latency_ms': elapsed,
                             'warmup': repetition < 2, 'repetition': repetition})
                close(sid)
        sources = ['djinn/__init__.py', 'tests/native_model_step_owner.py', 'tests/native_model_step_perf_probe.py',
                   'tests/model_step_perf_probe.py', 'djinn/core/model_execution_serializer.py',
                   'djinn/backend/runtime/host_memory.py']
        result = {'scope': 'single native PyTorch owner, A40, CPU client, loopback, sequential offers',
                  'contract': 'literal-delta KV, exact last row, sequence/version fencing and two-second reply retention',
                  'limitations': 'no Djinn VMU, multi-tenant quota, scheduling, or parking',
                  'samples_per_arm': samples, 'rows': rows, 'seed': seed,
                  'duplicate_forward_count': after['native_forwards'] - before['native_forwards'],
                  'host_budget_after_one_fenced_prefill': after['host_payload_budget'],
                  'client_cuda_initialized': torch.cuda.is_initialized(),
                  'sources': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources}}
        (run_dir / 'result.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
        print(json.dumps({'status': 'passed', 'rows': len(rows)}, sort_keys=True), flush=True)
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
