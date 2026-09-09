#!/usr/bin/env python3
"""Bounded public-path slot-layout experiment; see RING_LAYOUT_PILOT_20260906.md."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

# Diagnostic-only wrapper installed in the worker process by this harness.
# It invokes the real production loop and synchronizes only at request bounds.
WORKER_PROBE = r'''
import json, time, torch
import djinn.server.hybrid_executor as _he
_real_generation = _he.run_generation_loop
def _observed_generation(model, inputs, params):
    mgr = model._djinn_ring_streaming
    reg = mgr.ring_buffer.registrations[mgr.model_id]
    assert reg.streaming_layout, "pilot must actually stream"
    spans = []
    def before(_m, _args):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        spans.append((start, end))
    def after(_m, _args, _output):
        spans[-1][1].record()
    pre = model.register_forward_pre_hook(before)
    post = model.register_forward_hook(after)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    b0 = mgr.streamer.stats['total_bytes_prefetched']
    t0 = time.perf_counter()
    try:
        result = _real_generation(model, inputs, params)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - t0) * 1000
        obs = {
            'generation_ms': elapsed,
            'forward_cuda_ms': [a.elapsed_time(b) for a, b in spans],
            'copied_weight_bytes': mgr.streamer.stats['total_bytes_prefetched'] - b0,
            'layout': reg.streaming_layout,
            'backing': mgr.ring_buffer.backing,
            'allocated_bytes': torch.cuda.memory_allocated(),
            'reserved_bytes': torch.cuda.memory_reserved(),
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
        }
        print('LAYOUT_CALL=' + json.dumps(obs), flush=True)
        return result
    finally:
        pre.remove()
        post.remove()
_he.run_generation_loop = _observed_generation
'''


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preflight(ports):
    apps = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
        text=True, timeout=15).strip()
    if apps:
        raise RuntimeError(f"GPU already in use; will not share or stop it: {apps}")
    for port in ports:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', port))


def capture_source(out):
    files = sorted((REPO / 'djinn').rglob('*.py'))
    files += [Path(__file__), HERE / 'djinn_public_arm.py', HERE / 'measurement_protocol.py',
              HERE / 'ring_layout_reduce.py', HERE / 'test_ring_layout_reduce.py',
              HERE / 'RING_LAYOUT_PILOT_20260906.md', REPO / 'tests/test_ring_layout_policy.py',
              REPO / 'tests/test_ring_actual_forward_boundary.py',
              REPO / 'tests/test_ring_tied_mixed_residency.py',
              REPO / 'tests/test_ring_resident_params_bound.py']
    hashes = {}
    for src in files:
        rel = src.relative_to(REPO)
        dst = out / 'executed_source' / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        hashes[str(rel)] = digest(dst)
    (out / 'tracked.patch').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=REPO))
    (out / 'git_status.txt').write_bytes(subprocess.check_output(['git', 'status', '--short'], cwd=REPO))
    return hashes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--slots', type=int, choices=[1, 2, 3], required=True)
    ap.add_argument('--sizing', choices=['legacy', 'exact'], required=True)
    ap.add_argument('--reference', type=Path, required=True)
    ap.add_argument('--warm-calls', type=int, default=5)
    ap.add_argument('--ring-gib', type=float, default=34)
    ap.add_argument('--control-port', type=int, default=15994)
    ap.add_argument('--data-port', type=int, default=15995)
    a = ap.parse_args()
    if a.warm_calls < 1:
        ap.error('warm-calls must be positive')
    preflight((a.control_port, a.data_port))
    a.out.mkdir(parents=True, exist_ok=False)
    ref = json.loads(a.reference.read_text())
    shutil.copyfile(a.reference, a.out / 'reference.json')
    source_hashes = capture_source(a.out)
    env = {
        'GENIE_VMU_RING_BUFFER': 'true', 'GENIE_VMU_RING_BUFFER_GB': str(a.ring_gib),
        'GENIE_VMU_TEXT_RATIO': '.8', 'GENIE_VMU_DATA_RATIO': '.15',
        'GENIE_VMU_STACK_RATIO': '.05', 'DJINN_RING_REQUIRE_VMU': '1',
        'DJINN_RING_STREAMING_SLOTS': str(a.slots), 'DJINN_RING_SLOT_SIZING': a.sizing,
        'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
    }
    os.environ.update(env)
    os.environ.pop('DJINN_PREFETCH_LOOKAHEAD', None)
    manifest = {
        'argv': sys.argv, 'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
        'source_sha256': source_hashes, 'reference_sha256': digest(a.reference),
        'settings': env, 'python': sys.executable, 'python_version': sys.version,
        'gpu_preflight': subprocess.check_output(['nvidia-smi'], text=True),
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'status': 'RUNNING',
    }
    def save():
        (a.out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    save()
    import djinn_public_arm as dpa
    from measurement_protocol import ExperimentConfig
    dpa.SERVER_CODE = WORKER_PROBE + '\n' + dpa.SERVER_CODE
    (a.out / 'worker_program.py').write_text(dpa.SERVER_CODE)
    (a.out / 'client_program.py').write_text(dpa.CLIENT_CODE)
    cfg = ExperimentConfig()
    cfg.prompt_tokens = len(ref['prompt_ids'])
    cfg.generated_tokens = len(ref['generated_ids'])
    arm = dpa.DjinnPublicPathArm(ref['model'], cfg, revision=ref['revision'], ghost=True,
                               control_port=a.control_port, data_port=a.data_port,
                               log_dir=a.out / 'logs')
    stop_monitor = threading.Event()
    contaminated = threading.Event()
    process_samples = []
    def watch_gpu():
        while not stop_monitor.is_set():
            sample = {'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
            try:
                raw = subprocess.check_output(
                    ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'],
                    text=True, timeout=10).strip()
                allowed = {p.pid for p in (arm.server, arm.client) if p is not None}
                unexpected = [line for line in raw.splitlines()
                              if int(line.split(',')[0]) not in allowed]
                sample.update(raw=raw, unexpected=unexpected)
                if unexpected:
                    contaminated.set()
            except Exception as exc:
                sample['error'] = str(exc)
                contaminated.set()  # absent monitoring is not exclusive-use evidence
            process_samples.append(sample)
            # Preserve observation progress even if the session is interrupted
            # before finally runs. The final JSON is still the reducer input.
            with (a.out / 'gpu_process_samples.jsonl').open('a') as fh:
                fh.write(json.dumps(sample) + '\n')
            stop_monitor.wait(1)
    monitor = threading.Thread(target=watch_gpu, daemon=True)
    monitor.start()
    results = []
    try:
        arm.load_model()
        manifest['client_info'] = arm.client_info
        assert arm.client_info['resolved_revision'] == ref['revision']
        assert arm.client_info['ghost']
        save()
        # Full-logit correctness gate happens before accepting performance data.
        fwd = arm.forward_logits(ref['prompt_ids'])
        (a.out / 'oracle_forward.json').write_text(json.dumps(fwd))
        assert fwd['logits_last'] == ref['logits_last'], 'last-position logits differ from independent reference'
        for i in range(a.warm_calls + 1):
            if contaminated.is_set():
                raise RuntimeError('GPU exclusivity lost; preserving and aborting this replicate')
            req = {'input_ids': ref['prompt_ids'], 'max_new_tokens': cfg.generated_tokens,
                   'stop_on_eos': False, 'session_id': f'layout-{i}-{time.time_ns()}'}
            reply = arm._request(req)
            results.append({'index': i, 'cold': i == 0, 'request': req, 'reply': reply})
            (a.out / 'calls.json').write_text(json.dumps(results, indent=2))
            assert reply.get('generated_ids') == ref['generated_ids'], 'generated sequence differs'
            assert reply.get('generated_token_count') == cfg.generated_tokens
            assert reply.get('session_closed') is True, 'session close did not succeed'
            print(f"call {i} {'cold' if i == 0 else 'warm'}: {reply['elapsed_ms']:.2f} ms", flush=True)
        obs = [json.loads(line.split('LAYOUT_CALL=', 1)[1])
               for line in arm.worker_log.read_text().splitlines() if 'LAYOUT_CALL=' in line]
        (a.out / 'worker_calls.json').write_text(json.dumps(obs, indent=2))
        assert len(obs) == len(results), 'missing worker observation'
        for call in obs:
            assert call['backing'] == 'vmu_text_tail'
            assert call['layout']['allocated_slots'] == a.slots
            assert call['layout']['slot_sizing'] == a.sizing
            assert len(call['forward_cuda_ms']) == cfg.generated_tokens
            assert call['copied_weight_bytes'] == (
                cfg.generated_tokens * call['layout']['streamed_weight_bytes_per_pass'])
        manifest['worker_dtype'] = arm.worker_observations()
        assert manifest['worker_dtype'], 'worker dtype observation absent'
        assert all(json.loads(item)['ring_alloc_dtypes'] == ['torch.float16']
                   for item in manifest['worker_dtype']), 'worker precision mismatch'
        manifest['measurement_completed_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        manifest['status'] = 'PASS'
    except BaseException as exc:
        manifest['status'] = 'FAIL'
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        # Monitor the executing experiment, not CUDA context destruction.
        # nvidia-smi can block during teardown after the last response. Stop and
        # join before closing our subprocesses; never erase an earlier gap.
        stop_monitor.set()
        monitor.join(timeout=15)
        manifest['gpu_monitor_stopped_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        arm.close()
        (a.out / 'gpu_process_samples.json').write_text(json.dumps(process_samples, indent=2))
        if contaminated.is_set() or monitor.is_alive():
            manifest['status'] = 'CONTAMINATED_GPU'
        manifest['source_drift'] = [p for p, sha in source_hashes.items() if digest(REPO / p) != sha]
        if manifest['source_drift']:
            manifest['status'] = 'INVALID_SOURCE_DRIFT'
        manifest['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        save()
        hashes = {str(p.relative_to(a.out)): digest(p) for p in a.out.rglob('*') if p.is_file()}
        (a.out / 'SHA256.json').write_text(json.dumps(hashes, indent=2, sort_keys=True))
    return 0 if manifest['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
