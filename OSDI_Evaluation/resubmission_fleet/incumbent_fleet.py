"""Actual vLLM/LMCache qualification through a bounded loopback batch adapter.

No GPU-prefix reset belongs in a timing campaign. R2 explicitly induces a reset
to distinguish external restore from GPU reuse. The adapter returns generated
IDs and counters, never KV. It is not the stock vLLM HTTP interface.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.metadata
import json
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

from fleet_common import G, MODEL, REVISION, REPO, capture, digest, identity, seal, verify, write_json

AUTH = b'r9r-incumbent-loopback-not-a-security-boundary'
PYTHON = REPO.parent / '.venv-r7-incumbent-complete-py311/bin/python'


def metric(metrics, name):
    hits = [m for m in metrics if m['name'] == name]
    if len(hits) != 1 or type(hits[0].get('value')) not in (int, float):
        raise ValueError('missing/duplicate/non-numeric metric: ' + name)
    return hits[0]['value']


def reduce_incumbent(report, reference):
    fx = reference['fixture']
    phases = ('initial', 'gpu_hit', 'external_restore')
    expected = [(p, r['id']) for p in phases for r in fx['rows']]
    rows = report.get('rows', [])
    keys = [(r.get('phase'), r.get('id')) for r in rows]
    refs = {(r['id'], r['visit']): r for r in reference['rows']}
    checks = {'complete_unique_rows': sorted(keys) == sorted(expected) and len(keys) == len(set(keys)),
              'input_identity': report.get('fixture_sha256') == identity(fx),
              'native_controls_agree': reference.get('native_controls_agree') is True,
              'gpu_free_client': report.get('client_visible_gpus') == 0 and report.get('client_cuda_initialized') is False,
              'all_native_generated_ids': bool(rows) and all(
                  r.get('generated_ids') == refs.get((r.get('id'), 1 if r.get('phase') == 'external_restore' else 0), {}).get('generated_ids')
                  and len(r.get('generated_ids', [])) == G and not r.get('error') for r in rows),
              'all_input_transcripts': bool(rows) and all(
                  r.get('prompt_ids') == refs.get((r.get('id'), 1 if r.get('phase') == 'external_restore' else 0), {}).get('prompt_ids') for r in rows),
              'reset_succeeded': bool(report.get('reset_attempts')) and report['reset_attempts'][-1]['success'] is True,
              'same_precision': report.get('server_info', {}).get('dtype') == 'float16',
              'worker_shutdown': report.get('shutdown_ack') is True}
    restored = [r for r in rows if r.get('phase') == 'external_restore']
    retained = [r for r in rows if r.get('phase') == 'gpu_hit']
    # The obligation is observed reuse, not a promise to reuse the maximal
    # prefix. Engine scheduling/block policies may legally recompute a tail.
    checks['retained_prefix_observed'] = len(retained) == fx['n'] and all(
        type(r.get('num_cached_tokens')) is int and 0 < r['num_cached_tokens'] <= fx['context']
        for r in retained)
    expected_cached = (fx['context'] + G - 1) // 16 * 16
    checks['expected_external_prefix'] = len(restored) == fx['n'] and all(
        r.get('num_cached_tokens') == expected_cached for r in restored)
    try:
        delta = metric(report['external_metrics_after'], 'vllm:external_prefix_cache_hits') - metric(
            report['external_metrics_before'], 'vllm:external_prefix_cache_hits')
        checks['external_hit_counter'] = delta == expected_cached * fx['n']
    except (KeyError, ValueError, TypeError):
        delta = None
        checks['external_hit_counter'] = False
    return {'schema': 'r9r-incumbent-reduction/1', 'checks': checks, 'qualified': all(checks.values()),
            'external_hit_delta': delta, 'performance_comparison': False,
            'scope': 'finite greedy outputs and explicit external-prefix control; not task quality or a pressure result'}


def worker(out):
    os.environ.update(VLLM_WORKER_MULTIPROC_METHOD='spawn', CUDA_HOME='/usr/local/cuda-12.9',
                      CC='/usr/bin/gcc', CXX='/usr/bin/g++')
    os.environ['PATH'] = '/usr/local/cuda-12.9/bin' + os.pathsep + os.environ['PATH']
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    llm = child = None
    with (out / 'lmcache.log').open('x') as log:
        try:
            command = [str(PYTHON.parent / 'lmcache'), 'server', '--host', '127.0.0.1', '--port', '15995',
                       '--http-host', '127.0.0.1', '--http-port', '15996', '--prometheus-port', '15997',
                       '--l1-size-gb', '48', '--eviction-policy', 'LRU', '--chunk-size', '16']
            write_json(out / 'lmcache_command.json', command)
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 120
            while True:
                if child.poll() is not None:
                    raise RuntimeError('LMCache server exited during startup')
                try:
                    with socket.create_connection(('127.0.0.1', 15995), timeout=.2):
                        break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError('LMCache startup timeout')
                    time.sleep(.1)
            config = dict(model=MODEL, revision=REVISION, tokenizer_revision=REVISION, dtype='float16',
                          max_model_len=8448, gpu_memory_utilization=.90, max_num_seqs=80,
                          max_num_batched_tokens=8192, block_size=16, enforce_eager=True,
                          enable_prefix_caching=True, disable_log_stats=False)
            transfer = KVTransferConfig(kv_connector='LMCacheMPConnector', kv_role='kv_both',
                kv_connector_module_path='lmcache.integration.vllm.lmcache_mp_connector',
                kv_connector_extra_config={'lmcache.mp.host': '127.0.0.1', 'lmcache.mp.port': 15995})
            info = {'dtype': 'float16', 'config': config, 'environment': {
                k: importlib.metadata.version(k) for k in ('torch', 'vllm', 'lmcache', 'transformers')}}
            write_json(out / 'engine_config.json', info)
            llm = LLM(**config, kv_transfer_config=transfer)
            info['dtype'] = str(llm.llm_engine.model_config.dtype).removeprefix('torch.')
            params = SamplingParams(temperature=0, max_tokens=G, ignore_eos=True, repetition_penalty=1, top_p=1)
            with Listener(('127.0.0.1', 15998), authkey=AUTH) as listener:
                write_json(out / 'ready.json', info)
                with listener.accept() as conn:
                    while True:
                        command = conn.recv()
                        op = command['op']
                        if op == 'stop':
                            conn.send({'ok': True})
                            break
                        if op == 'reset':
                            ok = llm.reset_prefix_cache(reset_running_requests=False, reset_connector=False)
                            conn.send({'ok': True, 'success': ok})
                        elif op == 'metrics':
                            conn.send({'ok': True, 'metrics': [asdict(m) for m in llm.get_metrics()]})
                        elif op == 'generate':
                            outputs = llm.generate([{'prompt_token_ids': c['prompt_ids']} for c in command['rows']], params, use_tqdm=False)
                            if len(outputs) != len(command['rows']):
                                raise RuntimeError('incumbent omitted a response')
                            rows = [{'id': c['id'], 'prompt_ids': c['prompt_ids'],
                                     'generated_ids': list(o.outputs[0].token_ids),
                                     'num_cached_tokens': o.num_cached_tokens,
                                     'finish_reason': o.outputs[0].finish_reason}
                                    for c, o in zip(command['rows'], outputs, strict=True)]
                            conn.send({'ok': True, 'rows': rows})
                        else:
                            raise ValueError('unknown adapter operation')
        finally:
            try:
                if llm is not None:
                    llm.llm_engine.engine_core.shutdown()
            finally:
                if child is not None and child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait(timeout=10)


def client(out, reference):
    import torch
    assert torch.cuda.device_count() == 0 and not torch.cuda.is_initialized()
    ref = json.loads((reference / 'reference.json').read_text())
    fx = ref['fixture']
    report = {'fixture_sha256': identity(fx), 'client_visible_gpus': 0, 'client_cuda_initialized': False,
              'server_info': json.loads((out / 'ready.json').read_text()), 'rows': [], 'reset_attempts': []}
    with Client(('127.0.0.1', 15998), authkey=AUTH) as conn:
        def request(op, **kwargs):
            conn.send({'op': op, **kwargs})
            result = conn.recv()
            if not result.get('ok'):
                raise RuntimeError('baseline adapter request failed: ' + repr(result))
            return result
        try:
            for phase in ('initial', 'gpu_hit', 'external_restore'):
                visit = 1 if phase == 'external_restore' else 0
                rows = [{'id': r['id'], 'prompt_ids': r['prompt_ids']} for r in ref['rows'] if r['visit'] == visit]
                if phase == 'external_restore':
                    deadline = time.monotonic() + 60
                    while True:
                        ok = request('reset')['success']
                        report['reset_attempts'].append({'success': ok, 't': time.monotonic()})
                        if ok:
                            break
                        if time.monotonic() > deadline:
                            raise TimeoutError('GPU prefix reset never became valid')
                        time.sleep(.1)
                    report['external_metrics_before'] = request('metrics')['metrics']
                begin = time.monotonic()
                responses = request('generate', rows=rows)['rows']
                report['rows'].extend(dict(r, phase=phase) for r in responses)
                report[phase + '_batch_ms_diagnostic_only'] = (time.monotonic() - begin) * 1000
                if phase == 'external_restore':
                    report['external_metrics_after'] = request('metrics')['metrics']
                print(json.dumps({'phase': phase, 'outputs': [r['generated_ids'] for r in responses],
                                  'cached': [r['num_cached_tokens'] for r in responses]}), flush=True)
            report['shutdown_ack'] = request('stop')['ok']
        finally:
            write_json(out / 'client_report.json', report)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('role', choices=('run', 'worker', 'client'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--reference', type=Path, required=True)
    a = ap.parse_args()
    if a.role == 'worker':
        return worker(a.out)
    if a.role == 'client':
        return client(a.out, a.reference)
    verify(a.reference)
    if not json.loads((a.reference / 'reference.json').read_text())['native_controls_agree']:
        raise ValueError('native control gate has not passed')
    for port in (15995, 15996, 15997, 15998):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(('127.0.0.1', port))
    out = capture(a.out)
    site = PYTHON.parent.parent / 'lib/python3.11/site-packages'
    # Full selected connector/scheduler sources, not only package version names.
    import shutil
    for folder in ('lmcache/integration/vllm', 'lmcache/v1/multiprocess', 'vllm/v1/core', 'vllm/entrypoints'):
        for path in (site / folder).rglob('*.py'):
            target = out / 'incumbent_source' / path.relative_to(site)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    write_json(out / 'protocol.json', {'schema': 'r9r-incumbent-qualification/1',
        'reference': str(a.reference), 'reference_manifest_sha256': digest(a.reference / 'manifest.json'),
        'scope': 'qualification with induced GPU-prefix reset; not comparative latency',
        'service_objective': None, 'delta_min': None, 'tau_max': None})
    common = ['--out', str(out), '--reference', str(a.reference)]
    env = dict(os.environ, PYTHONPATH=str(REPO), PATH=str(PYTHON.parent) + os.pathsep + os.environ['PATH'])
    child = None
    try:
        with (out / 'worker.log').open('x') as log:
            child = subprocess.Popen([str(PYTHON), '-B', __file__, 'worker'] + common, env=env, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 900
            while not (out / 'ready.json').exists():
                if child.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('baseline worker startup failed')
                time.sleep(.1)
            with (out / 'client.log').open('x') as client_log:
                result = subprocess.run([sys.executable, '-B', __file__, 'client'] + common,
                    env=dict(env, CUDA_VISIBLE_DEVICES=''), stdout=client_log, stderr=subprocess.STDOUT, timeout=600)
            child.wait(timeout=120)
            write_json(out / 'exit.json', {'client': result.returncode, 'worker': child.returncode})
            if result.returncode or child.returncode:
                raise RuntimeError('baseline execution failed')
        reduced = reduce_incumbent(json.loads((out / 'client_report.json').read_text()),
                                   json.loads((a.reference / 'reference.json').read_text()))
        write_json(out / 'reduction.json', reduced)
        print(json.dumps(reduced), flush=True)
        return 0 if reduced['qualified'] else 2
    except BaseException as exc:
        write_json(out / 'failure.json', {'error': repr(exc), 'traceback': traceback.format_exc()})
        raise
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)
        seal(out)


if __name__ == '__main__':
    raise SystemExit(main())
