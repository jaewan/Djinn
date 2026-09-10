"""R9-S actual vLLM adapter; independent output scoring is performed separately.

Run under the existing exclusive GPU/host supervisor. Descendants keep its
process group so its census and safety fuse still account for all work.
Qualification: cold visit 0, dependent retained visit 1, then (LMCache only)
GPU-cache reset and replay of that same visit-1 prompt. Retained is not GPU-only.
Timed mode: two batched dependent visits, no logprobs and no cache reset.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.metadata
import json
import math
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
from urllib.request import urlopen

from fleet_common import G, MODEL_PATH, REPO, REVISION, capture, digest, identity, seal, write_json

# Keep the venv launcher path: resolving its symlink would bypass the venv.
PYTHON = Path(os.path.abspath(os.path.expanduser(os.environ.get(
    'DJINN_FLEET_INCUMBENT_PYTHON',
    str(REPO.parent / '.venv-r7-incumbent-complete-py311/bin/python')))))
AUTH = b'r9s-incumbent-loopback-not-a-security-boundary'
ADDRESS = ('127.0.0.1', 15998)
MAX_MODEL_LEN = 8448
VOCAB_SIZE = 152064
WARM_IDS = [23, 42, 87, 99] * 8
CACHE_METRICS = ('vllm:prefix_cache_queries', 'vllm:prefix_cache_hits',
                 'vllm:external_prefix_cache_queries', 'vllm:external_prefix_cache_hits')


def token_ids(value):
    return isinstance(value, list) and bool(value) and all(
        type(x) is int and 0 <= x < VOCAB_SIZE for x in value)


def validate_fixture(fixture):
    rows = fixture.get('rows') if isinstance(fixture, dict) else None
    if not isinstance(rows, list) or not 1 <= len(rows) <= 80:
        raise ValueError('fixture must contain 1..80 rows')
    ids = [r.get('id') for r in rows if isinstance(r, dict)]
    if len(ids) != len(rows) or any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError('fixture session IDs must be nonempty and unique')
    if fixture.get('n', len(rows)) != len(rows) or fixture.get('generated_tokens', G) != G or fixture.get('visits', 2) != 2:
        raise ValueError('fixture population/output/visit count mismatch')
    for row in rows:
        if not token_ids(row.get('prompt_ids')) or not token_ids(row.get('tool_ids')):
            raise ValueError('fixture contains invalid prompt/tool token IDs')
        if len(row['prompt_ids']) + len(row['tool_ids']) + 2 * G > MAX_MODEL_LEN:
            raise ValueError('fixture exceeds the declared model length')
    return fixture


def engine_config():
    return dict(model=str(MODEL_PATH), revision=REVISION, tokenizer_revision=REVISION,
                dtype='float16', max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=.90,
                max_num_seqs=80, max_num_batched_tokens=8192, block_size=16,
                enforce_eager=False, enable_prefix_caching=True, disable_log_stats=False,
                cpu_offload_gb=0, kv_offloading_size=None, logprobs_mode='raw_logprobs')


def sampling_kwargs(mode):
    if mode not in ('qualification', 'timed'):
        raise ValueError('invalid mode')
    return dict(temperature=0, max_tokens=G, ignore_eos=True, repetition_penalty=1,
                top_p=1, logprobs=0 if mode == 'qualification' else None, detokenize=False)


def phases(connector, mode):
    if connector not in ('lmcache', 'none') or mode not in ('qualification', 'timed'):
        raise ValueError('invalid connector/mode')
    if mode == 'timed':
        return [('visit0', 0), ('visit1', 1)]
    return [('cold', 0), ('retained', 1)] + ([('external_restore', 1)] if connector == 'lmcache' else [])


def counters(metrics):
    result = {}
    for name in CACHE_METRICS:
        values = [r.get('value') for r in metrics if r.get('name') == name]
        if len(values) != 1 or type(values[0]) not in (float, int) or not math.isfinite(values[0]) or values[0] < 0:
            raise ValueError('missing/duplicate/nonfinite cache counter: ' + name)
        result[name] = values[0]
    return result


def counter_delta(before, after):
    left, right = counters(before), counters(after)
    delta = {name: right[name] - left[name] for name in CACHE_METRICS}
    if any(value < 0 for value in delta.values()):
        raise ValueError('cache counters decreased within phase')
    return delta


def pack_outputs(requests, outputs, diagnostic):
    """Validate engine-returned identity/completion, retaining every offered row."""
    rows = []
    seen = set()
    for index, request in enumerate(requests):
        row = {'id': request['id'], 'submitted_prompt_ids': list(request['prompt_ids'])}
        try:
            output = outputs[index]
            row['engine_request_id'] = output.request_id
            row['prompt_ids'] = list(output.prompt_token_ids) if output.prompt_token_ids is not None else None
            row['full_prompt_ids'] = row['prompt_ids']
            row['finished'] = output.finished
            row['num_cached_tokens'] = output.num_cached_tokens
            row['num_cache_creation_tokens'] = getattr(output, 'num_cache_creation_tokens', None)
            if not isinstance(output.request_id, str) or not output.request_id or output.request_id in seen:
                raise ValueError('missing/duplicate engine request ID')
            seen.add(output.request_id)
            if row['prompt_ids'] != request['prompt_ids']:
                raise ValueError('engine-returned prompt differs from submitted transcript')
            if len(output.outputs) != 1:
                raise ValueError('engine did not return exactly one completion')
            completion = output.outputs[0]
            row.update(completion_index=completion.index, generated_ids=list(completion.token_ids),
                       finish_reason=completion.finish_reason, stop_reason=completion.stop_reason)
            if not token_ids(row['generated_ids']) or len(row['generated_ids']) != G:
                raise ValueError('engine returned invalid generated IDs/count')
            if output.finished is not True or completion.index != 0 or completion.finish_reason != 'length':
                raise ValueError('engine did not finish the fixed-length completion')
            if type(output.num_cached_tokens) is not int or not 0 <= output.num_cached_tokens <= len(request['prompt_ids']):
                raise ValueError('engine returned invalid cached-token count')
            if diagnostic:
                selected = []
                row['selected_token_logprobs'] = selected
                if completion.logprobs is None or len(completion.logprobs) != G:
                    raise ValueError('missing per-generated-token logprobs')
                for token, distribution in zip(row['generated_ids'], completion.logprobs, strict=True):
                    entry = distribution[token]
                    value = float(entry.logprob)
                    if not math.isfinite(value):
                        row['nonfinite_logprob'] = repr(value)
                        raise ValueError('nonfinite selected-token logprob')
                    selected.append({'token_id': token, 'logprob': value, 'rank': entry.rank})
        except Exception as exc:
            row['error'] = repr(exc)
        if len(outputs) != len(requests):
            row['error'] = 'engine output count mismatch: expected %d, received %d' % (len(requests), len(outputs))
        rows.append(row)
    return rows


def durable_event(out, event):
    with (Path(out) / 'events.jsonl').open('a') as stream:
        stream.write(json.dumps(event, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def run_protocol(fixture, connector, mode, request, record):
    """Pure orchestration seam for CPU failure/identity tests and pilot reuse."""
    validate_fixture(fixture)
    schedule = phases(connector, mode)
    report = {'schema': 'r9s-incumbent/1', 'fixture': fixture, 'fixture_sha256': identity(fixture),
              'connector': connector, 'mode': mode, 'policy': 'no-offload' if connector == 'none' else 'vllm-lmcache',
              'rows': [], 'phase_observations': {}, 'reset_attempts': [],
              'numerical_qualified': False, 'independent_output_scoring_required': True,
              'timing': 'batch times exclude barrier metrics/journaling; cohort includes them',
              'batch_policy': 'all ready cases submitted together; dependent visits use own outputs'}
    first = {}
    start = time.monotonic()
    try:
        for phase, visit in schedule:
            if phase == 'external_restore':
                deadline = time.monotonic() + 60
                while True:
                    reply = request('reset')
                    attempt = {'success': reply.get('success') is True, 't': time.monotonic()}
                    report['reset_attempts'].append(attempt)
                    record({'kind': 'reset', **attempt})
                    if attempt['success']:
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError('GPU-only prefix-cache reset did not succeed')
                    time.sleep(.1)
            ready, skipped = [], []
            for case in fixture['rows']:
                if visit and (case['id'] not in first or first[case['id']].get('error')):
                    skipped.append({'id': case['id'], 'phase': phase, 'visit': visit,
                                    'submitted': False, 'error': 'first visit failed; dependent visit not submitted'})
                    continue
                prompt = list(case['prompt_ids'])
                if visit:
                    prompt += first[case['id']]['generated_ids'] + case['tool_ids']
                ready.append({'id': case['id'], 'prompt_ids': prompt})
            report['rows'].extend(skipped)
            record({'kind': 'phase_submitted', 'phase': phase, 'visit': visit, 'requests': ready, 'skipped': skipped})
            observations = report['phase_observations'][phase] = {}
            observations['before'] = request('metrics')
            begin = time.monotonic()
            reply = request('generate', rows=ready) if ready else {'rows': []}
            end = time.monotonic()
            received = reply.get('rows', [])
            if [r.get('id') for r in received] != [r['id'] for r in ready]:
                record({'kind': 'invalid_response', 'phase': phase, 'reply': reply})
                raise ValueError('adapter omitted, duplicated, or reordered session rows')
            batch = [dict(row, phase=phase, visit=visit, submitted=True,
                          batch_submitted_at=begin, batch_response_at=end) for row in received]
            for submitted, row in zip(ready, batch, strict=True):
                if not row.get('error') and (
                        row.get('submitted_prompt_ids') != submitted['prompt_ids'] or
                        row.get('full_prompt_ids') != submitted['prompt_ids'] or
                        not token_ids(row.get('generated_ids')) or len(row['generated_ids']) != G or
                        row.get('finished') is not True or row.get('finish_reason') != 'length'):
                    row['error'] = 'client validation rejected adapter history/output/completion'
            report['rows'].extend(batch)
            if not visit:
                first = {row['id']: row for row in batch}
            observations['batch_s'] = end - begin
            record({'kind': 'phase_response', 'phase': phase, 'rows': batch, 'batch_s': end - begin})
            observations['after'] = request('metrics')
            observations['counter_delta'] = counter_delta(observations['before']['metrics'], observations['after']['metrics'])
            record({'kind': 'phase_observations', 'phase': phase, **observations})
    except Exception as exc:
        report['error'] = repr(exc)
        record({'kind': 'protocol_failure', 'error': repr(exc), 'traceback': traceback.format_exc()})
    finally:
        report['cohort_s'] = time.monotonic() - start
        present = {(r['phase'], r['id']) for r in report['rows']}
        missing = [{'id': row['id'], 'phase': phase, 'visit': visit, 'submitted': None,
                    'error': 'unfinished after acquisition failure; see durable phase_submitted events'}
                   for phase, visit in schedule for row in fixture['rows'] if (phase, row['id']) not in present]
        report['rows'].extend(missing)
        if missing:
            record({'kind': 'unfinished_rows', 'rows': missing})
    report['acquisition_valid'] = not report.get('error') and all(not r.get('error') for r in report['rows'])
    report['offered_sessions'] = len(fixture['rows'])
    report['completed_session_outputs'] = sum(all(
        any(r['id'] == case['id'] and r['visit'] == visit and not r.get('error') for r in report['rows'])
        for visit in (0, 1)) for case in fixture['rows'])
    if mode == 'qualification' and report['acquisition_valid']:
        retained = report['phase_observations']['retained']['counter_delta']
        checks = {'retained_reuse_observed': retained[CACHE_METRICS[1]] + retained[CACHE_METRICS[3]] > 0}
        if connector == 'lmcache':
            external = report['phase_observations']['external_restore']['counter_delta']
            checks.update(gpu_reset_succeeded=report['reset_attempts'][-1]['success'],
                          external_reuse_observed=external[CACHE_METRICS[3]] > 0,
                          reset_left_no_local_hits=external[CACHE_METRICS[1]] == 0)
        else:
            checks['no_external_reuse'] = all(obs['counter_delta'][CACHE_METRICS[3]] == 0
                                              for obs in report['phase_observations'].values())
        report['control_checks'] = checks
        # The workload may exceed connector-free cache capacity. Eviction and
        # correct recomputation are permitted; zero hits are not a wrong answer.
        # Small qualification fixtures still demonstrate that APC actually works.
        reuse_required = not (connector == 'none' and fixture.get('fixture_role') == 'workload')
        report['control_policy'] = {'schema': 'r9s-reuse-controls/2',
                                    'retained_reuse_required': reuse_required}
        report['control_checks_passed'] = all(value for key, value in checks.items()
            if key != 'retained_reuse_observed' or reuse_required)
    return report


def process_tree(root_pid):
    """Read descendant PID/start-time pairs; never target a foreign process group."""
    entries = {}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields = path.read_text().rsplit(')', 1)[1].split()
            entries[int(path.parent.name)] = (int(fields[1]), fields[19])
        except (OSError, ValueError, IndexError):
            continue
    owned = {root_pid}
    while True:
        added = {pid for pid, (parent, _) in entries.items() if parent in owned} - owned
        if not added:
            break
        owned.update(added)
    return {pid: entries[pid][1] for pid in owned if pid != root_pid and pid in entries}


def signal_owned(known, sig):
    for pid, started in known.items():
        try:
            fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
            if fields[19] == started:
                os.kill(pid, sig)
        except (ProcessLookupError, FileNotFoundError):
            pass


def interrupted(signum, frame):
    raise SystemExit(128 + signum)


def worker(out, fixture, connector, mode):
    signal.signal(signal.SIGTERM, interrupted)
    os.environ.update(VLLM_WORKER_MULTIPROC_METHOD='spawn', CUDA_HOME='/usr/local/cuda-12.9',
                      CC='/usr/bin/gcc', CXX='/usr/bin/g++')
    os.environ['PATH'] = '/usr/local/cuda-12.9/bin' + os.pathsep + os.environ['PATH']
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    llm = child = None
    try:
        transfer = None
        if connector == 'lmcache':
            command = [str(PYTHON.parent / 'lmcache'), 'server', '--host', '127.0.0.1', '--port', '15995',
                       '--http-host', '127.0.0.1', '--http-port', '15996', '--prometheus-port', '15997',
                       '--l1-size-gb', '48', '--eviction-policy', 'LRU', '--chunk-size', '16']
            write_json(out / 'lmcache_command.json', command)
            with (out / 'lmcache.log').open('x') as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 120
            while True:
                if child.poll() is not None:
                    raise RuntimeError('LMCache exited during startup')
                try:
                    with socket.create_connection(('127.0.0.1', 15995), timeout=.2):
                        break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError('LMCache startup timeout')
                    time.sleep(.1)
            transfer = KVTransferConfig(kv_connector='LMCacheMPConnector', kv_role='kv_both',
                kv_connector_module_path='lmcache.integration.vllm.lmcache_mp_connector',
                kv_connector_extra_config={'lmcache.mp.host': '127.0.0.1', 'lmcache.mp.port': 15995})
        config = engine_config()
        info = {'config': config, 'connector': connector, 'mode': mode, 'fixture_sha256': identity(fixture),
                'environment': {name: importlib.metadata.version(name) for name in ('torch', 'vllm', 'lmcache', 'transformers')}}
        write_json(out / 'engine_config.json', info)
        llm = LLM(**config, kv_transfer_config=transfer)
        info['dtype'] = str(llm.llm_engine.model_config.dtype).removeprefix('torch.')
        if info['dtype'] != 'float16':
            raise ValueError('engine did not resolve to FP16')
        resolved = llm.llm_engine.vllm_config
        info['resolved'] = {'kv_connector': resolved.kv_transfer_config.kv_connector if resolved.kv_transfer_config else None,
                            'kv_cache_dtype': resolved.cache_config.cache_dtype,
                            'enforce_eager': resolved.model_config.enforce_eager,
                            'max_num_seqs': resolved.scheduler_config.max_num_seqs,
                            'max_num_batched_tokens': resolved.scheduler_config.max_num_batched_tokens,
                            'compilation_config': repr(resolved.compilation_config)}
        expected_connector = 'LMCacheMPConnector' if connector == 'lmcache' else None
        if info['resolved']['kv_connector'] != expected_connector or info['resolved']['enforce_eager']:
            raise ValueError('engine resolved to a different connector/eager policy')
        params = SamplingParams(**sampling_kwargs(mode))
        with Listener(ADDRESS, authkey=AUTH) as listener:
            write_json(out / 'ready.json', info)
            with listener.accept() as conn:
                while True:
                    try:
                        command = conn.recv()
                    except EOFError:
                        break
                    op = command.get('op')
                    try:
                        if op == 'stop':
                            conn.send({'ok': True})
                            break
                        if op == 'reset':
                            if mode != 'qualification' or connector != 'lmcache':
                                raise ValueError('reset allowed only in LMCache qualification')
                            reply = {'success': llm.reset_prefix_cache(reset_running_requests=False, reset_connector=False)}
                        elif op == 'metrics':
                            reply = {'metrics': [asdict(m) for m in llm.get_metrics()]}
                            if connector == 'lmcache':
                                try:
                                    with urlopen('http://127.0.0.1:15997/metrics', timeout=5) as response:
                                        reply['lmcache_prometheus'] = response.read().decode()
                                except Exception as exc:
                                    reply['lmcache_metrics_error'] = repr(exc)
                        elif op == 'generate':
                            rows = command['rows']
                            if not isinstance(rows, list) or not 1 <= len(rows) <= 80 or any(
                                    not isinstance(r, dict) or not isinstance(r.get('id'), str) or not token_ids(r.get('prompt_ids'))
                                    or len(r['prompt_ids']) + G > MAX_MODEL_LEN for r in rows):
                                raise ValueError('invalid batch request')
                            outputs = llm.generate([{'prompt_token_ids': r['prompt_ids']} for r in rows], params, use_tqdm=False)
                            reply = {'rows': pack_outputs(rows, outputs, mode == 'qualification'),
                                     'engine_output_count': len(outputs)}
                        else:
                            raise ValueError('unknown adapter operation')
                        conn.send({'ok': True, **reply})
                    except Exception as exc:
                        write_json(out / 'worker_request_failure.json', {'op': op, 'error': repr(exc), 'traceback': traceback.format_exc()})
                        conn.send({'ok': False, 'error': repr(exc)})
                        break
    finally:
        cleanup = {}
        try:
            if llm is not None:
                llm.llm_engine.engine_core.shutdown()
            cleanup['engine_shutdown'] = True
        except Exception as exc:
            cleanup['engine_shutdown_error'] = repr(exc)
        finally:
            if child is not None:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait(timeout=10)
                cleanup['lmcache_returncode'] = child.returncode
            write_json(out / 'worker_cleanup.json', cleanup)
        if cleanup.get('engine_shutdown_error'):
            raise RuntimeError('vLLM engine shutdown failed; see worker_cleanup.json')


def client(out, fixture, connector, mode):
    import torch
    if torch.cuda.device_count() != 0 or torch.cuda.is_initialized():
        raise RuntimeError('client must have CUDA hidden and uninitialized')
    server_info = json.loads((out / 'ready.json').read_text())
    if server_info['fixture_sha256'] != identity(fixture) or (server_info['connector'], server_info['mode']) != (connector, mode):
        raise ValueError('client/server fixture or policy mismatch')
    report = None
    with Client(ADDRESS, authkey=AUTH) as conn:
        def request(op, **kwargs):
            conn.send({'op': op, **kwargs})
            if not conn.poll(1800):
                raise TimeoutError('adapter response timeout')
            reply = conn.recv()
            if not reply.get('ok'):
                raise RuntimeError('adapter request failed: ' + repr(reply))
            return reply
        try:
            warmup = request('generate', rows=[{'id': 'r9s-warm', 'prompt_ids': WARM_IDS}])
            write_json(out / 'warmup.json', warmup)
            if any(row.get('error') for row in warmup['rows']):
                raise ValueError('warmup acquisition failed')
            report = run_protocol(fixture, connector, mode, request, lambda event: durable_event(out, event))
        finally:
            if report is None:
                report = {'schema': 'r9s-incumbent/1', 'fixture': fixture, 'acquisition_valid': False,
                          'error': 'failure before cohort; see client.log', 'offered_sessions': len(fixture['rows']),
                          'fixture_sha256': identity(fixture), 'connector': connector, 'mode': mode,
                          'rows': [{'id': row['id'], 'phase': phase, 'visit': visit, 'submitted': False,
                                    'error': 'failure before cohort; no session request submitted'}
                                   for phase, visit in phases(connector, mode) for row in fixture['rows']]}
                durable_event(out, {'kind': 'unfinished_rows', 'rows': report['rows']})
            report.update(client_visible_gpus=0, client_cuda_initialized=False, server_info=server_info)
            try:
                report['shutdown_ack'] = request('stop').get('ok') is True
            except Exception as exc:
                report['shutdown_error'] = repr(exc)
                report['acquisition_valid'] = False
            write_json(out / 'client_report.json', report)
    return 0 if report['acquisition_valid'] and report.get('control_checks_passed', True) else 2


def capture_installed_sources(out):
    site = PYTHON.parent.parent / 'lib/python3.11/site-packages'
    paths = set()
    for folder in ('lmcache/integration/vllm', 'lmcache/v1/multiprocess', 'lmcache/v1/mp_observability',
                   'vllm/v1/core', 'vllm/v1/sample', 'vllm/v1/engine', 'vllm/v1/worker', 'vllm/entrypoints', 'vllm/config'):
        paths.update((site / folder).rglob('*.py'))
    paths.update(site / name for name in ('vllm/sampling_params.py', 'vllm/outputs.py', 'vllm/logprobs.py',
                                         'vllm/engine/arg_utils.py', 'vllm/envs.py', 'vllm/model_executor/models/qwen2.py'))
    entries = []
    for path in sorted(paths):
        target = out / 'incumbent_source' / path.relative_to(site)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        if digest(path) != digest(target):
            raise ValueError('installed source changed during capture: ' + str(path))
        entries.append({'original': str(path), 'file': str(target.relative_to(out)), 'sha256': digest(target)})
    write_json(out / 'incumbent_source_manifest.json', {'files': entries})


def preflight_ports(ports):
    """Match Listener's reuse policy, without bypassing an active listener."""
    for port in ports:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(('127.0.0.1', port))
            except OSError as exc:
                raise OSError(exc.errno, f'preflight port {port}: {exc.strerror}') from exc


def run(out_path, fixture_path, fixture, connector, mode):
    preflight_ports((15995, 15996, 15997, 15998) if connector == 'lmcache' else (15998,))
    out = capture(out_path, extra=[fixture_path])
    children, known = [], {}
    previous_term = signal.signal(signal.SIGTERM, interrupted)
    try:
        capture_installed_sources(out)
        write_json(out / 'fixture.json', fixture)
        write_json(out / 'protocol.json', {'schema': 'r9s-incumbent-protocol/1', 'fixture_sha256': identity(fixture),
            'connector': connector, 'mode': mode, 'phases': phases(connector, mode), 'warm_ids': WARM_IDS,
            'independent_output_scoring_required': True, 'no_offload_is_not_all_resident': True})
        common = ['--out', str(out), '--fixture', str(out / 'fixture.json'), '--connector', connector, '--mode', mode]
        env = dict(os.environ, PYTHONPATH=str(REPO), PATH=str(PYTHON.parent) + os.pathsep + os.environ.get('PATH', ''))
        with (out / 'worker.log').open('x') as worker_log, (out / 'client.log').open('x') as client_log:
            worker_child = subprocess.Popen([str(PYTHON), '-B', __file__, 'worker'] + common,
                                            env=env, stdout=worker_log, stderr=subprocess.STDOUT)
            children.append(worker_child)
            started = time.monotonic()
            while not (out / 'ready.json').exists():
                known.update(process_tree(os.getpid()))
                if worker_child.poll() is not None or time.monotonic() - started > 900:
                    raise RuntimeError('incumbent startup failed or timed out')
                time.sleep(.1)
            write_json(out / 'setup.json', {'worker_ready_s': time.monotonic() - started})
            client_child = subprocess.Popen([sys.executable, '-B', __file__, 'client'] + common,
                env=dict(env, CUDA_VISIBLE_DEVICES=''), stdout=client_log, stderr=subprocess.STDOUT)
            children.append(client_child)
            deadline = time.monotonic() + 1800
            while client_child.poll() is None:
                known.update(process_tree(os.getpid()))
                if time.monotonic() > deadline:
                    raise TimeoutError('client cohort timeout')
                time.sleep(.1)
            worker_child.wait(timeout=120)
            write_json(out / 'exit.json', {'client': client_child.returncode, 'worker': worker_child.returncode})
            returncode = client_child.returncode or worker_child.returncode
            if returncode:
                write_json(out / 'failure.json', {'error': 'worker/client failed', 'returncode': returncode})
            return returncode
    except BaseException as exc:
        write_json(out / 'failure.json', {'error': repr(exc), 'traceback': traceback.format_exc()})
        raise
    finally:
        known.update(process_tree(os.getpid()))
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)
        signal_owned(known, signal.SIGTERM)
        time.sleep(.2)
        signal_owned(known, signal.SIGKILL)
        write_json(out / 'owned_cleanup.json', {'tracked_pid_start_times': known,
                                               'remaining_descendants': process_tree(os.getpid())})
        seal(out)
        signal.signal(signal.SIGTERM, previous_term)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('run', 'worker', 'client'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--connector', choices=('lmcache', 'none'), required=True)
    parser.add_argument('--mode', choices=('qualification', 'timed'), default='qualification')
    args = parser.parse_args()
    fixture = validate_fixture(json.loads(args.fixture.read_text()))
    if args.role == 'run':
        return run(args.out, args.fixture, fixture, args.connector, args.mode)
    if args.role == 'worker':
        return worker(args.out, fixture, args.connector, args.mode)
    return client(args.out, fixture, args.connector, args.mode)


if __name__ == '__main__':
    raise SystemExit(main())
