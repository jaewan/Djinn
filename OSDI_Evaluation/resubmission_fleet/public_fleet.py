"""R9-R real public-client fleet acquisition. Qualification first; not SLO goodput."""
from __future__ import annotations

import argparse
import asyncio
import json
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import traceback

from fleet_common import (G, MODEL, REVISION, REPO, append_event, boundary, capture,
                          identity, reduce_qualification, seal, verify, write_json)
from r9s_reference import reference_ready

AUTH = b'r9r-loopback-observation-only'
WARM_IDS = [23, 42, 87, 99] * 8


async def worker(out, extension=None):
    import torch
    from allocator_observer import AllocatorObserver
    observer = AllocatorObserver(torch.cuda).install()
    from djinn.server.server import DjinnServer, ServerConfig
    from djinn.server.multi_tenant.kv_session_manager import get_kv_session_manager
    from djinn.server.host_swap_pool_v2 import get_swap_pool
    import djinn.server.host_swap_pool_v2 as pool_module
    from djinn.server.gpu_serialization import gpu_execution_guard
    from djinn.server.hybrid_executor import HybridExecutor
    torch.set_num_threads(1)
    mgr = get_kv_session_manager()
    mgr.idle_timeout_seconds = 7200
    pool_module.MAX_SWAP_AGE_SECONDS = 7200
    done = asyncio.Event()
    loop = asyncio.get_running_loop()
    executions = []
    # Qualification-only fault images. Never part of the served API or timing arm.
    control_images = {}
    original = HybridExecutor.execute_with_lazy_outputs

    async def observed(self, model, inputs, *args, **kwargs):
        row = {'id': kwargs.get('session_id'), 'dtype': str(next(model.parameters()).dtype),
               'revision': getattr(model.config, '_commit_hash', None),
               'attention': model.config._attn_implementation, 'success': False,
               'started': time.monotonic()}
        token, result, failure = None, None, None
        if extension is not None:
            token = extension.execution_begin(self, model, inputs, args, kwargs)
        try:
            result = await original(self, model, inputs, *args, **kwargs)
            row['success'] = True
            return result
        except BaseException as exc:
            failure = exc
            raise
        finally:
            if extension is not None:
                extension.execution_end(token, result=result, error=failure)
            row['ended'] = time.monotonic()
            executions.append(row)
            append_event(out / 'worker_events.jsonl', row)
    HybridExecutor.execute_with_lazy_outputs = observed

    def cache_info(kv):
        if kv is None:
            return None, 0
        pairs = kv.to_legacy_cache() if hasattr(kv, 'to_legacy_cache') else kv
        return int(pairs[0][0].shape[-2]), sum(t.numel() * t.element_size() for pair in pairs for t in pair)

    async def diagnostic(command):
        # Evaluation-only extensions own their guard for extra diagnostics.
        # Ordinary worker invocation and the existing stats/fault path remain
        # unchanged. Never nest their non-reentrant GPU guard around ours.
        if extension is not None and extension.handles(command):
            return await extension.diagnostic(command)
        async with gpu_execution_guard():
            pool = get_swap_pool()
            if command['op'] == 'drop':
                sid = command['id']
                if not sid.startswith('r9r-control-'):
                    raise ValueError('fault injection requires disposable control session')
                return {'released_bytes': pool.release_session(sid)}
            if command['op'] in ('fingerprint', 'replace_host', 'poison_host', 'snapshot_host',
                                  'apply_snapshot', 'discard_snapshot'):
                from r9s_integrity import tree_signature
                sid = command['id']
                if command['op'] != 'fingerprint' and not sid.startswith('r9r-control-'):
                    raise ValueError('fault injection requires disposable control session')
                if command['op'] == 'discard_snapshot':
                    del control_images[sid]
                    return {'remaining_snapshot_ids': sorted(control_images)}
                session = mgr._sessions[sid]
                mapping = pool.swapped_sessions.get(sid)
                if command['op'] == 'replace_host':
                    source = command['source_id']
                    if not source.startswith('r9r-control-') or source == sid:
                        raise ValueError('wrong-owner source must be a different disposable session')
                    mapping.cpu_data = pool.swapped_sessions[source].cpu_data
                elif command['op'] == 'poison_host':
                    leaf = mapping.cpu_data
                    while isinstance(leaf, (tuple, list)):
                        leaf = leaf[0]
                    location = (0,) * leaf.ndim
                    with torch.no_grad():
                        leaf[location] = 0 if float(leaf[location]) != 0 else 1
                elif command['op'] == 'snapshot_host':
                    if sid in control_images:
                        raise ValueError('snapshot already exists')
                    control_images[sid] = mapping.cpu_data
                elif command['op'] == 'apply_snapshot':
                    mapping.cpu_data = control_images[sid]
                data = session.kv_cache if session.kv_cache is not None else mapping.cpu_data
                length, _ = cache_info(data)
                return {'owner_id': sid, 'cache_len': length, 'signature': tree_signature(data),
                        'placement': 'device' if session.kv_cache is not None else 'host'}
            torch.cuda.synchronize()
            sessions = {}
            for sid, sess in mgr._sessions.items():
                length, size = cache_info(sess.kv_cache)
                sessions[sid] = {'cache_len': length, 'device_bytes': size,
                                 'kv_resident': sess.kv_cache is not None, 'is_swapped': bool(sess.is_swapped)}
            process = {}
            for line in Path('/proc/self/status').read_text().splitlines():
                key, _, value = line.partition(':')
                if key in ('VmRSS', 'VmHWM', 'RssAnon', 'RssFile'):
                    process[key] = int(value.split()[0]) * 1024
            result = {'sessions': sessions, 'host_mappings': {sid: int(m.size_bytes) for sid, m in pool.swapped_sessions.items()},
                    'pool_stats': pool.get_stats(), 'cuda_allocated': torch.cuda.memory_allocated(),
                    'cuda_reserved': torch.cuda.memory_reserved(), 'allocator': observer.snapshot(),
                    'executions': list(executions), 'process': process, 't': time.monotonic()}
            if extension is not None:
                result['resource_gate'] = extension.observe()
            return result

    def serve_observations(listener):
        with listener:
            with listener.accept() as conn:
                while True:
                    try:
                        command = conn.recv()
                    except EOFError:
                        loop.call_soon_threadsafe(done.set)
                        return
                    if command['op'] == 'stop':
                        conn.send({'ok': True})
                        loop.call_soon_threadsafe(done.set)
                        return
                    try:
                        value = asyncio.run_coroutine_threadsafe(diagnostic(command), loop).result(timeout=180)
                        conn.send({'ok': True, 'result': value})
                    except BaseException as exc:
                        conn.send({'ok': False, 'error': repr(exc)})

    server = DjinnServer(ServerConfig(node_id='r9r-fleet', control_port=15990, data_port=15991,
                                      registration_dtype='float16', registration_attention_implementation='sdpa'))
    if extension is not None:
        extension.bind(server, mgr, control_images, loop)
    await server.start()
    listener = Listener(('127.0.0.1', 15994), authkey=AUTH)
    thread = threading.Thread(target=serve_observations, args=(listener,), daemon=True)
    if extension is not None:
        extension.observer_started(thread, listener)
    thread.start()
    write_json(out / 'ready.json', {'pid': os.getpid(), 'dtype': 'float16', 'torch': torch.__version__,
                                  'gpu': torch.cuda.get_device_name(), 'expiry_seconds': 7200})
    try:
        await done.wait()
        write_json(out / 'worker_final.json', await diagnostic({'op': 'stats'}))
    finally:
        try:
            if extension is not None:
                await extension.before_server_stop()
        finally:
            try:
                await server.stop()
            finally:
                try:
                    if extension is not None:
                        await extension.after_server_stop()
                finally:
                    HybridExecutor.execute_with_lazy_outputs = original
                    observer.close()


def kv_hits(value, path=''):
    hits = []
    if isinstance(value, dict):
        for key, child in value.items():
            name = path + '/' + str(key)
            if key in ('past_key_values', 'past_key_value', 'pkv'):
                hits.append(name)
            hits.extend(kv_hits(child, name))
    elif isinstance(value, (tuple, list)):
        for i, child in enumerate(value):
            hits.extend(kv_hits(child, path + '/' + str(i)))
    return hits


async def client(out, reference_path, arm, integrity=False):
    import torch
    import transformers
    import djinn
    from djinn.core.enhanced_model_manager import get_model_manager
    assert torch.cuda.device_count() == 0 and not torch.cuda.is_initialized()
    ref = json.loads((reference_path / 'reference.json').read_text())
    fx = ref['fixture']
    if not reference_ready(ref):
        raise ValueError('the declared reference policy is unqualified')
    report = {'arm': arm, 'fixture_sha256': identity(fx), 'rows': [], 'close': {}, 'controls': [],
              'lifetime_policy': 'close_after_final_response',
              'client_visible_gpus': torch.cuda.device_count(), 'client_cuda_initialized': torch.cuda.is_initialized()}
    observations = {}
    integrity_report = {'schema': 'r9s-kv-integrity/1', 'expected': [], 'records': [],
                        'controls': [], 'control_closes': {}, 'snapshot_cleanup': None}
    initialized = await djinn.init_async(server_address='127.0.0.1:15991', auto_connect=True, intercept_huggingface=True)
    if initialized.get('status') != 'success':
        raise RuntimeError('client init failed: ' + repr(initialized))
    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION)
    manager = get_model_manager()
    conn = Client(('127.0.0.1', 15994), authkey=AUTH)

    def observe(tag, op='stats', **kwargs):
        conn.send({'op': op, **kwargs})
        response = conn.recv()
        if not response.get('ok'):
            raise RuntimeError('observation failed: ' + repr(response))
        if op != 'stop':
            observations[tag] = response['result']
            append_event(out / 'observations.jsonl', {'tag': tag, 'value': response['result']})
        return response.get('result')

    async def visit(sid, ids, full, number):
        row = {'id': sid, 'visit': number, 'sent_ids': list(ids), 'full_prompt_ids': list(full),
               'started': time.monotonic(), 'phase_ack': True}
        try:
            result, metrics = await manager.execute_model(model, {'input_ids': torch.tensor([ids], dtype=torch.long)},
                hints={'use_generate': True, 'max_new_tokens': G, 'do_sample': False, 'stop_on_eos': False,
                       'generation_response': True, 'session_id': sid, 'execution_phase': 'llm_prefill'}, return_metrics=True)
            row.update(generated_ids=metrics.get('generation', {}).get('generated_ids'),
                       generation=metrics.get('generation'), kv_scan_complete=True,
                       kv_hits=kv_hits(result) + kv_hits(metrics),
                       result_shape=list(getattr(result, 'shape', [])))
            if torch.is_tensor(result):
                torch.save(result.detach().cpu(), out / f'{sid}-v{number}-returned.pt')
        except Exception as exc:
            row['error'] = repr(exc)
        row['ended'] = time.monotonic()
        row['request_ms'] = (row['ended'] - row['started']) * 1000
        append_event(out / 'client_events.jsonl', row)
        return row

    def fingerprint(sid, tag):
        return observe(tag, op='fingerprint', id=sid)

    def record_fingerprint(sid, phase):
        value = fingerprint(sid, sid + ':' + phase)
        integrity_report['records'].append({'id': sid, 'phase': phase, **value})

    async def integrity_controls():
        # All modifications target disposable sessions after an actual wire park.
        # The observer rejects corruption independently; runtime rejection is NOT
        # claimed for arbitrary overwritten host memory.
        async def setup(sid, case):
            initial = await visit(sid, case['prompt_ids'], case['prompt_ids'], 0)
            if initial.get('error') or not await djinn.signal_phase_async('IO_WAIT', session_id=sid):
                raise RuntimeError('integrity control setup/park failed: ' + sid)
            return initial, fingerprint(sid, sid + ':original_host')

        async def restored(sid):
            if not await djinn.signal_phase_async('COMPUTE', session_id=sid):
                raise RuntimeError('injected-image restore refused: ' + sid)
            return fingerprint(sid, sid + ':injected_restored')

        if len(fx['rows']) < 2:
            raise ValueError('integrity qualification needs two distinct same-length cases')
        case, other = fx['rows'][:2]
        target, source = 'r9r-control-wrong-owner-target', 'r9r-control-wrong-owner-source'
        _, expected = await setup(target, case)
        _, source_image = await setup(source, other)
        observe('wrong_owner_injection', op='replace_host', id=target, source_id=source)
        actual = await restored(target)
        integrity_report['controls'].append({'kind': 'wrong_owner', 'id': target, 'expected': expected,
            'observed': actual, 'injected_source_id': source, 'source_signature': source_image['signature']})
        for sid in (target, source):
            integrity_report['control_closes'][sid] = await djinn.close_session_async(sid)

        sid = 'r9r-control-finite-corruption'
        _, expected = await setup(sid, case)
        observe('finite_corruption_injection', op='poison_host', id=sid)
        actual = await restored(sid)
        integrity_report['controls'].append({'kind': 'finite_corruption', 'id': sid,
                                             'expected': expected, 'observed': actual})
        integrity_report['control_closes'][sid] = await djinn.close_session_async(sid)

        sid = 'r9r-control-stale-image'
        initial, older = await setup(sid, case)
        observe('stale_snapshot', op='snapshot_host', id=sid)
        if not await djinn.signal_phase_async('COMPUTE', session_id=sid):
            raise RuntimeError('stale control initial restore failed')
        b = boundary(case['prompt_ids'], initial['generated_ids'], case['tool_ids'])
        resumed = await visit(sid, b['suffix'], b['full_prompt'], 1)
        if resumed.get('error') or not await djinn.signal_phase_async('IO_WAIT', session_id=sid):
            raise RuntimeError('stale control second visit/park failed')
        expected = fingerprint(sid, sid + ':new_host')
        observe('stale_image_injection', op='apply_snapshot', id=sid)
        actual = await restored(sid)
        integrity_report['controls'].append({'kind': 'stale_image', 'id': sid, 'expected': expected,
            'observed': actual, 'older_image': older})
        integrity_report['control_closes'][sid] = await djinn.close_session_async(sid)
        integrity_report['snapshot_cleanup'] = observe('discard_stale_snapshot', op='discard_snapshot', id=sid)

    try:
        # This warm call also separates registration from the finite cohort.
        warm_start = time.monotonic()
        warm = await visit('r9r-warm', WARM_IDS, WARM_IDS, 0)
        report['warmup'] = warm
        report['warmup_and_registration_s'] = time.monotonic() - warm_start
        report['warmup_close'] = await djinn.close_session_async('r9r-warm')
        if warm.get('error'):
            raise RuntimeError('warm registration failed: ' + warm['error'])
        first = {}
        report['cohort_started'] = time.monotonic()
        for v in range(2):
            for case in fx['rows']:
                sid = case['id']
                if v == 0:
                    sent = full = case['prompt_ids']
                else:
                    if sid not in first or first[sid].get('error'):
                        report['rows'].append({'id': sid, 'visit': v, 'error': 'first visit did not complete'})
                        continue
                    b = boundary(case['prompt_ids'], first[sid]['generated_ids'], case['tool_ids'])
                    sent, full = b['suffix'], b['full_prompt']
                    if arm == 'djinn_park':
                        ack = await djinn.signal_phase_async('COMPUTE', session_id=sid)
                        if not ack:
                            raise RuntimeError('restore refused for ' + sid)
                        if integrity:
                            record_fingerprint(sid, 'resident_after_restore')
                row = await visit(sid, sent, full, v)
                observe(f'{sid}:v{v}:resident')
                if v == 0:
                    first[sid] = row
                    if arm == 'djinn_park' and not row.get('error'):
                        if integrity:
                            integrity_report['expected'].append({'id': sid, 'cache_len': len(full) + G - 1})
                            record_fingerprint(sid, 'resident_before_park')
                        row['phase_ack'] = await djinn.signal_phase_async('IO_WAIT', session_id=sid)
                        observe(f'{sid}:park')
                        if integrity:
                            record_fingerprint(sid, 'host_after_park')
                report['rows'].append(row)
                if v == 1:
                    report['close'][sid] = await djinn.close_session_async(sid)
                    closed = observe(f'{sid}:closed')
                    if (report['close'][sid].get('status') != 'success' or
                            sid in closed.get('sessions', {}) or sid in closed.get('host_mappings', {})):
                        raise RuntimeError('final-response cleanup failed for ' + sid)
            observe('round' + str(v))
        report['cohort_ended'] = time.monotonic()
        for case in fx['rows']:
            if case['id'] not in report['close']:
                report['close'][case['id']] = await djinn.close_session_async(case['id'])
        if arm == 'djinn_park':
            case = fx['rows'][0]
            for kind in ('omit', 'duplicate', 'missing_backing'):
                sid = 'r9r-control-' + kind
                initial = await visit(sid, case['prompt_ids'], case['prompt_ids'], 0)
                if initial.get('error'):
                    raise RuntimeError('control setup failed: ' + repr(initial))
                g = initial['generated_ids']
                b = boundary(case['prompt_ids'], g, case['tool_ids'])
                ack = await djinn.signal_phase_async('IO_WAIT', session_id=sid)
                if not ack:
                    raise RuntimeError('control parking refused')
                if kind == 'missing_backing':
                    removed = observe('control_drop', op='drop', id=sid)
                    before = observe('control_before_missing')
                    resumed = await visit(sid, b['suffix'], b['full_prompt'], 1)
                    after = observe('control_after_missing')
                    control = {'kind': kind, 'initial': initial, 'resumed': resumed, 'removed': removed,
                               'execution_count_before': len(before['executions']),
                               'execution_count_after': len(after['executions'])}
                else:
                    if not await djinn.signal_phase_async('COMPUTE', session_id=sid):
                        raise RuntimeError('control restore refused')
                    sent = case['tool_ids'] if kind == 'omit' else g + case['tool_ids']
                    resumed = await visit(sid, sent, case['prompt_ids'] + g[:-1] + sent, 1)
                    state = observe('control_' + kind)
                    control = {'kind': kind, 'initial': initial, 'resumed': resumed,
                               'observed_cache_len': state['sessions'][sid]['cache_len'],
                               'correct_cache_len': len(b['full_prompt']) + G - 1}
                control['close'] = await djinn.close_session_async(sid)
                report['controls'].append(control)
        if integrity:
            await integrity_controls()
        observe('final')
        report['completed'] = True
    except BaseException as exc:
        report['failure'] = repr(exc)
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        write_json(out / 'client_report.json', report)
        write_json(out / 'observations.json', observations)
        if integrity:
            write_json(out / 'integrity.json', integrity_report)
        observe('stop', op='stop')
        conn.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('role', choices=('run', 'worker', 'client'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--reference', type=Path, required=True)
    ap.add_argument('--arm', choices=('djinn_park', 'djinn_resident'), default='djinn_park')
    ap.add_argument('--integrity', action='store_true')
    a = ap.parse_args()
    if a.integrity and a.arm != 'djinn_park':
        ap.error('--integrity requires the park qualification arm')
    if a.role == 'worker':
        return asyncio.run(worker(a.out))
    if a.role == 'client':
        return asyncio.run(client(a.out, a.reference, a.arm, a.integrity))
    verify(a.reference)
    for port in (15990, 15991, 15992, 15993, 15994):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(('127.0.0.1', port))
    out = capture(a.out)
    args = ['--out', str(out), '--reference', str(a.reference), '--arm', a.arm]
    if a.integrity:
        args += ['--integrity']
    settings = dict(DJINN_SESSION_LEASE_TIMEOUT_SECONDS='7200', DJINN_MODEL_REGISTRATION_TIMEOUT_S='1200',
                    DJINN_KV_HOST_POOL_GB='48', DJINN_MAX_SWAPPED_SESSIONS='1000',
                    GENIE_CONTROL_PORT='15990', GENIE_DATA_PORT='15991', GENIE_VMU_TEXT_CAP_GB='15')
    env = dict(os.environ, PYTHONPATH=str(REPO), **settings)
    write_json(out / 'protocol.json', {'schema': 'r9r-public-qualification/1', 'arm': a.arm,
        'reference': str(a.reference), 'reference_manifest_sha256': __import__('fleet_common').digest(a.reference / 'manifest.json'),
        'scope': 'serial acquisition with diagnostic barriers; not a performance comparison',
        'service_objective': None, 'delta_min': None, 'tau_max': None,
        'worker_environment': settings, 'byte_integrity_controls': a.integrity, 'warm_ids': WARM_IDS})
    child = None
    try:
        with (out / 'worker.log').open('x') as log:
            child = subprocess.Popen([sys.executable, __file__, 'worker'] + args,
                                     env=env, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 240
            while not (out / 'ready.json').exists():
                if child.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('worker startup failed')
                time.sleep(.1)
            with (out / 'client.log').open('x') as client_log:
                run = subprocess.run([sys.executable, __file__, 'client'] + args,
                    env=dict(env, CUDA_VISIBLE_DEVICES='', GENIE_CONTROL_PORT='15992', GENIE_DATA_PORT='15993'),
                    stdout=client_log, stderr=subprocess.STDOUT, timeout=1800)
            child.wait(timeout=120)
            write_json(out / 'exit.json', {'client': run.returncode, 'worker': child.returncode})
            if run.returncode or child.returncode:
                raise RuntimeError('worker/client execution failed')
        import torch
        report = json.loads((out / 'client_report.json').read_text())
        comparisons = []
        for row in report['rows']:
            name = f'{row["id"]}-v{row["visit"]}'
            observed = torch.load(out / (name + '-returned.pt'), map_location='cpu', weights_only=True).float().reshape(-1)
            expected = torch.load(a.reference / (name + '-cached-logits.pt'), map_location='cpu', weights_only=True).reshape(-1)
            comparisons.append({'id': row['id'], 'visit': row['visit'],
                                'exact': bool(torch.isfinite(observed).all() and torch.isfinite(expected).all()) and torch.equal(observed, expected),
                                'max_abs': float((observed - expected).abs().max())})
        reduction = reduce_qualification(report, json.loads((a.reference / 'reference.json').read_text()),
            json.loads((out / 'observations.json').read_text()), comparisons)
        if a.integrity:
            from r9s_integrity import reduce_integrity
            evidence = json.loads((out / 'integrity.json').read_text())
            checked = reduce_integrity(evidence)
            fixture_rows = json.loads((a.reference / 'reference.json').read_text())['fixture']['rows']
            checked['offered_fixture_binding'] = evidence['expected'] == [
                {'id': r['id'], 'cache_len': len(r['prompt_ids']) + G - 1} for r in fixture_rows]
            control_ids = {c['id'] for c in evidence['controls']} | {
                c['injected_source_id'] for c in evidence['controls'] if c['kind'] == 'wrong_owner'}
            checked['control_closes_succeeded'] = set(evidence['control_closes']) == control_ids and all(
                r.get('status') == 'success' for r in evidence['control_closes'].values())
            checked['snapshot_references_released'] = evidence['snapshot_cleanup'] == {'remaining_snapshot_ids': []}
            reduction['integrity'] = checked
            reduction['qualified'] = (reduction['qualified'] and checked['qualified'] and
                checked['offered_fixture_binding'] and checked['control_closes_succeeded'] and
                checked['snapshot_references_released'])
            reduction['lifecycle_qualified'] = reduction['qualified']
            reduction['remaining_gates'] = [] if reduction['qualified'] else ['see failed integrity/lifecycle checks']
        write_json(out / 'reduction.json', reduction)
        print(json.dumps(reduction), flush=True)
        return 0 if reduction['qualified'] else 2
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
