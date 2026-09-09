"""R9-5 one isolated service arm; qualification or prospectively frozen pilot.

No comparative verdict is emitted by this acquisition. All responses are checked
outside the timed interval and saved; a failed case invalidates the whole arm.
"""
import argparse
import asyncio
import json
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback
from evidence import REPO, snapshot, seal, verify, digest, write_json
from headroom_observations import observed_gpu_memory

sys.path.insert(0, str(REPO))
AUTH = b'r9-5-trusted-local-baseline'
UPDATES = ('identity', 'donor_all_channels', 'donor_first_half_channels')
OUTPUTS = ('donor', 'capture', 'B') + UPDATES


def no_delay(conn):
    sock = socket.socket(fileno=conn.fileno())
    try: sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    finally: sock.detach()


def host_resources():
    return {k: int(v.split()[0]) * 1024 for k, v in (line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines())
           if k in {'VmRSS', 'VmHWM', 'RssAnon', 'RssFile'}}


def process_resources():
    import torch
    row = host_resources()
    row.update(cuda_allocated=torch.cuda.memory_allocated(), cuda_reserved=torch.cuda.memory_reserved(),
               cuda_peak_allocated=torch.cuda.max_memory_allocated(), cuda_peak_reserved=torch.cuda.max_memory_reserved())
    return row


def incumbent_sources(spec):
    """Copy actual optional incumbent Python sources without importing its env."""
    if spec.get('baseline_backend') != 'nnsight': return []
    root = Path(spec['worker_python']).absolute().parent.parent
    site = root / 'lib/python3.13/site-packages'
    if not (site / 'nnsight/modeling/base.py').is_file(): raise ValueError('NNsight environment missing')
    sources = list((site / 'nnsight').rglob('*.py')) + list((site / 'accelerate').rglob('*.py'))
    sources += [site / 'transformers' / name for name in ('modeling_utils.py', 'masking_utils.py',
        'integrations/accelerate.py', 'models/gpt2/modeling_gpt2.py', 'models/opt/modeling_opt.py')]
    sources += list(site.glob('nnsight-*.dist-info/METADATA'))
    sources += list(site.glob('transformers-*.dist-info/METADATA'))
    return [p for p in sources if p.is_file()]


def baseline_worker(a):
    import torch
    build_options = {}
    if a.configuration_spec.get('baseline_backend') == 'nnsight':
        policy = a.configuration_spec.get('offload_policy')
        if policy is None:
            from nnsight_backend import build
        elif policy == 'pinned_no_clear':
            if 'placement_policy' in a.configuration_spec:
                from residency_nnsight_backend import build
                build_options.update(placement_policy=a.configuration_spec['placement_policy'],
                    resident_layer_count=a.configuration_spec['resident_layer_count'])
            else:
                from improved_nnsight_backend import build
            build_options['observe'] = a.mode == 'qualify'
        else:
            raise ValueError('unqualified NNsight offload policy')
    else:
        from comparison_backend import build
    torch.set_num_threads(1)
    service = build(a.scope, a.reference, a.configuration_spec.get('baseline_opt_ring_gib', a.protocol['baseline_opt_ring_gib']), **build_options)
    with Listener(('127.0.0.1', 15994), authkey=AUTH) as listener:
        placement = {'resources': process_resources(), 'backend': 'resident' if not service.hooks else 'shared ring implementation'}
        placement.update(getattr(service, 'placement_info', {}))
        if service.hooks:
            reg = service.hooks.ring_buffer.registrations['baseline']
            placement['ring'] = {'bytes': service.hooks.ring_buffer.capacity_bytes,
                'blocks': [{'index': b.block_idx, 'name': b.block_name, 'bytes': b.total_bytes, 'resident': b.is_resident} for b in reg.blocks]}
        write_json(a.out / 'ready.json', {'pid': os.getpid(), 'placement': placement})
        with listener.accept() as conn:
            no_delay(conn)
            while True:
                try: command = conn.recv()
                except EOFError: break
                if command['kind'] == 'stop': conn.send({'ok': True, 'response': process_resources()}); break
                try:
                    if command['kind'] == 'resources': value = process_resources()
                    else:
                        value = service.episode(command) if command['kind'] == 'analysis' else service.execute(command)
                    conn.send({'ok': True, 'response': value})
                except BaseException as exc:
                    conn.send({'ok': False, 'error': repr(exc), 'traceback': traceback.format_exc()})


async def client(a):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    assert torch.cuda.device_count() == 0 and not torch.cuda.is_initialized()
    scope = json.loads((a.scope / 'protocol.json').read_text())
    cases = json.loads((a.scope / 'cases.json').read_text())
    kind = scope['model'].get('architecture', 'gpt2'); layers = scope.get('layers', 12)
    report = {'arm': a.arm, 'configuration': a.configuration, 'mode': a.mode, 'block': a.block, 'rows': [], 'completed': False,
              'client_gpu_free': True, 'timed_comparison_claim': False}
    if a.arm == 'djinn':
        import djinn
        import transformers
        from djinn.core.enhanced_model_manager import get_model_manager
        from public import AUTH as PUBLIC_AUTH
        initialized = await djinn.init_async(server_address='127.0.0.1:15991', auto_connect=True, intercept_huggingface=True)
        if initialized.get('status') != 'success': raise RuntimeError('client initialization failed: ' + repr(initialized))
        model = transformers.AutoModelForCausalLM.from_pretrained(scope['model']['name'], revision=scope['model']['revision'])
        mgr = get_model_manager()
        diagnostic = Client(('127.0.0.1', 15994), authkey=PUBLIC_AUTH)
        async def execute(owner, ids=None, **request):
            inputs = {}
            if ids is not None:
                value = torch.tensor([ids]); inputs = {'input_ids': value, 'attention_mask': torch.ones_like(value)}
                if kind != 'opt': inputs['position_ids'] = torch.arange(value.shape[1]).unsqueeze(0)
            output, metadata = await mgr.execute_model(model, inputs, hints={'session_id': owner,
                'execution_phase': 'generic', 'continuation': {'schema': 'recipient-continuation/1', **request}}, return_metrics=True)
            if not torch.is_tensor(output): raise TypeError('full output missing')
            return output.cpu(), metadata
    else:
        conn = Client(('127.0.0.1', 15994), authkey=AUTH); no_delay(conn)
        def rpc(**command):
            conn.send(command); response = conn.recv()
            if not response['ok']: raise RuntimeError(response)
            return response['response']
        def unpack(reply):
            if reply['dtype'] != 'float16': raise TypeError('wire precision changed')
            return torch.from_numpy(np.frombuffer(reply['logits'], dtype=np.float16).copy()).reshape(reply['shape'])
    cuts = list(scope['cuts_zero_based']); rotate = a.block % len(cuts); cuts = cuts[rotate:] + cuts[:rotate]
    selected = ([cases[i] for i in a.configuration_spec['qualification_case_ids']]
                if a.mode == 'qualify' and 'qualification_case_ids' in a.configuration_spec else
                cases if a.mode == 'qualify' else [cases[i] for i in a.protocol['measured_case_ids']])
    tasks = [(True, cases[0], cut) for cut in cuts] if a.mode == 'pilot' else []
    tasks += [(False, case, cut) for cut in cuts for case in selected]
    event_cursor = 0
    try:
        with (a.out / 'events.jsonl').open('x') as log:
            for serial, (warmup, case, cut) in enumerate(tasks):
                reference = torch.load(a.reference / f'{kind}_{case["id"]:02d}_{cut:02d}.pt', map_location='cpu', weights_only=True)
                owner, B = f'A-{serial}', f'B-{serial}'
                row = {'serial': serial, 'case_id': case['id'], 'cut': cut, 'warmup': warmup, 'client_ms': {}, 'metadata': {}, 'phase_responses': {}}
                values, replies = {}, {}
                started = time.perf_counter_ns()
                if a.arm == 'djinn':
                    async def run(name, fn):
                        t = time.perf_counter_ns(); value = await fn()
                        row['client_ms'][name] = (time.perf_counter_ns() - t) / 1e6
                        if name.startswith(('park_', 'compute_')) and value is not True:
                            raise RuntimeError('phase refused: ' + name)
                        if name.startswith(('park_', 'compute_')): row['phase_responses'][name] = value
                        return value
                    for name, ids, role in [('donor', case['clean_ids'], 'donor'), ('capture', case['corrupt_ids'], 'recipient')]:
                        values[name], row['metadata'][name] = await run(name, lambda ids=ids, role=role: execute(owner, ids, op='capture', cut=cut, role=role))
                    handle = row['metadata']['capture']['continuation']['handle']
                    donor = row['metadata']['donor']['continuation']['handle']
                    await run('park_initial', lambda: djinn.signal_phase_async('IO_WAIT', session_id=owner))
                    values['B'], row['metadata']['B'] = await run('B', lambda: execute(B, case['clean_ids'], op='forward'))
                    for update in UPDATES:
                        await run('compute_' + update, lambda: djinn.signal_phase_async('COMPUTE', session_id=owner))
                        values[update], row['metadata'][update] = await run(update, lambda: execute(owner, op='resume', handle=handle,
                            update=update, **({'donor': donor} if update != 'identity' else {})))
                        await run('park_' + update, lambda: djinn.signal_phase_async('IO_WAIT', session_id=owner))
                    replies['closed'] = await run('close_A', lambda: djinn.close_session_async(owner))
                    replies['B_closed'] = await run('close_B', lambda: djinn.close_session_async(B))
                elif a.arm.endswith('bundled'):
                    t = time.perf_counter_ns()
                    bundle = rpc(kind='analysis', owner=owner, cut=cut, clean_ids=case['clean_ids'], corrupt_ids=case['corrupt_ids'],
                                 recompute=a.arm == 'recompute_bundled')
                    replies = bundle['replies']; values = {name: unpack(replies[name]) for name in OUTPUTS}
                    row['client_ms']['bundle'] = (time.perf_counter_ns() - t) / 1e6
                    row['worker_ms'] = bundle['worker_ms']
                else:
                    def run(name, **kw):
                        t = time.perf_counter_ns(); value = rpc(**kw)
                        if name in OUTPUTS: values[name] = unpack(value)
                        row['client_ms'][name] = (time.perf_counter_ns() - t) / 1e6
                        return value
                    replies['donor'] = run('donor', kind='donor', owner=owner, cut=cut, ids=case['clean_ids'])
                    replies['capture'] = run('capture', kind='capture', owner=owner, cut=cut, ids=case['corrupt_ids'])
                    handle = replies['capture']['handle']
                    replies['parked'] = run('park_initial', kind='park', owner=owner, handle=handle)
                    replies['B'] = run('B', kind='forward', owner=B, ids=case['clean_ids'])
                    for update in UPDATES:
                        run('compute_' + update, kind='compute', owner=owner)
                        replies[update] = run(update, kind='resume', owner=owner, handle=handle, update=update)
                        run('park_' + update, kind='park', owner=owner, handle=handle)
                    replies['closed'] = run('close_A', kind='close', owner=owner)
                    replies['B_closed'] = run('close_B', kind='close', owner=B)
                finished = time.perf_counter_ns()
                row['episode_ms'] = (finished - started) / 1e6
                row['episode_started_monotonic_ns'] = started
                row['episode_completed_monotonic_ns'] = finished
                row['close_responses'] = {k: replies[k] for k in ('closed', 'B_closed')}
                # Endpoints end before independent validation, diagnostics or IO.
                if a.arm == 'djinn':
                    diagnostic.send({'op': 'measurements', 'owner': owner}); observed = diagnostic.recv()
                    if not observed['ok']: raise RuntimeError(observed)
                    observed = observed['result']; events = observed.pop('events')
                    fresh = events[event_cursor:]
                    if len(fresh) != len(OUTPUTS): raise RuntimeError('execution trace coverage')
                    row['execution'] = dict(zip(OUTPUTS, fresh)); event_cursor = len(events)
                    row['resources'] = observed
                    row['closed'] = all(replies[k].get('status') == 'success' for k in ('closed', 'B_closed'))
                else:
                    row['execution'] = {k: {x: v for x, v in replies[k].items() if x != 'logits'} for k in OUTPUTS}
                    row['resources'] = rpc(kind='resources')
                    row['closed'] = all(not any(replies[k].values()) for k in ('closed', 'B_closed'))
                checks = {}
                for name in OUTPUTS:
                    target = reference['reference'][name] if name in UPDATES else reference['native_initial' if name == 'capture' else 'native_B']
                    value = values[name]
                    checks['output_' + name] = value.shape == target.shape and value.dtype == target.dtype and bool(torch.isfinite(value).all()) and torch.equal(value, target)
                    suffix = name in UPDATES and a.arm != 'recompute_bundled'
                    checks['visits_' + name] = row['execution'][name]['visits'] == list(range(cut + 1, layers) if suffix else range(layers))
                checks['closed'] = row['closed']
                row['client_resources'] = host_resources()
                checks['gpu_budget'] = observed_gpu_memory(
                    [row], nn=a.arm != 'djinn',
                    ceiling_bytes=a.protocol['gpu_ceiling_gib'] * 1024**3)['observed_ceiling_pass']
                if 'VmHWM' in row['resources']:
                    checks['host_budget'] = row['resources']['VmHWM'] + row['client_resources']['VmHWM'] <= a.protocol['host_ceiling_gib'] * 1024**3
                row['checks'] = checks; row['passed'] = all(checks.values()); row['tensors'] = f'episode_{serial:03d}.pt'
                torch.save(values, a.out / row['tensors'])
                report['rows'].append(row); log.write(json.dumps(row) + '\n'); log.flush()
                print(json.dumps({'serial': serial, 'case': case['id'], 'cut': cut, 'warmup': warmup,
                    'passed': row['passed'], 'failed': [k for k, v in checks.items() if not v], 'episode_ms': row['episode_ms']}), flush=True)
        report['completed'] = True
    except BaseException as exc: report.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        if a.arm == 'djinn': diagnostic.send({'op': 'stop', 'owner': 'none'}); diagnostic.recv(); diagnostic.close()
        else: report['final_resources'] = rpc(kind='stop'); conn.close()
        report['qualified'] = report['completed'] and len(report['rows']) == len(tasks) and all(r['passed'] for r in report['rows'])
        write_json(a.out / 'result.json', report)
    return 0 if report['qualified'] else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('role', choices=['run', 'worker', 'client']); ap.add_argument('--arm', choices=['djinn', 'retained_stepwise', 'retained_bundled', 'recompute_bundled'], required=True)
    ap.add_argument('--mode', choices=['qualify', 'pilot'], required=True); ap.add_argument('--block', type=int, default=0)
    ap.add_argument('--scope', type=Path, required=True); ap.add_argument('--reference', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--protocol', dest='protocol_path', type=Path, default=Path(__file__).with_name('comparison_protocol.json'))
    ap.add_argument('--configuration', help='prospectively declared placement variant; defaults to arm')
    a = ap.parse_args(); a.protocol = json.loads(a.protocol_path.read_text())
    a.configuration = a.configuration or a.arm
    model_kind = json.loads((a.scope / 'protocol.json').read_text())['model'].get('architecture', 'gpt2')
    from comparison_reduce import configurations
    a.configuration_spec = configurations(a.protocol)[model_kind][a.configuration]
    if a.configuration_spec['arm'] != a.arm: raise ValueError('configuration/arm mismatch')
    if a.role == 'worker':
        import faulthandler
        import signal
        faulthandler.register(signal.SIGUSR1, all_threads=True)
        if a.arm == 'djinn':
            from public import worker
            observe_copies = a.protocol.get('qualification_copy_observer', False) and a.mode == 'qualify'
            return asyncio.run(worker(a.out, a.scope, measure=not observe_copies))
        return baseline_worker(a)
    if a.role == 'client': return asyncio.run(client(a))
    verify(a.scope); verify(a.reference)
    out = snapshot(a.out, incumbent_sources(a.configuration_spec))
    write_json(out / 'comparison_protocol.json', a.protocol)
    write_json(out / 'inputs.json', {k: {'path': str(v), 'manifest_sha256': digest(v / 'manifest.json')} for k, v in [('scope', a.scope), ('reference', a.reference)]})
    scope = json.loads((a.scope / 'protocol.json').read_text())
    env = dict(os.environ, PYTHONPATH=str(REPO), GENIE_CONTROL_PORT='15990', GENIE_DATA_PORT='15991',
        DJINN_SESSION_LEASE_TIMEOUT_SECONDS='7200', DJINN_MODEL_REGISTRATION_TIMEOUT_S='1200')
    for key, value in a.protocol.get('worker_environment_defaults', {}).items():
        if value is None: env.pop(key, None)
        else: env[key] = value
    if a.arm == 'djinn': env.update(scope.get('worker_environment', {}))
    for key, value in a.configuration_spec.get('worker_environment', {}).items():
        if value is None: env.pop(key, None)
        else: env[key] = value
    write_json(out / 'configuration.json', {'name': a.configuration, 'spec': a.configuration_spec,
        'effective_worker_environment': {k: env.get(k) for k in
            set(a.protocol.get('worker_environment_defaults', {})) | set(scope.get('worker_environment', {})) |
            set(a.configuration_spec.get('worker_environment', {}))}})
    common = ['--arm', a.arm, '--configuration', a.configuration, '--mode', a.mode, '--block', str(a.block), '--scope', str(a.scope), '--reference', str(a.reference), '--out', str(out), '--protocol', str(a.protocol_path)]
    code = 2
    with (out / 'worker.log').open('x') as log:
        worker_python = a.configuration_spec.get('worker_python', sys.executable)
        worker_started = time.perf_counter_ns()
        child = subprocess.Popen([worker_python, __file__, 'worker'] + common, env=env, stdout=log, stderr=subprocess.STDOUT)
        telemetry = None
        try:
            if a.protocol.get('host_telemetry'):
                from host_telemetry import HostTelemetry
                telemetry = HostTelemetry(out, a.protocol['host_telemetry']).start()
            deadline = time.monotonic() + 600
            while not (out / 'ready.json').exists():
                if child.poll() is not None or time.monotonic() > deadline: raise RuntimeError('worker startup failed')
                time.sleep(.1)
            write_json(out / 'startup.json', {'worker_started_monotonic_ns': worker_started,
                'worker_ready_monotonic_ns': time.perf_counter_ns(),
                'scope': 'Ready differs: Djinn model registration/loading occurs in the first client episode; NNsight loads before ready. Compare worker-start to first completed episode, not ready durations as equivalent setup.'})
            with (out / 'client.log').open('x') as client_log:
                run = subprocess.run([sys.executable, __file__, 'client'] + common,
                    env=dict(env, CUDA_VISIBLE_DEVICES='', GENIE_CONTROL_PORT='15992', GENIE_DATA_PORT='15993'), stdout=client_log,
                    stderr=subprocess.STDOUT, timeout=a.protocol['timeout_per_arm_s'])
            child.wait(timeout=60); code = run.returncode or child.returncode
            write_json(out / 'exit.json', {'worker': child.returncode, 'client': run.returncode})
        except BaseException as exc:
            if isinstance(exc, subprocess.TimeoutExpired) and child.poll() is None:
                import signal
                os.kill(child.pid, signal.SIGUSR1)
                time.sleep(1)  # flush diagnostic stacks before this owned child is stopped
            write_json(out / 'failure.json', {'error': repr(exc), 'traceback': traceback.format_exc()})
        finally:
            if child.poll() is None:
                child.terminate()
                try: child.wait(timeout=10)
                except subprocess.TimeoutExpired: child.kill(); child.wait()
            if telemetry is not None:
                try:
                    telemetry.close()
                except BaseException as exc:
                    code = 2
                    write_json(out / 'telemetry_failure.json', {'error': repr(exc)})
            seal(out)
    return code


if __name__ == '__main__': raise SystemExit(main())
