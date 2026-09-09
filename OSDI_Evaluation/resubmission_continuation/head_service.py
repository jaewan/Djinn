"""R9-J named application through real services, with separate cold oracles.

Qualification and acquisition only; independent reduction decides validity.
Every artifact owns a fresh directory. No model weights or activations on the
client, and no Djinn execution helper in either baseline or reference.
"""
import argparse
import asyncio
from contextlib import ExitStack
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

from evidence import REPO, digest, seal, snapshot, verify, write_json
from comparison_run import host_resources, incumbent_sources, no_delay
from head_patching_screen import candidate_heads, choose_heads
sys.path.insert(0, str(REPO))
AUTH = b'r9j-head-local-comparator'


def groups(protocol, case, selection, schedule):
    if case['split'] == 'development':
        sites = candidate_heads(protocol)
        batches = ([[[list(site)]] for site in sites] if schedule == 'serial' else
                   [[[[layer, head]] for head in range(protocol['heads'])] for layer in range(protocol['layers'])]
                   if schedule == 'layer' else [[[list(site)] for site in sites]])
        return [(f'heads-{i}', patches) for i, patches in enumerate(batches)]
    return [('confirmation', [selection[key] for key in ('selected', 'deepest', 'random')] + [[]])]


def read(a):
    a.protocol = json.loads(a.protocol_path.read_text())
    a.scope = Path(a.protocol['scope'])
    a.study = json.loads((a.scope / 'protocol.json').read_text())
    a.cases = json.loads((a.scope / 'cases.json').read_text())
    a.selection = json.loads((Path(a.protocol['scientific_reference']) / 'selection.json').read_text())
    return a


def configure_torch():
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def native_model(a):
    import torch
    import transformers
    options = dict(local_files_only=True, attn_implementation='eager')
    options['dtype' if sys.version_info >= (3, 13) else 'torch_dtype'] = getattr(torch, a.protocol['precision']['worker_dtype'])
    return transformers.AutoModelForCausalLM.from_pretrained(a.study['snapshot'], **options).eval().cuda()


def reference(a):
    import torch
    from head_patching_reference import capture, full_replay
    configure_torch()
    model = native_model(a)
    rows = []
    for case in [c for c in a.cases if c['id'] in a.protocol['qualification_case_ids']]:
        clean, corrupt = [torch.tensor([case[key]], device='cuda') for key in ('clean_ids', 'corrupt_ids')]
        clean_out, _, donors = capture(model, clean, score_ids=case['answer_ids'])
        corrupt_out, prefixes, _ = capture(model, corrupt, score_ids=case['answer_ids'])
        data = {'clean': clean_out, 'corrupt': corrupt_out,
                'prefixes': prefixes, 'donors': donors, 'outputs': {}}
        for schedule in a.protocol['schedules']:
            data['outputs'][schedule] = {name: full_replay(model, corrupt, prefixes, donors, patches,
                    score_ids=case['answer_ids']) for name, patches in groups(a.study, case, a.selection, schedule)}
        file = f'case-{case["id"]}.pt'; torch.save(data, a.out / file)
        rows.append({'case_id': case['id'], 'file': file})
    write_json(a.out / 'result.json', {'completed': True, 'rows': rows,
        'versions': {key: importlib.metadata.version(key) for key in ('torch', 'transformers')},
        'cuda_peak_allocated': torch.cuda.max_memory_allocated(), **host_resources()})


def nn_worker(a):
    import torch
    from allocator_observer import AllocatorObserver
    from head_nnsight_backend import Service
    configure_torch()
    observer = AllocatorObserver(torch.cuda).install()
    service = Service(native_model(a), state_placement=a.protocol.get('nn_state_placement', 'cpu'))
    def resources(): return {**observer.snapshot(), **host_resources()}
    def execute(c):
        kind = c['kind']; owner = c['owner']
        visits, batch_visits = [], []
        with ExitStack() as hooks:
            if a.mode == 'qualify':
                for i, block in enumerate(service.model.transformer.h):
                    hooks.callback(block.attn.c_attn.register_forward_pre_hook(
                        lambda _m, _a, i=i: visits.append(i)).remove)
                    hooks.callback(block.attn.c_attn.register_forward_pre_hook(
                        lambda _m, args, i=i: batch_visits.append([i, args[0].shape[0]])).remove)
            if kind == 'capture':
                output, handle = service.capture(owner, c['ids'], c['role'], c['layers'], c['score_ids'])
                return {'output': output.numpy(), 'handle': handle, 'visits': visits, 'batch_visits': batch_visits}
            if kind == 'resume':
                output = service.resume(owner, c['handle'], c['donor'], c['patches'], c['score_ids'],
                                        schedule=c.get('schedule', 'fixed'))
                return {'output': output.numpy(), 'visits': visits, 'batch_visits': batch_visits}
            if kind == 'stats': return service.stats(owner)
            if kind == 'close': return service.close(owner)
            raise ValueError('unsupported NN command')
    try:
        with Listener(('127.0.0.1', 15994), authkey=AUTH) as listener:
            write_json(a.out / 'ready.json', {'pid': os.getpid(), 'resources': resources(),
                'versions': {key: importlib.metadata.version(key) for key in ('torch', 'transformers', 'nnsight', 'accelerate')}})
            with listener.accept() as conn:
                no_delay(conn)
                while True:
                    command = conn.recv()
                    try:
                        if command['kind'] == 'stop': conn.send({'ok': True, 'response': resources()}); break
                        if command['kind'] == 'resources': value = resources()
                        elif command['kind'] == 'case':
                            # Informed wrapper knows this complete per-case sequence.
                            case = command['case']; owner = command['owner']
                            shared = dict(owner=owner, score_ids=case['answer_ids'])
                            d = execute(dict(kind='capture', ids=case['clean_ids'], role='donor',
                                             layers=command['layers'], **shared))
                            r = execute(dict(kind='capture', ids=case['corrupt_ids'], role='recipient',
                                             layers=command['recipient_layers'], **shared))
                            outputs = {name: execute(dict(kind='resume', handle=r['handle'], donor=d['handle'],
                                                        patches=patches, schedule=command.get('schedule', 'fixed'),
                                                        **shared)) for name, patches in command['groups']}
                            value = {'donor': d, 'recipient': r, 'outputs': outputs, 'close': service.close(owner)}
                        else: value = execute(command)
                        conn.send({'ok': True, 'response': value})
                    except Exception as exc:
                        conn.send({'ok': False, 'error': repr(exc), 'traceback': traceback.format_exc()})
    finally:
        observer.close()


async def client(a):
    import torch
    assert torch.cuda.device_count() == 0 and not torch.cuda.is_initialized()
    if a.arm == 'djinn':
        import djinn
        import transformers
        from djinn.core.enhanced_model_manager import get_model_manager
        from public import AUTH as DJINN_AUTH, SCHEMA
        result = await djinn.init_async(server_address='127.0.0.1:15991', auto_connect=True, intercept_huggingface=True)
        if result.get('status') != 'success': raise RuntimeError(result)
        model = transformers.AutoModelForCausalLM.from_pretrained(a.study['model'], revision=a.study['revision'])
        manager = get_model_manager()
        conn = Client(('127.0.0.1', 15994), authkey=DJINN_AUTH)
    else:
        conn = Client(('127.0.0.1', 15994), authkey=AUTH)
        no_delay(conn)
    def diagnostic(owner, op='stats'):
        conn.send({'op': op, 'owner': owner}); r = conn.recv()
        if not r['ok']: raise RuntimeError(r)
        return r['result']
    def nn(c):
        conn.send(c); r = conn.recv()
        if not r['ok']: raise RuntimeError(r)
        return r['response']
    async def execute(owner, ids=None, **request):
        inputs = {}
        if ids is not None:
            value = torch.tensor([ids])
            inputs = {'input_ids': value, 'attention_mask': torch.ones_like(value),
                      'position_ids': torch.arange(value.shape[1]).unsqueeze(0)}
        output, metrics = await manager.execute_model(model, inputs,
            hints={'session_id': owner, 'execution_phase': 'generic', 'continuation': {'schema': SCHEMA, **request}},
            return_metrics=True)
        if not torch.is_tensor(output): raise TypeError('missing score tensor')
        return {'output': output.cpu(), 'metrics': metrics, 'handle': metrics['continuation'].get('handle')}
    async def case_run(case, selection, owner, qualify=False):
        batch_groups = groups(a.study, case, selection, a.schedule)
        schedule = 'growing' if a.schedule == 'growing' and case['split'] == 'development' else 'fixed'
        layers = list(range(a.study['layers'])) if case['split'] == 'development' else sorted(
            {layer for _, patches in batch_groups for patch in patches for layer, _ in patch})
        recipient_layers = layers if qualify or schedule == 'growing' else sorted({min(layer for patch in patches for layer, _ in patch)
                                                         for _, patches in batch_groups})
        if a.arm == 'nnsight' and not qualify:
            raw = nn({'kind': 'case', 'case': case, 'owner': owner, 'groups': batch_groups,
                      'layers': layers, 'recipient_layers': recipient_layers, 'schedule': schedule})
            for key in ('donor', 'recipient'): raw[key]['output'] = torch.from_numpy(raw[key]['output'])
            for value in raw['outputs'].values(): value['output'] = torch.from_numpy(value['output'])
            return raw
        row = {'outputs': {}, 'observations': {}}
        for name, role, ids in [('donor', 'donor', case['clean_ids']), ('recipient', 'recipient', case['corrupt_ids'])]:
            selected_layers = layers if role == 'donor' else recipient_layers
            if a.arm == 'djinn':
                row[name] = await execute(owner, ids, op='capture_heads', role=role, layers=selected_layers, score_ids=case['answer_ids'])
                if qualify: row['observations'][name] = diagnostic(owner)
            else:
                row[name] = nn(dict(kind='capture', owner=owner, ids=ids, role=role, layers=selected_layers, score_ids=case['answer_ids']))
                row[name]['output'] = torch.from_numpy(row[name]['output'])
                if qualify: row['observations'][name] = nn(dict(kind='stats', owner=owner))
        if qualify and a.arm == 'djinn':
            row['park_ack'] = await djinn.signal_phase_async('IO_WAIT', session_id=owner)
            row['observations']['parked'] = diagnostic(owner)
        for name, patches in batch_groups:
            if a.arm == 'djinn':
                row['outputs'][name] = await execute(owner, op='resume_heads', handle=row['recipient']['handle'],
                    donor=row['donor']['handle'], patches=patches, score_ids=case['answer_ids'], schedule=schedule)
                if qualify: row['observations'][name] = diagnostic(owner)
            else:
                row['outputs'][name] = nn(dict(kind='resume', owner=owner, handle=row['recipient']['handle'],
                    donor=row['donor']['handle'], patches=patches, score_ids=case['answer_ids'], schedule=schedule))
                row['outputs'][name]['output'] = torch.from_numpy(row['outputs'][name]['output'])
        if qualify:
            row['controls'] = []
            for control, who, handle, source in [('foreign', owner+'-foreign', row['recipient']['handle'], row['donor']['handle']),
                    ('role', owner, row['donor']['handle'], row['recipient']['handle'])]:
                try:
                    if a.arm == 'djinn':
                        await execute(who, op='resume_heads', handle=handle, donor=source,
                                      patches=batch_groups[0][1], score_ids=case['answer_ids'], schedule=schedule)
                    else:
                        nn(dict(kind='resume', owner=who, handle=handle, donor=source,
                                patches=batch_groups[0][1], score_ids=case['answer_ids'], schedule=schedule))
                    error = None
                except Exception as exc: error = str(exc)
                row['controls'].append({'kind': control, 'error': error})
            if a.arm == 'djinn': await djinn.close_session_async(owner+'-foreign')
        row['close'] = await djinn.close_session_async(owner) if a.arm == 'djinn' else nn(dict(kind='close', owner=owner))
        if qualify:
            row['observations']['closed'] = diagnostic(owner) if a.arm == 'djinn' else nn(dict(kind='stats', owner=owner))
        return row
    report = {'completed': False, 'arm': a.arm, 'mode': a.mode, 'schedule': a.schedule, 'rows': []}
    values = {}
    try:
        cohort = ([c for c in a.cases if c['id'] in a.protocol['qualification_case_ids']] if a.mode == 'qualify'
                  else a.cases[:2] if a.mode == 'schedule' else a.cases)
        # Full case-0 warmup charges registration separately, before the endpoint.
        setup_start = time.perf_counter_ns()
        await case_run(a.cases[0], a.selection, 'head-warmup')
        report['warmup_including_registration_ms'] = (time.perf_counter_ns()-setup_start)/1e6
        selected, effects = a.selection, []
        start = time.perf_counter_ns()
        for case in cohort:
            case_start = time.perf_counter_ns()
            row = await case_run(case, selected, f'head-{case["id"]}', qualify=a.mode == 'qualify')
            row.update(case_id=case['id'], split=case['split'], elapsed_ms=(time.perf_counter_ns()-case_start)/1e6)
            tensors = {'donor': row['donor'].pop('output'), 'recipient': row['recipient'].pop('output'),
                       'outputs': {key: v.pop('output') for key, v in row['outputs'].items()}}
            values[case['id']] = tensors
            if case['split'] == 'development':
                scores = torch.cat(list(tensors['outputs'].values())).double()
                base = tensors['recipient'].double()[0]
                effects.append((scores[:, 0]-scores[:, 1]-(base[0]-base[1])).tolist())
                if len(effects) == 24:
                    selected = choose_heads(a.study, effects)
            report['rows'].append(row)
        report['complete_analysis_ms'] = (time.perf_counter_ns()-start)/1e6
        report['selection'] = selected
        report['resources'] = diagnostic('none', 'measurements') if a.arm == 'djinn' else nn(dict(kind='resources'))
        report['client_resources'] = host_resources()
        report['client_cuda_initialized'] = torch.cuda.is_initialized()
        report['completed'] = True
    except BaseException as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        for case_id, tensors in values.items(): torch.save(tensors, a.out / f'case-{case_id}.pt')
        write_json(a.out / 'result.json', report)
        if a.arm == 'djinn': diagnostic('none', 'stop')
        else: nn(dict(kind='stop'))
        conn.close()
    return 0 if report['completed'] else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('role', choices=['reference', 'run', 'worker', 'client'])
    ap.add_argument('--arm', choices=['djinn', 'nnsight'], required=True)
    ap.add_argument('--mode', choices=['qualify', 'schedule', 'application'], default='qualify')
    ap.add_argument('--schedule', choices=['layer', 'all', 'growing'], default='layer')
    ap.add_argument('--protocol', dest='protocol_path', type=Path, default=Path(__file__).with_name('head_service_protocol.json'))
    ap.add_argument('--out', type=Path, required=True)
    a = read(ap.parse_args())
    if a.role == 'worker':
        if a.arm == 'nnsight': return nn_worker(a)
        from public import worker
        configure_torch()
        return asyncio.run(worker(a.out, a.scope, measure=True, trace_operations=a.mode == 'qualify',
                                  registration_dtype=a.protocol['precision']['worker_dtype']))
    if a.role == 'client': return asyncio.run(client(a))
    for path in (a.scope, Path(a.protocol['scientific_reference']), Path(a.protocol['reference_audit'])): verify(path)
    extras = incumbent_sources({'baseline_backend': 'nnsight', 'worker_python': a.protocol['nn_python']}) if a.arm == 'nnsight' else []
    snapshot(a.out, extras)
    write_json(a.out / 'protocol.json', a.protocol)
    write_json(a.out / 'inputs.json', {key: {'path': a.protocol[key], 'manifest_sha256': digest(Path(a.protocol[key])/'manifest.json')}
               for key in ('scope', 'scientific_reference', 'reference_audit')})
    code = 2
    try:
        if a.role == 'reference': reference(a); return 0
        for port in (15990, 15991, 15992, 15993, 15994):
            with socket.socket() as sock:
                # Match the services: TIME_WAIT is not a competing listener.
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(('127.0.0.1', port))
        common = ['--arm', a.arm, '--mode', a.mode, '--schedule', a.schedule,
                  '--protocol', str(a.protocol_path), '--out', str(a.out)]
        env = dict(os.environ, PYTHONPATH=str(REPO), GENIE_CONTROL_PORT='15990', GENIE_DATA_PORT='15991',
                   **a.protocol['worker_environment'])
        worker_python = a.protocol['nn_python'] if a.arm == 'nnsight' else sys.executable
        worker_start = time.perf_counter_ns()
        with (a.out / 'worker.log').open('x') as log:
            child = subprocess.Popen([worker_python, __file__, 'worker'] + common, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic()+180
                while not (a.out / 'ready.json').exists():
                    if child.poll() is not None or time.monotonic() > deadline: raise RuntimeError('worker startup failed')
                    time.sleep(.1)
                with (a.out / 'client.log').open('x') as client_log:
                    run = subprocess.run([sys.executable, __file__, 'client'] + common,
                        env=dict(env, CUDA_VISIBLE_DEVICES='', GENIE_CONTROL_PORT='15992', GENIE_DATA_PORT='15993'),
                        stdout=client_log, stderr=subprocess.STDOUT, timeout=a.protocol['limits']['timeout_s'])
                child.wait(timeout=60)
                code = 0 if run.returncode == child.returncode == 0 else 2
                write_json(a.out / 'exit.json', {'client': run.returncode, 'worker': child.returncode, 'returncode': code})
                write_json(a.out / 'parent_timing.json', {'worker_start_to_shutdown_ms':
                    (time.perf_counter_ns()-worker_start)/1e6,
                    'setup_note': 'client warmup includes Djinn lazy registration but not NN pre-ready model load; not a matched setup endpoint'})
            finally:
                if child.poll() is None:
                    child.terminate()
                    try: child.wait(timeout=10)
                    except subprocess.TimeoutExpired: child.kill(); child.wait()
        return code
    except BaseException as exc:
        write_json(a.out / 'failure.json', {'error': repr(exc), 'traceback': traceback.format_exc()})
        raise
    finally:
        seal(a.out)


if __name__ == '__main__': raise SystemExit(main())
