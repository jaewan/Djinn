"""R9-1 capable baseline over a trusted localhost socket, not the Djinn wire.

Reuses R7's subprocess/Listener design, not its donor-only/full-recompute actor.
Both stepwise and known-in-advance bundled analysis are qualified, never timed
as a comparative performance result. Client must have no visible GPU.
"""
import argparse
from contextlib import ExitStack
import json
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from evidence import digest, seal, snapshot, verify, write_json

AUTH = b'r9-local-trusted-research-baseline'
UPDATES = ('identity', 'donor_all_channels', 'donor_first_half_channels')


def worker_main(scope, out):
    import torch
    from transformers import AutoModelForCausalLM
    from baseline import RetainedWorker
    torch.set_num_threads(1)
    protocol = json.loads((scope / 'protocol.json').read_text())
    root = json.loads((scope / 'environment.json').read_text())['model_snapshot']
    model = AutoModelForCausalLM.from_pretrained(root, local_files_only=True,
        torch_dtype=torch.float16, attn_implementation='eager').eval().cuda()
    worker = RetainedWorker(model, protocol['model']['revision'])
    donors = {}

    def stats(owner):
        return dict(worker.stats(owner), donor_entries=sum(k[0] == owner for k in donors),
                    donor_host_bytes=sum(v.numel() * v.element_size() for k, v in donors.items() if k[0] == owner),
                    cuda_allocated=torch.cuda.memory_allocated())

    def execute(c):
        kind, owner = c['kind'], c.get('owner', '')
        if kind == 'stats':
            return stats(owner)
        if kind == 'close':
            worker.close(owner)
            for key in [k for k in donors if k[0] == owner]:
                del donors[key]
            return stats(owner)
        if kind == 'park':
            worker.park(owner, c['handle'])
            return stats(owner)
        visits = []
        with ExitStack() as stack:
            for index, block in enumerate(worker.blocks):
                hook = block.register_forward_pre_hook(lambda _m, _a, index=index: visits.append(index))
                stack.callback(hook.remove)
            if kind == 'resume':
                checkpoint = worker._get(owner, c['handle'])
                output = worker.resume(owner, c['handle'], update=c['update'], donor=donors.get((owner, checkpoint.cut)))
                response = {}
            else:
                ids = torch.tensor([c['ids']], dtype=torch.long, device='cuda')
                inputs = {'attention_mask': torch.ones_like(ids),
                          'position_ids': torch.arange(ids.shape[1], device='cuda').unsqueeze(0)}
                if kind == 'donor':
                    cut = c['cut']
                    def capture(_m, _args, output):
                        donors[(owner, cut)] = output[0][:, -1:, :].detach().to('cpu', copy=True)
                    stack.callback(worker.blocks[cut].register_forward_hook(capture).remove)
                    output, response = worker.forward(ids, **inputs), {}
                elif kind == 'capture':
                    output, handle = worker.capture(owner, ids, c['cut'], **inputs)
                    response = {'handle': handle}
                elif kind == 'forward':
                    output, response = worker.forward(ids, **inputs), {}
                else:
                    raise ValueError('unknown command')
            # Bytes avoid multiprocessing Tensor reducers/shared-memory state.
            # The only tensor payload is the required full logits, never KV or
            # the retained checkpoint. No GPU tensor is returned to the client.
            cpu = output.detach().cpu().contiguous()
            response.update(logits=cpu.numpy().tobytes(), shape=list(cpu.shape), dtype='float16', visits=visits)
            return response

    def episode(c):
        owner, cut = c['owner'], c['cut']
        replies = {}
        replies['donor'] = execute(dict(kind='donor', owner=owner, cut=cut, ids=c['clean_ids']))
        replies['capture'] = execute(dict(kind='capture', owner=owner, cut=cut, ids=c['corrupt_ids']))
        handle = replies['capture']['handle']
        replies['captured'] = stats(owner)
        replies['parked'] = execute(dict(kind='park', owner=owner, handle=handle))
        replies['B'] = execute(dict(kind='forward', owner='B', ids=c['clean_ids']))
        for update in UPDATES:
            replies[update] = execute(dict(kind='resume', owner=owner, handle=handle, update=update))
            execute(dict(kind='park', owner=owner, handle=handle))
        replies['closed'] = execute(dict(kind='close', owner=owner))
        return replies

    with Listener(('127.0.0.1', 0), authkey=AUTH) as listener:
        write_json(out / 'ready.json', {'address': list(listener.address), 'worker_pid': os.getpid(),
                    'dtype': str(next(model.parameters()).dtype), 'attention': model.config._attn_implementation})
        with listener.accept() as conn:
            while True:
                try:
                    command = conn.recv()
                except EOFError:
                    break
                if command['kind'] == 'stop':
                    conn.send({'ok': True}); break
                try:
                    with torch.no_grad():
                        response = episode(command) if command['kind'] == 'analysis' else execute(command)
                    conn.send({'ok': True, 'response': response})
                except Exception as exc:
                    conn.send({'ok': False, 'error_type': type(exc).__name__, 'error': str(exc)})


def client_main(scope, reference, out, mode):
    import numpy as np
    import torch
    assert torch.cuda.device_count() == 0 and not torch.cuda.is_initialized(), 'client must be GPU-free'
    protocol = json.loads((scope / 'protocol.json').read_text())
    cases = json.loads((scope / 'cases.json').read_text())
    verify(reference)
    if not json.loads((reference / 'reduction.json').read_text())['qualified']:
        raise ValueError('reference not qualified')
    ready = json.loads((out / 'ready.json').read_text())
    result = {'mode': mode, 'completed': False, 'client_visible_gpus': 0, 'rows': [],
              'scope': 'capable retained baseline only; not Djinn or a performance comparison'}
    conn = Client(tuple(ready['address']), authkey=AUTH)

    def rpc(**command):
        conn.send(command)
        response = conn.recv()
        if not response['ok']:
            raise RuntimeError(response)
        return response['response']

    def unpack(response):
        if response['dtype'] != 'float16':
            raise ValueError('wire dtype changed')
        return torch.from_numpy(np.frombuffer(response['logits'], dtype=np.float16).copy()).reshape(response['shape'])

    try:
        with (out / 'events.jsonl').open('x') as events:
            for case in cases:
                for cut in protocol['cuts_zero_based']:
                    owner = f'A-{case["id"]}-{cut}'
                    if mode == 'bundled':
                        replies = rpc(kind='analysis', owner=owner, cut=cut, clean_ids=case['clean_ids'], corrupt_ids=case['corrupt_ids'])
                    else:
                        replies = {}
                        replies['donor'] = rpc(kind='donor', owner=owner, cut=cut, ids=case['clean_ids'])
                        replies['capture'] = rpc(kind='capture', owner=owner, cut=cut, ids=case['corrupt_ids'])
                        handle = replies['capture']['handle']
                        replies['captured'] = rpc(kind='stats', owner=owner)
                        replies['parked'] = rpc(kind='park', owner=owner, handle=handle)
                        replies['B'] = rpc(kind='forward', owner='B', ids=case['clean_ids'])
                        for update in UPDATES:
                            replies[update] = rpc(kind='resume', owner=owner, handle=handle, update=update)
                            rpc(kind='park', owner=owner, handle=handle)
                        replies['closed'] = rpc(kind='close', owner=owner)
                    expected = torch.load(reference / f'gpt2_{case["id"]:02d}_{cut:02d}.pt', map_location='cpu', weights_only=True)
                    values = {key: unpack(replies[key]) for key in ('donor', 'capture', 'B') + UPDATES}
                    row = {'case_id': case['id'], 'cut': cut, 'checks': {},
                           'observations': {k: v for k, v in replies.items() if k not in values},
                           'visits': {k: replies[k]['visits'] for k in values}}
                    for key in ('donor', 'capture', 'B') + UPDATES:
                        target = expected['reference'][key] if key in UPDATES else expected['native_initial' if key == 'capture' else 'native_B']
                        row['checks']['output_' + key] = (values[key].dtype == target.dtype and values[key].shape == target.shape
                            and bool(torch.isfinite(values[key]).all()) and torch.equal(values[key], target))
                        row['checks']['visits_' + key] = row['visits'][key] == list(range(cut + 1, 12) if key in UPDATES else range(12))
                    row['checks']['parked'] = (replies['parked']['checkpoints'] == 1 and replies['parked']['host_bytes'] > 0 and replies['parked']['device_bytes'] == 0)
                    row['checks']['closed'] = all(replies['closed'][k] == 0 for k in ('checkpoints', 'host_bytes', 'device_bytes', 'donor_entries', 'donor_host_bytes'))
                    row['passed'] = all(row['checks'].values())
                    row['tensors'] = f'wire_{case["id"]:02d}_{cut:02d}.pt'
                    torch.save(values, out / row['tensors'])
                    result['rows'].append(row)
                    events.write(json.dumps(row) + '\n'); events.flush()
                    print(json.dumps({'case': case['id'], 'cut': cut, 'passed': row['passed']}), flush=True)
        result['completed'] = True
    except BaseException as exc:
        result.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        conn.send({'kind': 'stop'}); conn.recv(); conn.close()
        result['qualified'] = result['completed'] and len(result['rows']) == 48 and all(r['passed'] for r in result['rows'])
        write_json(out / 'result.json', result)
    return 0 if result['qualified'] else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('role', choices=['run', 'worker', 'client'])
    ap.add_argument('--scope', type=Path, required=True)
    ap.add_argument('--reference', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--mode', choices=['stepwise', 'bundled'], default='stepwise')
    args = ap.parse_args()
    if args.role == 'worker':
        return worker_main(args.scope, args.out)
    if args.role == 'client':
        return client_main(args.scope, args.reference, args.out, args.mode)
    verify(args.scope); verify(args.reference)
    out = snapshot(args.out)
    write_json(out / 'reference_identity.json', {'path': str(args.reference), 'manifest_sha256': digest(args.reference / 'manifest.json'),
               'scope': str(args.scope), 'scope_sha256': digest(args.scope / 'manifest.json'), 'mode': args.mode})
    command = [sys.executable, __file__]
    common = ['--scope', str(args.scope), '--out', str(out)]
    with (out / 'worker.log').open('x') as log:
        child = subprocess.Popen(command + ['worker'] + common, stdout=log, stderr=subprocess.STDOUT)
        returncode = 2
        try:
            deadline = time.monotonic() + 180
            while not (out / 'ready.json').exists():
                if child.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('worker startup failed')
                time.sleep(.1)
            with (out / 'client.log').open('x') as client_log:
                run = subprocess.run(command + ['client'] + common + ['--reference', str(args.reference), '--mode', args.mode],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdout=client_log, stderr=subprocess.STDOUT, timeout=600)
                returncode = run.returncode
            child.wait(timeout=30)
            if (out / 'result.json').is_file():
                from reduce import reduce_wire_capture
                reduction = reduce_wire_capture(out, args.reference)
                write_json(out / 'reduction.json', reduction)
                if not reduction['qualified']:
                    returncode = 2
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill(); child.wait()
            write_json(out / 'processes.json', {'worker_returncode': child.returncode, 'client_returncode': returncode})
            seal(out)
    return returncode


if __name__ == '__main__':
    raise SystemExit(main())
