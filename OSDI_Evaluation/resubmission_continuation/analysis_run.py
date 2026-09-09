"""R9-F2 local analysis algorithms: exact per-algorithm qualification, bounded cost."""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback
import torch
from evidence import REPO, snapshot, seal, verify, digest, write_json
sys.path.insert(0, str(REPO))
from comparison_backend import build
from comparison_run import process_resources
from analysis_endpoint import run, UPDATES
from precision_suffix import independent_full_replay


def checks(row, values, targets, layers):
    result = {name: values[name].dtype == targets[name].dtype and values[name].shape == targets[name].shape
        and bool(torch.isfinite(values[name]).all()) and torch.equal(values[name], targets[name]) for name in targets}
    result.update(closed=not any(row['observation']['closed'].values()),
        gpu_budget=0 < row['resources']['cuda_peak_allocated'] <= 40 * 1024**3,
        host_budget=0 < row['resources']['VmHWM'] <= 112 * 1024**3,
        duration=row['elapsed_ms'] > 0)
    if row['mode'] == 'qualify':
        full = [[i, 1] for i in range(layers)]
        suffix = [[i, 1 if row['algorithm'] == 'serial' else 2] for i in range(row['cut'] + 1, layers)]
        expected = full + full + suffix * (2 if row['algorithm'] == 'serial' else 1)
        result['actual_trace'] = row['observation']['visits'] == expected
    else: result['no_additional_timed_observer'] = row['observation']['visits'] == []
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('scope', 'reference', 'precision', 'out'): ap.add_argument('--' + name, type=Path, required=True)
    ap.add_argument('--algorithm', choices=['serial', 'batch_two'], required=True)
    ap.add_argument('--mode', choices=['qualify', 'pilot'], required=True); ap.add_argument('--block', type=int, default=0)
    a = ap.parse_args(); torch.set_num_threads(1)
    for p in (a.scope, a.reference, a.precision): verify(p)
    if not json.loads((a.precision / 'result.json').read_text())['qualified']: raise ValueError('precision acquisition must qualify first')
    out = snapshot(a.out); cfg = json.loads(Path(__file__).with_name('analysis_protocol.json').read_text())
    scope = json.loads((a.scope / 'protocol.json').read_text()); kind = scope['model'].get('architecture', 'gpt2')
    write_json(out / 'inputs.json', {k: {'path': str(v), 'sha256': digest(v / 'manifest.json')}
        for k,v in [('scope', a.scope), ('reference', a.reference), ('precision', a.precision)]})
    write_json(out / 'protocol.json', cfg)
    report = {'model': kind, 'algorithm': a.algorithm, 'mode': a.mode, 'block': a.block, 'rows': [], 'completed': False, 'qualified': False}
    try:
        service = build(a.scope, a.reference, 37)
        placement = {'kind': kind, 'resources': process_resources(), 'torch': torch.__version__,
                     'transformers': __import__('transformers').__version__, 'blocks': []}
        if service.hooks:
            registration = service.hooks.ring_buffer.registrations['baseline']
            placement['blocks'] = [{'name': b.block_name, 'index': b.block_idx, 'bytes': b.total_bytes,
                                    'resident': b.is_resident} for b in registration.blocks]
            placement['ring_bytes'] = service.hooks.ring_buffer.capacity_bytes
        write_json(out / 'placement.json', placement)
        cases = json.loads((a.scope / 'cases.json').read_text())
        cuts = scope['cuts_zero_based']; rotate = a.block % len(cuts); cuts = cuts[rotate:] + cuts[:rotate]
        tasks = [(True, 0, cut) for cut in cuts] if a.mode == 'pilot' else []
        tasks += [(False, i, cut) for cut in cuts for i in cfg['qualification_case_ids' if a.mode == 'qualify' else 'pilot_case_ids']]
        with (out / 'events.jsonl').open('x') as log, torch.no_grad():
            for serial, (warmup, i, cut) in enumerate(tasks):
                case = cases[i]
                ref = torch.load(a.reference / f'{kind}_{i:02d}_{cut:02d}.pt', map_location='cpu', weights_only=True)
                precision = torch.load(a.precision / f'case_{i:02d}_{cut:02d}.pt', map_location='cpu', weights_only=True)
                targets = {'donor': ref['native_B'], 'identity': ref['native_initial'],
                    'patches': torch.cat([ref['reference'][u] for u in UPDATES]) if a.algorithm == 'serial' else precision['float16']['batch_two'][1:]}
                torch.cuda.synchronize(); started = time.perf_counter_ns()
                values, obs = run(service, case, cut, a.algorithm, observe=a.mode == 'qualify')
                torch.cuda.synchronize(); elapsed = (time.perf_counter_ns() - started) / 1e6
                row = {'serial': serial, 'case_id': i, 'cut': cut, 'warmup': warmup, 'algorithm': a.algorithm,
                    'mode': a.mode, 'elapsed_ms': elapsed, 'observation': obs, 'resources': process_resources(),
                    'file': f'case_{serial:03d}.pt'}
                if a.mode == 'qualify' and a.algorithm == 'batch_two':
                    ids = torch.tensor([case['corrupt_ids']], device='cuda')
                    extra = {'attention_mask': torch.ones_like(ids)}
                    if kind == 'gpt2': extra['position_ids'] = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
                    with service.region():
                        replay = independent_full_replay(service.model, ids, extra, cut, ref['state_before'], ref['donor'], (1,2), torch.float16).cpu()
                    row['independent_replay_exact'] = torch.equal(values['patches'], replay)
                    values['native_replay'] = replay
                row['checks'] = checks(row, values, targets, len(service.worker.blocks))
                if a.mode == 'qualify' and a.algorithm == 'batch_two': row['checks']['independent_replay'] = row['independent_replay_exact']
                row['passed'] = all(row['checks'].values())
                torch.save(values, out / row['file']); report['rows'].append(row)
                log.write(json.dumps(row) + '\n'); log.flush()
                print(json.dumps({k:v for k,v in row.items() if k not in ('observation', 'resources')}), flush=True)
                if not row['passed']: raise RuntimeError('analysis qualification gate failed')
        report['completed'] = True; report['qualified'] = len(report['rows']) == len(tasks) and all(r['passed'] for r in report['rows'])
    except BaseException as exc: report.update(error=repr(exc), traceback=traceback.format_exc())
    finally: write_json(out / 'result.json', report); seal(out)
    return 0 if report['qualified'] else 2


if __name__ == '__main__': raise SystemExit(main())
