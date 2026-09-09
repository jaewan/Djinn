"""Independently reduce complete local analysis outputs and numerical/cost points."""
import argparse
import copy
import json
import math
from pathlib import Path
import statistics
import torch
from evidence import snapshot, seal, verify, digest, write_json
from attribution_audit import campaign_audit


def row_checks(row, values, target, *, layers, mode, algorithm, weight_bytes):
    checks = {name: values[name].shape == target[name].shape and values[name].dtype == target[name].dtype
        and bool(torch.isfinite(values[name]).all()) and torch.equal(values[name], target[name]) for name in target}
    checks['closed'] = bool(row['observation']['closed']) and all(type(v) is int and v == 0 for v in row['observation']['closed'].values())
    checks['weight_bytes'] = row['observation']['weight_bytes'] == weight_bytes
    checks['time'] = math.isfinite(row['elapsed_ms']) and row['elapsed_ms'] > 0
    checks['resources'] = 0 < row['resources']['cuda_peak_allocated'] <= 40 * 1024**3 and 0 < row['resources']['VmHWM'] <= 112 * 1024**3
    if mode == 'qualify':
        full = [[i, 1] for i in range(layers)]
        suffix = [[i, 1 if algorithm == 'serial' else 2] for i in range(row['cut'] + 1, layers)]
        checks['trace'] = row['observation']['visits'] == full + full + suffix * (2 if algorithm == 'serial' else 1)
        if algorithm == 'batch_two': checks['native_replay'] = torch.equal(values['patches'], values['native_replay'])
    else: checks['no_observer'] = row['observation']['visits'] == []
    return checks


def reduce(path):
    verify(path); raw = json.loads((path / 'result.json').read_text())
    inputs = json.loads((path / 'inputs.json').read_text()); cfg = json.loads((path / 'protocol.json').read_text())
    placement = json.loads((path / 'placement.json').read_text())
    for identity in inputs.values():
        p = Path(identity['path']); verify(p)
        if digest(p / 'manifest.json') != identity['sha256']: raise ValueError('input drift')
    scope, reference, precision = [Path(inputs[k]['path']) for k in ('scope','reference','precision')]
    cuts = json.loads((scope / 'protocol.json').read_text())['cuts_zero_based']
    kind, mode, algorithm = raw['model'], raw['mode'], raw['algorithm']
    layers = 48 if kind == 'opt' else 12; rows, mutations = [], []
    for row in raw['rows']:
        i,cut = row['case_id'],row['cut']
        values = torch.load(path / row['file'], map_location='cpu', weights_only=True)
        ref = torch.load(reference / f'{kind}_{i:02d}_{cut:02d}.pt', map_location='cpu', weights_only=True)
        numerics = torch.load(precision / f'case_{i:02d}_{cut:02d}.pt', map_location='cpu', weights_only=True)
        target = {'donor': ref['native_B'], 'identity': ref['native_initial'],
            'patches': torch.cat([ref['reference'][u] for u in ('donor_all_channels','donor_first_half_channels')]) if algorithm == 'serial' else numerics['float16']['batch_two'][1:]}
        blocks = placement['blocks']; full_bytes = sum(b['bytes'] for b in blocks if not b['resident'])
        suffix_bytes = sum(b['bytes'] for b in blocks if not b['resident'] and
            ((b['name'].startswith('model.decoder.layers.') and int(b['name'].split('.')[3]) > cut) or b['name'] in ('model.decoder.final_layer_norm','model.decoder.project_out','lm_head')))
        weight_bytes = 2 * full_bytes + (2 if algorithm == 'serial' else 1) * suffix_bytes
        kw = dict(layers=layers, mode=mode, algorithm=algorithm, weight_bytes=weight_bytes)
        c = row_checks(row, values, target, **kw)
        rows.append({'case_id': i, 'cut': cut, 'warmup': row['warmup'], 'checks': c,
                     'elapsed_ms': row['elapsed_ms'], 'weight_bytes': weight_bytes})
        for mutation in ('donor','identity','patches','close','bytes','time','resource','trace'):
            r=copy.deepcopy(row); v=dict(values)
            if mutation in target: v[mutation] = values[mutation] + 1
            elif mutation == 'close': r['observation']['closed']['checkpoints'] = 1
            elif mutation == 'bytes': r['observation']['weight_bytes'] += 1
            elif mutation == 'time': r['elapsed_ms'] = 0
            elif mutation == 'trace': r['observation']['visits'] = [] if mode == 'qualify' else [[0,1]]
            else: r['resources']['VmHWM'] = 113 * 1024**3
            mutations.append({'case_id': i, 'cut': cut, 'name': mutation, 'rejected': not all(row_checks(r,v,target,**kw).values())})
    keys=[(r['warmup'],r['case_id'],r['cut']) for r in raw['rows']]
    expected={(False,i,c) for c in cuts for i in cfg['qualification_case_ids' if mode == 'qualify' else 'pilot_case_ids']}
    if mode == 'pilot': expected |= {(True,0,c) for c in cuts}
    checks = {'coverage': len(keys)==len(set(keys))==len(expected) and set(keys)==expected,
        'completed': raw['completed'] and 'error' not in raw, 'rows': all(all(r['checks'].values()) for r in rows),
        'mutations': all(m['rejected'] for m in mutations)}
    sources=json.loads((path/'source_manifest.json').read_text())['files']
    critical={'analysis_run.py','analysis_endpoint.py','analysis_protocol.json','precision_suffix.py','comparison_backend.py','comparison_batch.py','baseline.py','evidence.py','comparison_run.py'}
    return {'path': str(path), 'manifest_sha256': digest(path/'manifest.json'), 'model': kind,
        'mode': mode, 'algorithm': algorithm, 'block': raw['block'], 'inputs': inputs, 'checks': checks,
        'sources': {s['original']:s['sha256'] for s in sources if Path(s['original']).name in critical or '/djinn/' in s['original']},
        'rows': rows, 'mutations': mutations, 'placement': placement}


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--captures',nargs='+',type=Path)
    ap.add_argument('--campaign',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    if a.captures is None: a.captures=[Path(j['capture']) for j in json.loads((a.campaign/'planned_commands.json').read_text())]
    torch.set_num_threads(1); out=snapshot(a.out); arms=[reduce(p) for p in a.captures]
    mode=arms[0]['mode']; keys=[(r['model'],r['algorithm'],r['block']) for r in arms]
    expected={(m,x,b) for m in ('gpt2','opt') for x in ('serial','batch_two') for b in (range(3) if mode=='pilot' else (0,))}
    campaign=campaign_audit(a.campaign,a.captures)
    checks={'all_qualified': all(all(r['checks'].values()) for r in arms),
        'matrix':len(keys)==len(set(keys)) and set(keys)==expected, 'one_mode':all(r['mode']==mode for r in arms),
        'sources':len({json.dumps(r['sources'],sort_keys=True) for r in arms})==1,
        'guards':all(campaign['checks'].values())}
    cells=[]
    for model in ('gpt2','opt'):
        members=[r for r in arms if r['model']==model]
        checks[model+'_common_inputs']=len({json.dumps(r['inputs'],sort_keys=True) for r in members})==1
        checks[model+'_common_placement']=len({json.dumps(r['placement']['blocks'],sort_keys=True) for r in members})==1
    for arm in arms:
        for cut in sorted({r['cut'] for r in arm['rows']}):
            rs=[r for r in arm['rows'] if r['cut']==cut and not r['warmup']]
            cells.append({'model':arm['model'],'algorithm':arm['algorithm'],'block':arm['block'],'cut':cut,
                'mean_ms':statistics.mean(r['elapsed_ms'] for r in rs),'rows':len(rs),'weight_bytes':sorted({r['weight_bytes'] for r in rs})})
    summary={'qualified':all(checks.values()),'checks':checks,'arms':arms,'campaign':campaign,
             'cells':cells if mode=='pilot' else [],'scope':'Local cost/precision operating points; not equal-quality speedup, Djinn service comparison, or optimized NNsight claim.'}
    write_json(out/'summary.json',summary); seal(out)
    print(json.dumps({'qualified':summary['qualified'],'checks':checks,'rows':sum(len(r['rows']) for r in arms)}))
    return 0 if summary['qualified'] else 2


if __name__=='__main__': raise SystemExit(main())
