"""Reconstruct the head-study decision from saved tensor values, not PASS flags."""
import argparse
import copy
import json
import math
from pathlib import Path
import random
import statistics

import torch

from evidence import digest, seal, snapshot, verify, write_json


def score(tensor, case):
    if (tensor.ndim != 3 or tensor.shape[0] != 1 or tensor.dtype != torch.float32
            or not torch.isfinite(tensor).all()):
        raise ValueError('invalid reference output')
    a, b = case['answer_ids']
    return float(tensor[0, -1, a]) - float(tensor[0, -1, b])


def reconstruct(protocol, cohort, raw, selection, load):
    if not raw['completed'] or 'error' in raw:
        raise ValueError('incomplete acquisition')
    groups = {split: [c for c in cohort if c['split'] == split]
              for split in ('development', 'confirmation')}
    for split, cases in groups.items():
        expected = len(protocol[split]['names']) * 2 * len(protocol[split]['templates'])
        if len(cases) != expected or [r['case_id'] for r in raw[split]] != [c['id'] for c in cases]:
            raise ValueError('case cohort mismatch')
    candidates = [(layer, head) for layer in range(protocol['layers']) for head in range(protocol['heads'])]
    maps, native = [], []
    for index, (case, row) in enumerate(zip(groups['development'], raw['development'])):
        data = load(row['file'])
        base = score(data['corrupt'], case)
        if data['clean'].shape != data['corrupt'].shape:
            raise ValueError('paired full-output geometry mismatch')
        logits = data['head_answer_logits']
        if logits.shape != (len(candidates), 2) or logits.dtype != torch.float32 or not torch.isfinite(logits).all():
            raise ValueError('incomplete head-logit map')
        effects = [float(a)-float(b)-base for a, b in logits.tolist()]
        if row['effects'] != effects or row['corrupt_margin'] != base or row['clean_margin'] != score(data['clean'], case):
            raise ValueError('development scalar mismatch')
        repeated = data['repeat']
        if index == 0:
            if repeated is None or not torch.equal(repeated, data['corrupt']) or row['repeat_exact'] is not True:
                raise ValueError('missing/incorrect independent repeat')
        elif repeated is not None or row['repeat_exact'] is not None:
            raise ValueError('unperformed repeat represented as evidence')
        maps.append(effects)
        native.append({'case_id': case['id'], 'clean_correct': int(data['clean'][0, -1].argmax()) == case['answer_ids'][0],
                       'corrupt_correct': int(data['corrupt'][0, -1].argmax()) == case['answer_ids'][1]})
    means = [statistics.mean(row[i] for row in maps) for i in range(len(candidates))]
    ordered = sorted(range(len(candidates)), key=lambda i: (-means[i], candidates[i]))
    count = protocol['selected_head_count']
    expected_selection = {
        'selected': [list(candidates[i]) for i in ordered[:count]],
        'deepest': [list(candidates[i]) for i in ordered if candidates[i][0] == protocol['layers']-1][:count],
        'random': [list(x) for x in sorted(random.Random(protocol['random_seed']).sample(candidates, count))]}
    if any(selection[key] != value for key, value in expected_selection.items()):
        raise ValueError('selection is not determined by development data')
    confirmations = []
    for index, (case, row) in enumerate(zip(groups['confirmation'], raw['confirmation'])):
        data = load(row['file'])
        base = score(data['corrupt'], case)
        if set(data['outputs']) != set(expected_selection):
            raise ValueError('missing/extra confirmation algorithm')
        if any(value.shape != data['corrupt'].shape for value in data['outputs'].values()):
            raise ValueError('confirmation output geometry mismatch')
        effects = {key: score(value, case)-base for key, value in data['outputs'].items()}
        if effects != row['effects']:
            raise ValueError('confirmation scalar mismatch')
        if score(data['reverse'], case)-score(data['clean'], case) != row['reverse_effect']:
            raise ValueError('reverse intervention scalar mismatch')
        if index == 0:
            if data['repeat'] is None or not torch.equal(data['repeat'], data['outputs']['selected']) or row['repeat_exact'] is not True:
                raise ValueError('missing/incorrect selected-output repeat')
        elif data['repeat'] is not None or row['repeat_exact'] is not None:
            raise ValueError('unperformed repeat represented as evidence')
        confirmations.append({'case_id': case['id'], 'effects': effects, 'reverse_effect': row['reverse_effect']})
        native.append({'case_id': case['id'], 'clean_correct': int(data['clean'][0, -1].argmax()) == case['answer_ids'][0],
                       'corrupt_correct': int(data['corrupt'][0, -1].argmax()) == case['answer_ids'][1]})
    gate = protocol['scientific_screen']
    fraction = sum(r['effects']['selected'] >= gate['minimum_case_effect'] for r in confirmations)/len(confirmations)
    advantage = {key: statistics.mean(r['effects']['selected']-r['effects'][key] for r in confirmations)
                 for key in ('deepest', 'random')}
    checks = {'resolved_case_fraction': fraction >= gate['minimum_confirmation_fraction'],
              **{'beats_'+key: value >= gate['minimum_mean_advantage_over_each_control'] for key, value in advantage.items()},
              'same_input_repeat': True}
    if raw['verdict']['checks'] != checks or raw['verdict']['passed'] != all(checks.values()):
        raise ValueError('scientific verdict mismatch')
    limits = protocol['limits']
    resources = raw['resources']
    if any(type(v) is not int or v < 0 for v in resources.values()):
        raise ValueError('invalid resources')
    if not (resources['cuda_peak_allocated'] <= limits['gpu_live_gib']*1024**3
            and resources['host_hwm_bytes'] <= limits['host_hwm_gib']*1024**3):
        raise ValueError('reference resources exceeded')
    return {'acquisition_valid': True, 'scientific_screen_pass': all(checks.values()),
        'checks': checks, 'selection': expected_selection, 'fraction': fraction,
        'mean_effects': {k: statistics.mean(r['effects'][k] for r in confirmations) for k in expected_selection},
        'mean_advantage': advantage, 'native_task': native,
        'development_cases': len(maps), 'confirmation_cases': len(confirmations),
        'confirmation_rows': confirmations, 'resources': resources,
        'scope': 'New controlled head-intervention application screen; no systems performance or full circuit claim'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture', type=Path, required=True)
    ap.add_argument('--guard', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    verify(a.capture)
    inputs = json.loads((a.capture/'inputs.json').read_text())
    scope = Path(inputs['scope']); verify(scope)
    if digest(scope/'manifest.json') != inputs['manifest_sha256']:
        raise ValueError('scope drift')
    guard = json.loads(a.guard.read_text())
    command = guard['command']
    if (guard['returncode'] != 0 or guard['failure'] is not None or guard['final_gpu_census']
            or not guard['exclusive_host'] or Path(command[command.index('--out')+1]).resolve() != a.capture.resolve()):
        raise ValueError('invalid/mismatched acquisition guard')
    p = json.loads((scope/'protocol.json').read_text())
    cohort = json.loads((scope/'cases.json').read_text())
    raw = json.loads((a.capture/'result.json').read_text())
    selection = json.loads((a.capture/'selection.json').read_text())
    if digest(a.capture/'selection.json') != raw['selection_sha256']:
        raise ValueError('selection identity mismatch')
    # Cache CPU-mapped tensors for in-memory negative controls; no GPU initialized.
    tensors = {row['file']: torch.load(a.capture/row['file'], map_location='cpu', weights_only=True, mmap=True)
               for split in ('development', 'confirmation') for row in raw[split]}
    result = reconstruct(p, cohort, raw, selection, tensors.__getitem__)
    mutations = []
    for name in ('effect', 'missing_case', 'duplicate_case', 'wrong_selection', 'false_verdict', 'missing_repeat', 'over_budget'):
        r = copy.deepcopy(raw); s = copy.deepcopy(selection)
        if name == 'effect': r['confirmation'][0]['effects']['selected'] += 10
        elif name == 'missing_case': r['confirmation'].pop()
        elif name == 'duplicate_case': r['confirmation'][-1] = copy.deepcopy(r['confirmation'][0])
        elif name == 'wrong_selection': s['selected'][0] = [-1, -1]
        elif name == 'false_verdict': r['verdict']['passed'] = not r['verdict']['passed']
        elif name == 'missing_repeat': r['confirmation'][0]['repeat_exact'] = None
        else: r['resources']['cuda_peak_allocated'] = 1000*1024**3
        try:
            reconstruct(p, cohort, r, s, tensors.__getitem__)
            rejected = False
        except (ValueError, KeyError, TypeError):
            rejected = True
        mutations.append({'name': name, 'rejected': rejected})
    if not all(m['rejected'] for m in mutations):
        raise ValueError('non-discriminating audit')
    out = snapshot(a.out, [a.guard])
    result.update(inputs={'capture': str(a.capture.resolve()), 'manifest_sha256': digest(a.capture/'manifest.json'),
        'guard': str(a.guard.resolve()), 'guard_sha256': digest(a.guard)}, mutations=mutations)
    write_json(out/'summary.json', result); seal(out)
    print(json.dumps({k: result[k] for k in ('acquisition_valid', 'scientific_screen_pass', 'checks', 'selection', 'mean_effects', 'mean_advantage', 'fraction')}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
