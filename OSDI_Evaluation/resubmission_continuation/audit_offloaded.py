"""Re-reduce the complete OPT reference from tensors, and perturb real evidence."""
import argparse
import copy
import json
from pathlib import Path
import statistics
import torch
from evidence import verify, digest, snapshot, seal, write_json
from reduce import reduce_case


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--capture', type=Path, required=True)
    ap.add_argument('--scope', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); verify(a.capture); verify(a.scope)
    out = snapshot(a.out)
    protocol = json.loads((a.scope / 'protocol.json').read_text()); cases = json.loads((a.scope / 'cases.json').read_text())
    result = json.loads((a.capture / 'result.json').read_text())
    env = json.loads((a.scope / 'environment.json').read_text())
    config_entry = next(e for e in env['files'] if Path(e['path']).name == 'config.json')
    # snapshot resolves HF cache symlinks into their blob paths. Locate the
    # preserved file by the frozen identity, not by a guessed snapshot layout.
    sources = json.loads((a.scope / 'source_manifest.json').read_text())['files']
    config_file = a.scope / next(e['file'] for e in sources if e['sha256'] == config_entry['sha256'])
    if digest(config_file) != config_entry['sha256']: raise RuntimeError('frozen config identity')
    config = json.loads(config_file.read_text())
    expected = [(c['id'], cut) for c in cases for cut in protocol['cuts_zero_based']]
    observed = [(r['case_id'], r['cut']) for r in result['rows']]
    rows, first = [], None
    for row in result['rows']:
        payload = torch.load(a.capture / row['tensors'], map_location='cpu', weights_only=True)
        kwargs = dict(cut=row['cut'], length=len(cases[row['case_id']]['corrupt_ids']),
            layers=config['num_hidden_layers'], vocab=config['vocab_size'], tolerance={'atol': 0, 'rtol': 0})
        checks = reduce_case(row, payload, **kwargs)
        rows.append({'case_id': row['case_id'], 'cut': row['cut'], 'checks': checks, 'passed': all(checks.values())})
        if first is None: first = (row, payload, kwargs)
    mutations = []
    if first:
        for name in ['changed_native', 'changed_suffix', 'changed_checkpoint', 'full_prefix', 'unparked', 'leaked_close']:
            row, payload, kwargs = copy.deepcopy(first)
            if name == 'changed_native': payload['native_initial'].add_(1)
            if name == 'changed_suffix': payload['actual']['donor_all_channels'].add_(1)
            if name == 'changed_checkpoint': payload['state_after']['identity']['hidden'].add_(1)
            if name == 'full_prefix': row['visits']['identity'] = list(range(config['num_hidden_layers']))
            if name == 'unparked': row['parked']['device_bytes'] = 1
            if name == 'leaked_close': row['closed']['host_bytes'] = 1
            checks = reduce_case(row, payload, **kwargs)
            mutations.append({'name': name, 'rejected': not all(checks.values())})
    effects = []
    for cut in protocol['cuts_zero_based']:
        for update in ['donor_all_channels', 'donor_first_half_channels']:
            deltas = []
            for case in cases:
                path = a.capture / f'opt_{case["id"]:02d}_{cut:02d}.pt'
                if not path.exists(): continue
                p = torch.load(path, map_location='cpu', weights_only=True)
                score = lambda z: float(z[0, -1, case['a_id']].float() - z[0, -1, case['b_id']].float())
                deltas.append(score(p['reference'][update]) - score(p['native_initial']))
            effects.append({'cut': cut, 'update': update, 'effects': deltas, 'positive': sum(x > 0 for x in deltas),
                'mean': statistics.mean(deltas) if deltas else None})
    audit = {'capture': str(a.capture), 'capture_sha256': digest(a.capture / 'manifest.json'),
        'coverage': expected == observed, 'rows': rows, 'mutations': mutations, 'task_effects': effects,
        'qualified': result['completed'] and expected == observed and bool(rows) and all(r['passed'] for r in rows)
                    and len(mutations) == 6 and all(m['rejected'] for m in mutations),
        'scope': 'all-case same-backend numerical qualification; task effects descriptive, not selected for performance'}
    write_json(out / 'audit.json', audit); seal(out)
    print(json.dumps({'qualified': audit['qualified'], 'rows': len(rows), 'mutations': mutations, 'task_effects': effects}), flush=True)
    return 0 if audit['qualified'] else 2


if __name__ == '__main__': raise SystemExit(main())
