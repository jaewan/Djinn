"""Independent tensor/trace reduction for R9-D qualification, never timings.

Checks observable saved inputs, not producer pass flags. Host reclamation,
remote NDIF, concurrent custody and matched service performance are not inferred.
"""
import argparse
import copy
import json
from pathlib import Path
import re
import torch
from evidence import snapshot, seal, verify, write_json, digest


def same(a, b):
    return (torch.is_tensor(a) and torch.is_tensor(b) and a.shape == b.shape and a.dtype == b.dtype
            and bool(torch.isfinite(a).all() and torch.isfinite(b).all()) and torch.equal(a, b))


def nn_checks(row, payload, layers, offloaded):
    checks = {'three_outputs': len(payload.get('outputs', [])) == len(payload.get('references', [])) == 3,
              'three_traces': len(row.get('observations', [])) == 3}
    checks['independent_full_output'] = checks['three_outputs'] and all(same(x, y) for x, y in zip(payload['outputs'], payload['references']))
    checks['actual_suffix_only'] = checks['three_traces'] and all(o['inner_visits'] == list(range(row['cut'] + 1, layers)) for o in row['observations'])
    if offloaded:
        full = row.get('native_full_observation', {})
        checks['native_full_trace'] = full.get('inner_visits') == list(range(layers))
        checks['full_offload_executed'] = sum(x['bytes'] for x in full.get('weight_h2d_to_calls', [])) > 0
        checks['suffix_offload_executed'] = checks['three_traces'] and all(sum(x['bytes'] for x in o.get('weight_h2d_to_calls', [])) > 0 for o in row['observations'])
        checks['no_skipped_layer_weight_transfer'] = all(not (m and int(m[1]) <= row['cut'])
            for o in row['observations'] for x in o.get('weight_h2d_to_calls', [])
            for m in [re.search(r'model\.decoder\.layers\.(\d+)\.', x['module'])])
    return checks


def batch_checks(row, payload, layers):
    return {'independent_full_replay': same(payload['batch'], payload['replay']),
        'three_rows': payload['batch'].shape[0] == 3,
        'one_batched_suffix': row['visits'] == [[i, 3] for i in range(row['cut'] + 1, layers)],
        'cross_batch_exact': same(payload['batch'], payload['single'])}


def mutations(checker, row, payload):
    results = {}
    for mutation in ('wrong_output', 'missing_output', 'wrong_cut', 'full_instead_of_suffix'):
        r, p = copy.deepcopy(row), {k: v for k, v in payload.items()}
        if 'outputs' in p:
            p['outputs'] = [t.clone() for t in p['outputs']]
            if mutation == 'wrong_output': p['outputs'][1].fill_(float('nan'))
            elif mutation == 'missing_output': p['outputs'] = p['outputs'][:2]
            elif mutation == 'wrong_cut': r['cut'] += 1
            else: r['observations'][0]['inner_visits'] = [0] + r['observations'][0]['inner_visits']
        else:
            if mutation == 'wrong_output': p['batch'] = p['batch'].clone(); p['batch'][1].fill_(float('nan'))
            elif mutation == 'missing_output': p['batch'] = p['batch'][:2]
            elif mutation == 'wrong_cut': r['cut'] += 1
            else: r['visits'] = [[0, 3]] + r['visits']
        # The cross-batch diagnostic may already fail. Mutation must break an
        # otherwise green *mechanism* obligation, not inherit that red value.
        checks = {k: v for k, v in checker(r, p).items() if not k.startswith('cross_')}
        results[mutation] = not all(checks.values())
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture', type=Path, required=True); ap.add_argument('--kind', choices=['nnsight', 'batch'], required=True)
    ap.add_argument('--model', choices=['gpt2', 'opt'], required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); verify(a.capture); out = snapshot(a.out)
    inputs = json.loads((a.capture / 'inputs.json').read_text()); scope = Path(inputs['scope']['path'])
    for name, entry in inputs.items():
        root = Path(entry['path']); verify(root)
        if digest(root / 'manifest.json') != entry['sha256']: raise ValueError('input identity drift: ' + name)
    protocol = json.loads((scope / 'protocol.json').read_text()); layers = 12 if a.model == 'gpt2' else 48
    producer = json.loads((a.capture / 'result.json').read_text())
    expected = {(i, c) for i in range(16) for c in protocol['cuts_zero_based']}
    pairs = [(r['case_id'], r['cut']) for r in producer['rows']]
    report = {'capture': str(a.capture), 'capture_sha256': digest(a.capture / 'manifest.json'),
        'producer_completed_without_error': producer.get('completed') is True and 'error' not in producer,
        'complete_case_matrix': len(pairs) == len(expected) and set(pairs) == expected, 'rows': [],
        'scope': 'saved full outputs and actual execution/transfer trace; not timing, host reclamation or remote lifecycle'}
    checker = (lambda r, p: nn_checks(r, p, layers, a.model == 'opt')) if a.kind == 'nnsight' else (lambda r, p: batch_checks(r, p, layers))
    for row in producer['rows']:
        payload = torch.load(a.capture / row['file'], map_location='cpu', weights_only=True)
        checks = checker(row, payload)
        if a.kind == 'nnsight':
            frozen = torch.load(Path(inputs['reference']['path']) / f'{a.model}_{row["case_id"]:02d}_{row["cut"]:02d}.pt', map_location='cpu', weights_only=True)
            checks['cross_engine_exact'] = (same(payload['initial'], frozen['native_initial']) and same(payload['donor'], frozen['native_B'])
                and len(payload['outputs']) == 3 and all(same(payload['outputs'][i], frozen['reference'][u])
                    for i, u in enumerate(('identity', 'donor_all_channels', 'donor_first_half_channels'))))
        report['rows'].append({'case_id': row['case_id'], 'cut': row['cut'], 'checks': checks,
            'mutations': mutations(checker, row, payload)})
    report['mechanism_qualified'] = report['producer_completed_without_error'] and report['complete_case_matrix'] and all(
        all(v for k, v in r['checks'].items() if not k.startswith('cross_')) and all(r['mutations'].values()) for r in report['rows'])
    report['original_exact_contract_qualified'] = report['mechanism_qualified'] and all(
        all(v for k, v in r['checks'].items() if k.startswith('cross_')) for r in report['rows'])
    write_json(out / 'summary.json', report); seal(out)
    print(json.dumps({k: v for k, v in report.items() if k != 'rows'}), flush=True)
    return 0 if report['mechanism_qualified'] else 2


if __name__ == '__main__': raise SystemExit(main())
