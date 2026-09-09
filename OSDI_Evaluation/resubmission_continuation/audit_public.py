"""Independently re-reduce sealed R9-2 captures and mutate in-memory evidence."""
import argparse
import copy
import json
from pathlib import Path

import torch
from evidence import digest, seal, snapshot, verify, write_json
from public import reduce_public


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--captures', nargs=2, type=Path, required=True)
    ap.add_argument('--scope', type=Path, required=True)
    ap.add_argument('--reference', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    for capture in [a.scope, a.reference] + a.captures: verify(capture)
    out = snapshot(a.out)
    cache = {}
    def load(path):
        path = path.resolve()
        if path not in cache: cache[path] = torch.load(path, map_location='cpu', weights_only=True)
        return cache[path]
    reductions = [reduce_public(c, a.reference, a.scope, load_tensor=load) for c in a.captures]
    reports = [json.loads((c / 'result.json').read_text()) for c in a.captures]
    protocol = json.loads((a.scope / 'protocol.json').read_text())
    repeats = []
    for left, right in zip(reports[0]['rows'], reports[1]['rows']):
        x, y = load(a.captures[0] / left['tensors']), load(a.captures[1] / right['tensors'])
        repeats.append({'case_id': left['case_id'], 'cut': left['cut'],
            'exact': (left['case_id'], left['cut']) == (right['case_id'], right['cut'])
              and set(x) == set(y) and all(torch.equal(x[k], y[k]) for k in x)})
    mutations = []
    names = ['wrong_logits', 'empty_logits', 'missing_B', 'changed_original', 'empty_backing',
                 'full_prefix', 'park_noop', 'B_close_failed', 'live_lease', 'control_accepted',
                 'missing_resume', 'hidden_payload', 'wrong_revision', 'wrong_recipient', 'phase_refused']
    if protocol.get('force_streaming'):
        names += ['full_prefix_copies', 'missing_copy', 'unfinished_copy', 'wrong_region']
    for name in names:
        report = copy.deepcopy(reports[0])
        row = report['rows'][0]
        if name == 'full_prefix_copies':
            # A resident prefix has no copies to add. Select the first declared
            # row with an actually streamed prefix, not a timing/output winner.
            row = next(r for r in report['rows'] if
                r['observations']['capture']['last_execution']['copies'] !=
                r['observations']['identity']['last_execution']['copies'])
        overrides = {}
        def mutated(path):
            path = path.resolve()
            if path not in overrides: overrides[path] = copy.deepcopy(load(path))
            return overrides[path]
        if name == 'wrong_logits': mutated(a.captures[0] / row['tensors'])['donor_all_channels'].add_(1)
        if name == 'empty_logits': mutated(a.captures[0] / row['tensors'])['donor_all_channels'] = torch.empty(0)
        if name == 'missing_B': del mutated(a.captures[0] / row['tensors'])['B']
        if name in ('changed_original', 'wrong_recipient'):
            obs = row['observations']['donor_all_channels' if name == 'changed_original' else 'capture']
            values = mutated(a.captures[0] / obs['tensors'])
            next(iter(values.values())).add_(1)
        if name == 'empty_backing':
            for obs in row['observations'].values():
                mutated(a.captures[0] / obs['tensors']).clear()
        if name == 'full_prefix': row['observations']['identity']['last_execution']['visits'] = list(range(protocol.get('layers', 12)))
        event = row['observations']['identity']['last_execution']
        if name == 'full_prefix_copies':
            # Output tensors stay correct. A transfer-only fallback must still
            # fail even if it does not execute prefix modules a second time.
            event['copies'] = copy.deepcopy(row['observations']['capture']['last_execution']['copies'])
            event['copy_completions'] = [True] * len(event['copies'])
        if name == 'missing_copy': event['copies'].pop()
        if name == 'unfinished_copy': event['copy_completions'][-1] = False
        if name == 'wrong_region': row['metrics']['identity']['continuation']['execution_region']['modules'] = []
        if name == 'park_noop': row['observations']['parked'] = copy.deepcopy(row['observations']['capture'])
        if name == 'B_close_failed': row['close'][next(k for k in row['close'] if k.startswith('B-'))]['status'] = 'error'
        if name == 'live_lease': row['observations']['closed']['lease']['state'] = 'active'
        if name == 'control_accepted': report['controls'][0]['error'] = None
        if name == 'missing_resume': del mutated(a.captures[0] / row['tensors'])['donor_first_half_channels']
        if name == 'hidden_payload': row['metrics']['capture']['continuation']['hidden'] = [1, 2, 3]
        if name == 'wrong_revision': row['observations']['capture']['last_execution']['revision'] = 'main'
        if name == 'phase_refused': row['phase_ack'] = False
        def altered(path): return overrides.get(path.resolve(), load(path))
        try:
            reduction = reduce_public(a.captures[0], a.reference, a.scope, report=report, load_tensor=altered)
            rejected = not reduction['qualified']
            error = None
        except (KeyError, ValueError, TypeError) as exc:
            rejected, error = True, repr(exc)
        mutations.append({'name': name, 'case_id': row['case_id'], 'cut': row['cut'], 'rejected': rejected, 'error': error})
    result = {'schema': 'r9-2-audit/1', 'inputs': [dict(path=str(c), manifest_sha256=digest(c / 'manifest.json')) for c in a.captures],
              'reductions': reductions, 'repeats': repeats, 'mutations': mutations,
              'qualified': all(r['qualified'] for r in reductions) and len(repeats) == 48 and all(r['exact'] for r in repeats)
                 and all(m['rejected'] for m in mutations),
              'boundary': 'Discrimination for these controls, not verification completeness or application benefit.'}
    write_json(out / 'audit.json', result)
    seal(out)
    print(json.dumps({'qualified': result['qualified'], 'repeat_rows': len(repeats), 'mutations': mutations}))
    return 0 if result['qualified'] else 2


if __name__ == '__main__': raise SystemExit(main())
