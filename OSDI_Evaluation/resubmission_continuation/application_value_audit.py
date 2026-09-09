"""Describe task preferences and precision-sensitive decisions in OLD fixtures.

No weights, new GPU runs, tolerance fitting, filtered cases, or scientific
acceptance. FP32 suffix is a sensitivity reference, not ground truth. Run under
the CPU host lock after timing, since full saved tensors must be read and hashed.
"""
import argparse
import json
import math
from pathlib import Path
from evidence import REPO, snapshot, seal, verify, digest, write_json
from freeze_optimized_lifecycle import INPUTS

ROOT = REPO / 'artifacts/resubmission'
ALGORITHMS = tuple(p + '/' + a for p in ('float16', 'float32')
                   for a in ('serial', 'batch_two', 'batch_three'))


def decision_sensitivity(rows, cases, cuts):
    expected = {(c['id'], cut) for c in cases for cut in cuts}
    keys = [(r['case_id'], r['cut']) for r in rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError('incomplete/duplicate effect matrix')
    for r in rows:
        if not r['checks'] or not all(r['checks'].values()) or set(r['effects']) != set(ALGORITHMS):
            raise ValueError('unqualified effect row')
        if not all(len(v) == 2 and all(math.isfinite(x) for x in v) for v in r['effects'].values()):
            raise ValueError('invalid effect vector')
    indexed = {(r['case_id'], r['cut']): r['effects'] for r in rows}
    result = []
    for case in cases:
        for update in range(2):
            orders, tops, effects, gaps = {}, {}, {}, {}
            for name in ALGORITHMS:
                values = {cut: indexed[case['id'], cut][name][update] for cut in cuts}
                effects[name] = values
                # Ties remain tied; cut index is not a fabricated scientific order.
                groups = [sorted(c for c, v in values.items() if v == x)
                          for x in sorted(set(values.values()), reverse=True)]
                orders[name] = groups
                tops[name] = groups[0]
                ranked = sorted(values.values(), reverse=True)
                gaps[name] = ranked[0] - ranked[1] if len(ranked) > 1 else None
            result.append({'case_id': case['id'], 'update': update,
                'effects': effects, 'descending_cut_groups': orders, 'top_cut_sets': tops,
                'top_minus_second_effect': gaps,
                'ranking_definition': 'Largest signed E toward donor name A, not largest absolute effect.',
                'all_six_same_top_set': len({tuple(x) for x in tops.values()}) == 1,
                'all_six_same_order': len({json.dumps(x) for x in orders.values()}) == 1,
                'serial16_vs_batch_two16_same_top': tops['float16/serial'] == tops['float16/batch_two'],
                'serial32_vs_batch_two32_same_top': tops['float32/serial'] == tops['float32/batch_two']})
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    if torch.cuda.is_initialized():
        raise ValueError('CPU-only assessment')
    precision = ROOT / '20260907_r9f2_precision_audit_v1'
    verify(precision)
    old = json.loads((precision / 'summary.json').read_text())
    if not old['qualified']:
        raise ValueError('prior precision audit failed')
    out = snapshot(a.out); models = []; inputs = {str(precision): digest(precision / 'manifest.json')}
    for kind, (scope_name, reference_name) in INPUTS.items():
        scope, reference = ROOT / scope_name, ROOT / reference_name
        for path in (scope, reference):
            verify(path); inputs[str(path)] = digest(path / 'manifest.json')
        cases = json.loads((scope / 'cases.json').read_text())
        p = json.loads((scope / 'protocol.json').read_text())
        cuts = p['cuts_zero_based']
        if [c['id'] for c in cases] != list(range(16)):
            raise ValueError('original all-case set required')
        arm = next(m for m in old['models'] if m['model'] == kind)
        precision_capture = Path(arm['path'])
        verify(precision_capture)
        if digest(precision_capture / 'manifest.json') != arm['manifest_sha256']:
            raise ValueError('prior precision capture identity changed')
        precision_inputs = json.loads((precision_capture / 'inputs.json').read_text())
        for key, path in (('scope', scope), ('reference', reference)):
            identity = precision_inputs[key]
            if Path(identity['path']).resolve() != path.resolve() or identity['sha256'] != inputs[str(path)]:
                raise ValueError('precision/task input mismatch')
        decisions = decision_sensitivity(arm['rows'], cases, cuts)
        preferences = []
        for case in cases:
            originals = []
            for cut in cuts:
                saved = torch.load(reference / f'{kind}_{case["id"]:02d}_{cut:02d}.pt',
                                   map_location='cpu', weights_only=True)
                originals.append((saved['native_B'], saved['native_initial']))
            if not all(torch.equal(x, y) for pair in originals[1:] for x, y in zip(pair, originals[0])):
                raise ValueError('initial reference differs across cuts')
            row = {'case_id': case['id'], 'name_a': case['a'], 'name_b': case['b']}
            for label, tensor, expected, other in (
                    ('clean', originals[0][0], case['a_id'], case['b_id']),
                    ('corrupt', originals[0][1], case['b_id'], case['a_id'])):
                if tensor.ndim != 3 or tensor.shape[0] != 1 or not bool(torch.isfinite(tensor).all()):
                    raise ValueError('invalid saved native logits')
                last = tensor[0, -1].double()
                margin = float(last[expected] - last[other])
                row[label] = {'expected_id': expected, 'alternative_id': other,
                    'expected_minus_alternative_logit': margin, 'expected_strictly_preferred': margin > 0,
                    'top1_id': int(last.argmax()), 'expected_is_top1': int(last.argmax()) == expected}
            preferences.append(row)
        models.append({'model': kind, 'cases': len(cases), 'preferences': preferences,
            'preference_counts': {label: {key: sum(r[label][key] for r in preferences)
                for key in ('expected_strictly_preferred', 'expected_is_top1')} for label in ('clean', 'corrupt')},
            'decision_rows': decisions,
            'decision_counts': {key: sum(r[key] for r in decisions) for key in
                ('all_six_same_top_set', 'all_six_same_order', 'serial16_vs_batch_two16_same_top',
                 'serial32_vs_batch_two32_same_top')}, 'case_update_decisions': len(decisions)})
    write_json(out / 'summary.json', {'inputs': inputs, 'models': models,
        'scientific_acceptance': None, 'new_gpu_runs': 0,
        'scope': 'Retrospective original development fixtures only. Pairwise preference is not top-1 correctness; top-cut/rank agreement is numerical sensitivity, not task acceptance, ground truth or independent sample statistics.'})
    seal(out)
    print(json.dumps([{'model': m['model'], 'preferences': m['preference_counts'],
                      'decisions': m['decision_counts'], 'n': m['case_update_decisions']} for m in models]))


if __name__ == '__main__':
    main()
