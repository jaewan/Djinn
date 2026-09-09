"""Independent complete-tensor precision reduction; no fitted equivalence threshold."""
import argparse
import copy
import json
from pathlib import Path
import torch
from evidence import snapshot, seal, verify, digest, write_json
from attribution_audit import campaign_audit

UPDATES = ('identity', 'donor_all_channels', 'donor_first_half_channels')
ALGORITHMS = ('serial', 'batch_two', 'batch_three')


def numeric_checks(values, original, prior_batch):
    return {'matrix': set(values) == {'float16', 'float32'} and all(set(x) == set(ALGORITHMS) for x in values.values()),
        'actual_dtypes_finite_shape': all(t.dtype == getattr(torch, precision) and t.shape == original.shape
            and bool(torch.isfinite(t).all()) for precision, tensors in values.items() for t in tensors.values()),
        'original_serial16': torch.equal(values['float16']['serial'], original),
        'prior_batch_three16': torch.equal(values['float16']['batch_three'], prior_batch)}


def sign(x): return (x > 0) - (x < 0)


def effect(t, case):
    delta = t[:, -1, case['a_id']].double() - t[:, -1, case['b_id']].double()
    return [float(delta[i] - delta[0]) for i in (1, 2)]


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--captures', type=Path, nargs=2, required=True)
    ap.add_argument('--out', type=Path, required=True); a = ap.parse_args(); torch.set_num_threads(1)
    out = snapshot(a.out); audits = []
    for path in a.captures:
        verify(path); raw = json.loads((path / 'result.json').read_text())
        env = json.loads((path / 'environment.json').read_text()); kind = env['model']
        inputs = json.loads((path / 'inputs.json').read_text())
        for identity in inputs.values():
            p = Path(identity['path']); verify(p)
            if digest(p / 'manifest.json') != identity['sha256']: raise ValueError('input drift')
        scope, reference, prior = [Path(inputs[k]['path']) for k in ('scope', 'reference', 'batch')]
        cases = {c['id']: c for c in json.loads((scope / 'cases.json').read_text())}
        cuts = json.loads((scope / 'protocol.json').read_text())['cuts_zero_based']
        rows, mutations = [], []
        for row in raw['rows']:
            i, cut = row['case_id'], row['cut']; case = cases[i]
            values = torch.load(path / row['file'], map_location='cpu', weights_only=True)
            ref = torch.load(reference / f'{kind}_{i:02d}_{cut:02d}.pt', map_location='cpu', weights_only=True)
            old = torch.load(prior / f'case_{i:02d}_{cut:02d}.pt', map_location='cpu', weights_only=True)
            single = torch.cat([ref['reference'][u] for u in UPDATES])
            checks = numeric_checks(values, single, old['batch'])
            checks['resources'] = 0 < row['resources']['cuda_peak_allocated'] <= 40 * 1024**3 and 0 < row['resources']['VmHWM'] <= 112 * 1024**3
            effects = {p + '/' + n: effect(t, case) for p, tensors in values.items() for n, t in tensors.items()}
            fp32 = effects['float32/serial']
            rows.append({'case_id': i, 'cut': cut, 'checks': checks, 'effects': effects,
                'comparisons_to_serial32': {name: {'strict_sign_flips': sum(x*y < 0 for x,y in zip(e,fp32)),
                    'sign_changes_including_zero': sum(sign(x) != sign(y) for x,y in zip(e,fp32)),
                    'max_effect_abs': max(abs(x-y) for x,y in zip(e,fp32))} for name,e in effects.items()},
                'all_six_same_nonzero_sign': [len({sign(e[j]) for e in effects.values()}) == 1 and sign(fp32[j]) != 0 for j in range(2)],
                'precision_batch_max_logit_abs': {name: float((t.double()-values['float32']['serial'].double()).abs().max())
                    for name,t in values['float32'].items()}})
            for mutation in ('single', 'batch', 'dtype', 'nan'):
                v = {p: dict(ts) for p, ts in values.items()}
                if mutation == 'single': v['float16']['serial'] = v['float16']['serial'] + 1
                elif mutation == 'batch': v['float16']['batch_three'] = v['float16']['batch_three'] + 1
                elif mutation == 'dtype': v['float32']['serial'] = v['float32']['serial'].half()
                else: v['float32']['batch_two'] = torch.full_like(v['float32']['batch_two'], float('nan'))
                mutations.append({'case_id': i, 'cut': cut, 'mutation': mutation, 'rejected': not all(numeric_checks(v, single, old['batch']).values())})
        keys = [(r['case_id'], r['cut']) for r in rows]
        expected = {(i,c) for i in range(16) for c in cuts}
        checks = {'complete_matrix': len(keys) == len(set(keys)) == 48 and set(keys) == expected,
            'complete_acquisition': raw['completed'] and 'error' not in raw,
            'tf32_disabled': env['matmul_tf32'] is False and env['cudnn_tf32'] is False,
            'precision_policy': env['float32_matmul_precision'] == 'highest' and env['fp16_reduced_precision_reduction'] is True,
            'pinned_versions': (env['python'], env['torch'], env['transformers']) == ('3.11.0', '2.8.0+cu128', '4.44.2'),
            'rows': all(all(r['checks'].values()) for r in rows), 'mutations': all(m['rejected'] for m in mutations)}
        cells = []
        for cut in cuts:
            rs = [r for r in rows if r['cut'] == cut]
            if not rs: continue
            cells.append({'cut': cut, 'effects': len(rs)*2, 'all_six_nonzero_sign_agreement': sum(sum(r['all_six_same_nonzero_sign']) for r in rs),
                'vs_serial32': {key: {'strict_sign_flips': sum(r['comparisons_to_serial32'][key]['strict_sign_flips'] for r in rs),
                    'sign_changes_including_zero': sum(r['comparisons_to_serial32'][key]['sign_changes_including_zero'] for r in rs),
                    'max_effect_abs': max(r['comparisons_to_serial32'][key]['max_effect_abs'] for r in rs)} for key in rs[0]['effects']},
                'fp32_batch_max_logit_abs': {k: max(r['precision_batch_max_logit_abs'][k] for r in rs) for k in ALGORITHMS}})
        critical={'precision_run.py','precision_suffix.py','precision_protocol.json','evidence.py','comparison_run.py','modeling_gpt2.py','modeling_opt.py'}
        sources={s['original']:s['sha256'] for s in json.loads((path/'source_manifest.json').read_text())['files'] if Path(s['original']).name in critical}
        audits.append({'path': str(path), 'manifest_sha256': digest(path / 'manifest.json'), 'model': kind, 'sources': sources,
                       'checks': checks, 'rows': rows, 'mutations': mutations, 'cells': cells})
    campaign=campaign_audit(a.captures[0].parent/'20260907_r9f2_precision_campaign_v1', a.captures)
    common_sources=len({json.dumps(r['sources'],sort_keys=True) for r in audits})==1
    qualified = {a['model'] for a in audits} == {'gpt2', 'opt'} and all(all(a['checks'].values()) for a in audits) and common_sources and all(campaign['checks'].values())
    write_json(out / 'summary.json', {'qualified': qualified, 'models': audits, 'common_execution_sources': common_sources, 'campaign': campaign,
        'scientific_tolerance': None, 'scope': 'FP32 is a more precise suffix of FP16 state/weights, not ground truth or a certified error bound. No batch algorithm is declared application-equivalent by sign agreement alone.'})
    seal(out); print(json.dumps({'qualified': qualified, 'models': [{'model': a['model'], 'checks': a['checks'], 'cells': a['cells']} for a in audits]}))
    return 0 if qualified else 2


if __name__ == '__main__': raise SystemExit(main())
