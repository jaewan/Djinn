"""R9-D independent wrapper audit and prospective whole-matrix reduction.

Existing Djinn/shared-ring arm checks are reused unchanged. NNsight timed weight
bytes are explicitly UNEVALUATED, never zero; separate qualification prices them.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import statistics
import torch
from evidence import snapshot, seal, verify, digest, write_json
from comparison_reduce import reduce_arm, row_checks, process_checks, protocol_digest, campaign_checks


def nn_row_checks(row, values, target, *, layers, resource, placement, arm='retained_bundled'):
    checks = row_checks(row, values, target, arm=arm, layers=layers, resource=resource, placement=placement)
    checks = {k: v for k, v in checks.items() if not k.startswith('bytes_')}
    checks['unmeasured_bytes_not_fabricated'] = all(e.get('weight_bytes') is None and
        e.get('weight_bytes_scope') == 'measured in separate qualification, not this timed wrapper' for e in row['execution'].values())
    return checks


def reduce_nn(capture):
    verify(capture); report = json.loads((capture / 'result.json').read_text())
    resource = json.loads((capture / 'comparison_protocol.json').read_text())
    identities = json.loads((capture / 'inputs.json').read_text())
    paths = {k: Path(v['path']) for k, v in identities.items()}
    for k, p in paths.items():
        verify(p)
        if digest(p / 'manifest.json') != identities[k]['manifest_sha256']: raise ValueError('input identity drift')
    protocol = json.loads((paths['scope'] / 'protocol.json').read_text()); model = protocol['model'].get('architecture', 'gpt2')
    config = resource['configurations'][model][report['configuration']]
    if config.get('baseline_backend') != 'nnsight' or config['arm'] != report['arm']: raise ValueError('wrong backend binding')
    cuts = list(protocol['cuts_zero_based']); rotate = report['block'] % len(cuts); cuts = cuts[rotate:] + cuts[:rotate]
    selected = config['qualification_case_ids'] if report['mode'] == 'qualify' else resource['measured_case_ids']
    expected = ([(True, 0, cut) for cut in cuts] if report['mode'] == 'pilot' else []) + [(False, i, cut) for cut in cuts for i in selected]
    actual = [(r['warmup'], r['case_id'], r['cut']) for r in report['rows']]
    placement = json.loads((capture / 'ready.json').read_text())['placement']
    versions = placement.get('versions', {})
    env_ok = versions.get('nnsight') == '0.7.0' and versions.get('transformers') == '5.15.0' and versions.get('torch') == '2.8.0+cu128'
    rows, controls = [], []
    for row in report['rows']:
        payload = torch.load(capture / row['tensors'], map_location='cpu', weights_only=True)
        target = torch.load(paths['reference'] / f'{model}_{row["case_id"]:02d}_{row["cut"]:02d}.pt', map_location='cpu', weights_only=True)
        args = dict(layers=12 if model == 'gpt2' else 48, resource=resource, placement=placement, arm=report['arm'])
        checks = nn_row_checks(row, payload, target, **args)
        rows.append({'serial': row['serial'], 'checks': checks, 'passed': all(checks.values())})
        for name in ('wrong_output', 'missing_B', 'wrong_visits', 'invent_bytes', 'bad_close', 'missing_time', 'bad_time', 'over_budget'):
            r, p = copy.deepcopy(row), {k: v for k, v in payload.items()}
            if name == 'wrong_output': p['donor_all_channels'] = p['donor_all_channels'].clone() + 1
            elif name == 'missing_B': del p['B']
            elif name == 'wrong_visits': r['execution']['identity']['visits'] = []
            elif name == 'invent_bytes': r['execution']['identity']['weight_bytes'] = 0
            elif name == 'bad_close': r['close_responses']['B_closed']['error'] = 'failed'
            elif name == 'missing_time': r['client_ms'] = {}
            elif name == 'bad_time': r['episode_ms'] = -1
            elif name == 'over_budget': r['resources']['cuda_peak_allocated'] = 999 * 1024**3
            try: rejected = not all(nn_row_checks(r, p, target, **args).values())
            except (KeyError, TypeError, ValueError): rejected = True
            controls.append({'serial': row['serial'], 'mutation': name, 'rejected': rejected})
    process = process_checks(capture)
    audit = {'path': str(capture), 'sha256': digest(capture / 'manifest.json'), 'model': model, 'mode': report['mode'],
        'arm': report['arm'], 'configuration': report['configuration'], 'block': report['block'],
        'protocol_sha256': protocol_digest(resource), 'inputs': identities, 'rows': rows, 'mutations': controls,
        'process_checks': process, 'coverage': expected == actual, 'environment_bound': env_ok,
        'weight_bytes': 'UNEVALUATED in timed wrapper; separate NNsight qualification',
        'qualified': all(process.values()) and env_ok and report['completed'] and report['client_gpu_free'] and bool(rows)
            and expected == actual and all(r['passed'] for r in rows) and all(c['rejected'] for c in controls)}
    return audit, report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--captures', type=Path, nargs='+', required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--individual', action='store_true', help='qualification-only audits, no campaign/ratios')
    a = ap.parse_args(); out = snapshot(a.out)
    pairs = []
    for capture in a.captures:
        report = json.loads((capture / 'result.json').read_text())
        pairs.append(reduce_nn(capture) if report['configuration'] == 'nnsight_bundled' else reduce_arm(capture, mutations=True))
    protocol = json.loads((a.captures[0] / 'comparison_protocol.json').read_text())
    checks = {'individual_qualification_only': all(x['mode'] == 'qualify' for x, _ in pairs)} if a.individual else campaign_checks(pairs, protocol)
    report = {'arms': [x for x, _ in pairs], 'campaign_checks': checks, 'cells': [], 'contrasts': [],
        'qualified': all(checks.values()) and all(x['qualified'] for x, _ in pairs),
        'interpretation': 'Descriptive composition cost, not SOTA superiority; custom NNsight socket/CPU-state wrapper, batching remains separate.'}
    if report['qualified'] and not a.individual:
        by_key = {}
        for audit, raw in pairs:
            for cut in sorted({r['cut'] for r in raw['rows']}):
                rows = [r for r in raw['rows'] if not r['warmup'] and r['cut'] == cut]
                cell = {'model': audit['model'], 'block': audit['block'], 'configuration': audit['configuration'], 'cut': cut,
                    'episode_ms': [r['episode_ms'] for r in rows], 'mean_ms': statistics.mean(r['episode_ms'] for r in rows),
                    'max_live_gpu_gib': max(r['resources']['cuda_peak_allocated'] for r in rows) / 1024**3,
                    'max_host_hwm_sum_gib': max(r['resources']['VmHWM'] + r['client_resources']['VmHWM'] for r in rows) / 1024**3}
                report['cells'].append(cell); by_key[(audit['model'], audit['block'], audit['configuration'], cut)] = cell
        for model, djinn in [('gpt2', 'djinn_sized'), ('opt', 'djinn_matched')]:
            for cut in sorted({c['cut'] for c in report['cells'] if c['model'] == model}):
                for left, right in [(djinn, 'nnsight_bundled'), (djinn, 'retained_bundled'), ('nnsight_bundled', 'retained_bundled')]:
                    ratios = [by_key[(model, b, left, cut)]['mean_ms'] / by_key[(model, b, right, cut)]['mean_ms'] for b in range(protocol['initial_blocks'])]
                    report['contrasts'].append({'model': model, 'cut': cut, 'left': left, 'right': right,
                        'block_ratios': ratios, 'geomean': math.exp(statistics.mean(math.log(x) for x in ratios))})
    write_json(out / 'summary.json', report); seal(out)
    print(json.dumps({k: v for k, v in report.items() if k not in ('arms', 'cells')}), flush=True)
    return 0 if report['qualified'] else 2


if __name__ == '__main__': raise SystemExit(main())
