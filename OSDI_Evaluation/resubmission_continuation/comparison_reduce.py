"""Independent saved-output/trace gate and block-level descriptive comparison."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import statistics
import torch
from evidence import snapshot, seal, verify, digest, write_json
from headroom_observations import observed_gpu_memory

UPDATES = ('identity', 'donor_all_channels', 'donor_first_half_channels')
OUTPUTS = ('donor', 'capture', 'B') + UPDATES


def protocol_digest(protocol):
    return hashlib.sha256(json.dumps(protocol, sort_keys=True, allow_nan=False).encode()).hexdigest()


def configurations(protocol):
    if protocol['schema'] == 'r9-5-descriptive-comparison/1':
        return {model: {arm: {'arm': arm} for arm in protocol['arms']} for model in ('gpt2', 'opt')}
    if protocol['schema'] == 'r9e-comparison/1':
        return protocol['configurations']
    raise ValueError('unknown campaign protocol')


def process_checks(capture):
    """Client correctness cannot substitute for a successful acquisition exit."""
    try:
        exits = json.loads((capture / 'exit.json').read_text())
    except (OSError, ValueError):
        exits = None
    return {
        'no_acquisition_failure': not (capture / 'failure.json').exists(),
        'clean_client_and_worker_exit': isinstance(exits, dict)
            and set(exits) == {'client', 'worker'}
            and all(type(value) is int and value == 0 for value in exits.values()),
    }


def campaign_checks(pairs, protocol):
    """Require the whole prospective matrix, not merely all supplied rows green."""
    modes = {a['mode'] for a, _ in pairs}
    mode = next(iter(modes)) if len(modes) == 1 else None
    configs = configurations(protocol)
    blocks = range(protocol['initial_blocks']) if mode == 'pilot' else (0,)
    expected = {(m, b, c) for m, cs in configs.items() for b in blocks for c in cs}
    observed = [(a['model'], a['block'], a.get('configuration', a['arm'])) for a, _ in pairs]
    inputs_by_model = {}
    for a, _ in pairs:
        inputs_by_model.setdefault(a['model'], set()).add(json.dumps(a['inputs'], sort_keys=True))
    checks = {
        'single_valid_mode': mode in ('qualify', 'pilot'),
        'exact_campaign_matrix': set(observed) == expected and len(observed) == len(expected),
        'distinct_captures': len({a['path'] for a, _ in pairs}) == len(pairs),
        'common_protocol': all(a['protocol_sha256'] == protocol_digest(protocol) for a, _ in pairs),
        'common_inputs_per_model': all(len(v) == 1 for v in inputs_by_model.values()),
        'configuration_arm_binding': all(configs.get(a['model'], {}).get(a.get('configuration', a['arm']), {}).get('arm') == a['arm'] for a, _ in pairs),
        'every_arm_qualified': bool(pairs) and all(a['qualified'] for a, _ in pairs),
    }
    indexed = {(a['model'], a['block'], a.get('configuration', a['arm'])): a for a, _ in pairs}
    for model, left, right in protocol.get('matched_placement_pairs', []):
        checks[f'matched_placement:{model}:{left}:{right}'] = all(
            (l := indexed.get((model, b, left))) is not None and
            (r := indexed.get((model, b, right))) is not None and
            len(l.get('weight_layouts', [])) == 1 and l['weight_layouts'] == r.get('weight_layouts')
            for b in blocks)
    return checks


def row_checks(row, values, reference, *, arm, layers, resource, placement):
    checks = {}
    for name in OUTPUTS:
        target = reference['reference'][name] if name in UPDATES else reference['native_initial' if name == 'capture' else 'native_B']
        actual = values[name]
        checks['output_' + name] = actual.shape == target.shape and actual.dtype == target.dtype and bool(torch.isfinite(actual).all()) and torch.equal(actual, target)
        event = row['execution'][name]
        suffix = name in UPDATES and arm != 'recompute_bundled'
        checks['visits_' + name] = event['visits'] == list(range(row['cut'] + 1, layers) if suffix else range(layers))
        blocks = event.get('ring_blocks') if arm == 'djinn' else placement.get('ring', {}).get('blocks')
        if blocks:
            order = reference['native_weight_visits']
            prefix = 'model.decoder.layers.' + str(row['cut'])
            if suffix:
                last = max(i for i, n in enumerate(order) if n == prefix or n.startswith(prefix + '.'))
                order = order[last + 1:]
            by_name = {b['name']: b for b in blocks}
            expected_bytes = sum(by_name[n]['bytes'] for n in order if not by_name[n]['resident'])
        else: expected_bytes = 0
        checks['bytes_' + name] = event['weight_bytes'] == expected_bytes
    close = row['close_responses']
    checks['close_A_B'] = (set(close) == {'closed', 'B_closed'} and
        (all(close[k].get('status') == 'success' for k in close) if arm == 'djinn' else all(not any(close[k].values()) for k in close)))
    phases = {'park_initial'} | {'park_' + u for u in UPDATES} | {'compute_' + u for u in UPDATES}
    if arm == 'djinn': checks['phase_acks'] = set(row['phase_responses']) == phases and all(v is True for v in row['phase_responses'].values())
    times = row['client_ms']
    expected_steps = {'bundle'} if arm.endswith('bundled') else set(OUTPUTS) | phases | {'close_A', 'close_B'}
    checks['endpoint_coverage'] = set(times) == expected_steps
    checks['positive_times'] = all(math.isfinite(v) and v > 0 for v in times.values()) and math.isfinite(row['episode_ms']) and row['episode_ms'] > 0
    checks['nested_endpoints'] = row['episode_ms'] >= sum(times.values()) - .001
    checks['gpu_budget'] = observed_gpu_memory(
        [row], nn=arm != 'djinn',
        ceiling_bytes=resource['gpu_ceiling_gib'] * 1024**3)['observed_ceiling_pass']
    checks['host_budget'] = row['resources']['VmHWM'] + row['client_resources']['VmHWM'] <= resource['host_ceiling_gib'] * 1024**3
    return checks


def reduce_arm(capture, *, mutations=False):
    verify(capture)
    acquisition = process_checks(capture)
    report = json.loads((capture / 'result.json').read_text())
    resource = json.loads((capture / 'comparison_protocol.json').read_text())
    identities = json.loads((capture / 'inputs.json').read_text())
    scope, reference = [Path(identities[k]['path']) for k in ('scope', 'reference')]
    for k, path in [('scope', scope), ('reference', reference)]:
        verify(path)
        if digest(path / 'manifest.json') != identities[k]['manifest_sha256']: raise RuntimeError('input identity drift')
    protocol = json.loads((scope / 'protocol.json').read_text()); cases = json.loads((scope / 'cases.json').read_text())
    kind = protocol['model'].get('architecture', 'gpt2'); layers = protocol.get('layers', 12)
    cuts = list(protocol['cuts_zero_based']); rotate = report['block'] % len(cuts); cuts = cuts[rotate:] + cuts[:rotate]
    selected = cases if report['mode'] == 'qualify' else [cases[i] for i in resource['measured_case_ids']]
    expected = [(True, 0, cut) for cut in cuts] if report['mode'] == 'pilot' else []
    expected += [(False, c['id'], cut) for cut in cuts for c in selected]
    observed = [(r['warmup'], r['case_id'], r['cut']) for r in report['rows']]
    placement = json.loads((capture / 'ready.json').read_text()).get('placement', {})
    config = configurations(resource).get(kind, {}).get(report.get('configuration', report['arm']))
    if config is None or config['arm'] != report['arm']: raise ValueError('undeclared configuration/arm')
    rows, first, layouts = [], None, set()
    for row in report['rows']:
        values = torch.load(capture / row['tensors'], map_location='cpu', weights_only=True)
        target = torch.load(reference / f'{kind}_{row["case_id"]:02d}_{row["cut"]:02d}.pt', map_location='cpu', weights_only=True)
        args = dict(arm=report['arm'], layers=layers, resource=resource, placement=placement)
        checks = row_checks(row, values, target, **args)
        for event in row['execution'].values():
            if report['arm'] == 'djinn':
                blocks = event.get('ring_blocks')
                capacity = event.get('ring_capacity_bytes')
                if 'expected_text_cap_gib' in config:
                    checks['configured_text_cap'] = (checks.get('configured_text_cap', True) and
                        event.get('text_capacity_bytes') == int(config['expected_text_cap_gib'] * 1024**3))
            else:
                ring = placement.get('ring', {})
                blocks, capacity = ring.get('blocks'), ring.get('bytes')
            if 'expected_ring_gib' in config:
                checks['configured_ring'] = checks.get('configured_ring', True) and capacity == int(config['expected_ring_gib'] * 1024**3)
            layouts.add(json.dumps({'bytes': capacity, 'blocks': blocks}, sort_keys=True))
        rows.append({'serial': row['serial'], 'checks': checks, 'passed': all(checks.values())})
        if first is None: first = row, values, target, args
    controls = []
    if mutations and first:
        mutation_names = ['wrong_output', 'missing_B', 'wrong_visits', 'wrong_bytes', 'B_close_failed', 'missing_phase_time', 'invalid_episode_time', 'over_budget']
        if report['arm'] == 'djinn':
            mutation_names += ['earlier_request_over_budget', 'missing_operation_peak']
        for name in mutation_names:
            row, values, target, args = copy.deepcopy(first)
            if name == 'wrong_output': values['donor_all_channels'].add_(1)
            if name == 'missing_B': del values['B']
            if name == 'wrong_visits': row['execution']['identity']['visits'] = []
            if name == 'wrong_bytes': row['execution']['identity']['weight_bytes'] += 1
            if name == 'B_close_failed': row['close_responses']['B_closed']['error'] = 'failure'; row['close_responses']['B_closed']['status'] = 'error'
            if name == 'missing_phase_time': row['client_ms'].pop(next(iter(row['client_ms'])))
            if name == 'invalid_episode_time': row['episode_ms'] = -1
            if name == 'over_budget': row['resources']['cuda_peak_allocated'] = 999 * 1024**3
            if name == 'earlier_request_over_budget': row['execution']['donor']['cuda_peak_allocated'] = 999 * 1024**3
            if name == 'missing_operation_peak': del row['execution']['capture']['cuda_peak_allocated']
            try: rejected = not all(row_checks(row, values, target, **args).values())
            except (KeyError, TypeError, ValueError): rejected = True
            controls.append({'name': name, 'rejected': rejected})
    return {'path': str(capture), 'sha256': digest(capture / 'manifest.json'), 'arm': report['arm'], 'mode': report['mode'],
        'configuration': report.get('configuration', report['arm']),
        'protocol_sha256': protocol_digest(resource), 'inputs': identities, 'weight_layouts': sorted(layouts),
        'block': report['block'], 'model': kind, 'rows': rows, 'mutations': controls, 'coverage': expected == observed,
        'process_checks': acquisition,
        'qualified': all(acquisition.values()) and report['completed'] and report['client_gpu_free'] and expected == observed and bool(rows)
            and all(r['passed'] for r in rows) and all(m['rejected'] for m in controls)}, report


def aggregate(pairs, protocol):
    checks = campaign_checks(pairs, protocol)
    summary = {'arms': [x for x, _ in pairs], 'campaign_checks': checks,
               'qualified': all(checks.values()), 'cells': [], 'contrasts': []}
    if not summary['qualified']:
        return summary
    indexed = {}
    for audit, report in pairs:
        if report['mode'] != 'pilot': continue
        for cut in sorted({r['cut'] for r in report['rows']}):
            rows = [r for r in report['rows'] if r['cut'] == cut and not r['warmup']]
            cell = {'model': audit['model'], 'block': audit['block'], 'arm': audit['arm'],
                'configuration': audit.get('configuration', audit['arm']), 'cut': cut,
                'episodes': len(rows), 'episode_mean_ms': statistics.mean(r['episode_ms'] for r in rows),
                'episode_ms': [r['episode_ms'] for r in rows],
                'step_means_ms': {k: statistics.mean(r['client_ms'][k] for r in rows) for k in rows[0]['client_ms']},
                'weight_bytes_per_episode': [sum(e['weight_bytes'] for e in r['execution'].values()) for r in rows],
                'max_gpu_bytes': max(r['resources']['cuda_peak_allocated'] for r in rows),
                'max_host_hwm_sum_upper_bound_bytes': max(r['resources']['VmHWM'] + r['client_resources']['VmHWM'] for r in rows),
                'max_worker_reserved_bytes': max(r['resources']['cuda_peak_reserved'] for r in rows)}
            key = (cell['model'], cell['block'], cell['configuration'], cut)
            if key in indexed: raise RuntimeError('duplicate block/arm/cut')
            indexed[key] = cell; summary['cells'].append(cell)
    for model, cut in sorted({(c['model'], c['cut']) for c in summary['cells']}):
        contrasts = protocol.get('contrasts', {}).get(model) if protocol.get('contrasts') else None
        for numerator, denominator, meaning in contrasts or [('djinn', 'retained_stepwise', 'complete service cost at equal envelope'),
                ('djinn', 'retained_bundled', 'known-in-advance alternative'),
                ('recompute_bundled', 'retained_bundled', 'suffix mechanism benefit, not Djinn differentiation')]:
            ratios = []
            for block in range(protocol['initial_blocks']):
                num, den = indexed.get((model, block, numerator, cut)), indexed.get((model, block, denominator, cut))
                if num and den: ratios.append(num['episode_mean_ms'] / den['episode_mean_ms'])
            summary['contrasts'].append({'model': model, 'cut': cut, 'numerator': numerator, 'denominator': denominator,
                'meaning': meaning, 'independent_blocks': len(ratios), 'block_ratios': ratios,
                'geomean': math.exp(statistics.mean(math.log(x) for x in ratios)) if ratios else None})
    summary['inference_limit'] = ('Three blocks are descriptive; no confidence/significance claim or automatic publication verdict. '
        'Legacy OPT ratios include unequal placement; declared matched-placement contrasts remove that particular difference, '
        'but still measure the whole service and state-management policy, not pure RPC overhead. The control shares the ring backend.')
    if summary['contrasts'] and any(c['independent_blocks'] != protocol['initial_blocks'] for c in summary['contrasts']):
        summary['qualified'] = False
        summary['campaign_checks']['complete_contrasts'] = False
    return summary


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--captures', type=Path, nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--mutations', action='store_true'); a = ap.parse_args()
    out = snapshot(a.out); pairs = [reduce_arm(p, mutations=a.mutations) for p in a.captures]
    protocol = json.loads((a.captures[0] / 'comparison_protocol.json').read_text())
    summary = aggregate(pairs, protocol)
    write_json(out / 'summary.json', summary); seal(out)
    print(json.dumps({'qualified': summary['qualified'], 'arms': len(pairs), 'contrasts': summary['contrasts']}))
    return 0 if summary['qualified'] else 2


if __name__ == '__main__': raise SystemExit(main())
