"""Independent complete-task, precision and paired-endpoint reduction.

The development-only schedule screen is not a timing headline. A complete pilot
can be acquisition-valid but numerically unresolved or lose to the incumbent.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import random
import shlex
import statistics
import torch
from evidence import digest, seal, snapshot, verify, write_json
from head_service_audit import (R9L_SCHEMA, campaign_execution_checks, capture_binding,
                               guarded_capture, qualification_binding)


def scores(tensor, shape, dtype):
    if tensor.shape != shape or tensor.dtype != dtype or not torch.isfinite(tensor).all():
        raise ValueError('invalid/nonfinite/incomplete score endpoint')
    return tensor.double()


def one(protocol, study, cohort, reference_raw, reference_selection, report, load, refload):
    dtype = getattr(torch, protocol['precision']['worker_dtype'])
    if not report['completed'] or report.get('error') or report['client_cuda_initialized'] is not False:
        raise ValueError('incomplete acquisition or GPU client')
    schedule_screen = report['mode'] == 'schedule'
    if report['mode'] not in ('schedule', 'application'): raise ValueError('wrong mode')
    wanted = cohort[:2] if schedule_screen else cohort
    if [r['case_id'] for r in report['rows']] != [c['id'] for c in wanted]:
        raise ValueError('missing/duplicate/out-of-order case')
    resources = report['resources']; limits = protocol['limits']
    for key in ('cumulative_peak_allocated', 'cumulative_peak_reserved', 'observed_resets', 'VmHWM'):
        if type(resources.get(key)) is not int or resources[key] < 0: raise ValueError('invalid resource field')
    if not 0 < resources['cumulative_peak_allocated'] <= limits['gpu_live_gib']*1024**3:
        raise ValueError('GPU ceiling')
    if resources['VmHWM']+report['client_resources']['VmHWM'] > limits['host_hwm_sum_gib']*1024**3:
        raise ValueError('host ceiling')
    elapsed = report['complete_analysis_ms']
    if not isinstance(elapsed, (float, int)) or not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError('invalid endpoint time')
    if any(not 0 < row['elapsed_ms'] <= elapsed for row in report['rows']): raise ValueError('invalid case timing')
    if sum(row['elapsed_ms'] for row in report['rows']) > elapsed: raise ValueError('endpoint excludes required cases')
    matrix, errors, confirmations, clean_errors, corrupt_errors = [], [], [], [], []
    references = {r['case_id']: r for split in ('development', 'confirmation') for r in reference_raw[split]}
    for case, row in zip(wanted, report['rows']):
        if report['arm'] == 'djinn':
            if row['close'].get('status') != 'success': raise ValueError('owner close failed')
        elif row['close'] != {'records': 0, 'host_bytes': 0, 'device_state_bytes': 0}: raise ValueError('NN owner not closed')
        values, ref = load(f'case-{case["id"]}.pt'), refload(references[case['id']]['file'])
        clean, corrupt = [scores(values[key], (1, 2), dtype)[0] for key in ('donor', 'recipient')]
        clean_margin, corrupt_margin = float(clean[0]-clean[1]), float(corrupt[0]-corrupt[1])
        a, b = case['answer_ids']
        ref_base = float(ref['corrupt'][0, -1, a])-float(ref['corrupt'][0, -1, b])
        clean_errors.append(abs(clean_margin-(float(ref['clean'][0, -1, a])-float(ref['clean'][0, -1, b]))))
        corrupt_errors.append(abs(corrupt_margin-ref_base))
        if case['split'] == 'development':
            count = 12 if report['schedule'] == 'layer' else 1
            if list(values['outputs']) != [f'heads-{i}' for i in range(count)]: raise ValueError('head map group coverage')
            z = torch.cat([scores(t, (12 if count == 12 else 144, 2), dtype) for t in values['outputs'].values()])
            effects = (z[:, 0]-z[:, 1]-corrupt_margin).tolist()
            matrix.append(effects)
            target = ref['head_answer_logits'].double()
            truth = target[:, 0]-target[:, 1]-ref_base
            errors.extend((torch.tensor(effects, dtype=torch.float64)-truth).abs().tolist())
        else:
            if list(values['outputs']) != ['confirmation']: raise ValueError('confirmation group coverage')
            z = scores(values['outputs']['confirmation'], (4, 2), dtype)
            effects = {key: float(z[i, 0]-z[i, 1]-corrupt_margin) for i, key in enumerate(('selected', 'deepest', 'random', 'identity'))}
            for key in ('selected', 'deepest', 'random'):
                target = ref['outputs'][key]
                truth = float(target[0, -1, a])-float(target[0, -1, b])-ref_base
                errors.append(abs(effects[key]-truth))
            errors.append(abs(effects['identity']))
            confirmations.append({'case_id': case['id'], 'effects': effects})
    selected = None
    if not schedule_screen:
        candidates = [(i, j) for i in range(study['layers']) for j in range(study['heads'])]
        means = [statistics.mean(row[i] for row in matrix) for i in range(len(candidates))]
        ranking = sorted(range(len(candidates)), key=lambda i: (-means[i], candidates[i]))
        selected = {'selected': [list(candidates[i]) for i in ranking[:3]],
            'deepest': [list(candidates[i]) for i in ranking if candidates[i][0] == 11][:3],
            'random': [list(x) for x in sorted(random.Random(study['random_seed']).sample(candidates, 3))]}
        if any(report['selection'][key] != value for key, value in selected.items()):
            raise ValueError('selection did not follow the measured development matrix')
    selection_matches = selected is None or all(selected[key] == reference_selection[key] for key in selected)
    precision = {'maximum_effect_error': max(errors), 'mean_effect_error': statistics.mean(errors),
        'effect_count': len(errors), 'effects_within_resolution': sum(e <= protocol['precision']['algorithm_effect_resolution'] for e in errors),
        'maximum_clean_margin_error': max(clean_errors), 'maximum_corrupt_margin_error': max(corrupt_errors),
        'selection_matches_fp32_reference': selection_matches}
    resolved = max(errors) <= protocol['precision']['algorithm_effect_resolution'] and selection_matches
    resolved = (resolved and max(clean_errors) <= protocol['precision']['algorithm_effect_resolution']
                and max(corrupt_errors) <= protocol['precision']['algorithm_effect_resolution'])
    scientific = None
    if confirmations:
        gate = study['scientific_screen']
        fraction = sum(row['effects']['selected'] >= gate['minimum_case_effect'] for row in confirmations)/len(confirmations)
        advantage = {key: statistics.mean(r['effects']['selected']-r['effects'][key] for r in confirmations) for key in ('deepest', 'random')}
        scientific = {'fraction': fraction, 'mean_advantage': advantage,
            'mean_effects': {key: statistics.mean(r['effects'][key] for r in confirmations) for key in ('selected', 'deepest', 'random')},
            'passes_task_criterion': fraction >= gate['minimum_confirmation_fraction'] and
                all(value >= gate['minimum_mean_advantage_over_each_control'] for value in advantage.values())}
    return {'acquisition_valid': True, 'numerically_resolved': resolved, 'precision': precision,
        'scientific': scientific, 'selection': selected, 'complete_analysis_ms': elapsed,
        'setup_including_warmup_ms': report['warmup_including_registration_ms'],
        'cases': len(wanted), 'resources': {k: resources[k] for k in ('cumulative_peak_allocated', 'cumulative_peak_reserved', 'VmHWM')},
        'arm': report['arm'], 'schedule': report['schedule'], 'mode': report['mode']}


def application_matrix(protocol, results):
    """Require each predeclared system/schedule exactly once in each fresh block."""
    orders = protocol['application_orders']
    settings = {'djinn:all', 'djinn:growing', 'nnsight:all', 'nnsight:growing'}
    if len(orders) != 5 or any(len(order) != 4 or set(order) != settings for order in orders):
        raise ValueError('undeclared/incomplete R9-L application orders')
    expected = [(block, *setting.split(':')) for block, order in enumerate(orders) for setting in order]
    actual = [(row['block'], row['arm'], row['schedule']) for row in results]
    if actual != expected or any(row['mode'] != 'application' for row in results):
        raise ValueError('incomplete/order-changed system/schedule matrix')
    return orders


def application_contrasts(protocol, results):
    orders = application_matrix(protocol, results)
    indexed = {(row['block'], row['arm']+':'+row['schedule']): row['complete_analysis_ms'] for row in results}
    definitions = protocol.get('application_contrasts', [
        ['djinn:growing', 'djinn:all'], ['nnsight:growing', 'nnsight:all'],
        ['djinn:all', 'nnsight:all'], ['djinn:growing', 'nnsight:growing']])
    settings = set(orders[0]); seen = set(); contrasts = []
    for left, right in definitions:
        if left == right or left not in settings or right not in settings or (left, right) in seen:
            raise ValueError('invalid/duplicate predeclared contrast')
        seen.add((left, right))
        ratios = [indexed[block, left]/indexed[block, right] for block in range(len(orders))]
        contrasts.append({'numerator': left, 'denominator': right, 'block_ratios': ratios,
                          'geomean': statistics.geometric_mean(ratios), 'range': [min(ratios), max(ratios)]})
    if not contrasts: raise ValueError('missing predeclared contrasts')
    return contrasts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--campaign', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); verify(a.campaign)
    campaign = json.loads((a.campaign/'campaign.json').read_text())
    if not campaign['completed']: raise ValueError('campaign incomplete')
    jobs = json.loads((a.campaign/'planned_commands.json').read_text())
    results, mutations, guards = [], [], []
    first_protocol = json.loads((Path(jobs[0]['capture'])/'protocol.json').read_text())
    r9l = first_protocol.get('schema') == R9L_SCHEMA
    binding = None
    if r9l:
        campaign_execution_checks(a.campaign, jobs)
        binding = qualification_binding(first_protocol['qualification_campaign'], first_protocol)
    for job in jobs:
        capture = Path(job['capture']); verify(capture)
        command = shlex.split(job['cmd']); guard_path = Path(command[command.index('--log')+1]).with_suffix('.status.json')
        guards.append(guard_path); guard = json.loads(guard_path.read_text())
        c = guard['command']
        if (guard['returncode'] != 0 or guard['failure'] is not None or guard['final_gpu_census'] or
                not guard['exclusive_host'] or Path(c[c.index('--out')+1]) != capture): raise ValueError('GPU guard failed')
        exits = json.loads((capture/'exit.json').read_text())
        if exits != {'client': 0, 'worker': 0, 'returncode': 0}: raise ValueError('dirty process exit')
        p = json.loads((capture/'protocol.json').read_text())
        if r9l:
            guarded_capture(job, mode='application')
            current = capture_binding(capture, first_protocol)
            if current['sources'] != binding['sources']:
                raise ValueError('application differs from qualified execution sources')
            if job['arm'] == 'nnsight' and current['external_sources'] != binding['external_sources']:
                raise ValueError('application NN dependencies differ from qualification')
        study = json.loads((Path(p['scope'])/'protocol.json').read_text())
        cohort = json.loads((Path(p['scope'])/'cases.json').read_text())
        refroot = Path(p['scientific_reference']); verify(refroot)
        reference = json.loads((refroot/'result.json').read_text())
        selection = json.loads((refroot/'selection.json').read_text())
        raw = json.loads((capture/'result.json').read_text())
        load = lambda file: torch.load(capture/file, map_location='cpu', weights_only=True)
        refload = lambda file: torch.load(refroot/file, map_location='cpu', weights_only=True, mmap=True)
        result = one(p, study, cohort, reference, selection, raw, load, refload)
        if result['arm'] != job['arm'] or result['schedule'] != job['schedule']: raise ValueError('configuration mismatch')
        result.update(block=job['block'], capture=str(capture), manifest_sha256=digest(capture/'manifest.json'))
        results.append(result)
        names = ('wrong_score', 'missing_case', 'false_close', 'missing_peak', 'earlier_peak', 'zero_time')
        if r9l: names += ('wrong_clean_score', 'wrong_corrupt_scores')
        for mutation in names:
            r = copy.deepcopy(raw)
            def mutated_load(file):
                value = load(file)
                if mutation == 'wrong_score' and file == 'case-0.pt':
                    next(iter(value['outputs'].values()))[0, 0] += 10
                if mutation == 'wrong_clean_score' and file == 'case-0.pt':
                    value['donor'][0, 0] += 10
                if mutation == 'wrong_corrupt_scores' and file == 'case-0.pt':
                    # Preserve every intervention effect while corrupting its base.
                    value['recipient'][0, 0] += 10
                    for output in value['outputs'].values(): output[:, 0] += 10
                return value
            if mutation == 'missing_case': r['rows'].pop()
            elif mutation == 'false_close': r['rows'][0]['close'] = {'status': 'error'}
            elif mutation == 'missing_peak': del r['resources']['cumulative_peak_allocated']
            elif mutation == 'earlier_peak': r['resources']['cumulative_peak_allocated'] = 1000*1024**3
            elif mutation == 'zero_time': r['complete_analysis_ms'] = 0
            try:
                mutant = one(p, study, cohort, reference, selection, r, mutated_load, refload)
                rejected = not mutant['numerically_resolved'] if mutation in ('wrong_score', 'wrong_clean_score', 'wrong_corrupt_scores') else False
            except (ValueError, KeyError, TypeError): rejected = True
            mutations.append({'capture': job['name'], 'mutation': mutation, 'rejected': rejected})
    modes = {r['mode'] for r in results}
    mode = next(iter(modes)) if len(modes) == 1 else None
    actual_matrix = [(r['block'], r['arm'], r['schedule']) for r in results]
    if r9l:
        orders = application_matrix(first_protocol, results)
        expected_matrix = actual_matrix
    elif mode == 'schedule':
        expected_matrix = [(i, *setting.split(':')) for i, order in enumerate(p['schedule_screen']['orders']) for setting in order]
    elif mode == 'application':
        stage_file = a.campaign/'stage.json'
        stage = json.loads(stage_file.read_text())['stage'] if stage_file.exists() else 'pilot'
        orders = p['confirmation_orders' if stage == 'confirmation' else 'pilot_orders']
        expected_matrix = [(i, arm) for i, order in enumerate(orders) for arm in order]
        actual_matrix = [(r['block'], r['arm']) for r in results]
    else: raise ValueError('mixed/wrong campaign modes')
    if actual_matrix != expected_matrix: raise ValueError('incomplete/order-changed campaign')
    result = {'qualified': all(r['acquisition_valid'] and r['numerically_resolved'] for r in results),
        'arms': results, 'mutations': mutations, 'mutation_checks_pass': all(m['rejected'] for m in mutations),
        'campaign': str(a.campaign), 'campaign_sha256': digest(a.campaign/'manifest.json'),
        'principal_performance_claim': False}
    if r9l:
        result['qualification_binding'] = binding
        result['contrasts'] = application_contrasts(first_protocol, results)
        result['task_conclusion_preserved'] = all(r['scientific'] is not None and
                                                r['scientific']['passes_task_criterion'] for r in results)
        result['qualified'] = result['qualified'] and result['task_conclusion_preserved'] and result['mutation_checks_pass']
        result['scope'] = ('Five descriptive fresh-process blocks, all four predeclared system/schedule arms. '
                           'Growing development map; fixed confirmation. No best-schedule selection from confirmation.')
    elif mode == 'schedule':
        medians = {arm: {schedule: statistics.median(r['complete_analysis_ms'] for r in results
            if r['arm'] == arm and r['schedule'] == schedule) for schedule in ('layer', 'all')} for arm in ('djinn', 'nnsight')}
        result['schedule_medians_ms'] = medians
        result['selected_schedules'] = {arm: min(('layer', 'all'), key=lambda k: medians[arm][k]) for arm in medians}
    else:
        result['paired_ratios_djinn_over_nnsight'] = [
            next(r['complete_analysis_ms'] for r in results if r['block'] == b and r['arm'] == 'djinn') /
            next(r['complete_analysis_ms'] for r in results if r['block'] == b and r['arm'] == 'nnsight') for b in range(len(orders))]
        result['geomean_ratio'] = statistics.geometric_mean(result['paired_ratios_djinn_over_nnsight'])
    out = snapshot(a.out, guards); write_json(out/'summary.json', result); seal(out)
    print(json.dumps({k: v for k, v in result.items() if k not in ('arms', 'mutations')}))
    return 0 if result['qualified'] and result['mutation_checks_pass'] else 2


if __name__ == '__main__': raise SystemExit(main())
