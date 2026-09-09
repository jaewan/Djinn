"""Conditional R9-N bounded cost comparison after four-arm qualification.

Three fresh-process blocks, one original development case/cut, no application
quality or statistical-significance claim. This wrapper never launches a GPU job.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import shlex
import statistics

from evidence import REPO, digest, snapshot, seal, verify, write_json
from r9n_diagnostic import (CONFIG_ORDER as QUAL_ORDER, COPY_OPERATIONS, GIB,
    REFERENCE, cumulative_checks, load, source_binding, validate_scope)

HERE = Path(__file__).resolve().parent
ROOT = REPO / 'artifacts/resubmission'
ARMS = ('djinn_original_tail32_one', 'djinn_exact_tail33_one', 'nn_tail33')
ORDERS = [list(ARMS[i:] + ARMS[:i]) for i in range(3)]
CONTRASTS = [(ARMS[1], ARMS[0], 'candidate versus fresh original best Djinn profile'),
             (ARMS[0], ARMS[2], 'fresh original best Djinn versus informed incumbent'),
             (ARMS[1], ARMS[2], 'candidate versus informed incumbent')]


def timing_protocol(qualification_protocol):
    p = copy.deepcopy(qualification_protocol)
    if p['packet'] != 'R9-N' or set(p['configurations']['opt']) != set(QUAL_ORDER):
        raise ValueError('complete four-arm N qualification protocol required')
    p.update(packet='R9-N2', initial_blocks=3,
        configurations={'opt': {name: p['configurations']['opt'][name] for name in ARMS}},
        arm_orders={'opt': copy.deepcopy(ORDERS)},
        contrasts={'opt': [list(c) for c in CONTRASTS]}, measured_case_ids=[0],
        status='conditional three-block development-only complete-operation cost comparison',
        qualification='All four original N qualifiers must have passed independently; this pilot does not replace qualification or expand its one-case/cut scope.',
        warmup='One complete original case-0/cut-27 episode before one measured episode per fresh worker, no flushing; all blocks retained.',
        decision='One bounded comparison; descriptive paired block ratios/ranges only. No significance, application quality, sustained capacity, or automatic publication conclusion.',
        setup='Loading/setup stays outside the measured episode; cumulative allocator and loading-inclusive host peaks remain in resource gates.',
        numerical_contract='Same original case 0, cut 27, six full fp16/eager exact outputs, unchanged independent oracle; all lifecycle calls remain charged.')
    return p


def qualification_shape_checks(summary):
    arms = summary.get('arms', [])
    names = [a.get('configuration') for a in arms]
    return {'qualified_summary': summary.get('qualified') is True,
        'all_independent_checks': bool(summary.get('checks')) and all(v is True for v in summary['checks'].values()),
        'four_qualified_arms': len(arms) == 4 and set(names) == set(QUAL_ORDER) and
            all(a.get('qualified') is True and a.get('mode') == 'qualify' and a.get('block') == 0 and
                a.get('model') == 'opt' for a in arms)}


def timing_source_binding(path, *, current=False, require=True):
    result = source_binding(path, current=current, require=require)
    entries = [e for e in load(path / 'source_manifest.json')['files']
               if Path(e['original']).name == 'r9n_timing.py']
    if len(entries) != 1:
        raise ValueError('missing/duplicate timing wrapper source')
    e = entries[0]; copied = path / e['file']
    if (not copied.resolve().is_relative_to(path.resolve()) or not copied.is_file() or
            copied.stat().st_size != e['bytes'] or digest(copied) != e['sha256']):
        raise ValueError('timing wrapper copied source mismatch')
    if current and (not Path(e['original']).is_file() or digest(e['original']) != e['sha256']):
        raise ValueError('timing wrapper live source drift')
    result['sources'][e['original']] = e['sha256']
    return result


def source_chain_checks(frozen, gates, acquisitions):
    return {'cpu_to_frozen_sources': bool(gates) and all(g['sources'] == frozen['sources'] for g in gates),
        'frozen_to_acquisition_sources': bool(acquisitions) and all(g['sources'] == frozen['sources'] for g in acquisitions),
        'frozen_to_incumbent_sources': bool(frozen['external_sources']) and
            any(g['external_sources'] for g in acquisitions) and all(
                g['external_sources'] == frozen['external_sources']
                for g in acquisitions if g['external_sources'])}


def qualified_to_pilot_sources(summary, frozen):
    base = {name: sha for name, sha in frozen['sources'].items()
            if Path(name).name != 'r9n_timing.py'}
    return {'qualified_runtime_is_pilot_runtime': bool(summary['arms']) and
                all(arm['sources'] == base for arm in summary['arms']),
            'qualified_incumbent_is_pilot_incumbent': bool(frozen['external_sources']) and
                any(arm['external_sources'] for arm in summary['arms']) and all(
                    arm['external_sources'] == frozen['external_sources']
                    for arm in summary['arms'] if arm['external_sources'])}


def qualification_gate(path, *, current):
    verify(path); summary = load(path / 'summary.json')
    if not all(qualification_shape_checks(summary).values()):
        raise ValueError('complete independent four-arm qualification required')
    scope = Path(summary['inputs']['scope']['path']); validate_scope(scope)
    verify(REFERENCE)
    if (Path(summary['inputs']['reference']['path']).resolve() != REFERENCE.resolve() or
            digest(REFERENCE / 'manifest.json') != summary['inputs']['reference']['manifest_sha256'] or
            digest(scope / 'manifest.json') != summary['inputs']['scope']['manifest_sha256']):
        raise ValueError('qualification input identity drift')
    campaign = Path(summary['campaign']['path']); verify(campaign)
    if digest(campaign / 'manifest.json') != summary['campaign']['manifest_sha256']:
        raise ValueError('qualification campaign identity drift')
    p = load(campaign / 'r9n_protocol.json')
    bindings, raw_by_name = [], {}
    frozen = source_binding(campaign)
    for arm in summary['arms']:
        capture = Path(arm['path']); verify(capture)
        if digest(capture / 'manifest.json') != arm['sha256']:
            raise ValueError('qualified capture identity drift')
        binding = source_binding(capture, current=current)
        if binding['sources'] != frozen['sources'] or (binding['external_sources'] and
                binding['external_sources'] != frozen['external_sources']):
            raise ValueError('qualified capture differs from frozen source')
        if binding['sources'] != arm['sources'] or binding['external_sources'] != arm['external_sources']:
            raise ValueError('qualification audit source identity mismatch')
        raw = load(capture / 'result.json')
        if (raw.get('completed') is not True or raw.get('error') or raw['mode'] != 'qualify' or
                raw['configuration'] != arm['configuration'] or
                [(r['case_id'], r['cut'], r['warmup']) for r in raw['rows']] != [(0, 27, False)]):
            raise ValueError('qualified operation coverage drift')
        bindings.append(binding); raw_by_name[arm['configuration']] = raw
    if not any(b['external_sources'] for b in bindings):
        raise ValueError('qualified incumbent provider sources absent')
    return summary, p, raw_by_name


def freeze(a):
    summary, qual_protocol, _ = qualification_gate(a.qualification_audit, current=True)
    gates, tests = [], set()
    for path in a.cpu_gates:
        verify(path); command = load(path / 'command.json')
        if command['returncode'] != 0 or command.get('cuda_visible_devices') != '' or command.get('host_lock') != 'exclusive':
            raise ValueError('failed/unisolated CPU gate')
        timing_source_binding(path, current=True)
        tests.update(Path(v.split('::', 1)[0]).name for v in command['command'])
        gates.append({'path': str(path.resolve()), 'manifest_sha256': digest(path / 'manifest.json')})
    if not {'test_r9n_timing.py', *a.required_test} <= tests:
        raise ValueError('missing named current CPU tests')
    if not a.tag.isalnum():
        raise ValueError('simple fresh tag required')
    p = timing_protocol(qual_protocol)
    from comparison_run import incumbent_sources
    out = snapshot(a.out, incumbent_sources(p['configurations']['opt']['nn_tail33']))
    if not all(qualified_to_pilot_sources(summary, timing_source_binding(out)).values()):
        raise ValueError('pilot snapshot differs from qualified executable sources')
    protocol_path = out.resolve() / 'r9n_timing_protocol.json'
    write_json(protocol_path, p)
    write_json(out / 'gate.json', gates)
    write_json(out / 'qualification.json', {'path': str(a.qualification_audit.resolve()),
        'manifest_sha256': digest(a.qualification_audit / 'manifest.json')})
    write_json(out / 'inputs.json', summary['inputs'])
    jobs = []
    for block, order in enumerate(ORDERS):
        for name in order:
            spec = p['configurations']['opt'][name]
            capture_name = f'20260908_r9n_pilot_opt_{name}_b{block}_{a.tag}'
            capture = ROOT / capture_name
            if capture.exists():
                raise ValueError('capture exists: ' + str(capture))
            command = ['../.venv-a40-py311/bin/python',
                'OSDI_Evaluation/resubmission_pilot/run_guarded.py', '--exclusive-host', '--timeout', '3000',
                '--log', str(ROOT / f'20260908_r9n_pilot_gpu_logs_{a.tag}' / (capture_name + '.log')), '--',
                '../.venv-a40-py311/bin/python', str(HERE / 'comparison_run.py'), 'run',
                '--protocol', str(protocol_path), '--arm', spec['arm'], '--configuration', name,
                '--mode', 'pilot', '--block', str(block), '--scope', summary['inputs']['scope']['path'],
                '--reference', str(REFERENCE), '--out', str(capture)]
            jobs.append({'name': capture_name, 'capture': str(capture), 'model': 'opt',
                'configuration': name, 'arm': spec['arm'], 'block': block,
                'cmd': 'PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ' + shlex.join(command)})
    write_json(out / 'planned_commands.json', jobs)
    print(json.dumps({'jobs': len(jobs), 'campaign': str(out), 'executed': False}))


def timed_event_checks(event, qualified_event, *, djinn):
    if not djinn:
        return {'same_informed_policy': event.get('offload_policy') == 'pinned_no_clear',
            'copy_observer_off': event.get('offload_observation', 'MISSING') is None,
            'no_fabricated_timed_bytes': event.get('weight_bytes', 'MISSING') is None}
    fields = ('ring_blocks', 'ring_layout', 'ring_slots', 'ring_capacity_bytes', 'text_capacity_bytes')
    return {'qualified_static_layout': all(event.get(k) == qualified_event.get(k) for k in fields),
        'copy_observer_off': event.get('copies') == [] and 'copy_completions' not in event,
        'physical_view_observer_off': 'resident_views' not in event and 'streaming_slot_offsets' not in event,
        'same_actual_byte_counter': event.get('weight_bytes') == qualified_event.get('weight_bytes')}


def pilot_extra_checks(raw, qualification, *, djinn):
    checks = {'one_warmup_one_measured': [(r['case_id'], r['cut'], r['warmup']) for r in raw['rows']] ==
                  [(0, 27, True), (0, 27, False)]}
    qualified = qualification['rows'][0]
    previous = 0
    for row in raw['rows']:
        prefix = str(row['serial']) + ':'
        checks.update({prefix + k: v for k, v in cumulative_checks(row, djinn=djinn).items()})
        current_peak = row['resources'].get('cumulative_peak_allocated' if djinn else 'cuda_peak_allocated', -1)
        checks[prefix + 'cumulative_monotonic'] = type(current_peak) is int and current_peak >= previous
        previous = current_peak
        checks[prefix + 'six_operations'] = set(row['execution']) == COPY_OPERATIONS
        for name, event in row['execution'].items():
            checks.update({prefix + name + ':' + k: v for k, v in timed_event_checks(
                event, qualified['execution'][name], djinn=djinn).items()})
    return checks


def pilot_mutations(raw, qualification, *, djinn):
    if not all(pilot_extra_checks(raw, qualification, djinn=djinn).values()):
        raise ValueError('pilot mutation control is not passing')
    names = ['observer_on', 'missing_measured', 'changed_counter']
    if djinn:
        names += ['changed_layout', 'startup_over_budget', 'missing_cumulative', 'physical_observer_on']
    controls = []
    for name in names:
        m = copy.deepcopy(raw); row = m['rows'][-1]; event = row['execution']['capture']
        if name == 'observer_on':
            if djinn: event['copies'] = [{'block': 0, 'bytes': 1}]
            else: event['offload_observation'] = {'copies': []}
        elif name == 'missing_measured': m['rows'].pop()
        elif name == 'changed_counter': event['weight_bytes'] = 1
        elif name == 'changed_layout': event['ring_layout']['unused_bytes'] += 1
        elif name == 'startup_over_budget': row['resources']['cumulative_peak_allocated'] = 41 * GIB
        elif name == 'missing_cumulative': row['resources'].pop('cumulative_peak_allocated')
        else: event['resident_views'] = []
        try: rejected = not all(pilot_extra_checks(m, qualification, djinn=djinn).values())
        except (KeyError, ValueError, TypeError): rejected = True
        controls.append({'mutation': name, 'rejected': rejected})
    return controls


def contrast_rows(cells):
    indexed = {(r['configuration'], r['block']): r['episode_ms'] for r in cells}
    if len(indexed) != 9 or len(cells) != 9 or set(indexed) != {(a, b) for a in ARMS for b in range(3)}:
        raise ValueError('incomplete/duplicate three-block matrix')
    results = []
    for numerator, denominator, meaning in CONTRASTS:
        ratios = [indexed[numerator, b] / indexed[denominator, b] for b in range(3)]
        if not all(math.isfinite(v) and v > 0 for v in ratios):
            raise ValueError('invalid complete-operation ratio')
        results.append({'numerator': numerator, 'denominator': denominator, 'meaning': meaning,
            'block_ratios': ratios, 'geomean': math.exp(statistics.mean(math.log(v) for v in ratios)),
            'range': [min(ratios), max(ratios)]})
    return results


def audit(a):
    from attribution_audit import campaign_audit
    from comparison_reduce import campaign_checks, reduce_arm
    from differentiation_compare import reduce_nn
    from optimized_lifecycle_audit import timing_checks
    from residency_audit import geometry, nn_placement_checks
    verify(a.campaign)
    frozen = timing_source_binding(a.campaign)
    identity = load(a.campaign / 'qualification.json'); qualification_path = Path(identity['path'])
    verify(qualification_path)
    if digest(qualification_path / 'manifest.json') != identity['manifest_sha256']:
        raise ValueError('independent qualification identity drift')
    summary, qual_protocol, qualified = qualification_gate(qualification_path, current=False)
    p = load(a.campaign / 'r9n_timing_protocol.json')
    if p != timing_protocol(qual_protocol) or load(a.campaign / 'inputs.json') != summary['inputs']:
        raise ValueError('changed pilot protocol/inputs')
    gate_bindings = []
    for entry in load(a.campaign / 'gate.json'):
        path = Path(entry['path']); verify(path)
        if digest(path / 'manifest.json') != entry['manifest_sha256']:
            raise ValueError('CPU gate identity drift')
        cmd = load(path / 'command.json')
        if cmd['returncode'] != 0 or cmd.get('cuda_visible_devices') != '' or cmd.get('host_lock') != 'exclusive':
            raise ValueError('failed/unisolated CPU gate')
        gate_bindings.append(timing_source_binding(path))
    jobs = load(a.campaign / 'planned_commands.json')
    if [(j['block'], j['configuration']) for j in jobs] != [(b, n) for b, order in enumerate(ORDERS) for n in order]:
        raise ValueError('changed/missing/duplicate Latin-order cells')
    captures = [Path(j['capture']) for j in jobs]
    guards = campaign_audit(a.campaign, captures)
    g = geometry(); pairs, cells, bindings, pids = [], [], [], []
    for job, capture in zip(jobs, captures):
        verify(capture)
        if load(capture / 'comparison_protocol.json') != p or load(capture / 'inputs.json') != summary['inputs']:
            raise ValueError('acquisition input/protocol mismatch')
        command = shlex.split(job['cmd']); spec = p['configurations']['opt'][job['configuration']]
        for option, expected in (('--protocol', str((a.campaign / 'r9n_timing_protocol.json').resolve())),
            ('--scope', summary['inputs']['scope']['path']), ('--reference', str(REFERENCE)),
            ('--out', str(capture)), ('--arm', spec['arm']), ('--configuration', job['configuration']),
            ('--mode', 'pilot'), ('--block', str(job['block']))):
            if command.count(option) != 1 or command[command.index(option) + 1] != expected:
                raise ValueError('guarded command/configuration mismatch')
        binding = timing_source_binding(capture); bindings.append(binding)
        djinn = spec['arm'] == 'djinn'
        if not djinn and not binding['external_sources']:
            raise ValueError('actual incumbent providers missing')
        arm, raw = reduce_arm(capture, mutations=True) if djinn else reduce_nn(capture)
        if raw['configuration'] != job['configuration'] or raw['block'] != job['block'] or raw['mode'] != 'pilot':
            raise ValueError('returned acquisition cell mismatch')
        extra = pilot_extra_checks(raw, qualified[job['configuration']], djinn=djinn)
        startup = load(capture / 'startup.json'); ready = load(capture / 'ready.json'); pids.append(ready['pid'])
        for row in raw['rows']:
            extra.update({str(row['serial']) + ':clock:' + k: v for k, v in timing_checks(row, startup).items()})
        if not djinn:
            extra.update(nn_placement_checks(ready['placement'], spec, g, 'opt', 'pilot'))
        if p.get('host_telemetry'):
            from host_telemetry import coverage_checks
            samples = [json.loads(line) for line in (capture / 'host_telemetry.jsonl').read_text().splitlines()]
            extra.update({'telemetry:' + k: v for k, v in coverage_checks(samples, raw['rows']).items()})
        controls = pilot_mutations(raw, qualified[job['configuration']], djinn=djinn) if all(extra.values()) else []
        arm.update(binding, pilot_checks=extra, pilot_mutations=controls)
        arm['qualified'] = arm['qualified'] and all(extra.values()) and bool(controls) and all(c['rejected'] for c in controls)
        pairs.append((arm, raw))
        measured = [r for r in raw['rows'] if not r['warmup']]
        if len(measured) == 1:
            r = measured[0]
            cells.append({'configuration': job['configuration'], 'block': job['block'], 'episode_ms': r['episode_ms'],
                'step_ms': r['client_ms'], 'setup_through_first_episode_ms':
                    (raw['rows'][0]['episode_completed_monotonic_ns'] - startup['worker_started_monotonic_ns']) / 1e6,
                'cuda_live_peak_bytes': r['resources']['cumulative_peak_allocated' if djinn else 'cuda_peak_allocated'],
                'loading_inclusive_host_hwm_sum_bytes': r['resources']['VmHWM'] + r['client_resources']['VmHWM'],
                'warm_worker_rss_bytes': r['resources']['VmRSS']})
    checks = campaign_checks(pairs, p)
    checks.update(source_chain_checks(frozen, gate_bindings, bindings))
    checks.update(qualified_to_pilot_sources(summary, frozen))
    checks.update(guards=all(guards['checks'].values()), distinct_worker_processes=len(set(pids)) == 9)
    out = snapshot(a.out)
    passed = all(checks.values())
    report = {'qualified': passed, 'checks': checks, 'arms': [x for x, _ in pairs], 'cells': cells,
        'contrasts': contrast_rows(cells) if passed else [], 'campaign': guards, 'qualification': identity,
        'scope': 'Three independent fresh-process blocks of the same original development case 0 / cut 27. Full six-output lifecycle charged. Descriptive ratios/ranges, not confidence intervals, application quality, general capacity or a strong resubmission verdict.',
        'host_memory_scope': 'Summed process HWM peaks are not simultaneous unique RAM; setup and measured endpoint remain separate.',
        'application_value_claim': False, 'statistical_significance_claim': False}
    write_json(out / 'summary.json', report); seal(out)
    print(json.dumps({'qualified': passed, 'checks': checks, 'contrasts': report['contrasts']}))
    return 0 if passed else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='action', required=True)
    f = sub.add_parser('freeze')
    f.add_argument('--qualification-audit', type=Path, required=True)
    f.add_argument('--cpu-gates', type=Path, nargs='+', required=True)
    f.add_argument('--required-test', action='append', default=[])
    f.add_argument('--out', type=Path, required=True); f.add_argument('--tag', default='v1')
    r = sub.add_parser('audit')
    r.add_argument('--campaign', type=Path, required=True); r.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    return freeze(a) if a.action == 'freeze' else audit(a)


if __name__ == '__main__':
    raise SystemExit(main())
