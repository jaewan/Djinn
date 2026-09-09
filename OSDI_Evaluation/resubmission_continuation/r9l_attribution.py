"""Strict, stdlib-only descriptive timing reduction of the frozen R9-L campaign.

This is not a new performance experiment or a replacement for tensor/task audit.
It never treats sums of worker durations subtracted from a client endpoint as
measured transport time, CUDA kernel time, or a causal optimization prediction.
"""
import argparse
import json
import math
from pathlib import Path
import shlex
import statistics

from evidence import digest, seal, snapshot, verify, write_json


SCHEMA = 'r9l-attribution/1'
SETTINGS = {'djinn:all', 'djinn:growing', 'nnsight:all', 'nnsight:growing'}
TIMERS = ('planning', 'placement', 'execution', 'srg_analysis', 'skeletonization', 'cleanup')
SCOPE_NOTES = {
    'complete_analysis_ms': 'Client perf_counter_ns elapsed: 48 serial cases, selection and close; excludes warmup, saving tensors and final resource query.',
    'case_elapsed_ms': 'Client perf_counter_ns elapsed around one complete capture/capture/resume/close sequence; excludes subsequent score reduction.',
    'executor_time_ms': 'Worker time.time duration beginning before execution preparation and ending after guarded execution/activity bookkeeping; not CUDA time.',
    'duration_ms': 'HybridExecutor perf_counter duration, including planning, placement, execution, materialization, completion wait and cleanup.',
    'execution': 'Host perf_counter around continuation.execute; includes Python, adapter/store/preflight/hooks and GPU submission. No paired CUDA-event kernel measurement.',
    'queue_latency_ms': 'Overwritten in _run_forward with time waiting to acquire the GPU guard; not all scheduler or end-to-end queuing.',
    'accounting': 'Different clocks and scopes: endpoint minus summed worker durations is descriptive accounting only. Not a measured RPC component or causal latency bound.',
}


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key: ' + key)
        result[key] = value
    return result


def read_json(path):
    def reject(value):
        raise ValueError('nonfinite JSON constant: ' + value)
    return json.loads(Path(path).read_text(), object_pairs_hook=_unique_pairs, parse_constant=reject)


def number(value, name, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError('invalid timing: ' + name)
    return value


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _summary(values):
    return {'sum': sum(values), 'median': statistics.median(values), 'minimum': min(values), 'maximum': max(values)}


def reduce_run(report, cohort):
    """Validate every required case/operation duration before any aggregation."""
    _require(report.get('completed') is True and not report.get('error') and
             report.get('client_cuda_initialized') is False, 'incomplete acquisition/GPU client')
    _require(report.get('mode') == 'application', 'not complete application mode')
    arm, schedule = report.get('arm'), report.get('schedule')
    _require(f'{arm}:{schedule}' in SETTINGS, 'undeclared arm/schedule')
    expected = [(c['id'], c['split']) for c in cohort]
    _require(len(expected) == 48 and len(set(c[0] for c in expected)) == 48 and
             [c[1] for c in expected] == ['development']*24+['confirmation']*24, 'wrong cohort/phase order')
    rows = report.get('rows', [])
    _require([(r.get('case_id'), r.get('split')) for r in rows] == expected, 'missing/duplicate/reordered/phase-changed case')
    elapsed = number(report.get('complete_analysis_ms'), 'complete endpoint', positive=True)
    number(report.get('warmup_including_registration_ms'), 'warmup', positive=True)
    measured = []
    for row in rows:
        case_ms = number(row.get('elapsed_ms'), 'case endpoint', positive=True)
        _require(case_ms <= elapsed, 'case exceeds endpoint')
        output_name = 'heads-0' if row['split'] == 'development' else 'confirmation'
        _require(list(row.get('outputs', {})) == [output_name], 'missing/extra/wrong-phase output')
        _require('donor' in row and 'recipient' in row, 'missing capture')
        if arm == 'djinn':
            _require(row.get('close', {}).get('status') == 'success', 'Djinn owner close failed')
        else:
            _require(row.get('close') == {'records': 0, 'host_bytes': 0, 'device_state_bytes': 0}, 'NN owner close failed')
        item = {'case_id': row['case_id'], 'split': row['split'], 'case_elapsed_ms': case_ms}
        if arm == 'djinn':
            operations = {}
            for label, value in [('donor', row['donor']), ('recipient', row['recipient']), ('resume', row['outputs'][output_name])]:
                metrics = value.get('metrics', {})
                c = metrics.get('continuation', {})
                _require(c.get('op') == ('resume_heads' if label == 'resume' else 'capture_heads'), 'wrong operation in timing row')
                if label == 'resume':
                    expected_schedule = 'growing' if schedule == 'growing' and row['split'] == 'development' else 'fixed'
                    _require(c.get('schedule', 'fixed') == expected_schedule, 'operation schedule/phase mismatch')
                else:
                    _require(c.get('role') == label, 'capture role mismatch')
                _require(metrics.get('session_id') == 'head-'+str(row['case_id']), 'wrong-session metrics')
                times = {k: number(metrics.get(k), k, positive=k != 'queue_latency_ms')
                         for k in ('executor_time_ms', 'duration_ms', 'queue_latency_ms')}
                breakdown = metrics.get('timing_breakdown_ms', {})
                _require(set(breakdown) == set(TIMERS), 'missing/extra timing breakdown')
                times['breakdown_ms'] = {k: number(breakdown[k], k) for k in TIMERS}
                _require(times['duration_ms'] <= times['executor_time_ms'] <= case_ms and
                         times['queue_latency_ms'] <= times['executor_time_ms'] and
                         sum(times['breakdown_ms'].values()) <= times['duration_ms'], 'inconsistent nested timing scopes')
                operations[label] = times
            item['operations'] = operations
            item['reported_executor_sum_ms'] = sum(v['executor_time_ms'] for v in operations.values())
            _require(item['reported_executor_sum_ms'] <= case_ms, 'executor durations exceed serial case endpoint')
        measured.append(item)
    case_sum = sum(r['case_elapsed_ms'] for r in measured)
    _require(case_sum <= elapsed, 'endpoint omits case work')
    result = {'arm': arm, 'schedule': schedule, 'complete_analysis_ms': elapsed,
              'case_sum_ms': case_sum, 'client_intercase_elapsed_ms': elapsed-case_sum,
              'application_requests_from_source': 192 if arm == 'djinn' else 48, 'cases': measured,
              'phase_case_ms': {phase: _summary([r['case_elapsed_ms'] for r in measured if r['split'] == phase])
                                for phase in ('development', 'confirmation')}}
    if arm == 'djinn':
        aggregate = {}
        for label in ('donor', 'recipient', 'resume'):
            values = [r['operations'][label] for r in measured]
            aggregate[label] = {k: sum(v[k] for v in values) for k in ('executor_time_ms', 'duration_ms', 'queue_latency_ms')}
            aggregate[label]['breakdown_ms'] = {k: sum(v['breakdown_ms'][k] for v in values) for k in TIMERS}
        executor = sum(v['executor_time_ms'] for v in aggregate.values())
        result.update(operation_sums_ms=aggregate, reported_executor_sum_ms=executor,
                      reported_executor_fraction=executor/elapsed,
                      endpoint_minus_reported_executor_ms_noncausal=elapsed-executor,
                      gpu_guard_acquisition_sum_ms=sum(v['queue_latency_ms'] for v in aggregate.values()),
                      capture_executor_fraction=(aggregate['donor']['executor_time_ms']+aggregate['recipient']['executor_time_ms'])/elapsed,
                      capture_duration_fraction=(aggregate['donor']['duration_ms']+aggregate['recipient']['duration_ms'])/elapsed,
                      capture_host_execution_fraction=(aggregate['donor']['breakdown_ms']['execution']+
                                                       aggregate['recipient']['breakdown_ms']['execution'])/elapsed)
    return result


def reduce_matrix(protocol, jobs, reports, cohort):
    orders = protocol.get('application_orders', [])
    _require(len(orders) == 5 and all(len(x) == 4 and set(x) == SETTINGS for x in orders), 'incomplete declared matrix')
    expected = [(block, *setting.split(':')) for block, order in enumerate(orders) for setting in order]
    actual = [(j.get('block'), j.get('arm'), j.get('schedule')) for j in jobs]
    _require(actual == expected and len(reports) == 20, 'incomplete/duplicate/reordered matrix')
    paths = [j.get('capture') for j in jobs]
    _require(all(isinstance(p, str) and p for p in paths) and len(set(paths)) == 20, 'missing/duplicate capture')
    results = []
    for job, report in zip(jobs, reports):
        _require((job['arm'], job['schedule']) == (report.get('arm'), report.get('schedule')), 'job/result arm mismatch')
        results.append(dict(reduce_run(report, cohort), block=job['block'], capture=job['capture']))
    indexed = {(r['block'], r['arm'], r['schedule']): r for r in results}
    comparisons = []
    for schedule in ('all', 'growing'):
        ratios, accounting = [], []
        for b in range(5):
            d, n = indexed[b, 'djinn', schedule], indexed[b, 'nnsight', schedule]
            ratios.append(d['complete_analysis_ms']/n['complete_analysis_ms'])
            accounting.append(d['reported_executor_sum_ms']/n['complete_analysis_ms'])
        comparisons.append({'schedule': schedule, 'endpoint_ratios': ratios,
                            'endpoint_ratio_geomean': statistics.geometric_mean(ratios),
                            'optimistic_remove_all_outside_executor_noncausal_ratios': accounting,
                            'optimistic_noncausal_geomean': statistics.geometric_mean(accounting)})
    return {'schema': SCHEMA, 'scope': SCOPE_NOTES, 'runs': results, 'comparisons': comparisons,
            'conclusion': 'DESCRIPTIVE_ONLY; no intrinsic overhead, reliable small speedup, or causal bottleneck established'}


def _option(command, name):
    _require(command.count(name) == 1 and command.index(name)+1 < len(command), 'missing/duplicate command option: '+name)
    return command[command.index(name)+1]


def load_campaign(campaign):
    """Verify existing seals and bind raw files/guards; do not rewrite old evidence."""
    campaign = Path(campaign).resolve()
    verify(campaign)
    protocol = read_json(campaign/'protocol.json')
    _require(protocol.get('schema') == 'r9l-head-service/1', 'not R9-L')
    jobs, executed = read_json(campaign/'planned_commands.json'), read_json(campaign/'campaign.json')
    _require(executed.get('completed') is True and not executed.get('error') and
             executed.get('planned_sha256') == digest(campaign/'planned_commands.json') and
             executed.get('captures') == [j['capture'] for j in jobs] and
             [(e['index'], e['name'], e['returncode']) for e in executed['executions']] ==
             [(i, j['name'], 0) for i, j in enumerate(jobs)], 'campaign execution binding failed')
    cohort_path = Path(protocol['scope'])/'cases.json'
    bindings, reports, pids = [], [], []
    canonical_sources = None
    for job in jobs:
        capture = Path(job['capture']); verify(capture)
        _require(read_json(capture/'protocol.json') == protocol, 'protocol changed between captures')
        inputs = read_json(capture/'inputs.json')
        _require(set(inputs) == {'scope', 'scientific_reference', 'reference_audit'}, 'incomplete input identities')
        for key, item in inputs.items():
            root = Path(protocol[key]); verify(root)
            _require(Path(item['path']).resolve() == root.resolve() and item['manifest_sha256'] == digest(root/'manifest.json'), 'input identity drift')
        command = shlex.split(job['cmd'])
        status = Path(_option(command, '--log')).with_suffix('.status.json')
        census = status.with_suffix('').with_suffix('.census.jsonl')
        guard = read_json(status)
        _require(guard.get('returncode') == 0 and guard.get('failure') is None and
                 guard.get('final_gpu_census') == [] and guard.get('exclusive_host') is True, 'failed GPU guard')
        invocation = guard['command']
        for key, value in (('--arm', job['arm']), ('--schedule', job['schedule']), ('--mode', 'application')):
            _require(_option(invocation, key) == value, 'guard command mismatch')
        _require(Path(_option(invocation, '--out')).resolve() == capture.resolve(), 'guard output mismatch')
        _require(read_json(capture/'exit.json') == {'client': 0, 'worker': 0, 'returncode': 0}, 'dirty process exit')
        samples = [json.loads(line, object_pairs_hook=_unique_pairs) for line in census.read_text().splitlines()]
        _require(len(samples) >= 2 and all(s.get('foreign') == [] for s in samples), 'missing/foreign census samples')
        elapsed = [number(s.get('elapsed_s'), 'census elapsed') for s in samples]
        _require(elapsed == sorted(set(elapsed)) and samples[0].get('processes') == [], 'nonmonotonic census or dirty start')
        source_manifest = read_json(capture/'source_manifest.json')['files']
        source_names = [s['original'] for s in source_manifest]
        _require(source_names and len(set(source_names)) == len(source_names), 'missing/duplicate source identity')
        bound_sources = {}
        for source in source_manifest:
            path = capture/source['file']
            _require(path.resolve().is_relative_to(capture.resolve()) and digest(path) == source['sha256'], 'copied source identity drift')
            name = source['original']
            if '/djinn/' in name or Path(name).name in ('head_service.py', 'public.py', 'head_nnsight_backend.py', 'wavefront_nnsight.py', 'run_guarded.py'):
                bound_sources[name] = source['sha256']
        _require({'server.py', 'hybrid_executor.py', 'head_service.py'} <= {Path(n).name for n in bound_sources}, 'missing timing implementation sources')
        if canonical_sources is None: canonical_sources = bound_sources
        _require(bound_sources == canonical_sources, 'execution sources differ across campaign')
        ready = read_json(capture/'ready.json'); pids.append(ready['pid'])
        reports.append(read_json(capture/'result.json'))
        files = [capture/'manifest.json', capture/'result.json', capture/'source_manifest.json', status, census]
        bindings.append({'capture': str(capture), 'files': [{'path': str(p), 'sha256': digest(p)} for p in files],
                         'worker_pid': ready['pid'], 'census_samples': len(samples),
                         'worker_versions': ready.get('versions'), 'guard_interpreter': invocation[0]})
    _require(len(set(pids)) == 20 and all(type(p) is int and p > 0 for p in pids), 'worker process reused/invalid')
    result = reduce_matrix(protocol, jobs, reports, read_json(cohort_path))
    result['bindings'] = bindings
    result['campaign'] = {'path': str(campaign), 'manifest_sha256': digest(campaign/'manifest.json')}
    result['input_bindings'] = inputs
    result['execution_sources'] = canonical_sources
    qualification = Path(protocol['qualification_campaign']); verify(qualification)
    reference_versions = []
    for job in read_json(qualification/'planned_commands.json'):
        if job.get('role') != 'reference': continue
        capture = Path(job['capture']); verify(capture)
        raw = read_json(capture/'result.json')
        _require(raw.get('completed') is True and not raw.get('error'), 'reference metadata incomplete')
        reference_versions.append({'arm': job['arm'], 'capture': str(capture),
                                   'result_sha256': digest(capture/'result.json'), 'versions': raw['versions']})
    _require(sorted(r['arm'] for r in reference_versions) == ['djinn', 'nnsight'], 'missing/duplicate reference stack metadata')
    result['reference_stack_metadata'] = reference_versions
    result['python_identity_limit'] = ('Commands identify the py311 driver environment and py313 NN worker environment. '
        'The captures do not directly record sys.version for both workers; do not claim a measured full Python version.')
    result['nn_worker_interpreter'] = protocol['nn_python']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = load_campaign(args.campaign)
    snapshot(args.out)
    write_json(args.out/'result.json', result)
    seal(args.out)
    print(json.dumps({'schema': result['schema'], 'runs': len(result['runs']), 'comparisons': result['comparisons']}, indent=2))


if __name__ == '__main__':
    main()
