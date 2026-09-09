"""Independent R9-Z raw qualification and observed-budget decision; no ratio."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gpu_budget import run as launch
from evidence_buffering import audit as y
from evidence_buffering.incumbent import bindings
from small_matched import reduce as semantics
from r9s_incumbent import engine_config as inherited_config, sampling_kwargs, WARM_IDS
from fleet_common import capture, digest, identity, seal, verify, write_json

read, require, lines = launch.read, launch.require, y.lines
ENVELOPE_BYTES = 20 * 2**30
KV_BYTES = 2 * 2**30


def expected_config():
    """Independent declared policy, not the adapter's output or default knobs."""
    return dict(inherited_config(), kv_cache_memory_bytes=2147483648, gpu_memory_utilization=0.45)


def memory_policy_facts(ready):
    wanted = expected_config()
    config, resolved = ready.get('config', {}), ready.get('resolved', {})
    checks = {'exact_requested_policy': config == wanted
        and all(type(config.get(k)) is type(v) for k, v in wanted.items()),
        'resolved_explicit_kv': type(resolved.get('kv_cache_memory_bytes')) is int
            and resolved.get('kv_cache_memory_bytes') == KV_BYTES,
        'resolved_startup_fraction': type(resolved.get('gpu_memory_utilization')) is float
            and resolved.get('gpu_memory_utilization') == 0.45}
    blocks, block_size = resolved.get('num_gpu_blocks'), resolved.get('block_size')
    valid = type(blocks) is int and blocks > 0 and type(block_size) is int and block_size == 16
    capacity = blocks * block_size * 57344 if valid else None
    checks['actual_kv_allocation_not_config_substitution'] = valid and 8448 * 57344 <= capacity <= KV_BYTES
    return dict(valid=all(checks.values()), checks=checks, actual_kv_capacity_bytes=capacity)


def resolution_facts(ready, receipt, report, budget_protocol, buffering):
    requested = {'kv_cache_memory_bytes': KV_BYTES, 'gpu_memory_utilization': 0.45}
    observed = {key: ready.get('resolved', {}).get(key) for key in
        (*requested, 'num_gpu_blocks', 'block_size')}
    expected = {'schema': 'r9z-resolved-gpu-budget/1', 'requested': requested,
        'resolved': observed, 'source': 'actual constructed llm.llm_engine.vllm_config.cache_config',
        'total_gpu_cap_established': False}
    resource_expected = {k: v for k, v in expected.items() if k != 'schema'}
    values = [report.get('phase_observations', {}).get(phase, {}).get(side, {})
        .get('resource_observation', {}).get('gpu_budget')
        for phase in ('visit0', 'visit1') for side in ('before', 'after')]
    checks = {'actual_resolution_receipt': receipt == ready.get('gpu_budget') == expected,
        'all_barrier_resolutions': values == [resource_expected] * 4,
        'two_knob_protocol': budget_protocol.get('schema') == 'r9z-gpu-budget/1'
            and budget_protocol.get('original_engine_config') == inherited_config()
            and budget_protocol.get('engine_config') == expected_config()
            and budget_protocol.get('overrides') == requested
            and budget_protocol.get('total_gpu_cap_established') is False,
        'explicit_buffering_policy': buffering.get('schema') == 'r9z-incumbent-buffered/1'
            and buffering.get('client_byte_limit') == y.LIMIT
            and buffering.get('changed_engine_settings') == requested
            and buffering.get('complete_cohort_retains_durable_meaning') is True
            and buffering.get('deferred_files') == ['client_evidence.jsonl', 'complete_receipt.json']
            and buffering.get('shared_worker_source_sha256') == digest(launch.prior.xrun.HERE / 'incumbent.py')
            and buffering.get('shared_buffered_client_source_sha256') == digest(launch.prior.HERE / 'incumbent.py')}
    return dict(valid=all(checks.values()), checks=checks)


def gpu_facts(events, report):
    """Use simultaneous successful censuses; never sum separate PID maxima."""
    sums, stamps, errors = [], [], []
    for row in events:
        if row.get('event') != 'census_query_end':
            continue
        if row.get('status') != 'ok' or not isinstance(row.get('processes'), list):
            errors.append('unknown/failed GPU query')
            continue
        values, pids = [], []
        for item in row['processes']:
            pid, raw = item.get('pid'), item.get('memory_mib')
            good = type(pid) is int and pid > 0 and type(raw) in (str, int)
            try:
                value = int(raw)
                good = good and str(value) == str(raw) and value >= 0
            except (ValueError, TypeError, OverflowError):
                good, value = False, 0
            if not good:
                errors.append('invalid process memory observation')
            values.append(value)
            pids.append(pid)
        if len(pids) != len(set(pids)):
            errors.append('duplicate PID in census')
        sums.append(sum(values) * 2**20)
        stamps.append(row.get('monotonic_ns'))
    if not sums or not max(sums):
        errors.append('missing actual GPU-use census')
    workers = [worker for phase in report.get('phase_observations', {}).values()
        for side in ('before', 'after')
        for worker in phase.get(side, {}).get('resource_observation', {}).get('workers', [])]
    peaks = [worker.get('peak_reserved_bytes') for worker in workers]
    if len(workers) != 4 or not all(type(v) is int and v > 0 for v in peaks):
        errors.append('missing actual allocator high-water observations')
    peak = max(sums) if sums else None
    allocator_peak = max(peaks) if peaks and all(type(v) is int for v in peaks) else None
    within = not errors and peak <= ENVELOPE_BYTES and allocator_peak <= ENVELOPE_BYTES
    return dict(valid=not errors, errors=errors, sampled_peak_bytes=peak,
        sampled_peak_observed_ns=stamps[sums.index(peak)] if sums else None,
        allocator_peak_reserved_bytes=allocator_peak, envelope_bytes=ENVELOPE_BYTES,
        within_observed_envelope=within, continuous_cap_established=False)


def query_bindings(status, events):
    """Bind raw resource arithmetic to the entire independently checked ledger."""
    keys = ('query', 'phase', 'status', 'processes', 'error', 'started_monotonic_ns',
            'ended_monotonic_ns', 'duration_s')
    queries = status.get('queries', [])
    ends = [row for row in events if row.get('event') == 'census_query_end']
    starts = [row for row in events if row.get('event') == 'census_query_start']
    valid = len(queries) >= 2 and len(queries) == len(ends) == len(starts)
    wanted = list(range(1, len(queries) + 1))
    for rows in (queries, ends, starts):
        ids = [row.get('query') for row in rows]
        valid = valid and all(type(i) is int for i in ids) and sorted(ids) == wanted
    if valid:
        ends_by_id = {row['query']: row for row in ends}
        starts_by_id = {row['query']: row for row in starts}
        for row in queries:
            end, start = ends_by_id[row['query']], starts_by_id[row['query']]
            valid = valid and set(row) == set(keys) and all(key in end for key in keys)
            valid = valid and identity(row) == identity({key: end.get(key) for key in keys})
            valid = valid and all(start.get(key) == row[key] for key in
                ('query', 'phase', 'started_monotonic_ns'))
    return dict(valid=bool(valid), actual_queries=len(queries), raw_ends=len(ends), raw_starts=len(starts),
        exact_status_to_raw_binding=bool(valid))


def host_facts(events):
    rows = [row for row in events if row.get('event') == 'host_sample']
    errors = []
    if not rows:
        errors.append('missing host samples')
    for row in rows:
        processes = row.get('processes')
        if type(processes) is not list:
            errors.append('unknown host process inventory')
            continue
        values, pids = [], []
        for proc in processes:
            if type(proc) is not dict or type(proc.get('pid')) is not int or proc['pid'] <= 0 \
                    or type(proc.get('start_ticks')) is not int or proc['start_ticks'] < 0 \
                    or type(proc.get('VmRSS')) is not int or proc['VmRSS'] < 0:
                errors.append('invalid host process identity or RSS')
                continue
            values.append(proc['VmRSS'])
            pids.append(proc['pid'])
        if len(pids) != len(set(pids)) or type(row.get('rss_sum_bytes')) is not int \
                or row['rss_sum_bytes'] != sum(values):
            errors.append('host simultaneous RSS does not equal complete process sum')
    peak = max(rows, key=lambda row: row.get('rss_sum_bytes', -1)) if rows and not errors else None
    return dict(valid=not errors, errors=errors, samples=len(rows),
        peak_owned_rss_bytes=peak['rss_sum_bytes'] if peak else None,
        peak_monotonic_ns=peak['monotonic_ns'] if peak else None,
        scope='whole-run simultaneous owned RSS; shared pages may be double-counted, not physical pinning')


def incumbent_output(fixture, report, scores):
    # Reuse all old numerical/history checks with only the two prospectively
    # declared expectations replaced. Do not rewrite any producer evidence.
    with bindings(semantics, engine_config=expected_config):
        return semantics.incumbent_facts(fixture, report, scores, oracle_lineage=y.xaudit.oracle_lineage())


def reduce_capture(outer, frozen):
    result = dict(schema='r9z-budget-audit/1', qualified=False, failures=[], parts={},
        decision='UNEVALUATED', scientific_verdict='NARROW', source_capture=str(outer), ratios=None)
    manifests = {}
    def checked(path):
        verify(path)
        sha = digest(path / 'manifest.json')
        require(str(path) not in manifests or manifests[str(path)] == sha, 'evidence changed during audit')
        manifests[str(path)] = sha
        return sha
    try:
        outer = y.safe_path(outer, launch.ROOT)
        acquisition = outer / 'acquisition'
        for path in (outer, acquisition, launch.NATIVE, launch.ORACLE, launch.SCORE_EXTENSION):
            checked(path)
        original, attempt = read(outer / 'result.json'), read(outer / 'attempt.json')
        require(original['packet'] == attempt['packet'] == launch.PACKET
            and original['arm'] == original['stage'] == attempt['arm'] == launch.ARM,
            'incorrect acquisition identity')
        require(original['frozen_sources'] == frozen and attempt['source_lock_sha256'] == identity(frozen),
            'acquisition and reader source differ')
        launch.source_bound(outer, frozen)
        require(read(outer / 'source_check.json') == {'unchanged': True, 'changed': []}
            and not (outer / 'failure.json').exists() and not (acquisition / 'buffering_failure.json').exists(),
            'failed/drifted acquisition')
        require(attempt['capture_id'] == attempt['run_id'] == outer.name
            and attempt['command'] == original['command'] and attempt.get('timings_reused_from', 'missing') is None,
            'new command/clock lineage missing')
        cpu = Path(original['cpu_gate']['capture'])
        checked(cpu)
        require(launch.cpu_gate(cpu, frozen) == original['cpu_gate'], 'CPU identity failed')
        prerequisite = launch.prior_y()
        require(prerequisite == original['prerequisites'] == read(outer / 'prerequisites.json')
            == read(cpu / 'prerequisites.json') == read(cpu / 'result.json')['prerequisites'], 'prerequisite differs')
        for location, sha in prerequisite['evidence'].items():
            require(checked(Path(location)) == sha, 'prior evidence changed')
        require(original['qualification_inferred'] is False
            and original['protocol_sha256'] == digest(HERE / 'PROTOCOL_R9Z.md'), 'wrong protocol')
        status, events = read(outer / 'worker.status.json'), lines(outer / 'worker.events.jsonl')
        require(status == original['monitor'] and status['command'] == original['command'], 'monitor differs')
        children = lines(outer / 'worker.child_events.jsonl')
        result['parts']['monitor'] = y.monitor_facts(status, events)
        result['parts']['query_bindings'] = query_bindings(status, events)
        scores = []
        for path in (launch.ORACLE, y.xaudit.SROOT / 'fp32_incumbent_lmcache_workload_8192_v2',
                     launch.SCORE_EXTENSION / 'oracle'):
            checked(path)
            source, _receipt = y.xaudit.load_scores(path)
            scores.append(source)
        native = read(launch.NATIVE / 'reference.json')
        fixture, report = native['fixture'], read(acquisition / 'client_report.json')
        require(original['fixture_sha256'] == identity(fixture)
            and original['reference_manifest_sha256'] == manifests[str(launch.NATIVE)]
            and original['oracle_manifest_sha256'] == manifests[str(launch.ORACLE)], 'wrong reference')
        protocol = read(acquisition / 'protocol.json')
        require(protocol.get('schema') == 'r9x-incumbent/1' and protocol.get('connector') == 'lmcache'
            and protocol.get('mode') == 'timed' and protocol.get('fixture_sha256') == identity(fixture)
            and protocol.get('sampling') == sampling_kwargs('timed')
            and protocol.get('engine_config') == expected_config() and protocol.get('warm_ids') == WARM_IDS,
            'changed competent baseline semantics')
        ready = read(acquisition / 'ready.json')
        y.require_baseline_ready(report, ready)
        result['parts']['memory_policy'] = memory_policy_facts(ready)
        result['parts']['resolution'] = resolution_facts(ready,
            read(acquisition / 'gpu_budget_resolution.json'), report,
            read(acquisition / 'gpu_budget_protocol.json'), read(acquisition / 'evidence_buffering_protocol.json'))
        result['parts']['output'] = incumbent_output(fixture, report, scores)
        result['parts']['resources'] = semantics.incumbent_resource_facts(report,
            read(acquisition / 'worker_cleanup.json'), complete_receipt=(acquisition / 'complete_receipt.json').read_bytes(),
            lmcache_log=(acquisition / 'lmcache.log').read_text(errors='replace'))
        result['parts']['processes'] = y.xaudit.process_facts(acquisition, launch.ARM, children)
        result['parts']['evidence'] = y.independent.evidence_facts(read(acquisition / 'buffering_receipt.json'),
            y.bytes_loader(acquisition), arm=launch.ARM, report=report)
        timing, result['parts']['endpoints'] = y.timing_facts(acquisition, launch.ARM, report, attempt, events, children)
        result['parts']['gpu'] = gpu_facts(events, report)
        host = result['parts']['host'] = host_facts(events)
        result.update(timing=timing, host_peak_owned_rss_bytes=host['peak_owned_rss_bytes'],
            host_peak_monotonic_ns=host['peak_monotonic_ns'], frozen_sources=frozen,
            delivered_responses=len(report['rows']), scored_tokens=result['parts']['output']['scored_tokens'])
        for location, sha in manifests.items():
            require(checked(Path(location)) == sha, 'bound source changed')
        require(launch.freeze() == frozen, 'audit source changed')
        result['source_manifests'] = manifests
        result['failures'] = [name for name, part in result['parts'].items()
            if part.get('valid', part.get('monitor_valid', False)) is not True]
        result['qualified'] = not result['failures']
        if result['qualified']:
            result['decision'] = ('COMPETENT_BASELINE_FITS_OBSERVED_BUDGET'
                if result['parts']['gpu']['within_observed_envelope'] else 'SELECTED_POINT_EXCEEDS_OBSERVED_BUDGET')
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, OverflowError) as exc:
        result['failures'].append(repr(exc))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    require(args.out.absolute() == args.out.resolve() and args.out.parent == launch.ROOT
        and not args.out.is_symlink(), 'fresh canonical R9-Z audit root required')
    import torch
    torch.set_num_threads(1)
    frozen = launch.freeze()
    out = capture(args.out, extra=launch.sources())
    result = reduce_capture(args.capture, frozen)
    try:
        require(launch.freeze() == frozen, 'reader drift')
        launch.source_bound(out, frozen)
    except (OSError, ValueError, TypeError) as exc:
        result['qualified'] = False
        result['decision'] = 'UNEVALUATED'
        result['failures'].append(repr(exc))
    write_json(out / 'reduction.json', result)
    seal(out)
    print(json.dumps({key: result.get(key) for key in ('qualified', 'failures', 'decision')}))
    return 0 if result['qualified'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
