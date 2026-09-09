"""Independent raw R9-Y cell and two-arm comparison; no legacy timing imports."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evidence_buffering import run as launch
from evidence_buffering import reduce as independent
from small_matched import audit as xaudit
from small_matched import reduce as semantics
from fleet_common import capture, digest, identity, seal, verify, write_json
from resource_lifecycle.audit import monitor_facts

read, require, lines = launch.read, launch.require, xaudit.lines
POLICY = 'r9y-client-evidence-buffering/1'
LIMIT = 512 * 2**20


def safe_path(value, parent):
    require(isinstance(value, (str, Path)), 'missing evidence path')
    path = Path(value)
    require(not path.is_symlink() and path.absolute() == path.resolve()
        and path.parent == parent and path.is_dir(), 'noncanonical/foreign capture')
    return path


def bytes_loader(root):
    root = root.resolve()
    def load(name):
        require(type(name) is str and bool(name) and '\\' not in name and '\x00' not in name
            and not Path(name).is_absolute() and Path(name).as_posix() == name
            and all(part not in ('.', '..') for part in Path(name).parts), 'unsafe evidence file')
        path = root / name
        require(path.resolve().is_relative_to(root) and not path.is_symlink(), 'escaping evidence file')
        return path.read_bytes()
    return load


def one(rows, event, *, field='event'):
    selected = [row for row in rows if row.get(field) == event]
    require(len(selected) == 1, 'missing/duplicate actual event: ' + event)
    return selected[0]


def require_baseline_ready(report, ready):
    require(report.get('server_info') == ready, 'actual baseline ready differs from report')
    xaudit.require_named_observer(ready)
    compilation = ready['resolved']['compilation_config']
    require("'mode': <CompilationMode.VLLM_COMPILE: 3>" in compilation
        and "'backend': 'inductor'" in compilation and 'CUDAGraphMode.FULL_AND_PIECEWISE' in compilation,
        'normal compiled baseline backend not active')
    return True


def timing_facts(acquisition, arm, report, attempt, monitor_events, child_events):
    """Bind both new endpoints to actual separate buffered/durable journals.

    X's per-arm round scopes differ; they are only ordering bounds here, never
    kernel-equivalent measurements. No timestamp is replaced by flush time.
    """
    episode = read(acquisition / 'episode.json')
    begin, end = episode['started_monotonic_ns'], episode['ended_monotonic_ns']
    service, durable = report['service_complete'], report['evidence_durable']
    start, service_end = service['started_monotonic_ns'], service['ended_monotonic_ns']
    durable_end = durable['monotonic_ns']
    journal = lines(acquisition / 'client_evidence.jsonl')
    def child(event):
        stamp = one(child_events, event)['monotonic_ns']
        require(type(stamp) is int, 'invalid actual child stamp')
        return stamp
    service_marker = one(child_events, 'service_complete')
    sink = read(acquisition / 'buffering_receipt.json')
    require(service_marker.get('service_complete_ns') == service_end
        and service_end <= service_marker['monotonic_ns'] <= sink['flush_started_ns']
        <= sink['flush_ended_ns'] <= durable_end,
        'actual service marker differs from declared endpoint')
    require(one(monitor_events, 'monitor_start')['boot_id'] == attempt['clock_boot_id'], 'clock boot differs')
    if arm == 'djinn_park':
        require(episode.get('completed') is True, 'incomplete public process episode')
        require(report['cohort_started_ns'] == start and report['cohort_ended_ns'] == durable_end,
            'legacy public endpoint is not evidence-durable')
        starts = one(journal, 'cohort_start')
        ending = one(lines(acquisition / 'client_events.jsonl'), 'cohort_end')
        require(starts['cohort_started_ns'] == ending['cohort_started_ns'] == start
            and ending['cohort_ended_ns'] == durable_end and ending['cohort_s'] == report['cohort_s'],
            'raw public start/durable journals differ')
        rounds = report['round_timings']
        require([row['visit'] for row in rounds] == [0, 1]
            and [row.get('timing') for row in journal if row.get('event') == 'round'] == rounds,
            'public immediate round observations differ')
        bounds = [(row['ready_ns'], row['observation_ended_ns']) for row in rounds]
        require(attempt['started_ns'] <= begin <= child('public_worker_started') <= start
            <= child('public_cohort_begin') <= bounds[0][0], 'public launch/start markers differ')
        require(durable_end <= child('public_cohort_end') <= child('worker_shutdown_requested')
            <= child('public_worker_body_end') <= end <= child('public_worker_exit'),
            'public flush/shutdown/actual exit ordering differs')
        require(child('public_client_exit') <= end, 'episode excludes actual client exit')
        require(sink['flush_ended_ns'] <= child('public_evidence_durable') <= durable_end,
            'public evidence-durable marker does not follow actual flush')
        durable_duration = report['cohort_s']
    else:
        require(all(type(episode.get(key)) is int and episode[key] == 0
            for key in ('client_exitcode', 'worker_exitcode')), 'incomplete baseline episode')
        require(read(acquisition / 'episode_started.json')['started_monotonic_ns'] == begin
            == read(acquisition / 'setup.json')['started_monotonic_ns'], 'actual baseline launch stamps differ')
        exits = read(acquisition / 'exit.json')
        for role in ('worker', 'client'):
            require(episode[role + '_pid'] == read(acquisition / (role + '_identity.json'))['pid']
                and episode[role + '_exitcode'] == exits[role], 'baseline process identity differs')
        cohort = report['complete_cohort']
        require(cohort['started_monotonic_ns'] == start and cohort['ended_monotonic_ns'] == durable_end,
            'legacy baseline endpoint is not evidence-durable')
        bounds = []
        for visit, phase in enumerate(('visit0', 'visit1')):
            rows = [row for row in report['rows'] if row['visit'] == visit]
            require(len(rows) == 80, 'incomplete baseline round')
            first, last = rows[0]['batch_submitted_at'], rows[0]['batch_response_at']
            require(all(row['batch_submitted_at'] == first and row['batch_response_at'] == last for row in rows),
                'baseline shared ready-batch stamps differ')
            bounds.append((round(first * 1e9), round(last * 1e9)))
            observations = report['phase_observations'][phase]
            wanted = {'phase_submitted': dict(phase=phase, visit=visit,
                requests=[dict(id=row['id'], prompt_ids=row['submitted_prompt_ids']) for row in rows], skipped=[]),
                'phase_response': dict(phase=phase, rows=rows, batch_s=observations['batch_s']),
                'phase_observations': dict(phase=phase, **observations)}
            for kind, value in wanted.items():
                matches = [row for row in journal if row.get('kind') == kind and row.get('phase') == phase]
                require(matches == [dict(kind=kind, **value)], 'baseline immediate client phase journal differs')
        require(attempt['started_ns'] <= begin <= child('worker_ready') <= start
            <= child('cohort_started') <= bounds[0][0], 'baseline actual start markers differ')
        require(sink['flush_ended_ns'] <= child('cohort_receipt_durable') <= durable_end <= child('shutdown_requested')
            <= child('worker_shutdown_receipt') <= end <= child('worker_exit_observed'),
            'baseline flush/shutdown/actual exit ordering differs')
        require(child('client_exit_observed') <= end, 'episode excludes actual baseline client exit')
        durable_duration = cohort['duration_s']
        require(math.isclose(episode['duration_s'], (end - begin) / 1e9, rel_tol=0, abs_tol=1e-8),
            'baseline episode duration differs')
    timing = dict(process_started_ns=begin, cohort_started_ns=start,
        round0_started_ns=bounds[0][0], round0_ended_ns=bounds[0][1],
        round1_started_ns=bounds[1][0], round1_ended_ns=bounds[1][1],
        service_completed_ns=service_end, evidence_durable_ns=durable_end, exit_observed_ns=end,
        service_s=service['duration_s'], durable_s=durable_duration, episode_s=(end - begin) / 1e9,
        clock_host=attempt['clock_host'], clock_boot_id=attempt['clock_boot_id'], timings_reused_from=None)
    facts = independent.endpoint_facts(timing)
    require(facts['valid'], 'new endpoint ordering/arithmetic failed: ' + repr(facts['errors']))
    facts['raw_client_and_process_markers_bound'] = True
    return timing, facts


def reduce_capture(outer, frozen):
    result = dict(schema='r9y-cell-audit/1', qualified=False, source_manifests_verified=False,
        source_capture=str(outer), scientific_verdict='NARROW', parts={}, failures=[],
        measurement_policy=POLICY, buffer_limit_bytes=LIMIT)
    tracked = {}
    def checked(path):
        verify(path)
        sha = digest(path / 'manifest.json')
        key = str(path.resolve())
        require(key not in tracked or tracked[key] == sha, 'capture changed while checking')
        tracked[key] = sha
        return sha
    try:
        outer = safe_path(outer, launch.ROOT)
        acquired = outer / 'acquisition'
        for path in (outer, acquired, launch.NATIVE, launch.ORACLE, launch.SCORE_EXTENSION):
            checked(path)
        original, attempt = read(outer / 'result.json'), read(outer / 'attempt.json')
        report = read(acquired / 'client_report.json')
        arm = original['arm']
        require(arm in launch.ARMS and original['packet'] == attempt['packet'] == 'R9-Y'
            and original['stage'] == attempt['arm'] == arm, 'packet/arm identity differs')
        result.update(arm=arm, frozen_sources=frozen, source_manifest_sha256=tracked[str(outer)])
        require(original['frozen_sources'] == frozen and attempt['source_lock_sha256'] == identity(frozen),
            'Y requires unchanged acquisition and reader source identity')
        launch.source_bound(outer, frozen)
        require(read(outer / 'source_check.json') == {'unchanged': True, 'changed': []}
            and not (outer / 'failure.json').exists() and not (acquired / 'buffering_failure.json').exists(),
            'failed or drifted acquisition')
        require(attempt['capture_id'] == attempt['run_id'] == outer.name and attempt['command'] == original['command']
            and attempt.get('timings_reused_from', 'missing') is None, 'new capture/command identity differs')
        cpu_path = Path(original['cpu_gate']['capture'])
        require(launch.cpu_gate(cpu_path, frozen) == original['cpu_gate'], 'CPU gate differs')
        checked(cpu_path)
        actual_prior = launch.prior_x()
        require(actual_prior == original['prerequisites'] == read(outer / 'prerequisites.json')
            == read(cpu_path / 'prerequisites.json') == read(cpu_path / 'result.json')['prerequisites'],
            'independently recomputed prerequisite/score-extension parent differs')
        for location, sha in actual_prior['evidence'].items():
            require(checked(Path(location)) == sha, 'prerequisite bound seal differs')
        require(actual_prior['extension_parent_sha256'] == tracked[str(launch.SCORE_EXTENSION)],
            'score-extension parent differs from independent qualified prerequisite')
        result['prerequisites_revalidated'] = actual_prior
        require(original['qualification_inferred'] is False and original['prerequisites']['qualified'] is True
            and original['protocol_sha256'] == digest(HERE / 'PROTOCOL_R9Y.md'), 'wrong protocol/prerequisite')
        if arm != 'djinn_park':
            require(launch.previous_gate(Path(original['prerequisite']['audit']), arm, frozen) == original['prerequisite'],
                'prior Djinn qualification differs')
        status, events = read(outer / 'worker.status.json'), lines(outer / 'worker.events.jsonl')
        children = lines(outer / 'worker.child_events.jsonl')
        require(status == original['monitor'] and status.get('command') == original['command'], 'monitor source differs')
        result['parts']['monitor'] = monitor_facts(status, events)
        score_sources, receipts = [], []
        roots = [launch.ORACLE, launch.SCORE_EXTENSION / 'oracle']
        if arm != 'djinn_park':
            roots.insert(1, xaudit.SROOT / ('fp32_' + arm + '_workload_8192_v2'))
        for path in roots:
            source, receipt = xaudit.load_scores(path)
            checked(path)
            score_sources.append(source)
            receipts.append(receipt)
        native = read(launch.NATIVE / 'reference.json')
        fixture = native['fixture']
        require(original['fixture_sha256'] == identity(fixture)
            and original['reference_manifest_sha256'] == tracked[str(launch.NATIVE)]
            and original['oracle_manifest_sha256'] == tracked[str(launch.ORACLE)], 'reference/fixture binding differs')
        protocol = read(acquired / 'protocol.json')
        buffering = read(acquired / 'evidence_buffering_protocol.json')
        require(buffering.get('client_byte_limit') == LIMIT, 'buffer byte policy differs')
        if arm == 'djinn_park':
            require(protocol.get('schema') == 'r9x-public-protocol/1' and protocol.get('arm') == arm
                and protocol.get('offered_calls') == [f's{i:03d}_v{v}' for v in (0, 1) for i in range(80)]
                and protocol.get('warmup_ids') == [23, 42, 87, 99] * 8
                and protocol.get('projection') == 'qwen2_last_position_v1', 'public serving policy differs')
            final, executions, shutdown = (read(acquired / name) for name in
                ('worker_final.json', 'execution_receipts.json', 'shutdown/result.json'))
            result['parts']['output'] = semantics.public_output_facts(report, xaudit.loader(acquired), native,
                xaudit.loader(launch.NATIVE), score_sources, read(acquired / 'input.json'), oracle_lineage=xaudit.oracle_lineage())
            result['parts']['lifecycle'] = semantics.public_lifecycle_facts(report, final,
                read(acquired / 'cohort_worker.json'), executions, terminal_shutdown=shutdown)
            result['parts']['execution'] = semantics.public_execution_facts(report, executions, final)
            result['parts']['shutdown'] = semantics.public_shutdown_facts(shutdown, report)
            result['parts']['owner_files'] = xaudit.owner_files_bound(acquired, report, shutdown)
        else:
            from r9s_incumbent import engine_config, sampling_kwargs, WARM_IDS
            require(protocol.get('schema') == 'r9x-incumbent/1' and protocol.get('connector') == 'lmcache'
                and protocol.get('mode') == 'timed' and protocol.get('fixture_sha256') == identity(fixture)
                and protocol.get('sampling') == sampling_kwargs('timed') and protocol.get('engine_config') == engine_config()
                and protocol.get('warm_ids') == WARM_IDS, 'baseline serving policy differs')
            require_baseline_ready(report, read(acquired / 'ready.json'))
            result['parts']['output'] = semantics.incumbent_facts(fixture, report, score_sources, oracle_lineage=xaudit.oracle_lineage())
            result['parts']['resources'] = semantics.incumbent_resource_facts(report, read(acquired / 'worker_cleanup.json'),
                complete_receipt=(acquired / 'complete_receipt.json').read_bytes(),
                lmcache_log=(acquired / 'lmcache.log').read_text(errors='replace'))
        result['parts']['processes'] = xaudit.process_facts(acquired, arm, children)
        result['parts']['evidence'] = independent.evidence_facts(read(acquired / 'buffering_receipt.json'),
            bytes_loader(acquired), arm=arm, report=report)
        timing, result['parts']['endpoints'] = timing_facts(acquired, arm, report, attempt, events, children)
        for location, sha in tracked.items():
            verify(Path(location))
            require(digest(Path(location) / 'manifest.json') == sha, 'bound evidence changed during audit')
        require(launch.freeze() == frozen, 'audit source drift')
        host = [event for event in events if event.get('event') == 'host_sample']
        result.update(source_manifests_verified=True, source_manifests=tracked, score_sources=receipts,
            capture_id=outer.name, run_id=attempt['run_id'], attempt=attempt, timing=timing,
            capture_manifest_sha256=tracked[str(outer)], source_lock_sha256=identity(frozen),
            fixture_sha256=identity(fixture), oracle_lineage_sha256=xaudit.oracle_lineage(),
            numerical_policy=xaudit.NUMERICAL_POLICY, device_identity=attempt['device_identity'],
            complete_sessions=80 if len(report['rows']) == 160 else 0, delivered_responses=len(report['rows']),
            scored_tokens=result['parts']['output']['scored_tokens'],
            host_peak_owned_rss_bytes=max(row['rss_sum_bytes'] for row in host),
            minimum_host_available_bytes=min(row['host_mem_available_bytes'] for row in host),
            host_scope='whole monitored-run simultaneous owned-process RSS sum, not unique physical/pinned memory')
        result['failures'] = [name for name, part in result['parts'].items()
            if part.get('valid', part.get('monitor_valid', False)) is not True]
        result['qualified'] = not result['failures']
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, OverflowError) as exc:
        result['failures'].append(repr(exc))
        result['qualified'] = False
    return result


def compare_audits(paths, frozen):
    result = dict(schema='r9y-sealed-comparison/1', qualified=False, cells=[], attempts=[],
        scientific_verdict='NARROW', errors=[], ratios=None)
    try:
        require(len(paths) == 2, 'exactly two fresh Y audits required')
        for arm, path in zip(launch.ARMS, paths, strict=True):
            path = safe_path(path, launch.ROOT)
            verify(path)
            launch.source_bound(path, frozen)
            recorded = read(path / 'reduction.json')
            require(recorded.get('schema') == 'r9y-cell-audit/1' and recorded.get('arm') == arm
                and recorded.get('qualified') is True and recorded.get('frozen_sources') == frozen, 'unqualified/mixed audit')
            actual = reduce_capture(Path(recorded['source_capture']), frozen)
            require(actual == recorded, 'recomputed raw audit differs from recorded audit')
            actual['audit_manifest_sha256'] = digest(path / 'manifest.json')
            result['cells'].append(actual)
            result['attempts'].append(actual['attempt'])
        compared = independent.complete_block(result['cells'], result['attempts'])
        require(compared['valid'], 'pair does not qualify: ' + repr(compared['errors']))
        result.update(qualified=True, ratios=compared['ratios'], comparison=compared)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, OverflowError) as exc:
        result['errors'].append(repr(exc))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('cell', 'compare'))
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--audits', nargs=2, type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if (args.stage == 'cell' and (args.capture is None or args.audits is not None)) or (
            args.stage == 'compare' and (args.audits is None or args.capture is not None)):
        parser.error('cell needs only --capture; compare needs only --audits')
    require(args.out.resolve().parent == launch.ROOT and not args.out.is_symlink(), 'fresh selected Y audit root required')
    import torch
    torch.set_num_threads(1)
    frozen = launch.freeze()
    out = capture(args.out.resolve(), extra=launch.sources())
    if args.stage == 'cell':
        result = reduce_capture(args.capture.resolve(), frozen)
        filename = 'reduction.json'
    else:
        result = compare_audits([path.resolve() for path in args.audits], frozen)
        filename = 'comparison.json'
    try:
        require(launch.freeze() == frozen, 'current audit source changed')
        launch.source_bound(out, frozen)
    except (OSError, ValueError, TypeError) as exc:
        result['qualified'] = False
        result.setdefault('failures', []).append(repr(exc))
        result['ratios'] = None
    write_json(out / filename, result)
    seal(out)
    print(json.dumps({key: result.get(key) for key in ('qualified', 'arm', 'failures', 'errors', 'ratios')}))
    return 0 if result['qualified'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
