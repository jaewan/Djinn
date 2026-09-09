"""Bind the independent R9-X reducer to complete immutable acquisition sources."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FLEET = HERE.parent
sys.path[:0] = [str(HERE), str(FLEET)]
import torch
from fleet_common import REPO, capture, digest, identity, seal, verify, write_json
from small_matched import reduce as independent
from small_matched import run as launch
from resource_lifecycle.audit import monitor_facts
from r9s_histories import extract_reference
from r9s_oracle import canonical_histories, reference_contract
from r9s_stage_gate import oracle_gate

NATIVE, ORACLE = launch.NATIVE, launch.ORACLE
SROOT = REPO / 'artifacts/resubmission/20260908_r9s'
NUMERICAL_POLICY = 'r9s-full-projection-fp32-0.05nat'


def require(value, message):
    if not value:
        raise ValueError(message)


read = launch.read


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def loader(root):
    def load(name):
        require(type(name) is str and name not in ('.', '..') and Path(name).name == name,
                'unsafe capture-local tensor')
        require((root / name).resolve().is_relative_to(root.resolve()), 'escaping tensor path')
        return torch.load(root / name, map_location='cpu', weights_only=True)
    return load


def oracle_lineage():
    return identity({'contract': reference_contract('full'),
        'scorer_sha256': digest(FLEET / 'r9s_oracle.py'),
        'history_binding_sha256': digest(FLEET / 'r9s_histories.py')})


def load_scores(root):
    root = root.resolve()
    verify(root)
    original, scores, environment = [read(root / name) for name in ('input.json', 'scores.json', 'environment.json')]
    from small_matched.lineage import check_source_subset, S_SOURCES
    source_manifest = read(root / 'source_manifest.json')
    source_receipt = check_source_subset(root, source_manifest, S_SOURCES)
    # The scorer's input digest refers to the original captured bytes, not
    # necessarily to the pretty-printed JSON in input.json.
    matched = [row for row in source_manifest['files'] if row.get('sha256') == scores.get('input_file_sha256')]
    require(len(matched) == 1, 'oracle original input copy is missing or ambiguous')
    original_copy = root / matched[0]['file']
    require(original_copy.resolve().is_relative_to(root) and digest(original_copy) == scores['input_file_sha256']
        and read(original_copy) == original, 'oracle input differs from original captured bytes')
    require(not (root / 'failure.json').exists(), 'failed oracle cannot supply scores')
    checked = oracle_gate({'rows': canonical_histories(original)}, scores, original, environment)
    require(checked['qualified'] and scores['reference'] == reference_contract('full'), 'unqualified oracle')
    return {'histories': original, 'scores': scores, 'oracle_lineage_sha256': oracle_lineage()}, {
        'capture': str(root), 'manifest_sha256': digest(root / 'manifest.json'),
        'score_sha256': digest(root / 'scores.json'), 'input_sha256': digest(root / 'input.json'),
        'source_revalidated': True, 'source_receipt': source_receipt,
        'scope': 'source-bound score evidence, never timing'}


def require_named_observer(ready):
    """The revised baseline uses its supported mixin, never pickle fallback."""
    expected = 'small_matched.incumbent.R9XWorkerObservation'
    resolved, observation = ready.get('resolved', {}), ready.get('observation', {})
    require(resolved.get('worker_extension_cls') == observation.get('worker_extension_cls') == expected
        and observation.get('rpc_method') == 'r9x_allocator_observation'
        and resolved.get('allow_insecure_serialization') is False
        and observation.get('allow_insecure_serialization') is False,
        'named baseline observation or safe serialization policy did not resolve')
    return True


def owner_files_bound(acquisition, report, shutdown):
    owners = {}
    for row in shutdown.get('owner_observations', []):
        import re
        name = row.get('file')
        require(type(name) is str and re.fullmatch(r'owners/[0-9]{4}\.json', name), 'unsafe owner snapshot')
        observed = read(acquisition / 'shutdown' / name)
        stamp = row.get('monotonic_ns')
        require(stamp not in owners and observed.get('monotonic_ns') == stamp, 'duplicate/mismatched owner snapshot')
        owners[stamp] = observed
    require(bool(owners), 'no original owner snapshots')
    offered = [o.get('resource_gate', {}).get('shutdown') for o in report.get('observations', {}).values()]
    offered.extend(shutdown.get(k) for k in ('owners_before_stop', 'owners_after_stop', 'owners_after_loop'))
    require(all(type(o) is dict and o == owners.get(o.get('monotonic_ns')) for o in offered),
            'summary owner observation differs from raw file')
    return {'valid': True, 'raw_owner_snapshots': len(owners)}


def process_facts(acquisition, arm, child_events):
    exits = read(acquisition / 'exit.json')
    require(all(type(exits.get(k)) is int and exits[k] == 0 for k in ('worker', 'client')),
            'managed process did not exit0')
    require(not exits.get('failure') and not exits.get('cleanup_errors') and not (acquisition / 'failure.json').exists(),
            'recorded driver/cleanup failure')
    if arm == 'djinn_park':
        for role in ('worker', 'client'):
            rows = [r for r in child_events if r.get('event') == f'public_{role}_exit']
            require(len(rows) == 1 and rows[0].get('returncode') == 0
                and rows[0].get(role + '_pid') == exits['identities'][role]['pid'], 'public waitpid not bound')
    else:
        managed = read(acquisition / 'owned_cleanup.json')['managed']
        require([r['role'] for r in managed] == ['worker', 'client'] and all(
            r.get('returncode_before') == r.get('returncode') == 0 and r.get('signals') == [] for r in managed),
            'forced direct-child cleanup cannot qualify a successful episode')
        for role in ('worker', 'client'):
            rows = [r for r in child_events if r.get('event') == f'{role}_exit_observed']
            own = read(acquisition / (role + '_identity.json'))
            require(len(rows) == 1 and rows[0].get('returncode') == 0 and rows[0].get('pid_observed') == own['pid'],
                    'incumbent waitpid not bound')
    return {'valid': True, 'actual_exits': exits}


def timing_facts(acquisition, arm, report, attempt, status, events, *, child_events=None):
    episode = read(acquisition / 'episode.json')
    if arm == 'djinn_park':
        require(episode.get('completed') is True, 'incomplete public episode')
    else:
        require(all(type(episode.get(k)) is int and episode[k] == 0 for k in ('client_exitcode', 'worker_exitcode')),
                'incomplete incumbent episode')
        require(read(acquisition / 'episode_started.json').get('started_monotonic_ns') == episode['started_monotonic_ns'],
                'incumbent episode start differs from actual launch receipt')
        require(read(acquisition / 'setup.json').get('started_monotonic_ns') == episode['started_monotonic_ns'],
                'incumbent setup launch stamp differs')
        exits = read(acquisition / 'exit.json')
        for role in ('worker', 'client'):
            require(episode.get(role + '_pid') == read(acquisition / (role + '_identity.json'))['pid']
                and episode.get(role + '_exitcode') == exits[role], 'incumbent episode identity/exit differs')
    begin, end = episode['started_monotonic_ns'], episode['ended_monotonic_ns']
    if arm == 'djinn_park':
        started, ended, duration = report['cohort_started_ns'], report['cohort_ended_ns'], report['cohort_s']
        rows = report['round_timings']
        journal = lines(acquisition / 'client_events.jsonl')
        # Journal contains the original same-host stamps, not an abridged timing.
        starts = [r for r in journal if r.get('event') == 'cohort_start']
        ends = [r for r in journal if r.get('event') == 'cohort_end']
        require(len(starts) == len(ends) == 1 and starts[0]['cohort_started_ns'] == started
            and ends[0]['cohort_ended_ns'] == ended and ends[0]['cohort_s'] == duration, 'public timing journal mismatch')
        recorded_rounds = [r.get('timing') for r in journal if r.get('event') == 'round']
        require(recorded_rounds == rows and [r['visit'] for r in rows] == [0, 1], 'public round journals differ')
        round_brackets = [(r['ready_ns'], r['observation_ended_ns']) for r in rows]
    else:
        cohort = report['complete_cohort']
        started, ended, duration = (cohort[k] for k in ('started_monotonic_ns', 'ended_monotonic_ns', 'duration_s'))
        rows = report['rows']
        # Native raw timestamps are seconds from time.monotonic(). Conversion
        # to integer ns retains observation precision, not extra accuracy.
        round_brackets = []
        for visit in (0, 1):
            actual = [r for r in rows if r['visit'] == visit]
            require(len(actual) == 80, 'incomplete timed baseline batch')
            first, last = actual[0]['batch_submitted_at'], actual[0]['batch_response_at']
            require(all(r['batch_submitted_at'] == first and r['batch_response_at'] == last for r in actual),
                    'baseline batch stamps differ')
            round_brackets.append((round(first * 1e9), round(last * 1e9)))
        # The original phase journal is the observation of offered and completed work.
        journal = lines(acquisition / 'events.jsonl')
        for phase, visit in (('visit0', 0), ('visit1', 1)):
            selected = [r for r in rows if r['phase'] == phase]
            observations = report['phase_observations'][phase]
            wanted = {'phase_submitted': {'phase': phase, 'visit': visit,
                'requests': [{'id': r['id'], 'prompt_ids': r['submitted_prompt_ids']} for r in selected], 'skipped': []},
                'phase_response': {'phase': phase, 'rows': selected, 'batch_s': observations['batch_s']},
                'phase_observations': {'phase': phase, **observations}}
            for kind, value in wanted.items():
                matches = [r for r in journal if r.get('kind') == kind and r.get('phase') == phase]
                require(matches == [dict(kind=kind, **value)], 'baseline original phase journal mismatch')
    require([r for r in events if r.get('event') == 'monitor_start'][0]['boot_id'] == attempt['clock_boot_id'],
            'clock boot identity differs')
    timing = dict(process_started_ns=begin, cohort_started_ns=started, cohort_ended_ns=ended,
        round0_started_ns=round_brackets[0][0], round0_ended_ns=round_brackets[0][1],
        round1_started_ns=round_brackets[1][0], round1_ended_ns=round_brackets[1][1],
        exit_observed_ns=end, final_observed_ns=end, cohort_s=duration, episode_s=(end - begin) / 1e9,
        clock_host=attempt['clock_host'], clock_boot_id=attempt['clock_boot_id'], timings_reused_from=None)
    reduction = independent.endpoint_facts(timing)
    require(reduction['valid'], 'timing bracket invalid: ' + repr(reduction['errors']))
    if arm != 'djinn_park':
        require(type(episode.get('duration_s')) in (int, float) and math.isclose(
            episode['duration_s'], timing['episode_s'], rel_tol=0, abs_tol=1e-8), 'episode duration differs')
    if child_events is not None:
        def stamp(event):
            matches = [r for r in child_events if r.get('event') == event]
            require(len(matches) == 1 and type(matches[0].get('monotonic_ns')) is int,
                    'missing/duplicate actual child event: ' + event)
            return matches[0]['monotonic_ns']
        if arm == 'djinn_park':
            require(attempt['started_ns'] <= begin <= stamp('public_worker_started') <= started
                <= stamp('public_cohort_begin') <= round_brackets[0][0], 'public start markers disagree')
            require(ended <= stamp('public_cohort_end') <= stamp('worker_shutdown_requested')
                <= stamp('public_worker_body_end') <= end <= stamp('public_worker_exit'),
                'public cohort/shutdown/exit markers disagree')
            require(stamp('public_client_exit') <= end, 'public wait occurred before actual client exit')
        else:
            require(attempt['started_ns'] <= begin <= stamp('worker_ready') <= started
                <= stamp('cohort_started') <= round_brackets[0][0], 'incumbent start markers disagree')
            require(round_brackets[1][1] <= stamp('cohort_receipt_durable') <= ended
                <= stamp('shutdown_requested') <= stamp('worker_shutdown_receipt')
                <= end <= stamp('worker_exit_observed'), 'incumbent cohort/shutdown/exit markers disagree')
            require(stamp('client_exit_observed') <= end, 'incumbent wait preceded client exit')
        reduction['raw_child_event_brackets_bound'] = True
    return timing, reduction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--extra-oracle', type=Path, action='append', default=[])
    parser.add_argument('--auditor-cpu-gate', type=Path,
        help='separate passing current CPU freeze for an audit-only revision of an unchanged acquisition')
    args = parser.parse_args()
    torch.set_num_threads(1)
    outer = args.capture.resolve()
    out = capture(args.out.resolve(), extra=launch.sources())
    result = {'schema': 'r9x-cell-audit/1', 'qualified': False, 'source_manifests_verified': False,
              'source_capture': str(outer), 'scientific_verdict': 'NARROW', 'parts': {}, 'failures': []}
    tracked = {}
    try:
        require(outer.parent == launch.ROOT, 'new selected R9-X capture required')
        acquisition = outer / 'acquisition'
        for root in (outer, acquisition, NATIVE, ORACLE):
            verify(root)
            tracked[str(root)] = digest(root / 'manifest.json')
        selected, attempt, report = read(outer / 'result.json'), read(outer / 'attempt.json'), read(acquisition / 'client_report.json')
        arm, acquisition_frozen = selected['arm'], selected['frozen_sources']
        frozen = launch.freeze()
        compatibility = launch.source_compatibility(acquisition_frozen, frozen, acquisition_arm=arm)
        result.update(arm=arm, frozen_sources=frozen, acquisition_frozen_sources=acquisition_frozen,
            source_compatibility=compatibility, source_manifest_sha256=tracked[str(outer)])
        require(arm in launch.ARMS and selected['stage'] == arm and attempt['arm'] == arm, 'arm identity differs')
        require(attempt.get('capture_id') == attempt.get('run_id') == outer.name
            and attempt.get('source_lock_sha256') == identity(acquisition_frozen)
            and attempt.get('command') == selected.get('command')
            and attempt.get('timings_reused_from', 'missing') is None, 'attempt is not bound to this new capture')
        require(read(outer / 'source_check.json') == {'unchanged': True, 'changed': []}
            and not (outer / 'failure.json').exists(), 'acquisition source drift or failure')
        launch.source_bound(outer, acquisition_frozen)
        launch.runner_body_unchanged(outer)
        launch.source_bound(out, frozen)
        cpu = launch.cpu_gate(Path(selected['cpu_gate']['capture']), acquisition_frozen)
        require(cpu == selected['cpu_gate'], 'CPU seal differs')
        if compatibility['changed_verification_paths'] or compatibility.get('nonexecuted_baseline_revision'):
            require(args.auditor_cpu_gate is not None, 'changed auditor needs a separate executed CPU gate')
        if args.auditor_cpu_gate is not None:
            result['auditor_cpu_gate'] = launch.cpu_gate(args.auditor_cpu_gate, frozen)
        else:
            result['auditor_cpu_gate'] = cpu
        if arm != 'djinn_park':
            require(launch.previous_gate(Path(selected['prerequisite']['audit']), arm, frozen) == selected['prerequisite'],
                    'predecessor changed')
        require(selected.get('qualification_inferred') is False and selected.get('prerequisites', {}).get('qualified') is True,
                'acquisition skipped independent prerequisite')
        status, events, child_events = read(outer / 'worker.status.json'), lines(outer / 'worker.events.jsonl'), lines(outer / 'worker.child_events.jsonl')
        require(status == selected['monitor'], 'outer monitor summary differs')
        result['parts']['monitor'] = monitor_facts(status, events)
        report_sources, score_receipts = [], []
        roots = [ORACLE]
        if arm != 'djinn_park':
            roots.append(SROOT / ('fp32_' + arm + '_workload_8192_v2'))
        roots += args.extra_oracle
        for root in dict.fromkeys(roots):
            scores, receipt = load_scores(root)
            report_sources.append(scores)
            score_receipts.append(receipt)
            tracked[str(root.resolve())] = receipt['manifest_sha256']
        native = read(NATIVE / 'reference.json')
        fixture = native['fixture']
        require(selected['fixture_sha256'] == identity(fixture) and selected['reference_manifest_sha256'] == tracked[str(NATIVE)]
            and selected['oracle_manifest_sha256'] == tracked[str(ORACLE)], 'fixture/reference binding differs')
        if arm == 'djinn_park':
            protocol = read(acquisition / 'protocol.json')
            require(protocol.get('schema') == 'r9x-public-protocol/1' and protocol.get('arm') == arm
                and protocol.get('offered_calls') == [f's{i:03d}_v{v}' for v in (0, 1) for i in range(80)]
                and protocol.get('warmup_ids') == [23, 42, 87, 99] * 8
                and protocol.get('projection') == 'qwen2_last_position_v1', 'wrong public protocol')
            final = read(acquisition / 'worker_final.json')
            receipts = read(acquisition / 'execution_receipts.json')
            shutdown = read(acquisition / 'shutdown/result.json')
            result['parts']['output'] = independent.public_output_facts(report, loader(acquisition), native,
                loader(NATIVE), report_sources, read(acquisition / 'input.json'), oracle_lineage=oracle_lineage())
            result['parts']['lifecycle'] = independent.public_lifecycle_facts(report, final,
                read(acquisition / 'cohort_worker.json'), receipts, terminal_shutdown=shutdown)
            result['parts']['execution'] = independent.public_execution_facts(report, receipts, final)
            result['parts']['shutdown'] = independent.public_shutdown_facts(shutdown, report)
            result['parts']['owner_files'] = owner_files_bound(acquisition, report, shutdown)
        else:
            from r9s_incumbent import engine_config, sampling_kwargs, WARM_IDS
            protocol = read(acquisition / 'protocol.json')
            require(protocol.get('schema') == 'r9x-incumbent/1'
                and protocol.get('connector') == arm.removeprefix('incumbent_')
                and protocol.get('mode') == 'timed' and protocol.get('fixture_sha256') == identity(fixture)
                and protocol.get('sampling') == sampling_kwargs('timed')
                and protocol.get('engine_config') == engine_config() and protocol.get('warm_ids') == WARM_IDS,
                'wrong incumbent protocol/sampling/fixture')
            require(report.get('server_info') == read(acquisition / 'ready.json'), 'actual ready differs from report')
            require_named_observer(report['server_info'])
            compilation = report['server_info']['resolved']['compilation_config']
            require("'mode': <CompilationMode.VLLM_COMPILE: 3>" in compilation
                and "'backend': 'inductor'" in compilation and 'CUDAGraphMode.FULL_AND_PIECEWISE' in compilation,
                'normal compiled baseline backend not active')
            result['parts']['output'] = independent.incumbent_facts(fixture, report, report_sources, oracle_lineage=oracle_lineage())
            result['parts']['resources'] = independent.incumbent_resource_facts(report, read(acquisition / 'worker_cleanup.json'),
                complete_receipt=(acquisition / 'complete_receipt.json').read_bytes(),
                lmcache_log=(acquisition / 'lmcache.log').read_text(errors='replace') if arm == 'incumbent_lmcache' else '')
        result['parts']['processes'] = process_facts(acquisition, arm, child_events)
        timing, result['parts']['endpoints'] = timing_facts(acquisition, arm, report, attempt, status, events,
                                                        child_events=child_events)
        for root, sha in tracked.items():
            verify(Path(root))
            require(digest(Path(root) / 'manifest.json') == sha, 'evidence changed during reduction')
        require(launch.freeze() == frozen, 'current auditor sources changed during reduction')
        host = [e for e in events if e.get('event') == 'host_sample']
        result.update(source_manifests_verified=True, source_manifests=tracked, score_sources=score_receipts,
            capture_id=outer.name, run_id=attempt['run_id'], attempt=attempt, timing=timing,
            capture_manifest_sha256=tracked[str(outer)], source_lock_sha256=identity(frozen),
            fixture_sha256=identity(fixture), oracle_lineage_sha256=oracle_lineage(), numerical_policy=NUMERICAL_POLICY,
            device_identity=attempt['device_identity'], complete_sessions=80 if len(report['rows']) == 160 else 0,
            delivered_responses=len(report['rows']), scored_tokens=result['parts']['output']['scored_tokens'],
            host_peak_owned_rss_bytes=max(e['rss_sum_bytes'] for e in host),
            minimum_host_available_bytes=min(e['host_mem_available_bytes'] for e in host),
            host_scope='external owned-process RSS sum; not a physical shared-page or pinned-byte total')
        result['qualified'] = all(part.get('valid', part.get('monitor_valid', False)) is True for part in result['parts'].values())
        if not result['qualified']:
            result['failures'] = [name for name, part in result['parts'].items() if not part.get('valid', part.get('monitor_valid', False))]
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, OverflowError) as exc:
        result['failures'].append(repr(exc))
        result['qualified'] = False
    finally:
        write_json(out / 'reduction.json', result)
        seal(out)
    print(json.dumps({'qualified': result['qualified'], 'arm': result.get('arm'), 'failures': result['failures']}))
    return 0 if result['qualified'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
