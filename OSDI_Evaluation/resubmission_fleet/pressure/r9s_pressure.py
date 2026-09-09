"""Conditional S3 finite-cohort matrix; no execution without --execute and S2.

The historical R9-R campaign and its failed exact cross-path gate are unchanged.
This driver uses the qualified R9-S capable incumbent, not the older adapter.
Every attempt is recorded before launch; no automatic retry or selected subset.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
FLEET = HERE.parent
sys.path.insert(0, str(FLEET))
from fleet_common import REPO, capture, digest, identity, seal, select_reference, verify, write_json
from r9s_schedule import check_gate, run_process
from r9s_stage_gate import launcher_gate
from r9s_incumbent import counter_delta, engine_config
from r9s_histories import extract_incumbent
from r9s_oracle import reduce_scores
from reduce_cell import compare_delivered_vectors, public_delivery_audit, reuse_numerical_scores

PYTHON = REPO.parent / '.venv-a40-py311/bin/python'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def event(out, **value):
    import os
    with (out / 'events.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(t=time.monotonic(), **value), allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def matrix():
    arms = ['djinn_resident', 'djinn_park', 'incumbent_lmcache']
    return [dict(block=b, context=c, n=n, arm=a) for b in range(3)
            for c, n in [(512, 8), (512, 80), (8192, 8), (8192, 80)]
            for a in arms[b:] + arms[:b]]


def source_freeze(gate):
    """Bind live helpers/runtime/installed baseline to the actual workload build."""
    spec, frozen = read(gate / 'input.json'), {}
    for context in spec['contexts'].values():
        for record in context['acquisitions'].values():
            directory = REPO / record['capture']
            verify(directory)
            manifests = [read(directory / 'source_manifest.json')]
            if (directory / 'incumbent_source_manifest.json').exists():
                manifests.append(read(directory / 'incumbent_source_manifest.json'))
            for manifest in manifests:
                for row in manifest['files']:
                    path = Path(row['original'])
                    if path.suffix != '.py':
                        continue
                    if str(path) in frozen:
                        require(frozen[str(path)] == row['sha256'], 'inconsistent qualified source: ' + str(path))
                    frozen[str(path)] = row['sha256']
    for path in HERE.glob('*.py'):
        frozen[str(path)] = digest(path)
    require(sum(Path(p).is_relative_to(REPO / 'djinn') for p in frozen) == 283, 'incomplete runtime freeze')
    check_sources(frozen)
    return spec, frozen


def check_sources(frozen):
    for path, expected in frozen.items():
        require(digest(path) == expected, 'qualified source changed: ' + path)


def baseline_timed_gate(fixture, report, ready, events):
    histories = extract_incumbent(fixture, report)
    require(report['mode'] == 'timed' and report['connector'] == 'lmcache', 'wrong timed baseline mode')
    require(report['server_info'] == ready and ready.get('config') == engine_config(), 'actual baseline configuration differs')
    resolved = ready.get('resolved', {})
    require(ready.get('dtype') == 'float16' and resolved.get('enforce_eager') is False and
            resolved.get('kv_connector') == 'LMCacheMPConnector' and resolved.get('max_num_seqs') == 80 and
            resolved.get('max_num_batched_tokens') == 8192 and resolved.get('kv_cache_dtype') == 'auto',
            'baseline did not resolve to its qualified capable policy')
    compilation = resolved.get('compilation_config', '')
    require("'mode': <CompilationMode.VLLM_COMPILE: 3>" in compilation and
            "'backend': 'inductor'" in compilation and 'CUDAGraphMode.FULL_AND_PIECEWISE' in compilation,
            'normal baseline compilation/graphs were disabled')
    require(report.get('reset_attempts') == [] and not any(e.get('kind') == 'reset' for e in events),
            'timed arm deliberately reset caches')
    require(not any('selected_token_logprobs' in r for r in report['rows']), 'timed arm requested qualification logprobs')
    require(set(report.get('phase_observations', {})) == {'visit0', 'visit1'}, 'wrong timed phase set')
    batches = []
    for phase, visit in [('visit0', 0), ('visit1', 1)]:
        rows = [r for r in report['rows'] if r['phase'] == phase]
        observation = report['phase_observations'][phase]
        require([r['id'] for r in rows] == [c['id'] for c in fixture['rows']], 'not all ready sessions offered together')
        require(counter_delta(observation['before']['metrics'], observation['after']['metrics']) == observation['counter_delta'],
                'counter brackets disagree')
        wanted = {'phase_submitted': {'kind': 'phase_submitted', 'phase': phase, 'visit': visit,
                    'requests': [{'id': r['id'], 'prompt_ids': r['submitted_prompt_ids']} for r in rows], 'skipped': []},
                  'phase_response': {'kind': 'phase_response', 'phase': phase, 'rows': rows, 'batch_s': observation['batch_s']},
                  'phase_observations': dict(kind='phase_observations', phase=phase, **observation)}
        for kind, value in wanted.items():
            require([e for e in events if e.get('kind') == kind and e.get('phase') == phase] == [value],
                    'durable timed evidence differs: ' + kind)
        duration = observation['batch_s']
        require(type(duration) in (int, float) and math.isfinite(duration) and duration > 0, 'bad batch timing')
        require(all(math.isclose(r['batch_response_at'] - r['batch_submitted_at'], duration,
                                abs_tol=1e-6, rel_tol=1e-9) for r in rows), 'row/batch times disagree')
        batches.append(duration)
    elapsed = report.get('cohort_s')
    require(type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= sum(batches),
            'cohort does not contain both batches')
    require(not any(e.get('kind') in ('protocol_failure', 'invalid_response', 'unfinished_rows') for e in events),
            'timed journal contains an acquisition failure')
    return histories


def launch(out, name, command, frozen, gpu):
    check_sources(frozen)
    original = [str(PYTHON), '-B', *map(str, command)]
    wrapped = ([str(PYTHON), '-B', str(FLEET / 'run_bounded.py'), '--log', str(out / 'logs' / (name + '.log')),
                '--timeout', '1800', '--host-rss-gib', '96', '--min-available-gib', '8', '--', *original] if gpu else original)
    event(out, kind='attempt_started', name=name, gpu=gpu, command=wrapped)
    result = run_process(wrapped, gpu)
    event(out, kind='attempt_returned', name=name, returncode=result)
    require(result == 0, 'attempt failed; preserve offered work and stop without retry: ' + name)
    if gpu:
        status = read(out / 'logs' / (name + '.status.json'))
        require(status.get('command') == original, 'launcher command differs: ' + name)
        destination = Path(original[original.index('--out') + 1])
        verify(destination)
        census = [json.loads(line) for line in (out / 'logs' / (name + '.census.jsonl')).read_text().splitlines()]
        launcher_gate(status, census, destination, REPO, read(destination / 'source_manifest.json')['invocation'])


def execute(gate, destination, do_execute=False):
    gate = (REPO / gate).resolve()
    destination = (REPO / destination).resolve()
    out = capture(destination, extra=[*HERE.glob('*.py'), *HERE.glob('*.md')])
    results, cells = [], matrix()
    old_handler = signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(InterruptedError('S3 interrupted')))
    try:
        gate_sha = check_gate(gate, 'workload')
        spec, frozen = source_freeze(gate)
        write_json(out / 'protocol.json', {'schema': 'r9s-pressure/1', 'matrix': cells,
            'workload_gate': str(gate), 'workload_gate_manifest_sha256': gate_sha,
            'frozen_sources': frozen, 'service_objective': None, 'delta_min': None, 'tau_max': None,
            'scope': 'fixed-work finite cohorts; not SLO, maximum density, application quality or automatic novelty',
            'public_numerical_check': 'exact cached-native prefix/token identity binds previously acquired FP32 scores; no invented partial continuation',
            'incumbent_numerical_check': 'reuse qualified full-FP32 scores only at identical actual prefixes/targets; otherwise fresh unchanged full-FP32 acquisition outside timing',
            'timing': 'cohort includes declared barriers and durable receipt I/O; excludes setup/warmup/offline scoring',
            'retry_policy': 'none; first invalid acquisition/silent mismatch stops the matrix'})
        if not do_execute:
            write_json(out / 'preflight.json', {'qualified_gate': True, 'gpu_workers_launched': 0, 'execution_selected': False})
            return 0
        fixtures = capture(out / 'fixtures', extra=[*HERE.glob('*.py'), *HERE.glob('*.md')])
        natives, references, scores, baseline_sources = {}, {}, {}, {}
        for context in (512, 8192):
            cell = spec['contexts'][str(context)]
            natives[context] = REPO / cell['acquisitions']['reference']['capture']
            references[context] = read(natives[context] / 'reference.json')
            scores[context] = read(REPO / cell['oracles']['reference']['capture'] / 'scores.json')
            baseline_dir = REPO / cell['acquisitions']['incumbent_lmcache']['capture']
            baseline_oracle = REPO / cell['oracles']['incumbent_lmcache']['capture']
            baseline_report = read(baseline_dir / 'client_report.json')
            baseline_sources[context] = {
                'histories': extract_incumbent(references[context]['fixture'], baseline_report),
                'scores': read(baseline_oracle / 'scores.json'), 'oracle': str(baseline_oracle),
                'oracle_manifest_sha256': digest(baseline_oracle / 'manifest.json')}
            for n in (8, 80):
                write_json(fixtures / f'c{context}_n{n}.json', select_reference(references[context], n)['fixture'])
        seal(fixtures)
        for cell in cells:
            name = f'b{cell["block"]}_c{cell["context"]}_n{cell["n"]}_{cell["arm"]}'
            acquired = out / name
            record = dict(cell=cell, name=name, offered_sessions=cell['n'], attempted=True, completed=False)
            results.append(record)
            event(out, kind='cell_started', **record)
            context, n = cell['context'], cell['n']
            fixture = fixtures / f'c{context}_n{n}.json'
            if cell['arm'].startswith('djinn_'):
                command = [FLEET / 'pilot_fleet.py', 'run', '--out', acquired, '--reference', natives[context],
                           '--n', n, '--arm', cell['arm']]
            else:
                command = [FLEET / 'r9s_incumbent.py', 'run', '--out', acquired, '--fixture', fixture,
                           '--connector', 'lmcache', '--mode', 'timed']
            launch(out, name, command, frozen, True)
            verify(acquired)
            report = read(acquired / 'client_report.json')
            if cell['arm'].startswith('djinn_'):
                audit = public_delivery_audit(report, references[context], scores[context], n)
                record['delivery_audit'] = audit
                require(audit['valid_capture'], 'public delivered output/lifecycle/timing failed: ' + name)
                vectors = compare_delivered_vectors(report, acquired, natives[context])
                record['vectors'] = vectors
                require(vectors['qualified'], 'public vocabulary mismatch: ' + name)
                record['complete_correct_sessions'] = audit['pilot']['complete_correct_sessions']
            else:
                rows = [json.loads(line) for line in (acquired / 'events.jsonl').read_text().splitlines()]
                bound = baseline_timed_gate(read(fixture), report, read(acquired / 'ready.json'), rows)
                histories, oracle = out / ('histories_' + name), out / ('fp32_' + name)
                launch(out, 'histories_' + name, [FLEET / 'r9s_histories.py', '--kind', 'incumbent',
                    '--fixture', fixture, '--acquisition', acquired, '--out', histories], frozen, False)
                verify(histories)
                require(read(histories / 'histories.json')['rows'] == bound['rows'], 'extracted baseline history differs')
                source = baseline_sources[context]
                reused = reuse_numerical_scores(bound, source['histories'], source['scores'])
                record['score_reuse'] = dict(reused, source_oracle=source['oracle'],
                                            source_manifest_sha256=source['oracle_manifest_sha256'])
                if reused['complete']:
                    record['oracle'] = source['oracle']
                    record['fresh_fp32_acquisition'] = False
                else:
                    launch(out, 'fp32_' + name, [FLEET / 'r9s_oracle.py', '--input', histories / 'histories.json',
                        '--out', oracle, '--projection', 'full'], frozen, True)
                    verify(oracle)
                    numerical = reduce_scores(bound, read(oracle / 'scores.json'))
                    require(numerical['qualified'], 'actual baseline outputs violate frozen numerical rule')
                    record['oracle'] = str(oracle)
                    record['fresh_fp32_acquisition'] = True
                record['complete_correct_sessions'] = n
            record.update(completed=True, valid_capture=True, cohort_s=report['cohort_s'],
                          acquisition_manifest_sha256=digest(acquired / 'manifest.json'))
            event(out, kind='cell_completed', **record)
            print(json.dumps({k: record[k] for k in ('name', 'complete_correct_sessions', 'offered_sessions', 'cohort_s')}), flush=True)
        write_json(out / 'result.json', {'completed_cells': len(results), 'scheduled_cells': len(cells),
                                      'results': results, 'performance_result_requires_matched_cell_reduction': True})
        return 0
    except BaseException as exc:
        write_json(out / 'failure.json', {'error': repr(exc), 'attempted_cells': results,
            'unexecuted_cells': cells[len(results):], 'no_failed_offered_work_removed': True})
        raise
    finally:
        signal.signal(signal.SIGTERM, old_handler)
        seal(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gate', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    return execute(args.gate, args.out, args.execute)


if __name__ == '__main__':
    raise SystemExit(main())
