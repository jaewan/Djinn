"""Frozen 3-block R3 matrix. Stop on invalid evidence, not on an unfavourable ratio."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from fleet_common import HERE, REPO, capture, digest, seal, verify, write_json, reduce_pilot, select_reference
from incumbent_fleet import PYTHON as INC_PYTHON
from pilot_fleet import recover_client_report


def append_event(path, value):
    with path.open('a') as stream:
        stream.write(json.dumps(value, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def run_launcher(command):
    """Let the bounded launcher reap its owned group if the campaign is stopped."""
    child = subprocess.Popen(command)
    try:
        return child.wait()
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=40)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)


def qualification_gate(root):
    records = []
    for context in (512, 8192):
        for kind in ('public', 'incumbent'):
            directory = root / f'{kind}{context}_v1'
            verify(directory)
            reduction = json.loads((directory / 'reduction.json').read_text())
            if not reduction.get('qualified'):
                raise ValueError(f'qualification failed: {directory}')
            sources = json.loads((directory / 'source_manifest.json').read_text())
            runtime_checked = 0
            for row in sources['files']:
                path = Path(row['original'])
                if path.is_relative_to(REPO / 'djinn'):
                    if digest(path) != row['sha256']:
                        raise ValueError('runtime differs from qualified build: ' + str(path))
                    runtime_checked += 1
            if not runtime_checked:
                raise ValueError('no runtime sources qualified')
            installed_checked = 0
            if kind == 'incumbent':
                site = INC_PYTHON.parent.parent / 'lib/python3.11/site-packages'
                for path in (directory / 'incumbent_source').rglob('*.py'):
                    actual = site / path.relative_to(directory / 'incumbent_source')
                    if digest(actual) != digest(path):
                        raise ValueError('incumbent source changed: ' + str(actual))
                    installed_checked += 1
                if not installed_checked:
                    raise ValueError('no installed incumbent sources qualified')
            records.append({'path': str(directory), 'manifest_sha256': digest(directory / 'manifest.json'),
                            'runtime_sources_checked': runtime_checked, 'installed_sources_checked': installed_checked})
        native = root / f'native{context}_n80_v1'
        verify(native)
        ref = json.loads((native / 'reference.json').read_text())
        expected = {(case['id'], v) for case in ref['fixture']['rows'] for v in range(2)}
        if (ref['fixture']['n'] != 80 or len(ref['rows']) != 160 or not ref['native_controls_agree'] or
            not ref['full_and_cached_logits_finite'] or
            {(r['id'], r['visit']) for r in ref['rows']} != expected or
            not all(r['generated_ids'] == r['cached_generated_ids'] and len(r['generated_ids']) == 2 for r in ref['rows'])):
            raise ValueError('full 80-session native reference is not qualified')
        records.append({'path': str(native), 'manifest_sha256': digest(native / 'manifest.json')})
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--evidence-root', type=Path, required=True)
    ap.add_argument('--check-only', action='store_true', help='evaluate the real prerequisite gate without launching any worker')
    a = ap.parse_args()
    out = capture(a.out)
    try:
        gates = qualification_gate(a.evidence_root)
    except BaseException as exc:
        write_json(out / 'gate.json', {'passed': False, 'error': repr(exc), 'gpu_workers_launched': 0})
        seal(out)
        print(json.dumps({'gate_passed': False, 'error': repr(exc), 'gpu_workers_launched': 0}), flush=True)
        return 2
    write_json(out / 'gate.json', {'passed': True, 'gates': gates, 'gpu_workers_launched_by_gate': 0})
    if a.check_only:
        seal(out)
        return 0
    frozen_runtime = [r for r in json.loads((out / 'source_manifest.json').read_text())['files']
                      if Path(r['original']).is_relative_to(REPO / 'djinn')]
    base = ['djinn_resident', 'djinn_park', 'incumbent']
    matrix = [{'block': block, 'context': context, 'n': n, 'arm': arm}
              for block in range(3) for context, n in [(512, 8), (512, 80), (8192, 8), (8192, 80)]
              for arm in base[block:] + base[:block]]
    write_json(out / 'scheduled.json', {'schema': 'r9r-campaign/1', 'gates': gates, 'matrix': matrix,
        'ordering': 'rotate arm order across three fresh-process blocks; fixed geometry order',
        'stop': 'invalid acquisition, silent oracle mismatch, safety fuse, or changed qualified runtime',
        'offered_arm_sessions': sum(row['n'] for row in matrix), 'service_objective': None})
    results = []
    try:
        for row in matrix:
            for source in frozen_runtime:
                if digest(source['original']) != source['sha256']:
                    raise ValueError('qualified runtime changed during campaign: ' + source['original'])
            name = f'b{row["block"]}_c{row["context"]}_n{row["n"]}_{row["arm"]}'
            directory = out / name
            reference = a.evidence_root / f'native{row["context"]}_n80_v1'
            command = [sys.executable, '-B', str(HERE / 'run_bounded.py'), '--log', str(out / 'logs' / (name + '.log')),
                       '--timeout', '1800', '--', sys.executable, '-B', str(HERE / 'pilot_fleet.py'), 'run',
                       '--out', str(directory), '--reference', str(reference), '--n', str(row['n']), '--arm', row['arm']]
            result = {'cell': row, 'directory': str(directory), 'offered_sessions': row['n'],
                      'attempted': True, 'finished': False}
            results.append(result)
            append_event(out / 'events.jsonl', {'event': 'start', **result, 'command': command})
            print(json.dumps({'event': 'start', **row}), flush=True)
            result['returncode'] = run_launcher(command)
            status_path = out / 'logs' / (name + '.status.json')
            try:
                status = json.loads(status_path.read_text()) if status_path.exists() else {'failure': 'no launcher status'}
            except (OSError, ValueError) as exc:
                status = {'failure': 'unreadable launcher status: ' + repr(exc)}
            result['launcher'] = status
            reduction_path = directory / 'reduction.json'
            if reduction_path.exists():
                try:
                    verify(directory)
                    result['reduction'] = json.loads(reduction_path.read_text())
                    result['manifest_sha256'] = digest(directory / 'manifest.json')
                except (OSError, ValueError) as exc:
                    result['evidence_error'] = repr(exc)
            if 'reduction' not in result:
                try:
                    recovered = recover_client_report(directory)
                    ref = select_reference(json.loads((reference / 'reference.json').read_text()), row['n'])
                    result['partial_reduction'] = reduce_pilot(recovered, ref)
                    result['recovery_scope'] = 'journaled delivered work; interrupted/unsealed acquisition is invalid'
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    result['recovery_error'] = repr(exc)
            result['finished'] = True
            append_event(out / 'events.jsonl', {'event': 'finish', **result})
            print(json.dumps({'event': 'finish', 'cell': row, 'returncode': result['returncode'],
                              'reduction': result.get('reduction')}), flush=True)
            if result['returncode'] or status.get('failure') or status.get('final_gpu_census') or not result.get('reduction', {}).get('valid_capture'):
                raise RuntimeError('matrix stopped on invalid evidence; retain unexecuted cells as unexecuted: ' + name)
        write_json(out / 'campaign_result.json', {'completed_cells': len(results), 'scheduled_cells': len(matrix), 'results': results})
        return 0
    except BaseException as exc:
        write_json(out / 'campaign_failure.json', {'error': repr(exc), 'attempted_cells': len(results),
            'completed_cells': sum(r.get('finished') is True for r in results),
            'scheduled_cells': len(matrix), 'results': results, 'unexecuted_cells': matrix[len(results):]})
        raise
    finally:
        seal(out)


if __name__ == '__main__':
    raise SystemExit(main())
