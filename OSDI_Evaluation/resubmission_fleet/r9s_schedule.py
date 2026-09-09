"""Bounded S1/S2 scheduling; preparation is the default and never launches work.

Each execution owns a fresh schedule capture. Completed manual captures may be
reused after independent verification, but an incomplete/failed capture or an
orphan prospective attempt is a stop, never a retry. This module contains no S3
pressure matrix and never modifies an existing capture. GPU commands are always
children of run_bounded; CPU histories and the stage gate run with CUDA hidden.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from fleet_common import HERE, REPO, capture, digest, identity, seal, verify, write_json

STAGES = ('calibration', 'confirmation', 'workload')
CONTEXTS = (512, 8192)
STREAMS = ('native', 'public', 'incumbent_none', 'incumbent_lmcache')
DEFAULT_ROOT = REPO / 'artifacts/resubmission/20260908_r9s'
DEFAULT_PYTHON = REPO.parent / '.venv-a40-py311/bin/python'
SOURCE_NAMES = ('r9s_schedule.py', 'r9s_reference.py', 'r9s_histories.py', 'r9s_oracle.py',
                'r9s_incumbent.py', 'public_fleet.py', 'r9s_integrity.py', 'fleet_common.py',
                'run_bounded.py', 'r9s_stage_gate.py')
SOURCE_PATHS = tuple(HERE / name for name in SOURCE_NAMES) + (
    REPO / 'OSDI_Evaluation/resubmission_continuation/evidence.py',
    REPO / 'OSDI_Evaluation/resubmission_continuation/allocator_observer.py')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def absolute(path):
    # Do not resolve an interpreter symlink: distinct virtual environments may
    # share the same underlying Python binary but have different dependencies.
    return Path(os.path.abspath(REPO / Path(path)))


def durable_json(path, value):
    path = Path(path)
    with path.open('x') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def journal(out, event):
    with (Path(out) / 'events.jsonl').open('a') as stream:
        stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def canonical_command(command):
    """Compare existing manual invocations without weakening flag/path binding."""
    require(type(command) is list and len(command) >= 2 and all(type(x) is str for x in command),
            'malformed launcher command')
    tokens = list(command)
    python = str(absolute(tokens.pop(0)))
    if tokens[0] == '-B':
        tokens.pop(0)
    require(bool(tokens) and not tokens[0].startswith('-'), 'missing direct Python script')
    script = str(absolute(tokens.pop(0)))
    role = tokens.pop(0) if tokens and not tokens[0].startswith('--') else None
    flags = {}
    paths = {'--out', '--fixture', '--reference', '--input', '--acquisition', '--inputs'}
    values = paths | {'--arm', '--connector', '--mode', '--kind', '--projection'}
    while tokens:
        key = tokens.pop(0)
        require(key not in flags, 'duplicate launcher argument: ' + key)
        if key == '--integrity':
            flags[key] = True
        else:
            require(key in values and tokens and not tokens[0].startswith('--'), 'unsupported launcher argument: ' + key)
            value = tokens.pop(0)
            flags[key] = str(absolute(value)) if key in paths else value
    return {'python': python, 'script': script, 'role': role, 'flags': flags}


def make_plan(stage, root=DEFAULT_ROOT, fixtures=None, out=None, python=DEFAULT_PYTHON, timeout=1800,
              run_version=1, previous_gate=None):
    require(stage in STAGES, 'unknown S1/S2 stage')
    require(type(run_version) is int and run_version >= 1, 'run version must be a positive integer')
    suffix = f'_v{run_version}'
    require(type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0,
            'a finite positive timeout is required')
    root, python = absolute(root), absolute(python)
    fixtures = absolute(fixtures) if fixtures is not None else root / 'fixtures_v1'
    out = absolute(out) if out is not None else root / (f'schedule_{stage}' + suffix)
    previous = None if stage == 'calibration' else root / f'stage_gate_{STAGES[STAGES.index(stage) - 1]}_v1'
    if previous_gate is not None:
        require(stage != 'calibration', 'calibration cannot override a predecessor')
        previous = absolute(previous_gate)
    jobs, cells = [], {}

    def job(name, kind, command, context, dependencies=(), **metadata):
        destination = root / name
        record = dict(name=name, kind=kind, stage=stage, context=context, capture=str(destination),
            command=[str(python), '-B', *map(str, command)], gpu=kind not in ('histories', 'gate'),
            dependencies=list(dependencies), attempt=str(root / (name + '.attempt.json')),
            log=str(root / (name + '.log')), status=str(root / (name + '.status.json')),
            **metadata)
        jobs.append(record)
        return record

    for context in CONTEXTS:
        fixture = fixtures / f'{stage}_{context}.json'
        cell = {'fixture': str(fixture), 'acquisitions': {}, 'oracles': {}}
        for stream in STREAMS:
            base = f'{stream}_{stage}_{context}'
            destination = root / (base + suffix)
            native = root / (f'native_{stage}_{context}' + suffix)
            if stream == 'native':
                command = [HERE / 'r9s_reference.py', 'generate', '--out', destination, '--fixture', fixture]
                dependencies, kind = [], 'native'
            elif stream == 'public':
                command = [HERE / 'public_fleet.py', 'run', '--out', destination, '--reference', native,
                           '--arm', 'djinn_park', '--integrity']
                dependencies, kind = [str(native)], 'public'
            else:
                command = [HERE / 'r9s_incumbent.py', 'run', '--out', destination, '--fixture', fixture,
                           '--connector', stream.removeprefix('incumbent_'), '--mode', 'qualification']
                dependencies, kind = [], 'incumbent'
            acquisition = job(base + suffix, kind, command, context, dependencies,
                              fixture=str(fixture), stream=stream)
            histories = root / ('histories_' + base + suffix)
            source_kind = 'reference' if stream == 'native' else kind
            history = job(histories.name, 'histories', [HERE / 'r9s_histories.py', '--kind', source_kind,
                '--fixture', fixture, '--acquisition', destination, '--out', histories], context,
                [str(destination)], fixture=str(fixture), acquisition=str(destination), source_kind=source_kind)
            oracle = root / ('fp32_' + base + suffix)
            score = job(oracle.name, 'oracle', [HERE / 'r9s_oracle.py', '--input', histories / 'histories.json',
                '--out', oracle, '--projection', 'full'], context, [str(histories)], histories=str(histories))
            gate_key = 'reference' if stream == 'native' else stream
            cell['acquisitions'][gate_key] = {'capture': str(destination), 'launcher': acquisition['status']}
            cell['oracles'][gate_key] = {'capture': str(oracle), 'launcher': score['status']}
        cells[str(context)] = cell
    inputs = {'schema': 'r9s-stage-input/1', 'stage': stage, 'fixture_capture': str(fixtures),
              'previous_gate': str(previous) if previous else None, 'contexts': cells}
    gate_out = root / (f'stage_gate_{stage}' + suffix)
    gate = job(gate_out.name, 'gate', [HERE / 'r9s_stage_gate.py', '--input', out / 'stage_inputs.json',
               '--out', gate_out], None, [j['capture'] for j in jobs], inputs=str(out / 'stage_inputs.json'))
    return {'schema': 'r9s-schedule/1', 'stage': stage, 'root': str(root), 'fixtures': str(fixtures),
            'out': str(out), 'python': str(python), 'timeout_s': timeout, 'run_version': run_version,
            'host_rss_gib_ceiling': 96, 'min_available_gib': 8, 'stage_inputs': inputs,
            'jobs': jobs, 'gate_capture': gate['capture'],
            'scope': 'S1/S2 qualification only; no S3 pressure or comparative timing',
            'reuse': 'verified clean GPU captures; CPU histories recomputed with full lineage envelope',
            'retry_policy': 'none; an incomplete/failed capture or orphan attempt stops execution'}


def check_launcher(job):
    status_path = Path(job['status'])
    status = read(status_path)
    require(type(status.get('returncode')) is int and status['returncode'] == 0 and
            'failure' in status and status['failure'] is None, 'failed launcher: ' + job['name'])
    require(status.get('final_gpu_census') == [] and status.get('owned_process_cleanup', {}).get('after') == [],
            'unclean/missing launcher cleanup: ' + job['name'])
    require(status.get('host_rss_gib_ceiling') == 96 and status.get('min_available_gib') == 8,
            'launcher did not use the declared host safety bounds: ' + job['name'])
    require(canonical_command(status.get('command')) == canonical_command(job['command']),
            'launcher command is not bound to this capture: ' + job['name'])
    require(Path(job['log']).is_file() and Path(job['log']).with_suffix('.census.jsonl').is_file(),
            'missing launcher log/census: ' + job['name'])
    return digest(status_path)


def check_payload(job):
    """Do not let a zero process exit turn an unqualified result into reuse."""
    destination, kind = Path(job['capture']), job['kind']
    require(not (destination / 'failure.json').exists(), 'capture records a failure: ' + job['name'])
    if kind == 'native':
        from r9s_reference import reference_ready
        reference = read(destination / 'reference.json')
        require(reference.get('schema') == 'r9s-cached-reference/1' and reference_ready(reference),
                'cached reference unqualified: ' + job['name'])
        require(reference.get('fixture_sha256') == identity(read(job['fixture'])), 'reference fixture mismatch')
    elif kind == 'public':
        reduction = read(destination / 'reduction.json')
        require(reduction.get('qualified') is True and reduction.get('lifecycle_qualified') is True and
                read(destination / 'protocol.json').get('byte_integrity_controls') is True,
                'public transfer/integrity unqualified: ' + job['name'])
        require(read(destination / 'client_report.json').get('fixture_sha256') == identity(read(job['fixture'])),
                'public fixture mismatch')
    elif kind == 'incumbent':
        report = read(destination / 'client_report.json')
        require(report.get('acquisition_valid') is True and report.get('control_checks_passed') is True and
                report.get('shutdown_ack') is True and not report.get('error') and not report.get('failure'),
                'incumbent acquisition/control failure: ' + job['name'])
        require(report.get('fixture_sha256') == identity(read(job['fixture'])) and
                report.get('connector') == job['stream'].removeprefix('incumbent_') and
                report.get('mode') == 'qualification', 'incumbent fixture/policy mismatch')
    elif kind == 'histories':
        from r9s_histories import extract_sealed
        expected = extract_sealed(job['source_kind'], Path(job['fixture']), Path(job['acquisition']))
        require(read(destination / 'histories.json') == expected,
                'history envelope does not match recomputed sealed lineage: ' + job['name'])
    elif kind == 'oracle':
        from r9s_oracle import reduce_scores
        histories = Path(job['histories']) / 'histories.json'
        inputs, scores = read(histories), read(destination / 'scores.json')
        require(read(destination / 'input.json') == inputs and scores.get('input_file_sha256') == digest(histories),
                'oracle input is not bound to the history capture: ' + job['name'])
        require(reduce_scores(inputs, scores).get('qualified') is True and
                read(destination / 'reduction.json').get('qualified') is True,
                'FP32 numerical gate failed: ' + job['name'])
    elif kind == 'gate':
        require(read(destination / 'input.json') == read(job['inputs']), 'stage gate input configuration differs')
        check_gate(destination, job['stage'])
    else:
        raise ValueError('unknown job kind')


def existing(job):
    """Return verified custody or None for truly untouched work; never skip errors."""
    destination = Path(job['capture'])
    siblings = [Path(job[key]) for key in ('attempt', 'log', 'status')]
    siblings += [Path(job['log']).with_suffix('.census.jsonl')]
    if not destination.exists():
        require(not any(p.exists() for p in siblings), 'orphan/in-progress/failed attempt: ' + job['name'])
        return None
    verify(destination)
    launcher = check_launcher(job) if job['gpu'] else None
    check_payload(job)
    verify(destination)
    return {'capture_manifest_sha256': digest(destination / 'manifest.json'),
            'launcher_status_sha256': launcher}


def check_fixtures(plan):
    fixtures = Path(plan['fixtures'])
    verify(fixtures)
    for context, cell in plan['stage_inputs']['contexts'].items():
        fx = read(cell['fixture'])
        low, high = {'calibration': (80, 84), 'confirmation': (84, 88), 'workload': (0, 80)}[plan['stage']]
        require(fx.get('fixture_role') == plan['stage'] and fx.get('context') == int(context) and
                fx.get('n') == high - low and [r.get('id') for r in fx['rows']] ==
                [f'r9r-s{i:03d}' for i in range(low, high)], 'fixture does not match the frozen stage/context/IDs')
    return digest(fixtures / 'manifest.json')


def check_gate(directory, stage):
    from r9s_stage_gate import validate_stage
    directory = Path(directory)
    verify(directory)
    reduction, spec = read(directory / 'stage_gate.json'), read(directory / 'input.json')
    require(not (directory / 'failure.json').exists() and
            reduction.get('schema') == 'r9s-stage-gate/1' and reduction.get('qualified') is True and
            reduction.get('stage') == stage and reduction.get('base') == str(REPO) and spec.get('stage') == stage,
            'stage must have a sealed qualified gate: ' + stage)
    fresh = validate_stage(spec, base=REPO)
    require(fresh.get('qualified') is True and fresh.get('stage') == stage,
            'stage gate no longer requalifies from its sealed inputs: ' + stage)
    verify(directory)
    return digest(directory / 'manifest.json')


def check_previous(plan):
    previous = plan['stage_inputs']['previous_gate']
    if previous is None:
        require(plan['stage'] == 'calibration', 'only calibration may omit the prior stage gate')
        return None
    wanted = STAGES[STAGES.index(plan['stage']) - 1]
    return check_gate(previous, wanted)


def run_process(command, gpu):
    """Give the owned bounded launcher time to finish its own group cleanup."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    if not gpu:
        env['CUDA_VISIBLE_DEVICES'] = ''
    child = subprocess.Popen(command, cwd=REPO, env=env)
    try:
        return child.wait()
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)


def execute(plan, runner=None):
    """Execute only after a complete preflight; injectable runner is CPU-test-only."""
    runner = run_process if runner is None else runner
    out = capture(Path(plan['out']))
    previous_handler = None

    def interrupted(signum, frame):
        raise InterruptedError(f'schedule received signal {signum}')

    try:
        write_json(out / 'plan.json', plan)
        write_json(out / 'stage_inputs.json', plan['stage_inputs'])
        fixture_sha = check_fixtures(plan)
        previous_sha = check_previous(plan)
        sources = {str(path): digest(path) for path in SOURCE_PATHS}
        write_json(out / 'frozen_sources.json', sources)
        journal(out, {'kind': 'preflight', 'fixture_manifest_sha256': fixture_sha,
                      'previous_stage_manifest_sha256': previous_sha})
        # Check every already-present job before launching any missing earlier
        # job. A failed late incumbent must not trigger unrelated fresh scoring.
        for job in plan['jobs']:
            existing(job)
        previous_handler = signal.signal(signal.SIGTERM, interrupted)
        for job in plan['jobs']:
            require(all(digest(path) == sha for path, sha in sources.items()),
                    'frozen stage source changed before ' + job['name'])
            require(check_fixtures(plan) == fixture_sha, 'fixture changed during schedule')
            previous = plan['stage_inputs']['previous_gate']
            if previous is not None:
                verify(Path(previous))
                require(digest(Path(previous) / 'manifest.json') == previous_sha,
                        'prior stage gate changed during schedule')
            custody = existing(job)
            if custody is not None:
                journal(out, {'kind': 'reuse', 'name': job['name'], 'retrospective_reuse': True, **custody})
                continue
            for dependency in job['dependencies']:
                dependent = next(j for j in plan['jobs'] if j['capture'] == dependency)
                require(existing(dependent) is not None, 'dependency not completed: ' + dependency)
            command = job['command']
            if job['gpu']:
                command = [plan['python'], '-B', str(HERE / 'run_bounded.py'), '--log', job['log'],
                    '--timeout', str(plan['timeout_s']), '--host-rss-gib', '96', '--min-available-gib', '8',
                    '--', *command]
            attempt = {'schema': 'r9s-scheduled-attempt/1', 'name': job['name'], 'stage': plan['stage'],
                       'command': command, 'gpu': job['gpu'], 'schedule': str(out), 'started_unix_s': time.time()}
            durable_json(job['attempt'], attempt)
            journal(out, {'kind': 'attempt_started', **attempt})
            returncode = runner(command, job['gpu'])
            journal(out, {'kind': 'attempt_returned', 'name': job['name'], 'returncode': returncode})
            require(type(returncode) is int and returncode == 0, 'command failed; no retries: ' + job['name'])
            custody = existing(job)
            require(custody is not None, 'command returned without a sealed capture: ' + job['name'])
            journal(out, {'kind': 'verified', 'name': job['name'], **custody})
        write_json(out / 'reduction.json', {'schema': 'r9s-schedule-reduction/1', 'stage': plan['stage'],
            'qualified': True, 'stage_gate': plan['gate_capture'], 'jobs': len(plan['jobs']),
            'scope': plan['scope']})
        return 0
    except BaseException as exc:
        write_json(out / 'failure.json', {'error': repr(exc), 'stage': plan['stage'],
                                         'retry_policy': 'none; preserve this attempt'})
        raise
    finally:
        if previous_handler is not None:
            signal.signal(signal.SIGTERM, previous_handler)
        seal(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=STAGES, required=True)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--fixtures', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--python', type=Path, default=DEFAULT_PYTHON)
    parser.add_argument('--timeout', type=float, default=1800)
    parser.add_argument('--run-version', type=int, default=1, help='explicit fresh acquisition version; never an automatic retry')
    parser.add_argument('--previous-gate', type=Path, help='explicit sealed predecessor for a repaired stage')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    plan = make_plan(args.stage, args.root, args.fixtures, args.out, args.python, args.timeout,
                     args.run_version, args.previous_gate)
    if not args.execute:
        plan['fixture_manifest_sha256'] = check_fixtures(plan)
        if args.out is not None:
            out = capture(Path(plan['out']))
            try:
                write_json(out / 'plan.json', plan)
                write_json(out / 'stage_inputs.json', plan['stage_inputs'])
                write_json(out / 'preparation.json', {'prepare_only': True, 'gpu_commands_launched': 0,
                    'execution_requires_a_fresh_schedule_out': True})
            finally:
                seal(out)
        print(json.dumps(plan, indent=2), flush=True)
        return 0
    return execute(plan)


if __name__ == '__main__':
    raise SystemExit(main())
