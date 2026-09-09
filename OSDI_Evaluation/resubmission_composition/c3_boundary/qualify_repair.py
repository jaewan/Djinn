"""Source-bound CPU/GPU qualification and separate reduction of the C3 repair."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FLEET = REPO / 'OSDI_Evaluation/resubmission_fleet'
sys.path[:0] = [str(REPO), str(HERE), str(FLEET)]
from fleet_common import capture, digest, seal, verify, write_json
from gpu_completion_probe import assess
from repair_monitor import qualify as qualify_monitor

ROOT = REPO / 'artifacts/resubmission/20260909_c3_repair'
CPU_TESTS = [str(HERE / name) for name in (
    'test_effect_guard_proposed.py', 'test_cancellation_guard.py',
    'test_completion_fence_cpu.py', 'test_gpu_completion_reader.py', 'test_qualify_repair.py',
    'test_repair_monitor.py')]
CPU_TESTS += [str(REPO / 'tests' / name) for name in (
    'test_state_program_executor.py', 'test_state_program_keepalive.py',
    'test_state_transition_contract.py', 'test_asplos_m0_persistent_state.py',
    'test_gpu_serialization.py', 'test_capability_policy.py', 'test_capability_manifest.py')]
GPU_TESTS = [str(REPO / 'tests/test_state_program_executor_gpu.py'),
    str(REPO / 'tests/test_state_program_workloads_gpu.py') +
    '::test_complete_state_program_sequence_matches_independent_cuda_reference']
RECLASSIFIED_GPU_TESTS = [str(REPO / 'tests/test_capability_policy.py') + '::' + name for name in (
    'test_receipt_names_the_overloads_decisions_level_and_digest', 'test_receipt_records_a_refusal')]
GPU_TESTS += RECLASSIFIED_GPU_TESTS
GPU_INVENTORY = {
    ('tests.test_state_program_executor_gpu',
        'test_gru_state_program_keeps_parameters_read_only_and_replays_without_execution'),
    *[('tests.test_state_program_workloads_gpu',
        'test_complete_state_program_sequence_matches_independent_cuda_reference[' + name + ']')
        for name in ('gru', 'kalman', 'conjugate_gradient')],
    *[('tests.test_capability_policy', name.split('::')[1]) for name in RECLASSIFIED_GPU_TESTS],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sources():
    paths = list((REPO / 'djinn').rglob('*.py'))
    paths += list(HERE.glob('*.py')) + list(HERE.glob('*.patch')) + [HERE / 'PROTOCOL_REPAIR.md']
    paths += [Path(name.split('::')[0]) for name in CPU_TESTS + GPU_TESTS]
    paths += [REPO / 'scripts/djinn_real_state_workloads.py', REPO / 'tests/conftest.py',
        REPO / 'tests/asplos_client_harness.py',
        FLEET / 'fleet_common.py', FLEET / 'quick_pilot/monitor.py',
        REPO / 'OSDI_Evaluation/resubmission_continuation/evidence.py']
    fixture = REPO/'artifacts/resubmission/20260909_r9z/lmcache_v1/worker.log'
    paths += [fixture.with_suffix(suffix) for suffix in ('.status.json','.events.jsonl')]
    return sorted(set(path for path in paths if path.exists()))


def freeze():
    return {str(path): digest(path) for path in sources()}


def read(path):
    return json.loads(Path(path).read_text())


def junit(path, expected=None):
    root = ET.parse(path).getroot()
    cases = root.findall('.//testcase')
    names = [(c.get('classname'), c.get('name')) for c in cases]
    require(cases and len(names) == len(set(names)), 'empty or duplicate test inventory')
    require(not any(c.find(tag) is not None for c in cases for tag in ('failure','error','skipped')),
        'failed or skipped test case')
    require(not any(int(s.get(key, '0')) for s in root.findall('.//testsuite')
        for key in ('failures','errors','skipped')), 'JUnit suite did not pass completely')
    if expected is not None:
        require(len(cases) == expected and set(names) == GPU_INVENTORY, 'wrong GPU test population')
    return dict(passed=len(cases), skipped=0, nodeids=[list(name) for name in names])


def gate(path, frozen, stage):
    path = Path(path).resolve()
    require(path.parent == ROOT, 'gate must name this packet root')
    verify(path)
    result = read(path / 'result.json')
    require(result.get('stage') == stage and result.get('passed') is True
        and result.get('sources') == frozen, 'gate did not pass with this exact source')
    require(read(path / 'source_check.json') == dict(unchanged=True, changed=[]), 'gate source drift')
    observed = {entry['original']: entry['sha256']
        for entry in read(path / 'source_manifest.json')['files'] if entry['original'] in frozen}
    require(observed == frozen, 'executed-source missing or mismatched')
    if stage == 'cpu':
        require(result.get('returncode') == 0 and result.get('command') == cpu_command(path / 'tests.xml'),
            'CPU execution returncode/command differs')
        require(result.get('tests') == junit(path / 'tests.xml'), 'CPU raw JUnit/result differs')
    return result


def command(tests, output):
    return [sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
        '--import-mode=importlib', '--junitxml=' + str(output), *tests]


def cpu_command(output):
    cmd = command(CPU_TESTS, output)
    # pytest reports/deselects repository-relative node IDs even when the input
    # collection paths were absolute. An absolute --deselect silently matches 0.
    cmd += ['--deselect=' + str(Path(name.split('::')[0]).relative_to(REPO))
            + '::' + name.split('::')[1] for name in RECLASSIFIED_GPU_TESTS]
    return cmd


def probe_command(out):
    return [sys.executable, '-B', str(HERE / 'gpu_completion_probe.py'), 'collect',
        '--observation', str(out / 'observation.json')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('cpu','gpu','audit'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cpu-gate', type=Path)
    parser.add_argument('--gpu-capture', type=Path)
    args = parser.parse_args()
    out = args.out.absolute()
    require(out == out.resolve() and out.parent == ROOT and not out.exists(), 'fresh canonical capture required')
    frozen = freeze()
    capture(out, extra=sources())
    environment = dict(PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    try:
        if args.stage == 'cpu':
            cmd = cpu_command(out / 'tests.xml')
            with (out / 'tests.log').open('x') as stream:
                completed = subprocess.run(cmd, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT,
                    env=dict(os.environ, **environment, CUDA_VISIBLE_DEVICES=''), timeout=300)
            require(completed.returncode == 0, 'CPU qualification failed; preserve tests.log')
            tests = junit(out / 'tests.xml')
            write_json(out / 'result.json', dict(stage='cpu', passed=True, sources=frozen,
                command=cmd, tests=tests, returncode=completed.returncode))
        elif args.stage == 'gpu':
            cpu = gate(args.cpu_gate, frozen, 'cpu')
            from quick_pilot.monitor import Config, run
            probe = probe_command(out)
            first = run(probe, out / 'probe.log', config=Config(timeout=300), extra_env=environment)
            require(first['valid_capture'], 'GPU control acquisition/monitor failed')
            first_audit = qualify_monitor(out / 'probe.log', probe)
            require(assess(read(out / 'observation.json'))['qualified'], 'completion control failed; no reroll')
            cmd = command(GPU_TESTS, out / 'tests.xml')
            second = run(cmd, out / 'tests.log', config=Config(timeout=300), extra_env=environment)
            require(second['valid_capture'], 'GPU workload qualification/monitor failed')
            second_audit = qualify_monitor(out / 'tests.log', cmd)
            tests = junit(out / 'tests.xml', 6)
            write_json(out / 'result.json', dict(stage='gpu', passed=True, sources=frozen,
                cpu_manifest_sha256=digest(Path(args.cpu_gate) / 'manifest.json'),
                monitors=[first,second], monitor_audits=[first_audit,second_audit], tests=tests, commands=[probe,cmd],
                independent_audit_pending=True, comparative_value_inferred=False))
        else:
            gate(args.cpu_gate, frozen, 'cpu')
            acquired = gate(args.gpu_capture, frozen, 'gpu')
            require(acquired['cpu_manifest_sha256'] == digest(Path(args.cpu_gate) / 'manifest.json'),
                'GPU/CPU gate binding differs')
            raw = Path(args.gpu_capture)
            verdict = assess(read(raw / 'observation.json'))
            require(verdict['qualified'], 'independent raw completion reduction failed')
            tests = junit(raw / 'tests.xml', 6)
            commands = [probe_command(raw), command(GPU_TESTS, raw / 'tests.xml')]
            require(acquired.get('commands') == commands, 'recorded GPU commands differ')
            monitor_audits = [qualify_monitor(raw / (name + '.log'), cmd)
                for name, cmd in zip(('probe','tests'), commands, strict=True)]
            require(acquired.get('monitor_audits') == monitor_audits, 'monitor raw/acquisition differs')
            write_json(out / 'result.json', dict(stage='audit', passed=True, sources=frozen,
                gpu_manifest_sha256=digest(raw / 'manifest.json'),
                cpu_manifest_sha256=digest(Path(args.cpu_gate) / 'manifest.json'),
                cpu_tests=junit(Path(args.cpu_gate) / 'tests.xml'), gpu_tests=tests, verdict=verdict,
                monitor_audits=monitor_audits,
                scope='bounded component/control-flow validity; no public-socket or comparative C3 qualification'))
        print(json.dumps(dict(stage=args.stage, passed=True, out=str(out))))
        return 0
    except BaseException as exc:
        write_json(out / 'failure.json', dict(error=repr(exc)))
        raise
    finally:
        after = freeze()
        changed = [k for k in sorted(set(frozen)|set(after)) if frozen.get(k) != after.get(k)]
        write_json(out / 'source_check.json', dict(unchanged=not changed, changed=changed))
        seal(out)
        if changed:
            raise RuntimeError('source changed during qualification: ' + repr(changed))


if __name__ == '__main__':
    raise SystemExit(main())
