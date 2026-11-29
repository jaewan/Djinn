"""Source-bound CPU gate and one prospectively selected B1 comparison cell."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent)]
from OSDI_Evaluation.resubmission_fleet.public_resource_gate import b1_contract as spec
from OSDI_Evaluation.resubmission_fleet.public_resource_gate import run as public_run
from OSDI_Evaluation.resubmission_fleet.public_resource_gate import b1_incumbent as baseline
from OSDI_Evaluation.resubmission_fleet.quick_pilot.monitor import Config, run as monitor_run
from fleet_common import capture, digest, seal, verify, write_json


def sources():
    paths = set(public_run.sources()) | set(baseline.shared.installed_sources())
    paths |= set((HERE.parent / 'small_matched').glob('*.py'))
    paths |= set((HERE.parent / 'evidence_buffering').glob('*.py'))
    paths |= set((HERE.parent / 'gpu_budget').glob('*.py'))
    paths |= {spec.ROOT / 'tests/test_host_load_constructed_buffers.py',
              spec.ROOT / 'tests/test_qos_queued_cancellation.py'}
    return sorted(paths)


def freeze():
    return {str(p.resolve()): digest(p) for p in sources()}


def load(path):
    return json.loads(Path(path).read_text())


def verify_cpu(path, frozen):
    verify(path)
    data = load(path / 'result.json')
    spec.require(data.get('role') == 'cpu' and data.get('returncode') == 0 and
                 data.get('frozen_sources') == frozen and load(path / 'source_check.json')['unchanged'],
                 'passing CPU gate must bind this exact comparison source')
    return digest(path / 'manifest.json')


def make_policy(fixture, fixture_path, *, arm, condition, frozen, cpu_sha, native_sha, oracle_sha, prior):
    """Keep semantic input identity separate from the exact source-file bytes."""
    return dict(spec.contract(fixture), selected_arm=arm, selected_condition=condition,
        frozen_sources=frozen, cpu_gate_manifest_sha256=cpu_sha,
        fixture_file=str(fixture_path.resolve()), fixture_file_sha256=digest(fixture_path),
        reference_manifest_sha256=native_sha, oracle_manifest_sha256=oracle_sha,
        no_pressure_prerequisite=prior)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('cpu', 'run'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cpu-gate', type=Path)
    parser.add_argument('--fixture', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--oracle', type=Path)
    parser.add_argument('--arm', choices=spec.ARMS)
    parser.add_argument('--condition', choices=spec.CONDITIONS)
    parser.add_argument('--prior-no-pressure', type=Path)
    args = parser.parse_args()
    frozen = freeze()
    extras = sources() + ([args.fixture] if args.fixture is not None and args.fixture.is_file() else [])
    out = capture(args.out.resolve(), extra=extras)
    try:
        if args.role == 'cpu':
            tests = [HERE / 'test_b1_comparison.py', HERE / 'test_shutdown.py',
                     HERE.parent / 'small_matched/test_incumbent.py',
                     HERE.parent / 'gpu_budget/test_incumbent.py', HERE.parent / 'quick_pilot/test_monitor.py',
                     spec.ROOT / 'tests/test_host_load_constructed_buffers.py',
                     spec.ROOT / 'tests/test_qos_queued_cancellation.py']
            commands = [[str(spec.PUBLIC_PYTHON), '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider', str(test)]
                        for test in tests]
            codes = []
            with (out / 'tests.log').open('x') as log:
                for command in commands:
                    result = subprocess.run(command, cwd=spec.ROOT, stdout=log, stderr=subprocess.STDOUT,
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                            OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                            HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', VLLM_PLUGINS='',
                            VLLM_ALLOW_INSECURE_SERIALIZATION='0', CUDA_HOME='/usr/local/cuda-12.9',
                            DJINN_FLEET_INCUMBENT_PYTHON=str(spec.BASELINE_PYTHON)))
                    codes.append(result.returncode)
            code = next((value for value in codes if value), 0)
            write_json(out / 'result.json', {'role': 'cpu', 'returncode': code,
                'commands': commands, 'returncodes': codes, 'frozen_sources': frozen})
            return code
        spec.require(all(x is not None for x in (args.cpu_gate, args.fixture, args.reference,
                     args.oracle, args.arm, args.condition)), 'all prospective cell inputs are required')
        cpu_sha = verify_cpu(args.cpu_gate.resolve(), frozen)
        for source in [args.fixture.parent, args.reference, args.oracle]:
            verify(source)
        fixture = spec.validate_fixture(load(args.fixture))
        native = load(args.reference / 'reference.json')
        from r9s_reference import reference_ready
        from r9s_histories import extract_reference
        from r9s_oracle import reduce_scores
        spec.require(reference_ready(native) and native['fixture'] == fixture and
            reduce_scores(extract_reference(fixture, native), load(args.oracle / 'scores.json'))['qualified'],
            'original selected native/FP32 reference is not independently qualified')
        declaration = spec.contract(fixture)
        prior = None
        if args.condition == 'pressure':
            spec.require(args.prior_no_pressure is not None, 'pressure requires the complete no-pressure control')
            from OSDI_Evaluation.resubmission_fleet.public_resource_gate.b1_compare import reduce_capture
            verify(args.prior_no_pressure)
            previous = load(args.prior_no_pressure / 'reduction.json')
            checked = reduce_capture(Path(previous['source_capture']), Path(previous['native_reference']),
                                     Path(previous['fp32_oracle']), auditor_cpu=args.cpu_gate.resolve())
            spec.require(checked['qualified'] and checked['condition'] == 'no_pressure' and
                checked['arm'] == args.arm and checked['counts']['complete_histories'] == 6 and
                checked['producer_source_sha256'] == spec.producer_identity(frozen), 'no-pressure control is incomplete/stale')
            prior = {'audit': str(args.prior_no_pressure.resolve()),
                     'manifest_sha256': digest(args.prior_no_pressure / 'manifest.json')}
        policy = make_policy(fixture, args.fixture, arm=args.arm, condition=args.condition,
            frozen=frozen, cpu_sha=cpu_sha, native_sha=digest(args.reference / 'manifest.json'),
            oracle_sha=digest(args.oracle / 'manifest.json'), prior=prior)
        write_json(out / 'prospective_contract.json', policy)
        env = dict(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
            OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
            DJINN_B1_COMPARISON_ARM=args.arm, DJINN_B1_COMPARISON_CONDITION=args.condition,
            DJINN_FLEET_INCUMBENT_PYTHON=str(spec.BASELINE_PYTHON),
            VLLM_PLUGINS='', VLLM_ALLOW_INSECURE_SERIALIZATION='0', CUDA_HOME='/usr/local/cuda-12.9',
            **spec.public_environment())
        if args.arm == 'incumbent_apc':
            command = [str(spec.PUBLIC_PYTHON), '-B', str(HERE / 'b1_incumbent.py'), 'run',
                '--out', str(out / 'acquisition'), '--fixture', str(args.fixture.resolve()),
                '--connector', 'none', '--condition', args.condition]
        else:
            command = [str(spec.PUBLIC_PYTHON), '-B', str(HERE / 'b1_public.py'), 'run',
                '--out', str(out / 'acquisition'), '--stage', 'pressure_resume',
                '--reference', str(args.reference.resolve()), '--oracle', str(args.oracle.resolve())]
        config = Config(timeout=declaration['deadline_seconds'],
                        host_rss_gib=declaration['raw_host_rss_gib'],
                        min_available_gib=declaration['min_host_available_gib'])
        write_json(out / 'selected_command.json', {'command': command, 'environment': env, 'monitor': asdict(config)})
        status = monitor_run(command, out / 'worker.log', config=config, extra_env=env)
        write_json(out / 'result.json', {'role': 'run', 'arm': args.arm, 'condition': args.condition,
            'monitor': status, 'command': command, 'frozen_sources': frozen,
            'cpu_gate': str(args.cpu_gate.resolve()), 'cpu_gate_manifest_sha256': cpu_sha,
            'prospective_contract_sha256': digest(out / 'prospective_contract.json'),
            'acquisition_complete': status['valid_capture'], 'qualification_inferred': False})
        return 0 if status['valid_capture'] else 2
    except BaseException as exc:
        write_json(out / 'failure.json', {'error': repr(exc)})
        raise
    finally:
        after = freeze()
        changed = sorted(k for k in set(frozen) | set(after) if frozen.get(k) != after.get(k))
        write_json(out / 'source_check.json', {'unchanged': not changed, 'changed': changed})
        seal(out)
        if changed:
            raise RuntimeError('comparison source changed during this cell')


if __name__ == '__main__':
    raise SystemExit(main())
