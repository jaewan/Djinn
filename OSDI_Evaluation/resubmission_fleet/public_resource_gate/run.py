"""Run one selected R9-W stage, with source-bound CPU and preceding-stage gates."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
FLEET = HERE.parent
sys.path[:0] = [str(HERE), str(FLEET), str(FLEET / 'quick_pilot')]
from fleet_common import REPO, capture, digest, seal, verify, write_json

TESTS = ['tests/test_session_kv_retry_history.py', 'tests/test_session_kv_binding.py',
    'tests/test_kv_restore_oom_fails_closed.py', 'tests/test_generation_projection.py',
    'tests/test_generation_projection_plumbing.py', 'tests/test_generation_workspace.py',
    'tests/test_generation_boundary_contract.py', 'tests/test_generation_eos_accounting.py',
    'tests/test_generation_input_scope.py', 'tests/test_generation_option_refusal.py',
    'tests/test_gpu_reservation.py', 'tests/test_hybrid_executor_kv_residency.py']
INSTALLED = Path(sys.prefix) / 'lib/python3.11/site-packages'
EXTERNAL = [INSTALLED / 'transformers/models/qwen2/modeling_qwen2.py',
    INSTALLED / 'torch/include/ATen/core/CachingHostAllocator.h', INSTALLED / 'torch/cuda/memory.py',
    INSTALLED / 'tqdm/std.py', INSTALLED / 'tqdm/_monitor.py']
NATIVE = REPO / 'artifacts/resubmission/20260908_r9s/native_workload_8192_v2'
ORACLE = REPO / 'artifacts/resubmission/20260908_r9s/fp32_native_workload_8192_v2'


def pressure_resume_environment():
    """Explicit public-cell policy; never inherit Tiny opt-ins implicitly."""
    return dict(DJINN_HOST_PAYLOAD_LIMIT_BYTES=str(32 * 1024 ** 3),
        DJINN_HOST_LOAD_BUFFER_ALLOWANCE_BYTES=str(16 * 1024 ** 2),
        DJINN_RETAIN_IMMUTABLE_HOST_SOURCES='0', DJINN_ENABLE_RING_TURNOVER='0',
        DJINN_RING_TURNOVER_ALLOWED_MODELS='')


def sources():
    result = [*HERE.glob('*.py'), *HERE.glob('*.md'), *FLEET.glob('*.py'),
              *(REPO / 'djinn').rglob('*.py'), *[REPO / name for name in TESTS], *EXTERNAL]
    result += [FLEET / 'merged_replay/observer.py', FLEET / 'merged_replay/test_observer.py',
        REPO / 'OSDI_Evaluation/resubmission_replay/campaign_readiness/retirement/owned_capture.py',
        REPO / 'OSDI_Evaluation/resubmission_replay/campaign_readiness/retirement/test_owned_capture.py']
    for name in ('quick_pilot', 'service_projection', 'resource_lifecycle'):
        result.extend((FLEET / name).glob('*.py'))
    return sorted(set(result))


def freeze():
    return {str(p): digest(p) for p in sources()}


def cpu_gate(path, frozen):
    if path is None:
        raise ValueError('matching captured CPU gate is required')
    verify(path)
    raw = json.loads((path / 'result.json').read_text())
    checks = json.loads((path / 'source_check.json').read_text())
    if (raw.get('stage') != 'cpu' or raw.get('returncode') != 0 or raw.get('passed') is not True
            or raw.get('frozen_sources') != frozen or checks.get('unchanged') is not True
            or checks.get('changed') != [] or (path / 'failure.json').exists()):
        raise ValueError('CPU gate failed or stale')
    return digest(path / 'manifest.json')


def prior_gate(path, stage, frozen):
    if stage == 'pressure_resume' and path is None:
        return dict(role='fresh_selected_cell_no_historical_lineage', current_source_qualification=False)
    if path is None:
        raise ValueError('independently qualified prerequisite is required')
    verify(path)
    raw = json.loads((path / 'reduction.json').read_text())
    if stage == 'pressure_resume':
        # Historical lineage is deliberately distinct from today's CPU freeze.
        # The selected extension rechecks all original pressure facts itself.
        if raw.get('qualified') is not True or raw.get('stage') != 'pressure':
            raise ValueError('qualified historical pressure lineage required')
        source = Path(raw['source_capture']).resolve()
        verify(source)
        if digest(source / 'manifest.json') != raw.get('source_manifest_sha256'):
            raise ValueError('historical pressure lineage seal mismatch')
        return dict(audit=str(path.resolve()), audit_manifest_sha256=digest(path / 'manifest.json'),
            source_capture=str(source), source_manifest_sha256=raw['source_manifest_sha256'],
            role='historical_pressure_lineage_only', current_source_qualification=False)
    needed = 'allow_fleet' if stage == 'fleet' else 'allow_pressure'
    if raw.get('qualified') is not True or raw.get('selected_next_stage_flags', {}).get(needed) is not True:
        raise ValueError('prerequisite has not qualified')
    source = Path(raw['source_capture']).resolve()
    verify(source)
    if digest(source / 'manifest.json') != raw['source_manifest_sha256']:
        raise ValueError('prior audit/source seal mismatch')
    previous = json.loads((source / 'result.json').read_text())
    checks = json.loads((source / 'source_check.json').read_text())
    expected = 'small' if stage == 'fleet' else 'fleet'
    if (previous.get('stage') != expected or previous.get('frozen_sources') != frozen
            or checks.get('unchanged') is not True or checks.get('changed') != []
            or (source / 'failure.json').exists()):
        raise ValueError('wrong stage or changed source after prerequisite')
    return dict(audit=str(path.resolve()), audit_manifest_sha256=digest(path / 'manifest.json'),
                source_capture=str(source), source_manifest_sha256=raw['source_manifest_sha256'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('cpu', 'small', 'fleet', 'pressure', 'pressure_resume'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cpu-gate', type=Path)
    parser.add_argument('--gate', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--oracle', type=Path)
    args = parser.parse_args()
    frozen = freeze()
    out = capture(args.out.resolve(), extra=sources())
    try:
        if args.stage == 'cpu':
            command = [sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                str(HERE), str(FLEET / 'quick_pilot/test_monitor.py'),
                str(FLEET / 'merged_replay/test_observer.py'), *TESTS]
            with (out / 'tests.log').open('x') as log:
                result = subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
            write_json(out / 'result.json', dict(stage='cpu', passed=result.returncode == 0,
                returncode=result.returncode, command=command, frozen_sources=frozen))
            return result.returncode
        cpu_sha = cpu_gate(args.cpu_gate, frozen)
        previous = prior_gate(args.gate, args.stage, frozen) if args.stage != 'small' else None
        native = args.reference.resolve() if args.reference else NATIVE
        oracle = args.oracle.resolve() if args.oracle else ORACLE
        if args.stage != 'pressure_resume' and (native != NATIVE or oracle != ORACLE):
            raise ValueError('explicit relocated references are selected only for pressure_resume')
        verify(native)
        verify(oracle)
        from monitor import Config, run
        config = Config(timeout=1500 if args.stage == 'fleet' else 900)
        extra_env = dict(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
                         OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        if args.stage == 'pressure_resume':
            from dataclasses import asdict
            from pressure import PressureConfig
            # Separate fixed budget from the Tiny 8 GiB participating-payload cell.
            extra_env.update(pressure_resume_environment())
            write_json(out / 'prospective_contract.json', dict(schema='r9w-pressure-resume-contract/1',
                stage=args.stage, monitor=asdict(config), pressure=asdict(PressureConfig()),
                offered_calls=['warm_v0', 'warm_v1', *[f'blocker{i}_v0' for i in range(4)],
                    'target_refused', 'target_v0', 'target_v1', *[f'blocker{i}_v1' for i in range(4)]],
                participating_host_payload_limit_bytes=32 * 1024 ** 3, environment=extra_env,
                host_load_buffer_allowance_bytes=16 * 1024 ** 2,
                retain_immutable_sources=False, ring_turnover_enabled=False,
                response_observer='merged-fleet-owned-decoded/1', response_receive_hashing=True,
                host_limit_scope='Participating managed allocations only; RSS remains separately guarded.',
                semantics='Constructed ballast; fixed no-park refusal then useful B completion, B close, one-at-a-time A continuation.',
                comparison=False, timing_qualified=False))
        command = [sys.executable, '-B', str(HERE / 'public_gate.py'), 'run', '--out', str(out / 'acquisition'),
            '--stage', args.stage, '--reference', str(native), '--oracle', str(oracle)]
        status = run(command, out / 'worker.log', config=config, extra_env=extra_env)
        write_json(out / 'result.json', dict(stage=args.stage, command=command, monitor=status,
            acquisition_completed=status['valid_capture'], qualification_inferred=False,
            frozen_sources=frozen, cpu_gate=str(args.cpu_gate.resolve()), cpu_gate_manifest=cpu_sha,
            selected_prerequisite=previous, reference_manifest_sha256=digest(native / 'manifest.json'),
            oracle_manifest_sha256=digest(oracle / 'manifest.json'),
            prospective_contract_sha256=digest(out / 'prospective_contract.json') if args.stage == 'pressure_resume' else None))
        return 0 if status['valid_capture'] else 2
    except BaseException as exc:
        write_json(out / 'failure.json', dict(error=repr(exc)))
        raise
    finally:
        after = freeze()
        changes = sorted(k for k in set(frozen) | set(after) if frozen.get(k) != after.get(k))
        write_json(out / 'source_check.json', dict(unchanged=not changes, changed=changes))
        seal(out)
        if changes:
            raise RuntimeError('source changed during acquisition: ' + repr(changes))


if __name__ == '__main__':
    raise SystemExit(main())
