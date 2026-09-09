"""Execute one prospectively selected R9-V stage; no automatic retries."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
FLEET = HERE.parent
QUICK = FLEET / 'quick_pilot'
sys.path[:0] = [str(HERE), str(FLEET), str(QUICK)]
from fleet_common import REPO, capture, digest, seal, verify, write_json

TORCH = Path(sys.prefix) / 'lib/python3.11/site-packages/torch'
EXTERNAL = [TORCH / 'cuda/memory.py', TORCH / 'include/ATen/core/CachingHostAllocator.h',
            TORCH / 'include/ATen/cuda/CachingHostAllocator.h']
TESTS = ['tests/test_gpu_reservation.py', 'tests/test_generation_workspace.py']
STAGES = ('cpu', 'flat_cached_exit', 'flat_explicit_release',
          'leaf_explicit_release', 'pressure')


def sources():
    return sorted(set([*HERE.glob('*.py'), *HERE.glob('*.md'),
        *QUICK.glob('*.py'), *FLEET.glob('*.py'), *(REPO / 'djinn').rglob('*.py'),
        *[REPO / name for name in TESTS], *EXTERNAL]))


def freeze():
    return {str(p): digest(p) for p in sources()}


def checked_cpu(path, current):
    if path is None:
        raise ValueError('GPU stage requires its matching captured CPU gate')
    verify(path)
    gate = json.loads((path / 'result.json').read_text())
    if gate.get('passed') is not True or gate.get('frozen_sources') != current:
        raise ValueError('CPU gate failed or stale; GPU not launched')
    return digest(path / 'manifest.json')


def checked_previous(path, stage, current):
    if path is None:
        raise ValueError('this changed arm requires the independently reduced prerequisite')
    verify(path)
    gate = json.loads((path / 'reduction.json').read_text())
    key = ('allow_flat_explicit_release' if stage == 'flat_explicit_release'
           else 'allow_leaf_explicit_release')
    if gate.get('selected_next_stage_flags', {}).get(key) is not True:
        raise ValueError('required next-stage gate did not pass')
    source = Path(gate['source_capture']).resolve()
    verify(source)
    if digest(source / 'manifest.json') != gate['source_manifest_sha256']:
        raise ValueError('prior audit no longer binds its acquisition')
    prior = json.loads((source / 'result.json').read_text())
    expected = 'flat_cached_exit' if stage == 'flat_explicit_release' else 'flat_explicit_release'
    if prior.get('stage') != expected or prior.get('frozen_sources') != current:
        raise ValueError('wrong prior stage or changed source; GPU not launched')
    return dict(audit=str(path.resolve()), audit_manifest=digest(path / 'manifest.json'),
                source_capture=str(source), source_manifest=gate['source_manifest_sha256'])


def probe_command(stage, acquisition):
    if stage == 'pressure':
        return [sys.executable, '-B', str(HERE / 'pressure_probe.py'),
            '--output', str(acquisition), '--blocker-images', '4', '--copy-batch-size', '8',
            '--max-live-device-bytes', str(40 * 1024**3),
            '--max-ballast-bytes', str(40 * 1024**3),
            '--max-host-bytes', str(16 * 1024**3),
            '--min-host-available-bytes', str(8 * 1024**3),
            '--target-shortfall-bytes', str(128 * 1024**2),
            '--tolerance-bytes', str(32 * 1024**2), '--execute']
    return [sys.executable, '-B', str(HERE / 'host_release_probe.py'),
        '--out', str(acquisition), '--mode',
        'baseline_cached_exit' if stage == 'flat_cached_exit' else 'explicit_cache_release',
        '--geometry', 'kv80_leaves' if stage == 'leaf_explicit_release' else 'flat80']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cpu-gate', type=Path)
    parser.add_argument('--gate', type=Path)
    args = parser.parse_args()
    current = freeze()
    out = capture(args.out.resolve(), extra=sources())
    try:
        if args.stage == 'cpu':
            command = [sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                       str(HERE), str(QUICK / 'test_monitor.py'), *TESTS]
            with (out / 'tests.log').open('x') as log:
                completed = subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                             OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
            write_json(out / 'result.json', dict(stage='cpu', command=command,
                returncode=completed.returncode, passed=completed.returncode == 0,
                frozen_sources=current))
            return completed.returncode
        cpu_sha = checked_cpu(args.cpu_gate, current)
        previous = None
        if args.stage in ('flat_explicit_release', 'leaf_explicit_release'):
            previous = checked_previous(args.gate, args.stage, current)
        from monitor import Config, run
        command = probe_command(args.stage, out / 'acquisition')
        observed = run(command, out / 'worker.log', config=Config(timeout=300),
            extra_env=dict(PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                           OPENBLAS_NUM_THREADS='1'))
        write_json(out / 'result.json', dict(stage=args.stage, command=command,
            monitor=observed, acquisition_completed=observed['valid_capture'],
            qualification_inferred=False, frozen_sources=current,
            cpu_gate=str(args.cpu_gate.resolve()), cpu_gate_manifest=cpu_sha,
            selected_prerequisite=previous))
        return 0 if observed['valid_capture'] else 2
    except BaseException as exc:
        write_json(out / 'failure.json', dict(error=repr(exc)))
        raise
    finally:
        after = freeze()
        changed = sorted(p for p in set(current) | set(after) if current.get(p) != after.get(p))
        write_json(out / 'source_check.json', dict(unchanged=not changed, changed=changed))
        seal(out)
        if changed:
            raise RuntimeError('source inventory/content changed during stage: ' + repr(changed))


if __name__ == '__main__':
    raise SystemExit(main())
