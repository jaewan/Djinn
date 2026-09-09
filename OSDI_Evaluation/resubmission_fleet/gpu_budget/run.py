"""One R9-Z source-bound CPU gate and capable baseline feasibility acquisition."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
FLEET = HERE.parent
sys.path.insert(0, str(FLEET))
from evidence_buffering import run as prior
from evidence_buffering import audit as prior_audit
from fleet_common import REPO, capture, digest, identity, seal, verify, write_json

ROOT = REPO / 'artifacts/resubmission/20260909_r9z'
PACKET = 'R9-Z'
ARM = 'incumbent_lmcache'
NATIVE, ORACLE, SCORE_EXTENSION = prior.NATIVE, prior.ORACLE, prior.SCORE_EXTENSION
read, require, source_bound = prior.read, prior.require, prior.source_bound
LOCAL = ('run.py', 'audit.py', 'test_run.py', 'test_audit.py',
         'incumbent.py', 'test_incumbent.py', 'PROTOCOL_R9Z.md')


def sources():
    site = REPO.parent / '.venv-r7-incumbent-complete-py311/lib/python3.11/site-packages/vllm'
    return sorted(set(prior.sources() + [HERE / name for name in LOCAL]
        + [prior.HERE / 'CLOSURE_R9Y_20260909.json']
        + [site / name for name in ('entrypoints/llm.py', 'config/cache.py',
             'v1/worker/gpu_worker.py', 'v1/worker/utils.py',
             'v1/engine/core.py', 'v1/engine/core_client.py')]))


def freeze():
    return {str(path): digest(path) for path in sources()}


def prior_y():
    """Raw re-reduction of the qualified predecessor, not reused timings."""
    audits = [prior.ROOT / name for name in ('djinn_audit_v1', 'lmcache_audit_v1')]
    result = prior_audit.compare_audits(audits, prior.freeze())
    require(result['qualified'] is True, 'qualified unchanged Y block required')
    closed_path = prior.HERE / 'CLOSURE_R9Y_20260909.json'
    closed = read(closed_path)
    require(closed.get('packet') == 'R9-Y' and closed.get('backup_verified') is True
        and closed.get('copy_only') is True, 'Y custody missing')
    evidence = {}
    for cell, path in zip(result['cells'], audits, strict=True):
        evidence.update(cell['source_manifests'])
        evidence[str(path)] = digest(path / 'manifest.json')
    return dict(qualified=True, evidence=evidence, closure_sha256=digest(closed_path),
        source_lock_sha256=identity(prior.freeze()),
        scope='prior correctness and custody only; no timing reused')


def cpu_gate(path, frozen):
    require(path is not None and not Path(path).is_symlink()
        and Path(path).absolute() == Path(path).resolve() and Path(path).parent == ROOT,
        'canonical matching R9-Z CPU capture required')
    checked = prior.xrun.cpu_gate(Path(path), frozen)
    require(read(Path(path) / 'result.json').get('packet') == PACKET, 'R9-Z CPU packet required')
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prework', 'cpu', ARM))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cpu-gate', type=Path)
    args = parser.parse_args()
    require(not args.out.is_symlink() and args.out.absolute() == args.out.resolve()
        and args.out.parent == ROOT, 'fresh canonical R9-Z root required')
    if args.stage == 'prework':
        out = capture(args.out, extra=[*prior.sources(), *prior.HERE.glob('*.py'),
            *prior.HERE.glob('*.md'), prior.HERE / 'CLOSURE_R9Y_20260909.json'])
        seal(out)
        print(json.dumps({'prework': str(out), 'manifest_sha256': digest(out / 'manifest.json')}))
        return 0
    frozen = freeze()
    out = capture(args.out, extra=sources())
    try:
        prerequisite = prior_y()
        write_json(out / 'prerequisites.json', prerequisite)
        source_bound(out, frozen)
        if args.stage == 'cpu':
            command = [sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                '--import-mode=importlib', str(HERE), str(prior.HERE),
                str(prior.xrun.HERE / 'test_reduce.py'), str(prior.xrun.HERE / 'test_incumbent.py'),
                str(FLEET / 'quick_pilot/test_monitor.py')]
            with (out / 'tests.log').open('x') as log:
                code = subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')).returncode
            write_json(out / 'result.json', dict(packet=PACKET, stage='cpu', passed=code == 0,
                returncode=code, command=command, frozen_sources=frozen, prerequisites=prerequisite))
            return code
        cpu = cpu_gate(args.cpu_gate, frozen)
        from quick_pilot.monitor import Config, run
        command = [sys.executable, '-B', str(HERE / 'incumbent.py'), 'run', '--out', str(out / 'acquisition'),
            '--fixture', str(NATIVE / 'fixture.json'), '--connector', 'lmcache']
        write_json(out / 'attempt.json', dict(arm=ARM, packet=PACKET, capture_id=out.name, run_id=out.name,
            started_ns=time.monotonic_ns(), clock_host=socket.gethostname(),
            clock_boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            device_identity=prior.device_record(), command=command,
            source_lock_sha256=identity(frozen), timings_reused_from=None))
        status = run(command, out / 'worker.log', config=Config(timeout=1500),
            extra_env=dict(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
                OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
        write_json(out / 'result.json', dict(packet=PACKET, stage=ARM, arm=ARM, command=command,
            monitor=status, acquisition_completed=status['valid_capture'], qualification_inferred=False,
            frozen_sources=frozen, cpu_gate=cpu, prerequisites=prerequisite,
            protocol_sha256=digest(HERE / 'PROTOCOL_R9Z.md'), fixture_sha256=identity(read(NATIVE / 'fixture.json')),
            reference_manifest_sha256=digest(NATIVE / 'manifest.json'), oracle_manifest_sha256=digest(ORACLE / 'manifest.json')))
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
            raise RuntimeError('source changed during R9-Z: ' + repr(changed))


if __name__ == '__main__':
    raise SystemExit(main())
