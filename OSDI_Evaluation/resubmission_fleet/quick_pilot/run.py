"""Explicit single-stage R9-T runner; never retries or launches a next stage."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from fleet_common import REPO, capture, digest, seal, verify, write_json
QWEN_SOURCE = Path(sys.prefix) / 'lib/python3.11/site-packages/transformers/models/qwen2/modeling_qwen2.py'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('cpu', 'teardown', 'teardown_small', 'projection'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cpu-gate', type=Path)
    parser.add_argument('--monitor-gate', type=Path)
    args = parser.parse_args()
    out = capture(args.out.resolve(), extra=[*HERE.glob('*.py'), *HERE.glob('*.md'), QWEN_SOURCE])
    freeze = {str(p): digest(p) for p in [*HERE.glob('*.py'), *HERE.parent.glob('*.py'),
                                        *(REPO / 'djinn').rglob('*.py'), QWEN_SOURCE]}
    try:
        if args.stage == 'cpu':
            command = [sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider', str(HERE),
                       'tests/test_generation_boundary_contract.py']
            with (out / 'tests.log').open('x') as log:
                result = subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                             MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1'))
            write_json(out / 'result.json', dict(stage=args.stage, command=command, returncode=result.returncode,
                passed=result.returncode == 0, frozen_sources=freeze))
            return result.returncode
        if args.cpu_gate is None:
            raise ValueError('GPU diagnostic requires a captured CPU gate')
        verify(args.cpu_gate)
        gate = json.loads((args.cpu_gate / 'result.json').read_text())
        if gate.get('passed') is not True or gate['frozen_sources'] != freeze:
            raise ValueError('missing/stale CPU prerequisite; no GPU launched')
        if args.stage == 'projection':
            if args.monitor_gate is None:
                raise ValueError('projection requires the separately observed monitor gate')
            verify(args.monitor_gate)
            monitor_gate = json.loads((args.monitor_gate / 'result.json').read_text())
            if monitor_gate.get('passed') is not True or monitor_gate['frozen_sources'] != freeze:
                raise ValueError('monitor diagnostic failed/stale; projection not launched')
        from monitor import Config, run
        kind = 'teardown' if args.stage == 'teardown_small' else args.stage
        command = [sys.executable, '-B', str(HERE / 'probe.py'), kind, '--out', str(out / 'acquisition')]
        if args.stage == 'teardown_small':
            command += ['--teardown-images', '1']
        result = run(command, out / 'worker.log', config=Config(timeout=300 if kind == 'teardown' else 600))
        write_json(out / 'result.json', dict(stage=args.stage, command=command,
            passed=result['valid_capture'], monitor=result, frozen_sources=freeze,
            cpu_gate=str(args.cpu_gate.resolve()), cpu_gate_manifest=digest(args.cpu_gate / 'manifest.json'),
            monitor_gate=None if args.monitor_gate is None else str(args.monitor_gate.resolve()),
            scope='single diagnostic, not comparative performance or universal measurement qualification'))
        return 0 if result['valid_capture'] else 2
    except BaseException as exc:
        write_json(out / 'failure.json', dict(error=repr(exc)))
        raise
    finally:
        changed = [p for p, sha in freeze.items() if digest(p) != sha]
        write_json(out / 'source_check.json', dict(changed=changed, unchanged=not changed))
        seal(out)
        if changed:
            raise RuntimeError('pilot source changed during acquisition: ' + repr(changed))


if __name__ == '__main__':
    raise SystemExit(main())
