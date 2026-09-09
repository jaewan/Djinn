"""Preserve per-file CPU test outputs and the import-order regression check."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from fleet_common import HERE, capture, seal, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--all-fleet', action='store_true', help='include all prospective R9-S helper tests')
    a = ap.parse_args()
    out = capture(a.out)
    selected = str(HERE if a.all_fleet else HERE / 'test_fleet.py')
    victim = 'tests/test_generation_boundary_contract.py'
    records = []
    try:
        for name, files in [('fleet', [selected]), ('boundary_baseline', [victim]),
                            ('fleet_then_boundary', [selected, victim])]:
            command = [sys.executable, '-B', '-m', 'pytest', *files, '-q', '-p', 'no:cacheprovider']
            with (out / (name + '.log')).open('x') as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1'))
            records.append({'command': command, 'returncode': result.returncode, 'log': name + '.log'})
        write_json(out / 'tests.json', {'checks': records, 'all_passed': all(r['returncode'] == 0 for r in records),
            'scope': 'selected per-file CPU tests and import order; not full repository, GPU or race coverage'})
        return 0 if all(r['returncode'] == 0 for r in records) else 2
    finally:
        seal(out)


if __name__ == '__main__':
    raise SystemExit(main())
