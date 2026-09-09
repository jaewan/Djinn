"""Fresh-process, per-file checks with the actual test source preserved.

Run under run_guarded.py --exclusive-host. CPU files explicitly hide CUDA;
GPU files retain the guard's device. This is a focused gate, not the full suite.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from evidence import REPO, snapshot, seal, write_json

HERE = Path(__file__).resolve().parent
CPU = ['test_comparison_backend.py', 'test_regions.py',
       'test_runtime_continuation.py', 'test_reference_baseline.py']
GPU = ['test_ring_failure_contract.py', 'test_ring_slot_and_lookahead.py',
       'test_ring_layout_policy.py', 'test_ring_tied_mixed_residency.py',
       'test_ws1e_weight_streamer_war.py', 'test_ring_actual_forward_boundary.py',
       'test_ring_registration_exclusivity.py', 'test_ring_resident_params_bound.py',
       'test_ring_streamed_model_not_moved_to_device.py',
       'test_c3_streamed_activation_custody.py']


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True); a = ap.parse_args()
    files = [('cpu', HERE / name) for name in CPU] + [('gpu', REPO / 'tests' / name) for name in GPU]
    test_config = [REPO / name for name in ('conftest.py', 'tests/conftest.py', 'pytest.ini', 'pyproject.toml', 'setup.cfg')]
    out = snapshot(a.out, [path for _, path in files] + [p for p in test_config if p.is_file()])
    report = {'scope': 'focused per-file regressions, not full-repository status', 'files': [], 'completed': False}
    try:
        for index, (mode, path) in enumerate(files):
            command = [sys.executable, '-m', 'pytest', '-p', 'no:cacheprovider', str(path), '-vv', '-rf']
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
            if mode == 'cpu': env['CUDA_VISIBLE_DEVICES'] = ''
            start = time.monotonic()
            with (out / f'{index:02d}_{path.stem}.log').open('x') as log:
                result = subprocess.run(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=120)
            row = {'file': str(path), 'mode': mode, 'command': command, 'returncode': result.returncode,
                   'cuda_visible_devices': env.get('CUDA_VISIBLE_DEVICES'), 'elapsed_s': time.monotonic() - start}
            report['files'].append(row); print(json.dumps(row), flush=True)
        report['completed'] = True
    except BaseException as exc: report.update(error=repr(exc), traceback=traceback.format_exc())
    finally:
        report['qualified'] = report['completed'] and all(r['returncode'] == 0 for r in report['files'])
        write_json(out / 'result.json', report); seal(out)
    return 0 if report['qualified'] else 2


if __name__ == '__main__': raise SystemExit(main())
