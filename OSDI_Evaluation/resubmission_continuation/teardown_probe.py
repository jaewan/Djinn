"""Ten bounded shutdown probes, stopping at the first failure; never pooled."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from evidence import REPO, snapshot, seal, write_json


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); out = snapshot(a.out); rows = []
    for index in range(10):
        capture = REPO / 'artifacts/resubmission' / f'20260907_r9e_teardown_probe{index + 2}_v1'
        command = [sys.executable, str(REPO / 'OSDI_Evaluation/resubmission_pilot/run_guarded.py'),
            '--exclusive-host', '--timeout', '240', '--log', str(out / f'probe_{index:02d}.log'), '--',
            sys.executable, str(Path(__file__).with_name('comparison_run.py')), 'run',
            '--protocol', str(Path(__file__).with_name('efficiency_protocol.json')), '--arm', 'djinn',
            '--configuration', 'djinn_sized', '--mode', 'pilot', '--block', '1',
            '--scope', str(REPO / 'artifacts/resubmission/20260907_r9_scope_v1'),
            '--reference', str(REPO / 'artifacts/resubmission/20260907_r9_gpt2_reference_v1'), '--out', str(capture)]
        result = subprocess.run(command, cwd=REPO)
        rows.append({'index': index, 'command': command, 'returncode': result.returncode, 'capture': str(capture)})
        print(json.dumps({'index': index, 'returncode': result.returncode}), flush=True)
        if result.returncode: break
    write_json(out / 'result.json', {'scope': 'diagnostic only, not timing comparison', 'rows': rows,
        'failure_reproduced': any(r['returncode'] for r in rows)})
    seal(out)
    return 0


if __name__ == '__main__': raise SystemExit(main())
