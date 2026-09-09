"""Execute a prewritten guarded command list sequentially; stop on first failure."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time
import traceback
from evidence import REPO, digest, seal, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--campaign', type=Path, required=True)
    a = ap.parse_args(); out = a.campaign
    if not out.resolve().is_relative_to(REPO / 'artifacts/resubmission') or (out / 'campaign.json').exists():
        raise ValueError('fresh in-scope campaign required')
    planned = out / 'planned_commands.json'; identity = digest(planned)
    jobs = json.loads(planned.read_text()); shutil.copyfile(__file__, out / 'launcher.py')
    report = {'completed': False, 'planned_sha256': identity, 'executions': [], 'captures': [j['capture'] for j in jobs]}
    try:
        with (out / 'progress.jsonl').open('x') as progress:
            for i, job in enumerate(jobs):
                if digest(planned) != identity: raise ValueError('prospective command list changed')
                command = shlex.split(job['cmd']); env = dict(os.environ)
                while command and re.match(r'^[A-Za-z_][A-Za-z0-9_]*=', command[0]):
                    k, v = command.pop(0).split('=', 1); env[k] = v
                if '--exclusive-host' not in command or not any(p.endswith('resubmission_pilot/run_guarded.py') for p in command):
                    raise ValueError('unguarded GPU command refused')
                print(json.dumps({'starting': i, 'total': len(jobs), 'name': job['name']}), flush=True)
                started = time.monotonic()
                with (out / f'command_{i:02d}.log').open('x') as log:
                    result = subprocess.run(command, env=env, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
                row = {'index': i, 'name': job['name'], 'returncode': result.returncode, 'elapsed_s': time.monotonic()-started}
                report['executions'].append(row); progress.write(json.dumps(row)+'\n'); progress.flush()
                print(json.dumps(row), flush=True)
                if result.returncode: raise RuntimeError('stopped at failed command '+str(i))
        report['completed'] = True
    except BaseException as exc: report.update(error=repr(exc), traceback=traceback.format_exc())
    finally: write_json(out / 'campaign.json', report); seal(out)
    return 0 if report['completed'] else 2


if __name__ == '__main__': raise SystemExit(main())
