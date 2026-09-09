"""Preserve exact CPU-test command, full logs and exit status under the host lock."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import time
from evidence import seal, snapshot, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('command', nargs=argparse.REMAINDER)
    a = ap.parse_args()
    command = a.command[1:] if a.command[:1] == ['--'] else a.command
    if not command:
        raise ValueError('missing command')
    with open('/tmp/djinn-resource-locks/host-performance.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        named_sources = [Path(arg.split('::', 1)[0]) for arg in command
                         if arg.split('::', 1)[0].endswith('.py')]
        out = snapshot(a.out, [p for p in named_sources if p.is_file()])
        started = time.monotonic()
        with (out / 'stdout.log').open('x') as stdout, (out / 'stderr.log').open('x') as stderr:
            run = subprocess.run(command, stdout=stdout, stderr=stderr,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                         OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'), timeout=300)
        write_json(out / 'command.json', {'command': command, 'returncode': run.returncode,
                   'elapsed_s': time.monotonic() - started, 'cuda_visible_devices': '', 'host_lock': 'exclusive'})
        seal(out)
        print((out / 'stdout.log').read_text())
        print((out / 'stderr.log').read_text())
        return run.returncode


if __name__ == '__main__':
    raise SystemExit(main())
