"""R3 exclusive launcher with continuous GPU census and conservative host fuse.

RSS is summed at each sample, not from independent process high-water marks.
Shared pages can be counted twice; this is a conservative safety bound, not a
measurement of unique physical host memory. Only our own process group is killed.
"""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from fleet_common import write_json


def census():
    # A stuck diagnostic must not disable the arm timeout or host safety fuse.
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                            capture_output=True, text=True, check=True, timeout=5)
    rows = []
    for line in result.stdout.strip().splitlines():
        pid, memory = line.split(',')
        rows.append({'pid': int(pid.strip()), 'memory_mib': memory.strip()})
    return rows


def host_sample(pgid, proc=Path('/proc')):
    processes = []
    for path in proc.iterdir():
        if not path.name.isdigit():
            continue
        try:
            stat = (path / 'stat').read_text()
            fields = stat[stat.rfind(')') + 2:].split()
            if int(fields[2]) != pgid or fields[0] == 'Z':
                continue
            status = {}
            for line in (path / 'status').read_text().splitlines():
                k, _, value = line.partition(':')
                if k in ('VmRSS', 'VmHWM'):
                    status[k] = int(value.split()[0]) * 1024
            processes.append({'pid': int(path.name), **status})
        except (FileNotFoundError, ProcessLookupError):
            continue
    available = next(int(line.split()[1]) * 1024 for line in (proc / 'meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:'))
    return {'processes': processes, 'rss_sum_bytes': sum(p.get('VmRSS', 0) for p in processes),
            'host_mem_available_bytes': available}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', type=Path, required=True)
    ap.add_argument('--timeout', type=float, default=1800)
    ap.add_argument('--host-rss-gib', type=float, default=96)
    ap.add_argument('--min-available-gib', type=float, default=8)
    ap.add_argument('command', nargs=argparse.REMAINDER)
    a = ap.parse_args()
    command = a.command[1:] if a.command[:1] == ['--'] else a.command
    if (not command or not all(math.isfinite(v) for v in (a.timeout, a.host_rss_gib, a.min_available_gib)) or
            a.timeout <= 0 or a.host_rss_gib <= 0 or a.min_available_gib < 0):
        raise ValueError('command and positive resource bounds required')
    locks = []
    for name in ('host-performance.lock', 'gpu0.lock', 'gpu0-a40.lock'):
        handle = open('/tmp/djinn-resource-locks/' + name, 'a')
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(handle)
    if census():
        raise RuntimeError('competing GPU process before launch')
    a.log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1',
               HF_HUB_CACHE='/home/anna_yoon/.cache/huggingface/hub', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
               PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    if Path(command[0]).is_absolute():
        env['PATH'] = str(Path(command[0]).parent) + os.pathsep + env.get('PATH', '')
    failure = None
    cleanup = {}
    with a.log.open('x') as log, a.log.with_suffix('.census.jsonl').open('x') as trace:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        start = time.monotonic()
        def interrupted(signum, frame):
            raise InterruptedError(f'launcher received signal {signum}')
        old_term_handler = signal.signal(signal.SIGTERM, interrupted)
        def owned_processes():
            nonlocal failure
            try:
                return host_sample(child.pid)['processes']
            except Exception as exc:
                failure = failure or 'cleanup host observation failed: ' + repr(exc)
                return [{'pid': child.pid, 'observation_unavailable': True}]
        try:
            while child.poll() is None:
                gpu = census()
                foreign = []
                for row in gpu:
                    try:
                        if os.getpgid(row['pid']) != child.pid:
                            foreign.append(row)
                    except ProcessLookupError:
                        pass
                host = host_sample(child.pid)
                elapsed = time.monotonic() - start
                trace.write(json.dumps({'elapsed_s': elapsed, 'processes': gpu, 'foreign': foreign,
                                        'host': host}) + '\n')
                trace.flush()
                if foreign:
                    raise RuntimeError('foreign GPU work invalidates capture')
                if host['rss_sum_bytes'] > a.host_rss_gib * 1024**3:
                    raise MemoryError('declared simultaneous process-group RSS safety ceiling exceeded')
                if host['host_mem_available_bytes'] < a.min_available_gib * 1024**3:
                    raise MemoryError('declared host MemAvailable safety floor crossed')
                if elapsed > a.timeout:
                    raise TimeoutError('declared arm timeout')
                time.sleep(1)
        except BaseException as exc:
            failure = repr(exc)
        finally:
            # Even if the driver has exited, an owned engine descendant may remain.
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            remaining = owned_processes()
            cleanup['before'] = remaining
            if child.poll() is not None:
                deadline = time.monotonic() + 2
                while remaining and time.monotonic() < deadline:
                    time.sleep(.1)
                    remaining = owned_processes()
            if remaining or child.poll() is None:
                if child.poll() is not None and not failure:
                    failure = 'owned descendants remained after driver exit'
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + 10
                while owned_processes() and time.monotonic() < deadline:
                    child.poll()
                    time.sleep(.1)
                if owned_processes():
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                failure = failure or 'owned driver did not exit after termination'
            deadline = time.monotonic() + 5
            remaining = owned_processes()
            while remaining and time.monotonic() < deadline:
                time.sleep(.1)
                remaining = owned_processes()
            cleanup['after'] = remaining
            if remaining:
                failure = failure or 'owned descendants survived termination'
            signal.signal(signal.SIGTERM, old_term_handler)
    try:
        final_gpu = census()
    except Exception as exc:
        final_gpu = None
        failure = failure or 'final GPU observation failed: ' + repr(exc)
    if final_gpu:
        failure = failure or 'GPU contexts remained at final observation'
    status = {'command': command, 'returncode': child.returncode, 'failure': failure,
              'elapsed_s': time.monotonic() - start, 'final_gpu_census': final_gpu,
              'owned_process_cleanup': cleanup,
              'host_rss_gib_ceiling': a.host_rss_gib, 'min_available_gib': a.min_available_gib,
              'host_metric': 'sampled simultaneous process-group RSS sum; shared pages may be counted twice'}
    write_json(a.log.with_suffix('.status.json'), status)
    print(json.dumps(status), flush=True)
    return 1 if failure or child.returncode else 0


if __name__ == '__main__':
    raise SystemExit(main())
