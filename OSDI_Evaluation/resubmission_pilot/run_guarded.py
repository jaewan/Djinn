"""Exclusive one-GPU launcher; preserve logs and reject foreign CUDA work.

Explicit host paths and a full physical GPU UUID are required. Resource locks
coordinate cooperating launchers; the sampled census is not an OS reservation.
"""
import argparse
from contextlib import ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time

# H100 host CLI queries normally take about 2.5 seconds; three seconds left
# insufficient scheduling margin and caused a preserved pre-output refusal.
# This bounds each query, without changing the declared acquisition deadline.
QUERY_TIMEOUT_S = 10
MAX_TIMEOUT_S = 3600


def query(fields, *, apps=False):
    return subprocess.run([
        'nvidia-smi', '--query-compute-apps=' + fields if apps else '--query-gpu=' + fields,
        '--format=csv,noheader,nounits'], capture_output=True, text=True,
        check=True, timeout=QUERY_TIMEOUT_S).stdout.strip().splitlines()


def census():
    rows = []
    for line in query('pid,used_memory', apps=True):
        pid, mem = line.split(',')
        rows.append({'pid': int(pid.strip()), 'memory_mib': mem.strip()})
    return rows


def device_snapshot(expected_uuid):
    rows = query('uuid,name,driver_version,memory.total,mig.mode.current')
    if len(rows) != 1:
        raise RuntimeError('exclusive replay requires one unambiguous physical GPU')
    uuid, name, driver, total, mig = [v.strip() for v in rows[0].split(',')]
    if uuid != expected_uuid or mig not in {'Disabled', '[N/A]', 'N/A'}:
        raise RuntimeError('physical GPU UUID differs or MIG is enabled/unknown')
    return dict(uuid=uuid, name=name, driver=driver, memory_total_mib=int(total), mig=mig)


def group_members(pgid):
    members = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            raw = (entry / 'stat').read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue
        fields = raw[raw.rfind(')') + 2:].split()
        if int(fields[2]) == pgid and fields[0] not in {'Z', 'X'}:
            if int(fields[3]) != pgid:
                raise RuntimeError('unexpected session in owned process group')
            members.append(int(entry.name))
    return members


def stop_owned_group(child):
    # Also clean orphan workers after the group leader has already exited.
    receipt = {'created_pgid': child.pid, 'signals': [], 'active_remaining': None,
               'cleanup_complete': False}
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(child.pid, sig)
            receipt['signals'].append(int(sig))
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 2
        while True:
            child.poll()
            receipt['active_remaining'] = group_members(child.pid)
            if not receipt['active_remaining']:
                child.wait(timeout=2)
                receipt['cleanup_complete'] = True
                return receipt
            if time.monotonic() >= deadline:
                break
            time.sleep(.05)
    return receipt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--log', type=Path, required=True)
    ap.add_argument('--lock-dir', type=Path, required=True)
    ap.add_argument('--hf-hub-cache', type=Path, required=True)
    ap.add_argument('--gpu-uuid', required=True)
    ap.add_argument('--exclusive-host', action='store_true')
    ap.add_argument('--timeout', type=float, default=1200)
    ap.add_argument('command', nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.command[1:] if a.command[:1] == ['--'] else a.command
    if not cmd or not math.isfinite(a.timeout) or not 0 < a.timeout <= MAX_TIMEOUT_S:
        raise ValueError('command and finite bounded timeout required')
    if not re.fullmatch(r'GPU-[0-9a-fA-F-]+', a.gpu_uuid):
        raise ValueError('full physical GPU UUID required')
    if not all(p.is_absolute() for p in (a.log, a.lock_dir, a.hf_hub_cache)):
        raise ValueError('log, lock directory and cache must be absolute host paths')
    if not a.hf_hub_cache.is_dir():
        raise ValueError('existing host checkpoint cache required; launcher is offline')
    a.log, a.lock_dir, a.hf_hub_cache = (p.resolve() for p in (a.log, a.lock_dir, a.hf_hub_cache))
    paths = [a.log, a.log.with_suffix('.census.jsonl'), a.log.with_suffix('.status.json')]
    if len(set(paths)) != 3 or any(p.exists() for p in paths):
        raise ValueError('fresh distinct log/census/status paths required')
    a.lock_dir.mkdir(parents=True, exist_ok=True)
    a.log.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        # Preserve aliases used by earlier guards in the chosen common lock dir.
        names = [('host-performance.lock', fcntl.LOCK_EX if a.exclusive_host else fcntl.LOCK_SH),
                 ('gpu0.lock', fcntl.LOCK_EX), ('gpu0-a40.lock', fcntl.LOCK_EX),
                 (a.gpu_uuid + '.lock', fcntl.LOCK_EX)]
        for name, mode in names:
            lock = stack.enter_context((a.lock_dir / name).open('a'))
            fcntl.flock(lock, mode | fcntl.LOCK_NB)
        log = stack.enter_context(paths[0].open('x'))
        trace = stack.enter_context(paths[1].open('x'))
        status_stream = stack.enter_context(paths[2].open('x'))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu_uuid, HF_HUB_OFFLINE='1',
                   TRANSFORMERS_OFFLINE='1', HF_HUB_CACHE=str(a.hf_hub_cache),
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
        if Path(cmd[0]).is_absolute():
            env['PATH'] = str(Path(cmd[0]).parent) + os.pathsep + env.get('PATH', '')
        child = None
        started = time.monotonic()
        failure = initial = final_device = final_rows = cleanup = None
        try:
            initial = device_snapshot(a.gpu_uuid)
            if census():
                raise RuntimeError('competing GPU process before launch')
            child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            while child.poll() is None:
                rows = census()
                foreign = []
                for row in rows:
                    try:
                        same = os.getpgid(row['pid']) == child.pid
                    except ProcessLookupError:
                        continue
                    if not same:
                        foreign.append(row)
                trace.write(json.dumps({'elapsed_s': time.monotonic()-started, 'processes': rows, 'foreign': foreign})+'\n')
                trace.flush()
                if foreign:
                    raise RuntimeError('foreign CUDA process appeared; invalidating run')
                if time.monotonic()-started > a.timeout:
                    raise TimeoutError('declared run timeout')
                time.sleep(1)
        except BaseException as exc:
            failure = repr(exc)
        finally:
            if child is not None:
                try:
                    cleanup = stop_owned_group(child)
                    if not cleanup['cleanup_complete']:
                        failure = failure or 'owned process group cleanup incomplete'
                except BaseException as exc:
                    failure = failure or 'owned cleanup failed: ' + repr(exc)
            try:
                final_device = device_snapshot(a.gpu_uuid)
                final_rows = census()
                if final_rows:
                    failure = failure or 'final GPU census is not empty'
            except BaseException as exc:
                failure = failure or 'final GPU census/identity unknown: ' + repr(exc)
        # Keep the existing exclusive-reducer contract, with additional custody.
        status = {'command': cmd, 'returncode': child.returncode if child else None,
                  'failure': failure, 'elapsed_s': time.monotonic()-started,
                  'final_gpu_census': final_rows, 'exclusive_host': a.exclusive_host,
                  'initial_device': initial, 'final_device': final_device,
                  'lock_dir': str(a.lock_dir), 'lock_names': [n for n, _ in names],
                  'hf_hub_cache': str(a.hf_hub_cache), 'timeout_s': a.timeout,
                  'group_cleanup': cleanup, 'peer_termination_attempts': 0}
        json.dump(status, status_stream, indent=2)
        print(json.dumps(status), flush=True)
        return 0 if not failure and child is not None and child.returncode == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
