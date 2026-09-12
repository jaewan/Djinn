"""Read-only external host-category sampler for one identified acquisition tree.

No CUDA access, process signals, thresholds, or intervention. Needed because a
synchronous registration stage can prevent the worker's asyncio sampler running.
"""
import argparse
import json
from pathlib import Path
import time
import psutil


STATUS_FIELDS = ('VmRSS','VmHWM','RssAnon','RssFile','RssShmem','VmSwap','VmLck')
# Kernel-aggregated reclaimability, which /proc/<pid>/status cannot express.
# The 70B attempt was refused at 120,426,921,984 owned RSS with only
# 473,083,904 anonymous bytes, i.e. overwhelmingly file-backed. Deciding
# whether that is a real host commitment needs clean/dirty and shared/private
# separation, not a larger RSS number.
ROLLUP_FIELDS = ('Rss','Pss','Shared_Clean','Shared_Dirty','Private_Clean',
                 'Private_Dirty','Referenced','Anonymous','Swap','Locked')


def _kv_bytes(path, wanted):
    """Parse a /proc key: N kB file. Returns (values, unreadable_keys)."""
    found = {}
    for line in Path(path).read_text().splitlines():
        key, _, value = line.partition(':')
        if key in wanted:
            parts = value.split()
            if parts and parts[0].isdigit():
                found[key] = int(parts[0]) * 1024
    return found, sorted(set(wanted) - set(found))


def sample(root):
    rows = []
    for process in [root] + root.children(recursive=True):
        try:
            fields, missing_status = _kv_bytes(f'/proc/{process.pid}/status', STATUS_FIELDS)
            try:
                rollup, missing_rollup = _kv_bytes(
                    f'/proc/{process.pid}/smaps_rollup', ROLLUP_FIELDS)
            except (FileNotFoundError, PermissionError, ProcessLookupError, OSError) as exc:
                # Absent is recorded as absent. A missing reclaimability reading
                # is not zero reclaimable and not zero pinned.
                rollup, missing_rollup = {}, [f'smaps_rollup unavailable: {type(exc).__name__}']
            faults = {}
            try:
                info = process.memory_info()
                stats = process.as_dict(attrs=['num_ctx_switches'])
                faults = dict(rss=info.rss, vms=info.vms,
                              ctx_switches=list(stats.get('num_ctx_switches') or ()))
                with Path(f'/proc/{process.pid}/stat').open() as f:
                    parts = f.read().rsplit(') ', 1)[-1].split()
                # minflt/majflt are fields 10/12 after the comm field.
                faults.update(minflt=int(parts[7]), majflt=int(parts[9]))
            except (psutil.Error, OSError, IndexError, ValueError):
                faults = faults or {}
            rows.append(dict(pid=process.pid, created=process.create_time(),
                             fields=fields, rollup=rollup, counters=faults,
                             unreadable=missing_status + missing_rollup))
        except (psutil.NoSuchProcess, FileNotFoundError, ProcessLookupError):
            pass
    return rows


def host_state():
    """Whole-host context. Owned RSS alone does not say what the host has left."""
    memory, swap = psutil.virtual_memory(), psutil.swap_memory()
    return dict(available=memory.available, total=memory.total, used=memory.used,
                cached=getattr(memory, 'cached', None), free=memory.free,
                swap_used=swap.used, swap_total=swap.total)


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--pid',type=int,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    root=psutil.Process(a.pid)
    if not any(x.endswith('/public_qualification.py') for x in root.cmdline()):
        raise ValueError('expected identified public acquisition, not arbitrary process')
    with a.out.open('x') as f:
        while root.is_running() and root.status() != psutil.STATUS_ZOMBIE:
            try:
                row=dict(time_ns=time.time_ns(), root_pid=root.pid,
                         schema='capacity-host-observation/2',
                         host=host_state(), processes=sample(root))
            except psutil.NoSuchProcess:
                break
            f.write(json.dumps(row)+'\n');f.flush();time.sleep(1)
