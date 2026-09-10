"""Read-only external host-category sampler for one identified acquisition tree.

No CUDA access, process signals, thresholds, or intervention. Needed because a
synchronous registration stage can prevent the worker's asyncio sampler running.
"""
import argparse
import json
from pathlib import Path
import time
import psutil


def sample(root):
    rows = []
    for process in [root] + root.children(recursive=True):
        try:
            fields = {}
            for line in Path(f'/proc/{process.pid}/status').read_text().splitlines():
                key, _, value = line.partition(':')
                if key in ('VmRSS','VmHWM','RssAnon','RssFile','RssShmem','VmSwap','VmLck'):
                    fields[key] = int(value.split()[0])*1024
            rows.append(dict(pid=process.pid, created=process.create_time(), fields=fields))
        except (psutil.NoSuchProcess, FileNotFoundError, ProcessLookupError):
            pass
    return rows


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--pid',type=int,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    root=psutil.Process(a.pid)
    if not any(x.endswith('/public_qualification.py') for x in root.cmdline()):
        raise ValueError('expected identified public acquisition, not arbitrary process')
    with a.out.open('x') as f:
        while root.is_running() and root.status() != psutil.STATUS_ZOMBIE:
            try:
                row=dict(time_ns=time.time_ns(), root_pid=root.pid, processes=sample(root))
            except psutil.NoSuchProcess:
                break
            f.write(json.dumps(row)+'\n');f.flush();time.sleep(1)
