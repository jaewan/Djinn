"""Low-rate process RSS observation for experiment qualification, never admission."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import threading
import time

import psutil


def _sample(root_pid, descendants):
    root = psutil.Process(root_pid)
    processes = [root]
    if descendants:
        processes += root.children(recursive=True)
    rows = []
    for process in processes:
        try:
            info = process.memory_info()
            rows.append(dict(pid=process.pid, rss_bytes=info.rss,
                             vms_bytes=info.vms, name=process.name()))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    memory = psutil.virtual_memory()
    return dict(
        monotonic_s=time.monotonic(), processes=rows,
        process_count=len(rows), rss_bytes=sum(row["rss_bytes"] for row in rows),
        vms_bytes=sum(row["vms_bytes"] for row in rows),
        host_available_bytes=memory.available,
    )


@contextmanager
def observe_process_memory(output, root_pid=None, *, descendants=True, period=.25):
    """Sample one owned process tree without changing its memory policy.

    RSS is intentionally reported as an observation rather than physical unique
    memory: shared mappings can be counted once per process. The managed payload
    quota remains the admission authority.
    """
    if root_pid is None:
        root_pid = os.getpid()
    if type(root_pid) is not int or root_pid <= 0 or period <= 0:
        raise ValueError("memory observer requires a live pid and positive period")
    output = Path(output)
    stop = threading.Event()
    samples = []

    def collect():
        while not stop.is_set():
            try:
                samples.append(_sample(root_pid, descendants))
            except psutil.NoSuchProcess:
                break
            stop.wait(period)

    thread = threading.Thread(target=collect, name="djinn-rss-observer", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=max(1.0, 2 * period))
        try:
            samples.append(_sample(root_pid, descendants))
        except psutil.NoSuchProcess:
            pass
        record = dict(
            schema="djinn.process-rss-observation/1", root_pid=root_pid,
            descendants=descendants, period_seconds=period,
            semantics=("sum of per-process RSS; shared mappings may be counted more than once; "
                       "observation only, not an admission or physical-memory guarantee"),
            samples=samples,
            peak_rss_bytes=max((sample["rss_bytes"] for sample in samples), default=None),
            minimum_host_available_bytes=min(
                (sample["host_available_bytes"] for sample in samples), default=None
            ),
        )
        output.write_text(json.dumps(record, indent=2) + "\n")

