"""Run one local benchmark and record NVML compute-owner changes throughout its window."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import pynvml


def ancestry(pid, owner):
    current = pid
    while current > 1:
        if current == owner:
            return True
        try:
            fields = Path(f"/proc/{current}/stat").read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            return False
        current = int(fields[1])  # state, ppid, ...
    return False


def main(log, command):
    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    known = {}
    foreign = set()
    previous = None
    samples = 0
    process = None
    with log.open("x", buffering=1) as out:
        def record(**fields):
            out.write(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), **fields))+"\n")

        def sample():
            nonlocal previous, samples
            current = {}
            for entry in pynvml.nvmlDeviceGetComputeRunningProcesses(gpu):
                pid = entry.pid
                if pid not in known:
                    known[pid] = bool(process and ancestry(pid, process.pid))
                if not known[pid]:
                    foreign.add(pid)
                current[pid] = dict(study=known[pid], memory_bytes=entry.usedGpuMemory)
            samples += 1
            if set(current) != previous:
                record(event="owners", owners=current)
                previous = set(current)

        try:
            sample()
            if foreign:
                record(event="end", child_exit=None, samples=samples, foreign=sorted(foreign))
                return 75
            # The child inherits the original affinity. Only the independent
            # NVML observer runs off the four benchmark cores.
            process = subprocess.Popen(command)
            observer_cpus = sorted(os.sched_getaffinity(0) - {8, 9, 10, 11})
            if observer_cpus:
                os.sched_setaffinity(0, {observer_cpus[0]})
            os.nice(10)
            record(event="start", child_pid=process.pid, observer_affinity=sorted(os.sched_getaffinity(0)))
            while process.poll() is None:
                sample()
                try:
                    process.wait(1)
                except subprocess.TimeoutExpired:
                    pass
            sample()
            record(event="end", child_exit=process.returncode, samples=samples, foreign=sorted(foreign))
            return process.returncode or (75 if foreign else 0)
        finally:
            if process and process.poll() is None:
                process.terminate()
                process.wait()
            pynvml.nvmlShutdown()


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), sys.argv[2:]))
