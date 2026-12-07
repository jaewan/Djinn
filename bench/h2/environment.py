"""Read-only host snapshot taken outside each timed sequence."""
from pathlib import Path
import datetime
import json
import os
import platform
import subprocess
import sys


def output(command):
    p = subprocess.run(command,capture_output=True,text=True)
    return p.stdout.strip() if p.returncode == 0 else p.stderr.strip()


root = Path("/sys/devices/system/cpu")
settings = {}
for cpu in (8,9,10,11):
    p = root/f"cpu{cpu}"/"cpufreq"
    settings[str(cpu)] = {k: (p/k).read_text().strip() for k in ("scaling_governor","scaling_cur_freq") if (p/k).exists()}
print(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),hostname=platform.node(),
    kernel=platform.release(),current_affinity=sorted(os.sched_getaffinity(0)),cpu_settings=settings,
    host_load=os.getloadavg(),gpu=output(["nvidia-smi","--query-gpu=name,uuid,driver_version,memory.total,memory.used",
        "--format=csv,noheader"]),compute=output(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader"])),indent=2))
