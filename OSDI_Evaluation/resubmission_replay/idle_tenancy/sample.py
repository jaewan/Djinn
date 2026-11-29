"""Read-only longitudinal sample of GPU tenancy on a shared interactive host.

Records what each compute process HOLDS and whether the device is doing any
work. Touches nothing: no signals, no GPU allocation, and no reading of other
users' files -- only nvidia-smi queries and /proc metadata already visible to
ps. Bounded lifetime so it cannot be forgotten on a shared machine.
"""
import json
import subprocess
import time
from pathlib import Path

OUT = Path.home() / "idle_tenant_trace" / "tenancy.jsonl"
PERIOD_S = 60
DURATION_S = 12 * 3600


def smi(query):
    cmd = ["nvidia-smi", "--format=csv,noheader,nounits", query]
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return ""


def ps_fields(pid):
    try:
        out = subprocess.run(["ps", "-o", "user=,etimes=,%cpu=,rss=", "-p", str(pid)],
                             capture_output=True, text=True, timeout=10).stdout.split()
        return dict(user=out[0], etime_s=int(out[1]), cpu_pct=float(out[2]), rss_kb=int(out[3]))
    except (subprocess.SubprocessError, OSError, ValueError, IndexError):
        return {}


def main():
    end = time.time() + DURATION_S
    with OUT.open("a") as sink:
        while time.time() < end:
            row = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            parts = [p.strip() for p in smi(
                "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total").split(",")]
            if len(parts) == 4 and all(p.isdigit() for p in parts):
                row.update(gpu_util_pct=int(parts[0]), mem_util_pct=int(parts[1]),
                           mem_used_mib=int(parts[2]), mem_total_mib=int(parts[3]))
            procs = []
            for line in smi("--query-compute-apps=pid,used_memory").splitlines():
                bits = [b.strip() for b in line.split(",")]
                if len(bits) != 2 or not bits[0].isdigit():
                    continue
                entry = {"pid": int(bits[0]), "gpu_mib": int(bits[1])}
                entry.update(ps_fields(bits[0]))
                procs.append(entry)
            row["processes"] = procs
            row["tenant_count"] = len(procs)
            row["tenant_gpu_mib"] = sum(p["gpu_mib"] for p in procs)
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            time.sleep(PERIOD_S)


if __name__ == "__main__":
    main()
