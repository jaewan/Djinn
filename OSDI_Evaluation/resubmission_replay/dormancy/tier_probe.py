"""Does allocating LMCache's host tier stall the machine?

A soft lockup holds ONE cpu in the kernel, so a userspace timer on another core
sees nothing. PSI does: /proc/pressure/* counts cumulative microseconds during
which tasks were stalled on memory or cpu, which is the same condition the
watchdog trips on. Sampled across the allocation, a jump says the tier was
taken in one uninterruptible piece; a flat line says it was taken
incrementally and its size is not a hazard.
"""
import json, os, subprocess, sys, threading, time

TIER_GB = float(sys.argv[1]) if len(sys.argv) > 1 else 32.0
VENV = "/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-r7-incumbent-complete-py311"


def psi(kind):
    try:
        with open(f"/proc/pressure/{kind}") as h:
            for line in h:
                if line.startswith("full"):
                    return int(line.split("total=")[1])
    except (OSError, IndexError, ValueError):
        return None
    return None


def mem_free_gb():
    with open("/proc/meminfo") as h:
        for line in h:
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 1024 ** 2
    return None


samples = []
stop = threading.Event()


def sampler():
    while not stop.is_set():
        samples.append((time.monotonic(), psi("memory"), psi("cpu"), mem_free_gb()))
        time.sleep(0.25)


child = f'''
import os
os.environ["LMCACHE_LOCAL_CPU"] = "True"
os.environ["LMCACHE_MAX_LOCAL_CPU_SIZE"] = "{TIER_GB}"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
from vllm import LLM
from vllm.config import KVTransferConfig
llm = LLM(model="NousResearch/Meta-Llama-3-8B",
          revision="315b20096dc791d381d514deb5f8bd9c8d6d3061",
          tokenizer_revision="315b20096dc791d381d514deb5f8bd9c8d6d3061",
          dtype="float16", max_model_len=1056, gpu_memory_utilization=0.9,
          block_size=16, enforce_eager=False, enable_prefix_caching=True,
          kv_transfer_config=KVTransferConfig(kv_connector="LMCacheConnectorV1",
                                              kv_role="kv_both"))
print("ENGINE_UP")
'''

thread = threading.Thread(target=sampler, daemon=True)
thread.start()
env = dict(os.environ, PATH=f"{VENV}/bin:" + os.environ.get("PATH", ""))
started = time.monotonic()
proc = subprocess.run([f"{VENV}/bin/python", "-c", child], env=env,
                      capture_output=True, text=True, timeout=1500)
stop.set(); thread.join(timeout=3)

ok = "ENGINE_UP" in proc.stdout
gaps, mem_stall, cpu_stall, low_free = [], 0, 0, None
for (t0, m0, c0, f0), (t1, m1, c1, f1) in zip(samples, samples[1:]):
    gaps.append(t1 - t0)
    if m0 is not None and m1 is not None: mem_stall += m1 - m0
    if c0 is not None and c1 is not None: cpu_stall += c1 - c0
    low_free = f1 if low_free is None else min(low_free, f1)

print(json.dumps({
    "tier_gb": TIER_GB,
    "engine_started": ok,
    "elapsed_s": round(time.monotonic() - started, 1),
    "samples": len(samples),
    "max_sample_gap_s": round(max(gaps), 2) if gaps else None,
    "memory_stall_s": round(mem_stall / 1e6, 3),
    "cpu_stall_s": round(cpu_stall / 1e6, 3),
    "min_available_gb": round(low_free, 1) if low_free else None,
    "stderr_tail": proc.stderr[-300:] if not ok else "",
}, indent=2))
