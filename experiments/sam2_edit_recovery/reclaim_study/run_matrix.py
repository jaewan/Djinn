"""Run the fixed development matrix under the shared A40 and host locks."""
import argparse
from contextlib import ExitStack
import fcntl
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ARMS = ["keep", "callback", "delegated", "self", "queue", "serial"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="2", PYTHONHASHSEED="0")
    env.pop("PYTORCH_ALLOC_CONF", None)
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    schedule = []
    # Reverse the order of both placements and policies in the second block.
    for block in (1, 2):
        placements = ["resident", "offloaded"]
        arms = ARMS
        if block == 2:
            placements = placements[::-1]
            arms = arms[::-1]
        for placement in placements:
            schedule.extend((block, placement, 900, arm) for arm in arms)
    for placement in ("resident", "offloaded"):
        for cap in (800, 1536):
            schedule.extend((1, placement, cap, arm) for arm in ARMS)
    (args.out/"schedule.json").write_text(json.dumps(schedule, indent=2)+"\n")
    with ExitStack() as locks:
        for name in ("host-performance", "gpu0"):
            lock = locks.enter_context(open("/tmp/djinn-resource-locks/"+name+".lock", "a"))
            fcntl.flock(lock, fcntl.LOCK_EX)
        for block, placement, cap, arm in schedule:
            stem = f"{placement}-{cap}-{arm}-{block}"
            print(stem, flush=True)
            out = args.out/(stem+".json")
            with (args.out/(stem+".log")).open("x") as log:
                subprocess.run([sys.executable, "-B", str(HERE/"benchmark_reclaim.py"),
                                "--placement", placement, "--cap-mib", str(cap), "--arm", arm,
                                "--out", str(out)], env=env, stdout=log, stderr=log, check=True)
            raw = out.read_bytes()
            (args.out/(stem+".json.gz")).write_bytes(gzip.compress(raw, mtime=0))
            out.unlink()


if __name__ == "__main__":
    main()
