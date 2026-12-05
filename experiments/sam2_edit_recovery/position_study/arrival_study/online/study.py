"""Run the preregistered online admission comparison, one A40 worker per case."""
import argparse
from contextlib import ExitStack
import fcntl
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import sys

from policy import Observation, admission

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run import run_cell, source_identity

PATTERNS = ("resuming", "short_idle", "long_idle")
RULES = ("hold", "drain", "capacity", "online")
CAPS = (860, 1050)
ARMS = ("native", "djinn")
SEED = 20261205


def releases(pattern, block):
    rng = random.Random(SEED + block)
    traces = {
        "resuming": {"alice": 0, "bob": rng.randint(10, 25)},
        "short_idle": {"alice": rng.randint(250, 400), "bob": 0},
        "long_idle": {"alice": rng.randint(1400, 1700), "bob": 0},
    }
    return traces[pattern]


def schedule():
    pairs = list(product(PATTERNS, CAPS, RULES))
    random.Random(SEED).shuffle(pairs)
    result = []
    for block in (1, 2):
        for pattern, cap, rule in (pairs if block == 1 else reversed(pairs)):
            for arm in (ARMS if block == 1 else reversed(ARMS)):
                result.append((pattern, cap, rule, arm, block))
    return result


def file_name(case):
    return "-".join(map(str, case)) + ".json"


def harness_hashes():
    files = [HERE / name for name in ("policy.py", "study.py", "PROTOCOL.md")]
    files.append(HERE.parent / "run.py")
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in files}


def cell(case):
    pattern, cap, rule, arm, block = case
    def decide(cap_mib, live, ready):
        return admission(rule, Observation(cap_mib, live, ready))
    receipt = run_cell(arm, "resident", "undecided", pattern, block, "expandable",
                       checkpoint="cpu" if arm == "djinn" else None,
                       cap_mib=cap, releases=releases(pattern, block), decide=decide)
    receipt.update(rule=rule, process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   harness_hashes=harness_hashes())
    return receipt


def campaign(out):
    out.mkdir(parents=True, exist_ok=False)
    cases = schedule()
    manifest = dict(schema_version=2, allocator="expandable", source=source_identity(),
                    harness_hashes=harness_hashes(), schedule=cases)
    manifest["runner_sha256"] = manifest["harness_hashes"]["run.py"]
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", DJINN_IMPORT_MODE="managed",
               TQDM_DISABLE="1", PYTHONHASHSEED="0")
    for key in ("CUDA_LAUNCH_BLOCKING", "PYTORCH_ALLOC_CONF"):
        env.pop(key, None)
    for case in cases:
        name = file_name(case)
        print(name, flush=True)
        with ExitStack() as locks:
            for key in ("host-performance", "gpu0"):
                path = Path("/tmp/djinn-resource-locks") / (key + ".lock")
                path.parent.mkdir(exist_ok=True)
                lock = locks.enter_context(path.open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX)
            subprocess.run([sys.executable, "-B", __file__, str(out/name), "--cell", *map(str,case)],
                           env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cell", nargs=5)
    args = parser.parse_args()
    if args.cell:
        pattern, cap, rule, arm, block = args.cell
        data = cell((pattern, int(cap), rule, arm, int(block)))
        with args.out.open("x") as f:
            f.write(json.dumps(data, indent=2) + "\n")
    else:
        campaign(args.out)
