"""Measure the SAM schema omission and reference policies under the same offer sequence."""
import argparse
from contextlib import ExitStack
import fcntl
import gzip
import json
import os
from pathlib import Path
import subprocess

from measure import measure, sha, source_identity


def schedule():
    cases = []
    for placement in ("resident", "offloaded"):
        for control in ("native-shared", "djinn-inline", "djinn-baseline"):
            cases.append((placement, 1, control, None))
    for block in (1, 2):
        for pi, placement in enumerate(("resident", "offloaded")):
            for cap in (None, 800, 900, 1000, 1536):
                if block == 2 and cap is not None:
                    continue
                pair = ["djinn-omission", "djinn-shared"]
                if (block + pi) % 2:
                    pair.reverse()
                cases.extend((placement, block, policy, cap) for policy in pair)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--phase", choices=("controls", "pairs", "all"), default="all")
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", PYTHONHASHSEED="0")
    for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "CUDA_LAUNCH_BLOCKING"):
        os.environ.pop(key, None)
    cases = schedule()
    manifest = {"schedule": cases, "runner_sha256": sha(Path(__file__)),
                "measure_sha256": sha(Path(__file__).with_name("measure.py")),
                "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,memory.total,driver_version",
                                                "--format=csv"], text=True)}
    path = root / "manifest.json"
    content = json.dumps(manifest, indent=2) + "\n"
    if path.exists() and path.read_text() != content:
        raise ValueError("existing benchmark manifest differs")
    path.write_text(content)
    for placement, block, policy, cap in cases:
        is_pair = policy in ("djinn-omission", "djinn-shared")
        if args.phase != "all" and is_pair != (args.phase == "pairs"):
            continue
        key = f"{placement}-{cap or 'roomy'}-{policy}-{block}"
        path = root / (key + ".json.gz")
        if path.exists():
            raise FileExistsError(path)
        with ExitStack() as locks:
            for lock in ("host-performance", "gpu0"):
                file = locks.enter_context(open(f"/tmp/djinn-resource-locks/{lock}.lock", "a"))
                fcntl.flock(file, fcntl.LOCK_EX)
            print(key, flush=True)
            identity = source_identity()
            data = measure(root / "workers" / key, placement, block, policy, cap)
            data["source"] = identity
            path.write_bytes(gzip.compress(json.dumps(data).encode(), mtime=0))


if __name__ == "__main__":
    main()
