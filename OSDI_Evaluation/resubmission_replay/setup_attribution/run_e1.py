"""Run a re-prepared E1 job set in its recorded order, with phase tracing on.

The stage order is mandatory: full200pilot's guard refuses without a complete,
same-source control12 reduction. Each role gets its own trace file so the public
arm's registrations and retirements stay separable from anything else.

  python run_e1.py <commands.json> <stage> [role ...]
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main(argv):
    commands = Path(argv[1]).resolve()
    stage = argv[2]
    only = set(argv[3:]) or None
    spec = json.loads(commands.read_text())
    jobs = spec["jobs"][stage]
    traces = commands.parent / "phase_traces"
    traces.mkdir(exist_ok=True)

    for job in jobs:
        if only and job["name"] not in only:
            continue
        env = dict(os.environ)
        env.update(job["environment"])
        # A reduce step runs without CUDA and registers nothing; tracing it would
        # only create an empty file.
        if env.get("CUDA_VISIBLE_DEVICES") and not os.environ.get("RUN_E1_NO_TRACE"):
            env["DJINN_REGISTRATION_PHASE_TRACE"] = str(traces / f"{stage}_{job['name']}.jsonl")
        began = time.monotonic()
        print(f"=== {stage}/{job['name']} ===", flush=True)
        result = subprocess.run(job["argv"], env=env, cwd=str(Path(spec_repo(spec))))
        elapsed = time.monotonic() - began
        print(f"=== {stage}/{job['name']} rc={result.returncode} in {elapsed:.1f}s ===", flush=True)
        if result.returncode != 0:
            return result.returncode
    return 0


def spec_repo(spec):
    for job in spec["jobs"].values():
        for entry in job:
            path = entry["environment"].get("PYTHONPATH")
            if path:
                return path
    return "."


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
