"""Freeze caps, arrival traces and deadline/prediction inputs before mixed timing."""

import argparse
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import median
import subprocess


def p95(samples):
    return sorted(samples)[ceil(.95 * len(samples)) - 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--roomy", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = {name: path.read_bytes() for name, path in (
        ("calibration", args.calibration), ("handoff", args.handoff),
        ("roomy", args.roomy), ("baseline", args.baseline))}
    calibration, handoff, roomy, baseline = map(json.loads, raw.values())
    if handoff["retained"]["status"] == "ok" or handoff["decode"]["status"] != "ok":
        raise ValueError("tight cap has no successful forced handoff")
    if roomy["retained"]["status"] != "ok":
        raise ValueError("roomy cap did not run the resident decode")
    arms = calibration["samples"]
    if not all(len(times) == 20 for arm in arms.values() for times in arm.values()):
        raise ValueError("deadline calibration requires twenty isolated samples per workload and arm")
    deadlines = {name: ceil(1.25 * max(p95(arm[name]) for arm in arms.values()))
                 for name in ("edit", "track", "decode")}
    predictions = {name: {phase: int(median(arm[f"{phase}_compute" if phase in {"edit", "track"} else phase]))
                          for phase in ("edit", "track", "decode", "release", "restore")}
                   for name, arm in arms.items()}
    release_time = max(p95(arm["release"]) for arm in arms.values())
    decode_at = max(100_000_000, 2 * release_time)
    sam_at = decode_at + max(1_000_000, deadlines["decode"] // 2)
    patterns = {
        "simultaneous": dict(sam_ns=0, llama_ns=0, notice_ns=None),
        "useful-notice": dict(sam_ns=sam_at, llama_ns=decode_at, notice_ns=0),
        "no-notice": dict(sam_ns=sam_at, llama_ns=decode_at, notice_ns=None),
        "early-return": dict(sam_ns=decode_at // 4, llama_ns=decode_at, notice_ns=0),
    }
    result = dict(schema="sam-llama-placement/2", caps=[handoff["cap_bytes"] / (1 << 30),
                  roomy["cap_bytes"] / (1 << 30)], deadlines_ns=deadlines, predictions=predictions,
                  patterns=patterns, blocks_per_cap=20, native_workspace=calibration["native_workspace"],
                  execution_profile={"decode_workspace_bytes": calibration["native_workspace"],
                                     "compact_host_staging": True, "deadline_notice": True},
                  release_bytes=handoff["physical_release_bytes"],
                  baseline=baseline, inputs={key: sha256(data).hexdigest() for key, data in raw.items()},
                  source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    layout = calibration.get("llama_kv_layout", "dense")
    if layout not in ("dense", "spare"):
        raise ValueError("unknown calibrated KV layout")
    if layout == "spare":
        result["execution_profile"]["llama_kv_layout"] = layout
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
