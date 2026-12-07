"""Reconstruct the five-seed verdict from frozen arrivals, raw replies and client timestamps."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics

from h2.paths import BASE
STRICT = 2 * 0.18187003955245018
SEEDS = range(6, 11)


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def releases(trace):
    lines = read_lines(trace)
    header = lines[0]
    times = {r["tenant"]: r["start_s"] for r in lines if r["kind"] == "tenant"}
    expected = {}
    for item in lines:
        if item["kind"] == "step":
            tenant = item["tenant"]
            times[tenant] += item["think_before_s"]
            if item["step"] > 0 and header["warmup_s"] <= times[tenant] <= header["duration_s"]:
                expected[tenant, item["step"]] = times[tenant]
    return expected


def regrade(run, expected, ref, trace_hash):
    log = read_lines(run / "results.jsonl")
    if ((run / "exit").read_text().strip() != "0" or log[-1]["kind"] != "run_end"
            or log[0]["trace_sha256"] != trace_hash or log[0]["config"]["arrival_clock"] != "fixed_per_tenant"):
        raise ValueError(f"invalid fixed-arrival run {run}")
    steps = [r for r in log if r["kind"] == "step"]
    outputs = [r for r in read_lines(run / "events.jsonl") if r["event"] == "visible"]
    records = {(r["tenant"], r["step"]): r for r in steps}
    visible = {(r["tenant"], r["step"]): r for r in outputs}
    if len(records) != len(steps) or len(visible) != len(outputs):
        raise ValueError(f"duplicate terminal record or output in {run}")
    count = Counter(offered=len(expected), verified=0, strict=0, relaxed=0)
    for unit, offset in expected.items():
        record = records[unit]
        if abs(record["ready"] - log[0]["start"] - offset) > 1e-6:
            raise ValueError(f"shifted arrival {unit} in {run}")
        if record["status"] == "ok":
            if any(visible[unit][k] != ref[unit][k] for k in ("sha256", "dtype", "shape")):
                raise ValueError(f"wrong visible row {unit} in {run}")
            count["verified"] += 1
            elapsed = record["end"] - record["ready"]
            if elapsed < 0:
                raise ValueError(f"completion before release for {unit} in {run}")
            count["strict"] += int(elapsed <= STRICT)
            count["relaxed"] += int(elapsed <= 1.5 * STRICT)
    return count


def t975_df4():
    lo, hi = 0., 10.
    for _ in range(64):
        t = (lo + hi) / 2
        s = t / math.sqrt(t*t + 4)
        cdf = .5 + (3*s - s**3) / 4
        if cdf < .975:
            lo = t
        else:
            hi = t
    return (lo + hi) / 2


def main():
    primary = json.loads((BASE / "held-out-result.json").read_text())
    selected, native = primary["selected"], primary["native_ref"]
    arms = ("observe", selected, native)
    manifest = json.loads((BASE / "traces/held-out-manifest.json").read_text())
    counts, totals = {}, {arm: Counter() for arm in arms}
    for i, seed in enumerate(SEEDS):
        trace = BASE / "traces" / f"n32_s{seed}.jsonl"
        digest = hashlib.sha256(trace.read_bytes()).hexdigest()
        oracle = read_lines(BASE / "oracle" / trace.name)
        if digest != manifest[trace.name] or oracle[0]["trace_sha256"] != digest:
            raise ValueError(f"trace mismatch for seed {seed}")
        ref = {(r["tenant"], r["step"]): r for r in oracle if r["event"] == "visible"}
        expected = releases(trace)
        counts[seed] = {}
        for arm in arms:
            run = BASE / "runs" / f"{arm}-n32-s{seed}-d420-fixed"
            result = regrade(run, expected, ref, digest)
            published = primary["seeds"][i]["arms"][arm]
            if any(result[k] != published[k] for k in ("offered", "strict")) or published["wrong"]:
                raise ValueError(f"independent grader disagrees for {run}")
            counts[seed][arm] = dict(result)
            totals[arm].update(result)
    comparisons = {}
    for other in ("observe", native):
        diffs = [(v[selected]["strict"] - v[other]["strict"])/360 for v in counts.values()]
        mean = statistics.mean(diffs)
        half = t975_df4() * statistics.stdev(diffs) / math.sqrt(len(diffs))
        limits = [mean-half, mean+half]
        if any(abs(a-b) > 1e-6 for a, b in zip(limits, primary["summary"][other]["t95"])):
            raise ValueError(f"paired interval disagrees for {other}")
        comparisons[other] = dict(paired_goodput_difference=mean, t95=limits)
    return dict(selected=selected, native=native, counts=counts, totals=totals, comparisons=comparisons)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
