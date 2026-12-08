"""Independently reconstruct releases and verify exact hardware outputs for each arm."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev


def rows(path):
    return [json.loads(s) for s in path.read_bytes().splitlines() if s]


def index(records):
    found = {(r["tenant"], r["step"]): r for r in records}
    if len(found) != len(records):
        raise ValueError("duplicate offer or publication")
    return found


def grade(root, run):
    log = rows(run / "results.jsonl")
    header, footer = log[0], log[-1]
    arm = header["system"]
    assert footer["kind"] == "run_end" and not footer["errors"]
    source = header["source_provenance"]
    assert source["sha"] == (root / "density-revision.txt").read_text().strip() and not source["dirty"]
    gpu = rows(run / "gpu-owners.jsonl")[-1]
    assert gpu["event"] == "end" and not gpu["foreign"] and gpu["child_exit"] == 0
    assert header["budget_bytes"] == 79 << 30 and header["config"]["arrival_clock"] == "fixed_per_tenant"
    name = Path(header["trace"]).name
    trace_path = root / "traces" / name
    trace = rows(trace_path)
    ref_header, *reference = rows(root / "oracle" / name)
    assert sha256(trace_path.read_bytes()).hexdigest() == header["trace_sha256"] == ref_header["trace_sha256"]
    ref = index(reference)
    next_time = {r["tenant"]: r["start_s"] for r in trace if r["kind"] == "tenant"}
    expected = {}
    for r in trace:
        if r["kind"] == "step":
            tid, step = r["tenant"], r["step"]
            next_time[tid] += r["think_before_s"]
            if next_time[tid] <= header["duration_s"]:
                expected[tid, step] = next_time[tid], r
    offers = index([r for r in log if r["kind"] == "step"])
    assert set(offers) == set(expected) and set(offers) <= set(ref)
    wires = arm in ("djinn", "native-layer")
    events = rows(run / "events.jsonl") if wires else []
    visible = index([r for r in events if r["event"] == "visible"])
    executed = index([r for r in events if r["event"] == "execute" and r["status"] == "success"])
    cutoff = header["start"] + header["duration_s"]
    published_after_stop = []
    if wires:
        qualified = {key for key, row in offers.items() if row["status"] == "ok"}
        assert set(executed) == set(visible) and qualified <= set(visible) <= set(offers)
        for key in sorted(set(visible) - qualified):
            publication = visible[key]
            assert offers[key]["status"] == "unfinished" and publication["at"] >= cutoff
            assert all(publication[f] == ref[key][f] for f in ("sha256", "dtype", "shape"))
            published_after_stop.append(dict(tenant=key[0], step=key[1],
                                             ms_after_stop=(publication["at"] - cutoff) * 1000))
    else:
        assert arm in ("b2", "b3") and footer["capture_peak_bytes"] <= 20 << 30
    periods = {k: Counter() for k in ("clean", "warmup", "cold_scored", "warm_scored", "all_scored")}
    costs = {k: [] for k in periods}
    statuses = Counter()
    failures = []
    versions = 0
    for key, (offset, line) in expected.items():
        r = offers[key]
        assert abs(r["ready"] - header["start"] - offset) < 1e-6
        statuses[r["status"]] += 1
        exact = False
        if r["status"] == "ok":
            v = visible[key] if wires else r["visible"]
            exact = all(v[field] == ref[key][field] for field in ("sha256", "dtype", "shape"))
            if not exact:
                failures.append(list(key))
        if wires and key in executed:
            m = executed[key]["metrics"]
            group = "activation_captures" if not key[1] else "activation_reads"
            wanted = {f"{key[0]}-clean-{(line['hook_layer'] + i) % 32}": 0 for i in range(line["span"])}
            assert len(m[group]) == len(wanted) and {v["state_id"]: v["version"] for v in m[group]} == wanted
            versions += len(wanted)
            if arm == "djinn" and key[1]:
                assert executed[key]["policy"] == "auto" and m["kv_read"]["version"] == 1
        periods_for_row = ["clean"] if not key[1] else (["warmup"] if offset < 60 else
                          ["all_scored", "cold_scored" if offset < 70 else "warm_scored"])
        in_window = exact and r["end"] <= cutoff
        if exact and not in_window:
            published_after_stop.append(dict(tenant=key[0], step=key[1], ms_after_stop=(r["end"] - cutoff) * 1000))
        duration = (r["end"] - r["ready"]) * 1000 if in_window else float("inf")
        assert duration >= 0
        for period in periods_for_row:
            periods[period].update(offered=1, exact=exact, within_93ms=duration <= 93,
                                  within_363ms=duration <= 363.740)
            if in_window:
                costs[period].append(duration)
    for period, latencies in costs.items():
        if latencies:
            latencies.sort()
            periods[period]["successful_p95_ms"] = round(latencies[round(.95*(len(latencies)-1))], 3)
    return dict(arm=arm, seed=trace[0]["seed"], trace=header["trace_sha256"], periods=periods,
                statuses=statuses, wrong=failures, versions_verified=versions, sha=source["sha"],
                device_samples=gpu["samples"], cache=footer.get("prefix_cache"),
                peak_capture_bytes=footer.get("capture_peak_bytes"),
                **({"after_stop_no_credit": published_after_stop} if published_after_stop else {}))


def aggregate(root):
    data = {}
    for folder in sorted((root / "runs").glob("s*-*")):
        if (folder / "grade.json").is_file():
            result = grade(root, folder)
            assert result == json.loads((folder / "grade.json").read_text())
            data[result["seed"], result["arm"]] = result
    pairs = {}
    for other in ("native-layer", "b3", "b2"):
        for period in ("all_scored", "cold_scored", "warm_scored"):
            for target in ("within_93ms", "within_363ms"):
                diffs = []
                for seed in range(45, 50):
                    a, b = data[seed, "djinn"], data[seed, other]
                    assert a["trace"] == b["trace"]
                    a, b = a["periods"][period], b["periods"][period]
                    assert a["offered"] == b["offered"]
                    diffs.append(100 * (a[target] - b[target]) / a["offered"])
                delta = mean(diffs)
                half = 2.7764451051977987 * stdev(diffs) / len(diffs)**.5
                lo, hi = delta - half, delta + half
                pairs[f"djinn_minus_{other}/{period}/{target}"] = dict(per_seed=diffs, mean=delta,
                       ci95=[lo, hi], within_five=lo >= -5 and hi <= 5)
    return dict(cells=list(data.values()), paired_percentage_points=pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("run", type=Path, nargs="?")
    a = p.parse_args()
    result = grade(a.root, a.run) if a.run else aggregate(a.root)
    print(json.dumps(result, indent=2))
