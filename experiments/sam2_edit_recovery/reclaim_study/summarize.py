"""Audit each episode and summarize the full fixed development schedule."""
import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

MIB = 2**20


def audit(run):
    rows = run["offers"]
    assert [(r["user"], r["op"], r["attempt"]) for r in rows if not r["queued_retry"]] == [
        ("alice","open","open"), ("bob","open","open"), ("alice","edit","initial"),
        ("bob","edit","initial"), ("bob","track","track"), ("alice","edit","initial"),
        ("alice","edit","correction"), ("alice","track","track"), ("alice","close","close"),
        ("bob","track","track"), ("bob","observe","return"), ("bob","close","close")]
    samples = [s for r in rows for s in r["attempts"]]
    reclaim = [s["reclaim"] for s in samples if "reclaim" in s]
    ooms = sum(s["result"] == "allocator_oom" for s in samples)
    assert run["end_memory"]["ooms"] - run["start_memory"]["ooms"] == ooms
    assert all(s["peak_reserved"] <= run["cap_mib"] * MIB for s in samples)
    assert all(s["before"]["live"] <= s["peak_live"] and s["after"]["live"] <= s["peak_live"]
               for s in samples)
    for r in rows:
        assert r["completed_ns"] >= r["offered_ns"]
        for s in r["attempts"]:
            assert r["offered_ns"] <= s["start_ns"] <= s["end_ns"] <= r["completed_ns"]
            if "reclaim" in s:
                action = s["reclaim"]
                assert s["result"] == "allocator_oom"
                assert (r["user"] == action["donor"]) == (run["arm"] == "self")
                assert s["end_ns"] <= action["start_ns"] <= action["end_ns"] <= r["completed_ns"]
        if len(r["attempts"]) == 2:
            action = r["attempts"][0]["reclaim"]
            assert action["result"] == "released" and action["end_ns"] <= r["attempts"][1]["start_ns"]
    original = next(r for r in rows if r["user"] == "bob" and r["op"] == "track")
    if "queue_result" in original:
        drained, = [r for r in rows if r["queued_retry"]]
        assert original["queue_result"] == drained["result"]
    def completed(user):
        return all(r.get("queue_result",r["result"]) == "ok" for r in rows if r["user"] == user)
    def success_ms(user, op, attempt):
        r = next(r for r in rows if (r["user"], r["op"], r["attempt"]) == (user,op,attempt))
        if r.get("queue_result",r["result"]) == "ok":
            return r.get("queue_elapsed_ns",r["completed_ns"]-r["offered_ns"])/1e6
    return dict(alice=completed("alice"), bob=completed("bob"),
                joint=completed("alice") and completed("bob"), ooms=ooms,
                offers=len(rows), attempts=len(samples), released=sum(a["result"]=="released" for a in reclaim),
                missing_predecessors=sum(r["result"]=="missing_predecessor" for r in rows),
                peak_live_mib=max(s["peak_live"] for s in samples)/MIB,
                peak_reserved_mib=max(s["peak_reserved"] for s in samples)/MIB,
                drop_live_mib=[(a["before"]["live"]-a["after"]["live"])/MIB for a in reclaim if a["result"]=="released"],
                drop_reserved_mib=[(a["before"]["reserved"]-a["after"]["reserved"])/MIB for a in reclaim if a["result"]=="released"],
                driver_free_gain_mib=[(a["after"]["driver_free"]-a["before"]["driver_free"])/MIB for a in reclaim if a["result"]=="released"],
                alice_correction_ms=success_ms("alice","edit","correction"),
                bob_track_ms=success_ms("bob","track","track"),
                episode_ms=max(r["completed_ns"] for r in rows)/1e6,
                encoders=sum(s["encoders"] for s in samples), decoders=sum(s["decoders"] for s in samples))


def summarize(path):
    by_arm = defaultdict(list)
    for block, placement, cap, arm in json.loads((path/"schedule.json").read_text()):
        name = f"{placement}-{cap}-{arm}-{block}.json.gz"
        with gzip.open(path/name,"rt") as f:
            run = json.load(f)
        assert (placement,cap,arm) == (run["placement"],run["cap_mib"],run["arm"])
        by_arm[placement,cap,arm].append(audit(run))
    result = []
    for (placement,cap,arm), runs in by_arm.items():
        group = dict(placement=placement, cap_mib=cap, arm=arm, n=len(runs))
        for name in ("alice","bob","joint","ooms","released","missing_predecessors","offers","attempts"):
            group[name] = sum(r[name] for r in runs)
        for name in ("alice_correction_ms","bob_track_ms","episode_ms","encoders","decoders",
                     "peak_live_mib","peak_reserved_mib"):
            values = [r[name] for r in runs if r[name] is not None]
            group[name+"_median"] = round(median(values),3) if values else None
        for name in ("drop_live_mib","drop_reserved_mib","driver_free_gain_mib"):
            group[name] = sorted({v for r in runs for v in r[name]})
        result.append(group)
    return result


def audit_controls(expandable_path, idle_path):
    result = {}
    for placement in ("resident", "offloaded"):
        for arm in ("keep", "delegated", "callback", "serial", "idle"):
            modes = ("default", "expandable") if arm == "idle" else ("expandable",)
            for mode in modes:
                if arm == "idle":
                    source = idle_path/f"{mode}-{placement}-900-idle.json.gz"
                else:
                    source = expandable_path/f"{placement}-900-{arm}.json.gz"
                with gzip.open(source, "rt") as f:
                    run = json.load(f)
                assert (run["placement"],run["arm"],run["cap_mib"]) == (placement,arm,900)
                assert (run["allocator_control"]["expandable_segments"] > 0) == (mode == "expandable")
                row = audit(run)
                if arm == "idle":
                    actions = run["idle_releases"]
                    assert all(a["status"] == "released" for a in actions)
                    assert len(actions) == 7
                    row["idle_releases"] = len(actions)
                result[source.name] = row
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("evidence", type=Path, nargs="?")
    inputs.add_argument("--controls", type=Path, nargs=2, metavar=("EXPANDABLE", "IDLE"))
    args = parser.parse_args()
    result = audit_controls(*args.controls) if args.controls else summarize(args.evidence)
    print(json.dumps(result, indent=2))
