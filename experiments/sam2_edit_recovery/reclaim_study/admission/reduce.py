"""Verify all process receipts and report results at the full workflow boundary."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from summarize import audit

def read(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def reduce(root):
    results = []
    for mode in ("default", "expandable"):
        for placement in ("resident", "offloaded"):
            profile = root/f"{mode}-{placement}-calibration.json.gz"
            calibration = read(profile)
            assert audit(calibration)["joint"]
            profile_hash = hashlib.sha256(profile.read_bytes()).hexdigest()
            for policy in ("reactive", "native", "djinn"):
                rows = []
                for block in (1, 2):
                    data = read(root/f"{mode}-{placement}-{policy}-{block}.json.gz")
                    assert data["control"] == policy and data["cap_mib"] == 900
                    assert data["profile_sha256"] == profile_hash
                    assert data["placement"] == placement and data["oracle_sha256"] == calibration["oracle_sha256"]
                    events = data["broker_events"]
                    check = audit(data)
                    assert sum(e["reason"] == "after_oom" for e in events) == check["released"]
                    if policy == "reactive":
                        assert all(e["reason"] == "after_oom" for e in events)
                    if policy == "djinn":
                        stats = data["manager_stats"]
                        assert stats["sessions_created"] == stats["sessions_killed"] == 2
                    rows.append(check)
                result = dict(mode=mode, placement=placement, policy=policy, n=len(rows))
                for name in ("alice", "bob", "joint", "ooms"):
                    result[name] = sum(r[name] for r in rows)
                for name in ("encoders","bob_track_ms","alice_correction_ms","episode_ms"):
                    samples = [r[name] for r in rows if r[name] is not None]
                    result[name] = round(median(samples),2) if samples else None
                results.append(result)
    return results


def reduce_capacity(root, profiles):
    profile = profiles/"default-resident-calibration.json.gz"
    digest = hashlib.sha256(profile.read_bytes()).hexdigest()
    results = []
    for cap in (800, 1000, 1536):
        for policy in ("reactive", "djinn"):
            data = read(root/f"{cap}-{policy}.json.gz")
            assert data["cap_mib"] == cap and data["control"] == policy
            assert data["profile_sha256"] == digest
            check = audit(data)
            results.append(dict(cap_mib=cap, policy=policy, joint=check["joint"],
                                ooms=check["ooms"], encoders=check["encoders"],
                                before_track=sum(e["reason"] == "before_track" for e in data["broker_events"]),
                                alice_correction_ms=check["alice_correction_ms"],
                                bob_track_ms=check["bob_track_ms"], episode_ms=check["episode_ms"]))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--capacity", type=Path)
    args = parser.parse_args()
    result = reduce_capacity(args.capacity, args.path) if args.capacity else reduce(args.path)
    print(json.dumps(result, indent=2))
