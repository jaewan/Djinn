"""Audit the predeclared schedule and reduce full-worker and transfer measurements."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

MIB = 2**20
EXP = Path(__file__).resolve().parents[1]
LABELS = ["alice_open","bob_open","alice_initial","bob_initial","bob_track","alice_replay",
          "alice_correction","alice_track","bob_replay","alice_close","bob_close"]


def correction_transfers(path):
    events = [json.loads(line) for line in path.read_text().splitlines()]
    offer_id, = (e["offer_id"] for e in events if e["event"] == "commit" and
                 e.get("session_id") == "lost-alice" and e.get("attempt") == "correction")
    stages = defaultdict(int)
    for e in events:
        if (e.get("offer_id") == offer_id and e["event"] == "copy" and
                {e.get("source"),e.get("destination")} == {"cpu","cuda"}):
            stages[e["stage"]] += e["bytes"]
    assert stages and stages["restore_device_staging"] and stages["state_to_store_device"]
    return dict(offer_id=offer_id, stages_bytes=dict(stages), total_mib=sum(stages.values())/MIB)


def summarize(campaign, qualification, controls):
    groups = defaultdict(list)
    cfg = json.loads((campaign/"manifest.json").read_text())
    assert len(cfg["schedule"]) == len(set(tuple(x) for x in cfg["schedule"])) == 66
    files = [(placement,block,name,cap,campaign/f"{placement}-{cap or 'roomy'}-{name}-{block}.json.gz")
             for placement,block,name,cap in cfg["schedule"]]
    files.extend((placement,1,name,cap,controls/f"{placement}-{cap}-{name}.json.gz")
                 for placement in ("resident","offloaded") for cap in (1000,1536)
                 for name in ("djinn-baseline","djinn-shared","native-shared"))
    for placement, block, name, cap, path in files:
        with gzip.open(path, "rt") as stream:
            data = json.load(stream)
        assert (data["placement"],data["block"],data["policy"],data["cap_mib"]) == (placement,block,name,cap)
        reference = EXP/"results"/("qualified_"+placement)/"oracle.json"
        assert data["oracle_sha256"] == hashlib.sha256(reference.read_bytes()).hexdigest()
        assert len(data["episodes"]) == (3 if cap is None else 1) and data["warmups"] == int(cap is None)
        for idx, ep in enumerate(data["episodes"]):
            offers = ep["offers"]
            assert [r["label"] for r in offers] == LABELS
            assert ep["joint"] == all(r["status"] == "ok" for r in offers)
            if cap is None:
                assert ep["joint"]
            for r in offers:
                if r["status"] == "missing_predecessor":
                    continue
                assert r["ms"] > 0 and r["peak_reserved_bytes"] >= r["peak_allocated_bytes"]
                assert r["peak_allocated_bytes"] >= r["allocated_after_bytes"] > 0
                if cap:
                    assert cap*MIB >= r["peak_reserved_bytes"]
                if r["status"] != "ok":
                    assert r["allocator_ooms"] > 0 and "out of memory" in str(r["error"]).lower()
            if idx >= data["warmups"]:
                groups[placement,name,cap].append((block,ep))

    rows = []
    for (placement,name,cap), episodes in groups.items():
        offers = [r for _,e in episodes for r in e["offers"]]
        passed = [e for _,e in episodes if e["joint"]]
        def latency(label):
            ms = [r["ms"] for r in offers if r["label"]==label and r["status"]=="ok"]
            return median(ms) if ms else None
        rows.append(dict(placement=placement,policy=name,cap_mib=cap,episodes=len(episodes),
                         joint=len(passed),alice=sum(all(r["status"]=="ok" for r in e["offers"] if r["user"]=="alice")
                                                    for _,e in episodes),
                         bob=sum(all(r["status"]=="ok" for r in e["offers"] if r["user"]=="bob")
                                 for _,e in episodes),
                         allocator_ooms=sum(r.get("allocator_ooms",0) for r in offers),
                         offers=len(offers),missing=sum(r["status"]=="missing_predecessor" for r in offers),
                         median_complete_ms=median(e["whole_ms"] for e in passed) if passed else None,
                         peak_allocated_mib=max(r.get("peak_allocated_bytes",0) for r in offers)/MIB,
                         median_correction_ms=latency("alice_correction"),median_bob_track_ms=latency("bob_track"),
                         per_block_complete_ms=[median(e["whole_ms"] for b,e in episodes if b==block and e["joint"])
                                                for block in sorted({b for b,e in episodes if e["joint"]})]))
    transfers = {}
    for placement in ("resident","offloaded"):
        modes = {}
        for mode in ("baseline","shared"):
            base = qualification/mode/placement
            audit = json.loads((base/"audit.json").read_text())
            assert audit["passed"] and all(t["passed"] for t in audit["trials"])
            for t in audit["trials"]:
                ready = json.loads((base/t["trial"]/"ready.json").read_text())
                assert ready["model_positions"] == (mode == "shared")
            modes[mode] = correction_transfers(base/"djinn-1/events.jsonl")
        transfers[placement] = modes
    return dict(rows=rows,correction_transfer=transfers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign",type=Path)
    parser.add_argument("qualification",type=Path)
    parser.add_argument("controls",type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.campaign,args.qualification,args.controls),indent=2))
