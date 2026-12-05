"""Check the matched arrival receipts and report successful answers alongside all offers."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from run import ARRIVALS, EXP, HERE, STEPS, schedule


def summarize(campaign):
    manifest = json.loads((campaign/"manifest.json").read_text())
    assert manifest["runner_sha256"] == sha256((HERE/"run.py").read_bytes()).hexdigest()
    assert manifest["schedule"] == schedule()
    cases = [tuple(x) for x in manifest["schedule"]]
    assert len(set(cases)) == len(cases) == 56
    assert len(list(campaign.glob("*.json"))) == len(cases)+1
    groups = defaultdict(list)
    metrics = ("bob_preview_ms","alice_correction_ms","joint_finish_ms")
    for case in cases:
        arm, placement, policy, arrival, block = case
        key = "-".join(map(str,case))
        data = json.loads((campaign/(key+".json")).read_text())
        assert tuple(data[k] for k in ("arm","placement","policy","arrival","block")) == case
        assert data["cap_mib"] == 1000 and "A40" in data["gpu"]
        assert data["releases_ms"] == ARRIVALS[arrival]
        oracle = EXP/"results"/("qualified_"+placement)/"oracle.json"
        assert sha256(oracle.read_bytes()).hexdigest()==data["oracle_sha256"]
        rows = data["offers"]
        assert all(r["status"] in ("ok","error","missing_predecessor","blocked_by_admin") for r in rows)
        ok = {(r["user"],r["operation"]):r for r in rows if r["status"]=="ok"}
        for user, steps in STEPS.items():
            for label, op, base, _, refs in steps:
                offers = [r for r in rows if (r["user"],r["operation"])==(user,label)]
                assert 1 <= len(offers) <= 2
                if len(offers) == 2:
                    assert offers[0]["status"] in ("error","blocked_by_admin") and offers[1]["retry"]
                for r in offers:
                    if r["status"] == "ok":
                        assert r["revision"]==base+int(op in ("edit","track"))
                        assert r["verified_masks"]==len(refs)
        for r in rows:
            if "peak_bytes" in r:
                assert 0 < r["peak_bytes"] <= r["reserved_bytes"] <= 1000*2**20
                assert r["finish_ms"] >= r["start_ms"] >= r["due_ms"]-0.1
        for user,label,metric in (("alice","correct","alice_correction_ms"),("bob","initial","bob_preview_ms")):
            success = ok.get((user,label))
            elapsed = success["finish_ms"]-ARRIVALS[arrival][user] if success else None
            assert elapsed == data[metric]
        tracks = [ok[(u,"track")]["finish_ms"] for u in STEPS if (u,"track") in ok]
        assert (max(tracks) if len(tracks)==2 else None)==data["joint_finish_ms"]
        close = ok.get(("alice","close"))
        preview = ok.get(("bob","initial"))
        reloads = [r for r in rows if r["operation"] == "reload"]
        groups[(placement,arrival,arm,policy)].append({
            **{m:data[m] for m in metrics}, "preview_before_alice_close":bool(preview and
                (not close or preview["finish_ms"] < close["finish_ms"])),
            "live_at_reload":bool(reloads and (not close or reloads[0]["start_ms"] < close["finish_ms"])),
            "parked":any(r["operation"] == "park_alice" and r["status"] == "ok" for r in rows),
            "failed_attempts":sum(r["status"] in ("error","blocked_by_admin") for r in rows),
            "missing":sum(r["status"]=="missing_predecessor" for r in rows),
            "drain_wait_ms":data["drain_wait_ms"]})
    result = []
    for (placement,arrival,arm,policy), samples in sorted(groups.items()):
        row=dict(placement=placement,arrival=arrival,arm=arm,policy=policy,workers=len(samples))
        for m in metrics:
            values=[s[m] for s in samples if s[m] is not None]
            row[m]=dict(delivered=len(values), median=median(values) if values else None,
                        samples=[s[m] for s in samples])
        row.update(preview_before_alice_close=sum(s["preview_before_alice_close"] for s in samples),
                   live_at_reload=sum(s["live_at_reload"] for s in samples),
                   parked=sum(s["parked"] for s in samples),
                   failed_attempts=sum(s["failed_attempts"] for s in samples),
                   missing=sum(s["missing"] for s in samples),
                   median_drain_wait_ms=median(s["drain_wait_ms"] for s in samples))
        result.append(row)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign",type=Path)
    print(json.dumps(summarize(parser.parse_args().campaign),indent=2))
