"""Check the matched arrival receipts and report successful answers alongside all offers."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from run import ARRIVALS, EXP, HERE, STEPS, schedule


ALLOCATOR_REVIEW_RUNNER = "09176a5a2778e1cacb10feb31c329b179ba60092e568a2a235bb2521fa026841"
LEGACY_RUNNER = "2e2f84e027d50b46383fadcb895f322407789f5f7d091fe4f9b80acc2c0d868f"


def check_history(data, oracle, manifest, *, expected_releases=None):
    """Replay user-visible dependencies and verify timing and mask evidence."""
    if not __debug__:
        raise RuntimeError("receipt verification requires Python assertions")
    version = manifest.get("schema_version", 1)
    assert data.get("schema_version", 1) == version
    assert data["releases_ms"] == (ARRIVALS[data["arrival"]] if expected_releases is None else expected_releases)
    if version == 2:
        assert data["runner_sha256"] == manifest["runner_sha256"]
        assert data["source_sha256"] == manifest["source"]["source_sha256"]
        assert data["allocator"] == manifest["allocator"]
        assert 0 <= data["expandable_segments"] <= data["total_segments"] and data["total_segments"] > 0
        assert bool(data["expandable_segments"]) == (data["allocator"] == "expandable")

    first, replacement = data["generation_ids"]
    assert first and first != replacement
    opened = {"alice"}
    completed = set()
    index = dict.fromkeys(STEPS, 0)
    due = dict(data["releases_ms"])
    failed_at = {}
    last_end = 0
    last_admin = None
    reloaded = False
    parked = False
    absent = []

    def next_user():
        ready = []
        for u, steps in STEPS.items():
            if index[u] == len(steps):
                continue
            if u == "bob" and data["policy"] == "drain" and "alice" not in completed:
                continue
            key = (u, steps[index[u]][0])
            peer = "bob" if u == "alice" else "alice"
            if key in failed_at and (peer not in completed or failed_at[key]):
                continue
            ready.append(u)
        return min(ready, key=due.get) if ready else None

    for r in data["offers"]:
        user, label, status = r["user"], r["operation"], r["status"]
        assert user in STEPS
        assert status in ("ok", "error", "missing_predecessor", "blocked_by_admin")
        if status == "missing_predecessor":
            absent.append((user,label))
            continue
        assert user == next_user() and not absent and r["due_ms"] == due[user]
        if status == "blocked_by_admin":
            assert last_admin == (user, "error") and r["finish_ms"] >= last_end
        else:
            assert max(last_end, due[user]-0.1) <= r["start_ms"] <= r["finish_ms"]
            assert 0 < r["peak_bytes"] <= r["reserved_bytes"] <= data["cap_mib"] * 2**20
        last_end = r.get("observer_end_ms", r["finish_ms"])
        assert last_end >= r["finish_ms"]
        if status == "error":
            assert "out of memory" in r.get("message","").lower()
        if label in ("reload", "park_alice", "restore_alice"):
            assert status in ("ok","error")
            last_admin = user, status
            if label == "reload":
                assert user == "bob" and index["bob"] == 0 and not reloaded
                if data["policy"] == "drain":
                    assert "alice" in completed
                if data["policy"] in ("park","park-drop") and "alice" in opened:
                    if STEPS["alice"][index["alice"]][1] != "close":
                        assert parked
                reloaded = status == "ok"
            elif label == "park_alice":
                assert user == "bob" and "alice" in opened and not reloaded and not parked
                assert data["policy"] in ("park","park-drop")
                parked = status == "ok"
            else:
                assert user == "alice" and data["arm"] == "djinn" and parked
                parked = status != "ok"
            continue
        if last_admin == (user, "error"):
            assert status == "blocked_by_admin"
        last_admin = None
        expected, op, base, _, refs = STEPS[user][index[user]]
        assert label == expected
        peer = "bob" if user == "alice" else "alice"
        key = (user,label)
        assert r["retry"] == (key in failed_at)
        if key in failed_at:
            assert peer in completed and failed_at[key] is False
        if status != "ok":
            failed_at[key] = peer in completed
            continue
        if user == "bob":
            assert reloaded
        assert user in opened or op == "open"
        if op == "open":
            assert user not in opened
            opened.add(user)
        if op == "close":
            opened.remove(user)
            completed.add(user)
        assert r["revision"] == base + int(op in ("track","edit"))
        assert r["verified_masks"] == len(refs)
        if version == 2:
            assert r["mask_sha256"] == [oracle[user+"_single"][ref]["mask_sha256"] for ref in refs]
            scope = first if user == "alice" else replacement
            assert r["session_generation"] == (None if op=="close" else scope)
        index[user] += 1
        due[user] = r["finish_ms"]
    assert next_user() is None
    assert sorted(opened) == data["cleanup_sessions"]
    expected_missing = [(u, step[0]) for u, steps in STEPS.items() for step in steps[index[u]:]
                        if (u,step[0]) not in failed_at]
    assert absent == expected_missing
    assert reloaded == bool(replacement)
    close = next((r for r in data["offers"] if r["user"]=="alice" and r["operation"]=="close"
                  and r["status"]=="ok"), None)
    wait = max(0,close["finish_ms"]-data["releases_ms"]["bob"]) if close and data["policy"]=="drain" else 0
    assert data["drain_wait_ms"] == wait


def summarize(campaign):
    if not __debug__:
        raise RuntimeError("receipt verification requires Python assertions")
    manifest = json.loads((campaign/"manifest.json").read_text())
    version = manifest.get("schema_version", 1)
    assert version in (1,2)
    approved = {LEGACY_RUNNER} if version == 1 else {
        ALLOCATOR_REVIEW_RUNNER, sha256((HERE/"run.py").read_bytes()).hexdigest()}
    assert manifest["runner_sha256"] in approved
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
        check_history(data, json.loads(oracle.read_text())["references"], manifest)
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
            "drain_wait_ms":data["drain_wait_ms"],
            "allocator_ooms":sum(r.get("oom_count",0) for r in rows),
            "allocator_retries":sum(r.get("allocation_retries",0) for r in rows),
            "peak_bytes":max(r.get("peak_bytes",0) for r in rows),
            "reserved_bytes":max(r.get("reserved_bytes",0) for r in rows)})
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
        if version == 2:
            row.update(allocator=manifest["allocator"],
                       allocator_ooms=sum(s["allocator_ooms"] for s in samples),
                       allocator_retries=sum(s["allocator_retries"] for s in samples),
                       peak_allocated_mib=max(s["peak_bytes"] for s in samples)/2**20,
                       peak_reserved_mib=max(s["reserved_bytes"] for s in samples)/2**20)
        result.append(row)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign",type=Path)
    print(json.dumps(summarize(parser.parse_args().campaign),indent=2))
