"""Independently verify distinct-generation A40 receipts and score the frozen paired campaign."""

import argparse
from hashlib import sha256
from itertools import product
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from study import releases

PATTERNS = ("resuming", "short_idle", "long_idle")
ARMS = ("djinn", "native")
CAPS = (860, 1050)
BLOCKS = (1, 2)
DEADLINE_MS = 1500
SLOTS = {"single_slot", "single_slot_cold"}
STEPS = {
    "alice": (
        ("correct", "edit", 2, ("edit_2_preview",)),
        ("track", "track", 3, ("tracked_frame_0", "tracked_frame_1")),
        ("close", "close", 3, ()),
    ),
    "bob": (
        ("open", "open", 0, ()),
        ("initial", "edit", 1, ("edit_1_preview",)),
        ("track", "track", 2, ("tracked_frame_0", "tracked_frame_1")),
        ("close", "close", 2, ()),
    ),
}


def roster():
    for arm, pattern, cap, block in product(ARMS, PATTERNS, CAPS, BLOCKS):
        baseline = "edf_cold" if cap == 860 else "edf_prepared"
        yield arm, pattern, cap, block, baseline
        yield arm, pattern, cap, block, "single_slot"
        if cap == 860 and pattern == "resuming":
            yield arm, pattern, cap, block, "single_slot_cold"


def verify_case(data, case, refs, oracle_digest, source):
    arm, pattern, cap, block, mode = case
    slot = mode in SLOTS
    assert (data["arm"], data["pattern"], data["cap_mib"], data["block"], data["mode"]) == case
    assert "A40" in data["gpu"] and data["distinct_weights"] and data["separate_client_process"]
    assert data["oracle_sha256"] == oracle_digest and data["source"] == source
    assert data["ooms"] == 0 and 0 < data["peak_allocated_mib"] <= data["peak_reserved_mib"] <= cap
    assert isfinite(data["rss_peak_mib"]) and data["rss_peak_mib"] > 0
    assert data["prepared"] is (slot or mode == "edf_prepared")
    assert isfinite(data["preparation_ms"]) and data["preparation_ms"] >= 0
    assert isfinite(data["cold_staging_ms"]) and data["cold_staging_ms"] >= 0
    assert (data["cold_staging_ms"] > 0) is (mode == "single_slot_cold")
    assert isfinite(data["pinned_weight_mib"]) and data["pinned_weight_mib"] >= 0
    assert (data["pinned_weight_mib"] > 0) is slot

    due = releases(pattern, block)
    assert data["releases_ms"] == due and data["users"].keys() == STEPS.keys()
    bindings = {"alice": data["old_generation"], "bob": data["new_generation"]}
    assert len(set(bindings.values())) == 2 and all(bindings.values())
    assert data["open_bindings"] == bindings
    ticket = data["activation_ticket"]
    assert re.fullmatch(r"[0-9a-f]{32}", ticket)
    rows = data["dispatches"]
    assert len(rows) == sum(map(len, STEPS.values()))
    assert all(prev["finish_ms"] <= cur["start_ms"] for prev, cur in zip(rows, rows[1:]))
    bob_open = next(r for r in rows if (r["user"], r["op"]) == ("bob", "open"))
    assert bob_open["activation_ticket"] == ticket and bob_open["required_scope"] == bindings["bob"]
    assert all("activation_ticket" not in r and "required_scope" not in r for r in rows if r is not bob_open)
    alice_close = next(r for r in rows if (r["user"], r["op"]) == ("alice", "close"))
    if not slot and cap == 860:
        assert alice_close["finish_ms"] <= bob_open["start_ms"]

    resident = bindings["alice"]
    expected_switches = []
    for row in rows:
        if row["scope"] is not None and row["scope"] != resident:
            expected_switches.append(row["scope"])
            resident = row["scope"]
    switches = data["switch_ms"]
    if slot:
        assert [scope for scope, _ in switches] == expected_switches
        assert all(isfinite(ms) and ms > 0 for _, ms in switches)
    else:
        assert not switches

    track_ms = {}
    for user, steps in STEPS.items():
        client = data["users"][user]
        dispatches = [row for row in rows if row["user"] == user]
        replies = client["replies"]
        assert len(replies) == len(dispatches) == len(steps)
        previous = client["offered_ms"]
        assert isfinite(previous) and previous >= due[user] - 0.1
        for observed, dispatch, (label, operation, revision, masks) in zip(replies, dispatches, steps):
            delivery = observed["finish_ms"]
            assert observed["op"] == dispatch["attempt"] == label and dispatch["op"] == operation
            assert dispatch["scope"] == (None if operation == "close" else bindings[user])
            assert all(isfinite(dispatch[k]) for k in ("start_ms", "finish_ms"))
            assert isfinite(delivery) and delivery >= previous
            assert delivery >= dispatch["finish_ms"] >= dispatch["start_ms"] >= client["offered_ms"]
            assert observed["revision"] == revision
            assert observed["masks"] == [refs[user][frame]["mask_sha256"] for frame in masks]
            previous = delivery
            if operation == "track":
                track_ms[user] = delivery - due[user]

    worst_ms = max(track_ms.values())
    return dict(arm=arm, pattern=pattern, cap_mib=cap, block=block, mode=mode, track_ms=track_ms,
                worst_ms=worst_ms, both_on_time=worst_ms <= DEADLINE_MS,
                overlapped_leases=bob_open["start_ms"] < alice_close["start_ms"],
                preparation_ms=data["preparation_ms"], cold_staging_ms=data["cold_staging_ms"],
                switch_ms=[ms for _, ms in switches], peak_allocated_mib=data["peak_allocated_mib"],
                peak_reserved_mib=data["peak_reserved_mib"], pinned_weight_mib=data["pinned_weight_mib"],
                rss_peak_mib=data["rss_peak_mib"])


def summarize(cells):
    groups = []
    for arm, cap, mode in sorted({(d["arm"], d["cap_mib"], d["mode"]) for d in cells}):
        matched = [d for d in cells if (d["arm"], d["cap_mib"], d["mode"]) == (arm, cap, mode)]
        switches = [ms for d in matched for ms in d["switch_ms"]]
        groups.append(dict(
            arm=arm, cap_mib=cap, mode=mode, workers=len(matched),
            both_on_time=sum(d["both_on_time"] for d in matched),
            median_worst_ms=median(d["worst_ms"] for d in matched),
            overlap=sum(d["overlapped_leases"] for d in matched),
            max_reserved_mib=max(d["peak_reserved_mib"] for d in matched),
            max_pinned_weight_mib=max(d["pinned_weight_mib"] for d in matched),
            median_rss_peak_mib=median(d["rss_peak_mib"] for d in matched),
            median_preparation_ms=median(d["preparation_ms"] for d in matched),
            median_cold_staging_ms=median(d["cold_staging_ms"] for d in matched),
            switch_events=len(switches), median_switch_ms=median(switches) if switches else None,
            max_switch_ms=max(switches, default=None),
        ))
    return groups


def paired_shifts(cells):
    lookup = {(d["arm"], d["pattern"], d["cap_mib"], d["block"], d["mode"]): d for d in cells}
    result = []
    for arm, cap, mode in sorted({(d["arm"], d["cap_mib"], d["mode"]) for d in cells if d["mode"] in SLOTS}):
        baseline = "edf_cold" if cap == 860 else "edf_prepared"
        shifted = [d for d in cells if (d["arm"], d["cap_mib"], d["mode"]) == (arm, cap, mode)]
        pairs = [(lookup[arm, d["pattern"], cap, d["block"], baseline], d) for d in shifted]
        result.append(dict(
            arm=arm, cap_mib=cap, baseline=baseline, candidate=mode, pairs=len(pairs),
            deadline_gains=sum(not old["both_on_time"] and new["both_on_time"] for old, new in pairs),
            deadline_losses=sum(old["both_on_time"] and not new["both_on_time"] for old, new in pairs),
            median_worst_change_ms=median(new["worst_ms"] - old["worst_ms"] for old, new in pairs),
        ))
    return result


def grade(campaign, oracle):
    if not __debug__:
        raise RuntimeError("receipt verification requires assertions")
    data = oracle.read_bytes()
    expected = json.loads(data)
    checkpoint_digests = expected["checkpoints"]
    assert len(checkpoint_digests) == 2 and checkpoint_digests[0] != checkpoint_digests[1]
    assert all(re.fullmatch(r"[0-9a-f]{64}", value) for value in checkpoint_digests)
    refs = {"alice": expected["old"]["alice"], "bob": expected["new"]["bob"]}
    assert any(ref["mask_sha256"] != expected["old"]["bob"][key]["mask_sha256"]
               for key, ref in refs["bob"].items())
    cases = list(roster())
    names = ["-".join(map(str, case)) + ".json" for case in cases]
    assert len(cases) == len(set(cases)) == 52
    assert {p.name for p in campaign.glob("*.json")} == set(names)
    oracle_digest = sha256(data).hexdigest()
    source = json.loads((campaign / names[0]).read_text())["source"]
    assert source and all(re.fullmatch(r"[0-9a-f]{64}", value) for value in source.values())
    cells = []
    tickets = set()
    for name, case in zip(names, cases):
        try:
            receipt = json.loads((campaign / name).read_text())
            cells.append(verify_case(receipt, case, refs, oracle_digest, source))
            ticket = receipt["activation_ticket"]
            assert ticket not in tickets
            tickets.add(ticket)
        except (AssertionError, KeyError, ValueError, StopIteration) as exc:
            raise ValueError(f"invalid evidence in {name}: {exc}") from exc
    return dict(deadline_ms=DEADLINE_MS, total_workers=len(cells), oracle_sha256=oracle_digest,
                checkpoints=checkpoint_digests, source=source, results=summarize(cells),
                paired_against_baseline=paired_shifts(cells), cells=cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("oracle", type=Path)
    args = parser.parse_args()
    print(json.dumps(grade(args.campaign, args.oracle), indent=2))
