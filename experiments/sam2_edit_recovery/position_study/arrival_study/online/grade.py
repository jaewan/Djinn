"""Reconstruct online inputs, check oracle-backed replies, and grade every deadline offer."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from study import ARMS, RULES, file_name, harness_hashes, releases, schedule
from analyze import check_history
from run import EXP


def read(path):
    return json.loads(path.read_text())


def verify_decision(data):
    decision = data["decision"]
    start = decision["after_offers"]
    rows = data["offers"]
    assert 0 <= start < len(rows)
    prefix = rows[:start]
    t = decision["at_ms"]
    assert data["releases_ms"]["bob"] <= t <= rows[start]["start_ms"]
    # Before Bob's first eligible open, Alice alone can have issued work.
    due = data["releases_ms"]["alice"]
    live = True
    for r in prefix:
        assert live and r["user"] == "alice" and r["status"] == "ok"
        assert due <= data["releases_ms"]["bob"] and r["observer_end_ms"] <= t
        due = r["finish_ms"]
        live = r["operation"] != "close"
    if live:
        assert data["releases_ms"]["bob"] < due  # tie priority belongs to Alice
    ready = live and due <= t
    cap = data["cap_mib"]
    assert (cap, live, ready) == (decision["cap_mib"], decision["alice_live"], decision["alice_ready"])
    rule = data["rule"]
    if rule in ("hold", "drain"):
        expected = rule
    elif live and cap < 1000:
        expected = "drain"
    else:
        expected = "drain" if rule == "online" and ready else "hold"
    assert decision["action"] == data["policy"] == expected


def grade_cell(data, case, manifest, oracle_bytes):
    pattern, cap, rule, arm, block = case
    assert (data["arrival"], data["cap_mib"], data["rule"], data["arm"], data["block"]) == case
    assert data["checkpoint"] == ("cpu" if arm == "djinn" else None)
    assert data["placement"] == "resident" and "A40" in data["gpu"]
    assert data["harness_hashes"] == manifest["harness_hashes"]
    assert data["oracle_sha256"] == sha256(oracle_bytes).hexdigest()
    check_history(data, json.loads(oracle_bytes)["references"], manifest,
                  expected_releases=releases(pattern, block))
    verify_decision(data)
    rows = [r for r in data["offers"] if "peak_bytes" in r]
    if arm == "djinn":
        assert max(r["checkpoint_bytes"] for r in rows) > 0
        assert all(r["checkpoint_devices"] == (["cpu"] if r["checkpoint_bytes"] else []) for r in rows)
    ends = {r["user"]: r["finish_ms"] for r in rows if r["operation"] == "track" and r["status"] == "ok"}
    assert data["joint_finish_ms"] == (max(ends.values()) if len(ends) == 2 else None)
    assert data["process_peak_rss_kib"] > 0
    return dict(pattern=pattern, cap_mib=cap, rule=rule, arm=arm, block=block,
                track_ms={u: ends[u]-data["releases_ms"][u] if u in ends else None for u in ("alice","bob")},
                decision=data["decision"]["action"], alice_ready=data["decision"]["alice_ready"],
                allocator_ooms=sum(r["oom_count"] for r in rows),
                gpu_peak_allocated_mib=max(r["peak_bytes"] for r in rows)/2**20,
                gpu_peak_reserved_mib=max(r["reserved_bytes"] for r in rows)/2**20,
                sampled_checkpoint_mib=max(r["checkpoint_bytes"] for r in rows)/2**20 if arm == "djinn" else None,
                process_peak_rss_mib=data["process_peak_rss_kib"]/1024)


def both_on_time(cell, deadline):
    return all(t is not None and t <= deadline for t in cell["track_ms"].values())


def counts(cells):
    result = dict(trials=len(cells), both_complete=sum(None not in c["track_ms"].values() for c in cells),
                  drain_decisions=sum(c["decision"] == "drain" for c in cells),
                  allocator_ooms=sum(c["allocator_ooms"] for c in cells))
    for ms in (1000, 1500, 2000):
        users = defaultdict(int)
        both = 0
        for cell in cells:
            meets = [u for u, t in cell["track_ms"].items() if t is not None and t <= ms]
            both += len(meets) == 2
            for u in meets:
                users[u] += 1
        result[str(ms)] = dict(alice=users["alice"], bob=users["bob"], both=both)
    result["median_process_peak_rss_mib"] = median(c["process_peak_rss_mib"] for c in cells)
    return result


def summarize(folder):
    manifest = read(folder/"manifest.json")
    cases = schedule()
    assert manifest["schedule"] == [list(c) for c in cases] and len(set(cases)) == 96
    current = harness_hashes()
    archived = dict(current, **{"run.py": "35a12b6ac87aa70e53d0bf5201ebc36d2a422e8e719607fa49bd33806a237ce2"})
    assert manifest["harness_hashes"] in (current, archived)
    assert manifest["runner_sha256"] == manifest["harness_hashes"]["run.py"]
    assert manifest["allocator"] == "expandable" and manifest["schema_version"] == 2
    assert {p.name for p in folder.glob("*.json")} == {"manifest.json", *map(file_name, cases)}
    oracle = (EXP/"results/qualified_resident/oracle.json").read_bytes()
    cells = [grade_cell(read(folder/file_name(case)), case, manifest, oracle) for case in cases]
    groups = {}
    scenarios = {}
    for arm in ARMS:
        for rule in RULES:
            selected = [c for c in cells if (c["arm"], c["rule"]) == (arm, rule)]
            groups[f"{arm}/{rule}"] = counts(selected)
            for pattern, cap in sorted({(c["pattern"], c["cap_mib"]) for c in selected}):
                scenarios[f"{arm}/{rule}/{pattern}/{cap}"] = counts(
                    [c for c in selected if (c["pattern"], c["cap_mib"]) == (pattern, cap)])
    contrasts = {}
    for arm in ARMS:
        for baseline in ("hold", "drain", "capacity"):
            pairs = defaultdict(dict)
            for c in cells:
                if c["arm"] == arm and c["rule"] in (baseline, "online"):
                    pairs[c["pattern"], c["cap_mib"], c["block"]][c["rule"]] = c
            wins = losses = same_action = 0
            for pair in pairs.values():
                online, control = pair["online"], pair[baseline]
                online_met = both_on_time(online, 1500)
                control_met = both_on_time(control, 1500)
                wins += online_met and not control_met
                losses += control_met and not online_met
                same_action += online["decision"] == control["decision"]
            contrasts[f"{arm}/online_vs_{baseline}"] = dict(
                pairs=len(pairs), online_only=wins, baseline_only=losses,
                same_outcome=len(pairs)-wins-losses, same_action=same_action)
    return dict(groups=groups, scenarios=scenarios, paired_primary=contrasts, cells=cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.campaign), indent=2))
