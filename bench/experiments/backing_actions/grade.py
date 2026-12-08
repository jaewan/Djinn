"""Independently validate backing-action evidence and pair results by process."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import mean, median


ARMS = ("djinn-local", "native-joint", "djinn-joint", "native-local")
UTILITY_ARMS = ("djinn-utility", "native-joint", "djinn-joint", "native-utility")
VERSIONS = {"edit": 2, "track": 3, "decode": 2, "gallery-a": 0, "gallery-b": 0,
            "gallery-feedback": 1, "gallery-refined": 1}
WRITES = {"edit", "track", "decode", "gallery-feedback"}
MIB = 1024**2
MS = 1_000_000


def check(condition, message):
    if not condition:
        raise ValueError(message)


def references(manifest, sam_path, llama_path):
    check(sha256(sam_path.read_bytes()).hexdigest() == manifest["sam_oracle_sha256"], "SAM oracle file changed")
    check(sha256(llama_path.read_bytes()).hexdigest() == manifest["llama_oracle_sha256"], "Llama oracle file changed")
    sam = json.loads(sam_path.read_text())["old"]["alice"]
    llama = json.loads(llama_path.read_text())["oracle_sha256"]
    result = dict(manifest["gallery_oracle"])
    for name, masks in (("edit", [sam["edit_2_preview"]]),
                        ("track", [sam[f"tracked_frame_{index}"] for index in range(2)])):
        result[name] = {"masks": [m["mask_sha256"] for m in masks], "logits": [m["logit_sha256"] for m in masks],
                        "shapes": [m["shape"] for m in masks]}
    result["decode"] = {"logit_sha256": llama, "seq_length": 513}
    return result


def inspect(result, manifest, pattern, expected, *, count_blocked=False):
    outcomes = result["outcomes"]
    check(set(outcomes) == set(VERSIONS), "offer missing or unexpected")
    origin = result["origin_ns"]
    actions = result["actions"]
    check(all(action["ns"] >= origin for action in actions), "action predates episode")
    check(all(action["event"] != "quarantined" for action in actions), "worker completion unknown")
    commits = Counter((action["authority"]["attempt"], action["version"]) for action in actions
                      if action["event"] in ("publication", "host_publication"))
    expected_commits = Counter()
    timely, latency = {}, {}
    for name, reply in outcomes.items():
        offered = pattern["arrivals_ms"][name] * MS
        deadline = offered + manifest["deadline_ms"][name] * MS
        check((reply["offered_ns"], reply["deadline_ns"]) == (offered, deadline), f"{name}: timing differs from manifest")
        if count_blocked and reply["status"] == "missing":
            parent = {"track": "edit", "gallery-feedback": "gallery-a", "gallery-refined": "gallery-feedback"}.get(name)
            check(parent is not None and outcomes[parent]["status"] != "ok" and "dispatch_ns" not in reply
                  and "proof" not in reply, f"{name}: missing without a failed input dependency")
            timely[name] = False
            continue
        success = reply["status"] == "ok"
        check(reply["status"] != "missing", f"{name}: scheduled offer was not attempted")
        check(offered <= reply["dispatch_ns"] <= reply["delivered_ns"], f"{name}: invalid delivery timestamps")
        if success:
            check(reply["revision"] == VERSIONS[name] and reply["proof"] == expected[name], f"{name}: exact output changed")
            if name in WRITES:
                expected_commits[name, VERSIONS[name]] += 1
                check(any(action["authority"]["attempt"] == name and action["ns"] <= origin + reply["delivered_ns"]
                          and action["event"] in ("publication", "host_publication") for action in actions),
                      f"{name}: delivery preceded publication")
            latency[name] = (reply["delivered_ns"] - offered) / MS
        timely[name] = success and reply["delivered_ns"] <= deadline
    check(commits == expected_commits, "duplicated, unreported, or missing commit")
    departures = result["departures"]
    check(result["prefixes"] == pattern["prefixes"], "resident cohort size differs from manifest")
    if "departure_ms" in pattern:
        check(len(departures) == 1 and departures[0]["ns"] >= origin + pattern["departure_ms"] * MS,
              "cohort departed early or was not accounted")
        cohort_bytes = sum(manifest["prefix_tokens"][:pattern["prefixes"]]) * 128 * 1024
        check(departures[0]["before"]["allocated"] - departures[0]["after"]["allocated"] == cohort_bytes,
              "cohort retirement did not release the exact KV allocations")
    else:
        check(not departures, "unexpected cohort departure")
    moves = {}
    for receipt in result["placement"]:
        source, destination = receipt["source"], receipt["destination"]
        before, after = receipt["memory_before"], receipt["memory_after"]
        start, end = receipt["started_ns"], receipt["settled_ns"]
        check(source["key"] == destination["key"] and source["version"] == destination["version"]
              and source["placement"] != destination["placement"] and source["holders"] == destination["holders"]
              and source["borrowers"] == destination["borrowers"] == 0, "move lost backing authority")
        check(origin <= start <= end and receipt["driver_delta"] == after["driver_free"] - before["driver_free"]
              and receipt["allocated_delta"] == before["allocated"] - after["allocated"], "unsettled memory credit")
        phase = "gallery_move" if source["key"] == "gallery.maps" else (
            "sam_release" if source["placement"] == "gpu" else "sam_restore")
        check(any(action["event"] == "settled" and action["phase"] == phase and action["launched"]
                  and action["error"] is None and start <= action["ns"] <= end
                  and action["memory"]["driver_free"] == after["driver_free"]
                  and action["memory"]["allocated"] == after["allocated"] for action in actions),
              f"{phase}: memory credit lacks an owner settlement")
        if source["placement"] == "gpu":
            moves.setdefault(source["key"], []).append(receipt)
    for decision in result["decisions"]:
        if decision["event"] == "defer":
            continue
        if decision["event"] == "cache_trim":
            check(decision["before"] < decision["target"] <= decision["before"] + decision["unused"],
                  "allocator trim exceeded its admissible opportunity")
            continue
        if decision["event"] == "interleave":
            offer = outcomes[decision["offer"]]
            check(origin + offer["offered_ns"] <= decision["ns"] <= origin + offer["dispatch_ns"],
                  "interleaved request admitted before arrival")
            continue
        offer = outcomes[decision["offer"]]
        if decision["advance"]:
            notice = pattern.get("notices_ms", {}).get(decision["offer"])
            if decision["offer"] == "decode":
                notice = pattern.get("decode_notice_ms", notice)
            check(notice is not None and origin + notice * MS <= decision["ns"] <= origin + offer["dispatch_ns"],
                  "early reclaim used unavailable arrival information")
        earlier = decision["ns"]
        for move in moves.get(decision["key"], []):
            if move["started_ns"] >= earlier and move["destination"]["placement"] == decision["destination"]:
                offer_end = origin + offer["delivered_ns"]
                check(move["settled_ns"] <= offer_end, "delivery used premature release credit")
                break
    for action in actions:
        if action["event"] == "dispatch":
            admission = action["admission"]
            if "free_after" in admission and "demand_bytes" in admission:
                check(admission["free_after"] >= admission["demand_bytes"], "action launched without physical capacity")
    return timely, latency


def paired(values):
    rng = random.Random(1090)
    bootstrap = sorted(mean(rng.choices(values, k=len(values))) for _ in range(10000))
    return {"delta_pp": 100 * mean(values), "ci95_pp": [100 * bootstrap[250], 100 * bootstrap[9749]]}


def aggregate(rows, patterns, *, utility=False):
    def rate(rows):
        return mean(all(timely.values()) for timely, _ in rows)

    arms = UTILITY_ARMS if utility else ARMS
    if utility:
        comparisons = (("djinn-utility", "djinn-joint"), ("native-utility", "native-joint"),
                       ("djinn-utility", "native-utility"))
    else:
        comparisons = (("djinn-joint", "djinn-local"), ("native-joint", "native-local"),
                       ("djinn-joint", "native-joint"))
    tables = {}
    for group, names in {"all": list(patterns), **{key: [key] for key in patterns}}.items():
        table = {}
        for arm in arms:
            data = [block[arm][name] for block in rows for name in names]
            table[arm] = {"all_on_time": sum(all(timely.values()) for timely, _ in data), "episodes": len(data),
                          "offers_on_time": {key: sum(timely[key] for timely, _ in data) for key in VERSIONS},
                          "median_ms": {key: median([lat[key] for _, lat in data if key in lat])
                                        if any(key in lat for _, lat in data) else None for key in VERSIONS}}
        for lhs, rhs in comparisons:
            table[f"{lhs}_vs_{rhs}"] = paired([rate([block[lhs][name] for name in names]) -
                                              rate([block[rhs][name] for name in names]) for block in rows])
        tables[group] = table
    return tables


def grade(manifest_path, sam_oracle, llama_oracle, files, *, utility=False):
    manifest = json.loads(manifest_path.read_text())
    digest = sha256(manifest_path.read_bytes()).hexdigest()
    expected = references(manifest, sam_oracle, llama_oracle)
    gpu = json.loads(llama_oracle.read_bytes())["gpu"]
    check(json.loads(sam_oracle.read_bytes()).get("gpu", "NVIDIA A40") == gpu, "device differs between oracles")
    arms = UTILITY_ARMS if utility else ARMS
    caps = {}
    for file in files:
        block = json.loads(file.read_text())
        check(block["manifest_sha256"] == digest and block["gallery_oracle"] == manifest["gallery_oracle"]
              and block["gpu"] == gpu, f"{file}: calibration, oracle, or GPU differs")
        offset = block["block"] % len(arms)
        check(block["arms"] == [arms[(offset + position) % len(arms)] for position in (0, 1, 3, 2)],
              f"{file}: arm order differs")
        rows = caps.setdefault(block["cap"], {})
        check(block["block"] not in rows, f"{file}: duplicate process block")
        check(set(block["results"]) == set(arms), f"{file}: incomplete process block")
        rows[block["block"]] = {}
        for arm, results in block["results"].items():
            check(set(results) == set(manifest["patterns"]), f"{file}: missing patterns")
            rows[block["block"]][arm] = {key: inspect(result, manifest, manifest["patterns"][key], expected)
                                         for key, result in results.items()}
    return {cap: aggregate(list(rows.values()), manifest["patterns"], utility=utility) for cap, rows in caps.items()}


def require_campaign_size(manifest, files, *, utility=False):
    design = manifest["design"]
    expected = {design["tight_cap_gib"]: set(range(design["tight_blocks"]))}
    check(("roomy_blocks" in design) != utility, "frozen design does not match the selected comparison")
    if not utility:
        expected[design["roomy_cap_gib"]] = set(range(design["roomy_blocks"]))
    observed = {}
    for file in files:
        with file.open() as stream:
            entry = json.load(stream)
        observed.setdefault(entry["cap"], set()).add(entry["block"])
    check(observed == expected, "campaign does not match the frozen set of process blocks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sam-oracle", type=Path, required=True)
    parser.add_argument("--llama-oracle", type=Path, required=True)
    parser.add_argument("--utility", action="store_true", help="grade the paired deadline-utility study")
    parser.add_argument("--partial", action="store_true", help="allow grading completed blocks during data collection")
    parser.add_argument("blocks", nargs="+", type=Path)
    args = parser.parse_args()
    if not args.partial:
        require_campaign_size(json.loads(args.manifest.read_text()), args.blocks, utility=args.utility)
    print(json.dumps(grade(args.manifest, args.sam_oracle, args.llama_oracle, args.blocks, utility=args.utility), indent=2))


if __name__ == "__main__":
    main()
