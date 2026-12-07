"""Independently check raw handoff receipts against frozen isolated references."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean, median

from experiments.sam_llama_placement.model_check import compare


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_actions(actions, initial_allocated=None, *, allow_host_publication=False,
                  allow_frame_park=False, allow_backbone_reclaim=False):
    outstanding = None
    publications = set()
    fenced = set()
    last_allocated = initial_allocated
    def authority_key(event):
        return tuple(event["authority"][field]
                     for field in ("incarnation", "session", "epoch", "version", "attempt"))

    for event in actions:
        kind = event["event"]
        if kind == "dispatch":
            require(outstanding is None, "concurrent device dispatch")
            outstanding = (event["phase"], event["authority"])
        elif kind in {"publication", "host_publication"}:
            authority = event["authority"]
            if kind == "host_publication":
                require(allow_host_publication and event["phase"] in {"sam_edit", "sam_track"}
                        and (event["phase"], authority_key(event)) in fenced,
                        "host publication without successful device settlement")
            else:
                require(outstanding == (event["phase"], authority), "publication without admitted action")
            key = tuple(authority[name] for name in ("incarnation", "session", "epoch", "attempt"))
            require(key not in publications, "duplicate publication")
            publications.add(key)
        elif kind == "settled":
            if event["launched"]:
                require(outstanding == (event["phase"], event["authority"]), "settled a different action")
                if event.get("host_commit_ready") is True and event["error"] is None:
                    fenced.add((event["phase"], authority_key(event)))
            else:
                require(outstanding is None, "refusal occurred during another action")
            outstanding = None
            allocated = event["memory"]["allocated"]
            released = event["released_bytes"]
            if released:
                slot_release = event["phase"] == "sam_release" and event["placement"] == "host"
                cache_release = (allow_frame_park and event["phase"] == "sam_park_frames"
                                 or allow_backbone_reclaim and event["phase"] == "sam_reclaim_cache")
                settled_placement = slot_release or cache_release and event["placement"].startswith("gpu:")
                require(settled_placement and event["error"] is None and event["launched"]
                        and last_allocated is not None
                        and released <= last_allocated - allocated, "premature or unsupported physical release")
            last_allocated = allocated
        elif kind == "quarantined":
            raise ValueError("unknown completion in qualified trace")
    require(outstanding is None, "missing settlement")
    return publications


def check_handoff(path, sam_references, llama_oracle):
    receipt = read(path)
    actions = rows(path.with_suffix(".actions.jsonl"))
    sam = rows(path.with_suffix(".sam.jsonl"))
    check_actions(actions, allow_host_publication=receipt.get("phased_sam", False))
    require(actions[-1]["event"] == "teardown" and actions[-1]["host"]["reserved_bytes"] == 0,
            "host charges remain at teardown")
    require(receipt["ooms"] == 0 and receipt["peak_reserved"] <= receipt["cap_bytes"], "allocator exceeded cap")
    alice = sam_references["old"]["alice"]
    references = [alice["edit_1_preview"]]
    commits = ["open", "initial", "close"]
    completed = receipt["decode"]["status"] == "ok"
    if completed:
        require(receipt["decode"]["logit_sha256"] == llama_oracle["oracle_sha256"]
                and receipt["decode"]["seq_length"] == 513 and receipt["decode"]["revision"] == 2,
                "incorrect Llama decode")
        if receipt["control"] == "generations":
            references.append(sam_references["new"]["bob"]["edit_1_preview"])
            commits.extend(("open-bob", "initial-bob", "close-bob"))
        references.extend(alice[name] for name in ("edit_2_preview", "tracked_frame_0", "tracked_frame_1"))
        commits.extend(("correction", "track"))
        decode_publications = [e for e in actions if e["event"] == "publication" and e["phase"] == "decode"]
        require(len(decode_publications) == 1 and decode_publications[0]["version"] == 2, "missing Llama publication")
    elif receipt["decode"].get("code") != "RESOURCE_EXHAUSTED":
        raise ValueError("unexpected incomplete decode")
    expected_logits = [reference["logit_sha256"] for reference in references]
    returned = [event for event in sam if event["event"] == "logits"]
    require(receipt["sam_logits"] == expected_logits
            and [(row["logit_sha256"], row["mask_sha256"]) for row in returned]
            == [(ref["logit_sha256"], ref["mask_sha256"]) for ref in references], "incorrect SAM logits or masks")
    require(Counter(event["attempt"] for event in sam if event["event"] == "commit") == Counter(commits),
            "missing or duplicate SAM commits")

    decodes = [event for event in actions if event["event"] == "settled" and event["phase"] == "decode"]
    first = decodes[0]
    if receipt["retained"]["status"] != "ok":
        require(not first["launched"] and first["error"] == "GpuReservationRejected", "retained decode was launched")
        second = decodes[1]
        require(first["authority"] == second["authority"]
                and first["admission"]["demand_bytes"] == second["admission"]["demand_bytes"],
                "retained and released decode demands differ")
        release = [event for event in actions if event["event"] == "settled"
                   and event["phase"] == "sam_release" and first["ns"] < event["ns"] < second["ns"]]
        require(len(release) == 1 and release[0]["released_bytes"] == receipt["physical_release_bytes"] > 0,
                "no fenced physical release between attempts")
        require(second["launched"] == completed, "decode outcome disagrees with launch evidence")
    else:
        require(first["launched"] and completed, "resident control never launched")
    if completed:
        require(len([row for row in sam if row["event"] == "replay"
                     and row["attempt"] == "track" and row.get("terminal")]) == 1, "missing terminal track replay")
    return {"cap_bytes": receipt["cap_bytes"], "control": receipt["control"], "retained_admitted": first["launched"],
            "decode_completed": completed, "sam_logit_count": len(references),
            "released_bytes": receipt.get("physical_release_bytes", 0)}


ARMS = ("djinn-local", "native-joint", "djinn-joint", "native-local")
OFFERS = ("edit", "track", "decode")


def grade_trial(trial, pattern, config, sam, llama, cap):
    require(set(trial["offers"]) == set(OFFERS), "missing or extra offered work")
    require(trial["peak_reserved"] <= int(cap * (1 << 30)), "allocator exceeded cap")
    origin = trial.get("clock_origin_ns")
    if "clock_origin_ns" in trial or config.get("schema") == "sam-llama-placement/2":
        require(type(origin) is int and origin >= 0, "missing or invalid trial clock origin")
    profile = config.get("execution_profile", {})
    phased_sam = profile.get("phased_sam", False) and trial["arm"].startswith("djinn-")
    frame_park = profile.get("frame_references", False) and trial["arm"].startswith("djinn-")
    publications = check_actions(trial["actions"], trial["initial_memory"]["allocated"],
                                 allow_host_publication=phased_sam, allow_frame_park=frame_park,
                                 allow_backbone_reclaim=frame_park and profile.get("feature_cache_mode") == "resident")
    commits = Counter(row["attempt"] for row in trial["commits"] if row["attempt"] in {"track", "edit"})
    require(all(count == 1 for count in commits.values()), "duplicate native or Djinn SAM commit")
    refs = {"edit": [sam["edit_2_preview"]],
            "track": [sam["tracked_frame_0"], sam["tracked_frame_1"]]}
    correct, ontime, latencies = {}, {}, {}
    outcomes = {}
    incarnation = None
    for name in OFFERS:
        reply = trial["offers"][name]
        is_decode = name == "decode"
        offer_ns = pattern["llama_ns"] if is_decode else pattern["sam_ns"]
        require(reply["offer"] == name and reply["offered_ns"] == offer_ns, "offer did not follow the frozen trace")
        verifier_fields = ("verification_enqueued_ns", "verification_started_ns", "verification_finished_ns")
        if any(field in reply for field in verifier_fields):
            require(all(field in reply for field in verifier_fields)
                    and reply["sent_ns"] <= reply[verifier_fields[0]] <= reply[verifier_fields[1]]
                    <= reply[verifier_fields[2]] == reply["received_ns"], "invalid client verification timing")
        correct[name] = ontime[name] = False
        if reply["status"] != "ok":
            require(reply["status"] in {"error", "timeout", "missing"}, "unknown reply status")
            outcomes[name] = "refused" if reply.get("code") == "RESOURCE_EXHAUSTED" else reply["status"]
            continue
        require(offer_ns <= reply["dispatched_ns"] <= reply["sent_ns"] <= reply["received_ns"],
                "reply timing violates the offer or completion order")
        proof = [row for row in trial["actions"] if row["event"] in {"publication", "host_publication"}
                 and row["authority"]["attempt"] == name]
        require(len(proof) == 1 and proof[0]["version"] == reply["revision"], "delivered result lacks one exact commit")
        if origin is not None:
            published_ns = proof[0].get("ns")
            require(type(published_ns) is int and published_ns >= 0, "missing or invalid publication timestamp")
            require(type(reply["sent_ns"]) is int, "invalid reply send timestamp")
            require(published_ns <= origin + reply["sent_ns"], "publication occurs after reply send")
        authority = proof[0]["authority"]
        if incarnation is None:
            incarnation = authority["incarnation"]
        require(bool(incarnation) and (authority["incarnation"], authority["session"], authority["epoch"],
                                      authority["version"], proof[0]["phase"])
                == (incarnation, "llama" if is_decode else "1", 1, 2 if name == "track" else 1,
                    "decode" if is_decode else f"sam_{name}"),
                "publication does not match the offer's authority")
        require(any(key[-1] == name for key in publications), "missing guarded publication")
        if is_decode:
            correct[name] = (reply["logits"] == [llama] and reply["seq_length"] == 513 and reply["revision"] == 2)
        else:
            require(commits[name] == 1, "missing SAM application commit")
            correct[name] = (reply["logits"] == [ref["logit_sha256"] for ref in refs[name]]
                             and reply["masks"] == [ref["mask_sha256"] for ref in refs[name]]
                             and reply["revision"] == (2 if name == "edit" else 3))
        elapsed = reply["received_ns"] - offer_ns
        latencies[name] = elapsed / 1e6
        ontime[name] = correct[name] and elapsed <= config["deadlines_ns"][name]
        outcomes[name] = "on_time" if ontime[name] else "late" if correct[name] else "wrong"
    return dict(joint=all(ontime.values()), ontime=ontime, correct=correct, latency_ms=latencies,
                outcomes=outcomes, peak_rss_kib=trial.get("peak_rss_kib"),
                peak_allocated=trial["peak_allocated"], peak_reserved=trial["peak_reserved"],
                moves_ns=sum(move["stop_ns"] - move["start_ns"] for move in trial["moves"]),
                flush_ns=sum(event["memory"]["flush_ns"] for event in trial["actions"] if event["event"] == "settled"),
                staged_bytes=trial["staging_bytes"], staging_cpu_ns=trial["staging_cpu_ns"])


def paired_interval(differences):
    random = Random(0)
    estimates = sorted(mean(random.choices(differences, k=len(differences))) for _ in range(10_000))
    return [estimates[250], estimates[9749]]


def grade_campaign(paths, manifest_path, sam_references, llama_oracle):
    raw = manifest_path.read_bytes()
    config = json.loads(raw)
    expected = sha256(raw).hexdigest()
    campaigns = {cap: {} for cap in config["caps"]}
    for path in paths:
        report = read(path)
        cap, block = report["cap"], report["block"]
        require(cap in campaigns and block not in campaigns[cap], "unexpected or duplicate block")
        require(report["manifest_sha256"] == expected, "block used a different frozen manifest")
        keys = [(row["arm"], row["pattern"]) for row in report["results"]]
        order = [ARMS[(block + position) % len(ARMS)] for position in (0, 1, 3, 2)]
        require(report["order"] == order and keys == [(arm, p) for arm in order for p in config["patterns"]],
                "blocks did not preserve all offers and counterbalanced arm order")
        scored_block = campaigns[cap][block] = {}
        for trial in report["results"]:
            scored = grade_trial(
                trial, config["patterns"][trial["pattern"]], config, sam_references["old"]["alice"],
                llama_oracle["oracle_sha256"], cap)
            scored["model"] = compare(trial, config["patterns"][trial["pattern"]], config)
            scored_block[trial["arm"], trial["pattern"]] = scored
    summary = {}
    for cap, blocks in campaigns.items():
        require(set(blocks) == set(range(config["blocks_per_cap"])), "missing matched process blocks")
        report = summary[str(cap)] = {}
        for arm in ARMS:
            scored = [trial for block in blocks.values() for (mode, _), trial in block.items() if arm == mode]
            report[arm] = dict(joint=sum(item["joint"] for item in scored), trials=len(scored),
                               joint_by_pattern={pattern: sum(block[arm, pattern]["joint"] for block in blocks.values())
                                                 for pattern in config["patterns"]},
                               exact={name: sum(item["correct"][name] for item in scored) for name in OFFERS},
                               ontime={name: sum(item["ontime"][name] for item in scored) for name in OFFERS},
                               outcomes={name: dict(Counter(item["outcomes"][name] for item in scored)) for name in OFFERS},
                               median_latency_ms={name: median([item["latency_ms"][name] for item in scored
                                                   if name in item["latency_ms"]]) if any(
                                                       name in item["latency_ms"] for item in scored) else None for name in OFFERS},
                               peak_allocated=max(item["peak_allocated"] for item in scored),
                               peak_reserved=max(item["peak_reserved"] for item in scored),
                               peak_rss_kib=max(item["peak_rss_kib"] for item in scored),
                               median_moves_ms=median(item["moves_ns"] for item in scored) / 1e6,
                               median_flush_ms=median(item["flush_ns"] for item in scored) / 1e6,
                               median_staging_bytes=median(item["staged_bytes"] for item in scored),
                               median_staging_cpu_ms=median(item["staging_cpu_ns"] for item in scored) / 1e6,
                               missed_modeled_offers={
                                   pattern: sum(block[arm, pattern]["model"]["missed_modeled_offers"]
                                                for block in blocks.values())
                                   for pattern in config["patterns"]})
        for reference in ("djinn-local", "native-joint"):
            difference = [mean(block["djinn-joint", p]["joint"] - block[reference, p]["joint"]
                               for p in config["patterns"]) for block in blocks.values()]
            interval = paired_interval(difference)
            report[f"joint_vs_{reference}"] = dict(delta=mean(difference), ci95=interval,
                                                    gain=mean(difference) >= 0.1 and interval[0] > 0)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam-oracle", required=True, type=Path)
    parser.add_argument("--llama-oracle", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("receipts", type=Path, nargs="+")
    args = parser.parse_args()
    sam_oracle, llama_oracle = read(args.sam_oracle), read(args.llama_oracle)
    report = (grade_campaign(args.receipts, args.manifest, sam_oracle, llama_oracle) if args.manifest else
              [check_handoff(path, sam_oracle, llama_oracle) for path in args.receipts])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
