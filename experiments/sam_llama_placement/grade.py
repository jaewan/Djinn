"""Independently check raw handoff receipts against frozen isolated references."""

import argparse
from collections import Counter
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_actions(actions):
    outstanding = None
    publications = set()
    last_allocated = None
    for event in actions:
        kind = event["event"]
        if kind == "dispatch":
            require(outstanding is None, "concurrent device dispatch")
            outstanding = (event["phase"], event["authority"])
        elif kind == "publication":
            authority = event["authority"]
            require(outstanding == (event["phase"], authority), "publication without admitted action")
            key = tuple(authority[name] for name in ("incarnation", "session", "epoch", "attempt"))
            require(key not in publications, "duplicate publication")
            publications.add(key)
        elif kind == "settled":
            if event["launched"]:
                require(outstanding == (event["phase"], event["authority"]), "settled a different action")
            else:
                require(outstanding is None, "refusal occurred during another action")
            outstanding = None
            allocated = event["memory"]["allocated"]
            released = event["released_bytes"]
            if released:
                require(event["phase"] == "sam_release" and event["error"] is None and event["launched"]
                        and event["placement"] == "host" and last_allocated is not None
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
    check_actions(actions)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam-oracle", required=True, type=Path)
    parser.add_argument("--llama-oracle", required=True, type=Path)
    parser.add_argument("receipts", type=Path, nargs="+")
    args = parser.parse_args()
    sam_oracle, llama_oracle = read(args.sam_oracle), read(args.llama_oracle)
    print(json.dumps([check_handoff(path, sam_oracle, llama_oracle) for path in args.receipts], indent=2))


if __name__ == "__main__":
    main()
