"""Freeze and replay paired local, eager-joint and utility policies on transferred traces."""
import argparse
import asyncio
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

ARMS = ("djinn-local", "native-joint", "djinn-utility", "native-local", "djinn-joint", "native-utility")
# Williams order balances both position and first-order carryover over six blocks.
ORDER = (0, 1, 5, 2, 4, 3)


def manifest_for(base, block):
    rng = random.Random(20261208 + block)
    original = list(base["patterns"])
    pairs = list(base["patterns"].items())
    sources = {}
    for draw in range(4):
        source = rng.choice(original)
        variant = deepcopy(base["patterns"][source])
        arrivals = variant["arrivals_ms"]
        for name, arrival in arrivals.items():
            arrivals[name] = max(0, arrival + rng.randint(-30, 30))
        for prior, after in (("edit","track"), ("gallery-a","gallery-feedback"), ("gallery-feedback","gallery-refined")):
            arrivals[after] = max(arrivals[prior] + 1, arrivals[after])
        for name, notice in variant.get("notices_ms", {}).items():
            variant["notices_ms"][name] = min(arrivals[name], max(0, notice + rng.randint(-30, 30)))
        if "decode_notice_ms" in variant:
            variant["decode_notice_ms"] = min(arrivals["decode"], max(0, variant["decode_notice_ms"] + rng.randint(-30, 30)))
        if "departure_ms" in variant:
            variant["departure_ms"] += rng.randint(-30, 30)
        name = f"draw-{draw}-{source}"
        pairs.append((name, variant))
        sources[name] = source
    rng.shuffle(pairs)
    arms = [ARMS[(block + i) % len(ARMS)] for i in ORDER]
    return dict(base, patterns=dict(pairs), paper=dict(block=block, arms=arms, original=original,
                                                       heldout=sources, pattern_order=[name for name, _ in pairs]))


def freeze(reference, target):
    base = json.loads(reference.read_bytes())
    target.mkdir(parents=True, exist_ok=True)
    for index in range(6):
        manifest = manifest_for(base, index)
        manifest["paper"]["reference_sha256"] = sha256(reference.read_bytes()).hexdigest()
        output = target / f"block-{index}.json"
        data = (json.dumps(manifest, indent=2) + "\n").encode()
        if output.exists() and output.read_bytes() != data:
            raise ValueError(f"frozen inputs differ at {output}")
        output.write_bytes(data)


def run():
    from experiments.backing_actions import study
    args = study.parse_args()
    manifest = json.loads(args.manifest.read_bytes())
    if manifest["paper"]["block"] != args.block:
        raise ValueError("block differs from the frozen input")
    variants = {arm:(arm, {"record_setup_refusals": True}) for arm in manifest["paper"]["arms"]}
    if args.output.exists() or args.output.with_suffix(".jsonl").exists():
        raise FileExistsError(args.output)
    result = asyncio.run(study.run(args, variants=variants))
    with args.output.open("x") as output:
        json.dump(result, output, separators=(",", ":"))
        output.write("\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["freeze"]:
        parser = argparse.ArgumentParser()
        parser.add_argument("reference", type=Path)
        parser.add_argument("target", type=Path)
        arguments = parser.parse_args(sys.argv[2:])
        freeze(arguments.reference, arguments.target)
    else:
        run()
