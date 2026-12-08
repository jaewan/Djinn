"""Audit the frozen paired H100 blocks and count every intended workflow and reply."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

from experiments.backing_actions.grade import VERSIONS, check, inspect, paired, references
from experiments.backing_actions.paper_campaign import ARMS

CONTRASTS = (("djinn-utility", "djinn-local"), ("djinn-utility", "djinn-joint"),
             ("djinn-joint", "djinn-local"), ("native-utility", "native-local"),
             ("native-utility", "native-joint"), ("djinn-utility", "native-utility"),
             ("djinn-local","native-local"), ("djinn-joint","native-joint"))
SCALES = (1., 1.25, 1.5, 2.)


def audit(root, kind, block, choice):
    manifest_path = root / "manifests" / f"block-{block}.json"
    config = json.loads(manifest_path.read_bytes())
    ref = json.loads((root / "h100-reference.json").read_bytes())
    check(config["paper"]["reference_sha256"] == sha256((root / "h100-reference.json").read_bytes()).hexdigest(),
          "manifest parent changed")
    for key in config["paper"]["original"]:
        check(config["patterns"][key] == ref["patterns"][key], "original pattern changed")
    expected = references(config, root / "h100-sam/oracle.json", root / "h100-llama.json")
    gpu = json.loads((root / "h100-llama.json").read_bytes())["gpu"]
    stem = f"{kind}-{block}"
    sample = json.loads((root / "results" / f"{stem}.json").read_bytes())
    gpu_log = (root / "results" / f"{stem}.gpu").read_text().splitlines()
    end = json.loads(gpu_log[-1])
    check(end["event"] == "end" and not end["foreign"] and end["child_exit"] == 0, "GPU owner or child failed")
    check(sample["gpu"] == gpu and sample["gpu"] == json.loads((root/"h100-sam/oracle.json").read_text())["gpu"]
          and sample["cap"] == (choice["cap"] if kind == "tight" else 19.5) and sample["block"] == block
          and sample["gallery_oracle"] == config["gallery_oracle"] and
          sample["manifest_sha256"] == sha256(manifest_path.read_bytes()).hexdigest(), "hardware or input changed")
    check(sample["arms"] == config["paper"]["arms"] and list(sample["results"]) == sample["arms"], "arm order changed")
    result = {}
    for arm in sample["arms"]:
        cases = sample["results"][arm]
        check(list(cases) == config["paper"]["pattern_order"], "pattern sequence changed")
        for name, case in cases.items():
            group = "heldout" if name in config["paper"]["heldout"] else "original"
            pattern = config["patterns"][name]
            if "setup_refusal" in case:
                refusal = case["setup_refusal"]
                check(case["offered"] == 0 and case["prefixes"] == pattern["prefixes"]
                      and 0 <= case["filled_prefixes"] <= case["prefixes"]
                      and refusal["code"] == "RESOURCE_EXHAUSTED" and refusal["reason"] == "physical_hbm_reservation"
                      and not any(a["event"] == "quarantined" for a in case["actions"]), "unqualified setup refusal")
                timely = dict.fromkeys(VERSIONS, False)
                latencies, decisions, moves = {}, [], []
            else:
                timely, latencies = inspect(case, config, pattern, expected, count_blocked=True)
                decisions, moves = case["decisions"], case["placement"]
            scaled = {str(scale): {key: key in latencies and latencies[key] <= config["deadline_ms"][key]
                                     * (scale if key.startswith("gallery-") else 1) for key in VERSIONS}
                      for scale in SCALES}
            check(timely == scaled["1.0"], "raw time disagrees with fixed grader")
            result[arm, name] = dict(group=group, setup="setup_refusal" in case, hits=timely, scaled=scaled,
                decisions=Counter((d["event"] + ("-advance" if d.get("advance") else "")) for d in decisions),
                moves=len(moves), exact=len(latencies))
    return result


def aggregate(blocks):
    table = {}
    groups = {k for rows in blocks for (_, k), v in rows.items() if v["group"] == "original"}
    for group in ("original","heldout",*sorted(groups)):
        samples = {}
        for arm in ARMS:
            samples[arm] = [[s for (a,k),s in rows.items() if a == arm and (s["group"] == group or k == group)]
                            for rows in blocks]
        by_arm = {}
        for arm, by_block in samples.items():
            flat = [s for vals in by_block for s in vals]
            by_arm[arm] = dict(workflows=sum(all(s["hits"].values()) for s in flat), intended=len(flat),
                individual=sum(sum(s["hits"].values()) for s in flat), intended_replies=len(flat)*len(VERSIONS),
                successes_exact=sum(s["exact"] for s in flat), setup_refusals=sum(s["setup"] for s in flat),
                hits_by_request={k:sum(s["hits"][k] for s in flat) for k in VERSIONS},
                moves=sum(s["moves"] for s in flat), decisions=dict(sum((s["decisions"] for s in flat),Counter())),
                gallery_deadline_sensitivity={str(t):dict(workflows=sum(all(s["scaled"][str(t)].values()) for s in flat),
                    individual=sum(sum(s["scaled"][str(t)].values()) for s in flat)) for t in SCALES})
        effects = {}
        for a,b in CONTRASTS:
            def score(s, metric):
                return float(all(s["hits"].values())) if metric == "workflows" else sum(s["hits"].values())/len(VERSIONS)
            for metric in ("workflows","individual"):
                values = [mean(score(s,metric) for s in l) - mean(score(s,metric) for s in r)
                          for l,r in zip(samples[a],samples[b])]
                effects[f"{a}_vs_{b}/{metric}"] = dict(paired(values), per_block_pp=[100*v for v in values])
        table[group] = dict(arms=by_arm, paired=effects)
    return table


def main(root):
    choice = json.loads((root / "pressure/choice.json").read_text())
    return {kind:aggregate([audit(root,kind,i,choice) for i in range(count)]) for kind,count in (("tight",6),("roomy",2))}


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2))
