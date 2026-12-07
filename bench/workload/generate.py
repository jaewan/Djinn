"""Workload generator (SPEC step 1): writes a trace for (lineage, N, seed).

Usage:
  python -m workload.generate --lineage A --n 8 --seed 1 --out traces/A_n8_s1.jsonl
  python -m workload.generate --lineage A --seed 1 --isolated agent:llama3-8b --out traces/A_iso_agent.jsonl
Options: --duration S --warmup S --arrival fixed|poisson --rate R --real-text --params JSON (deep-merged overrides).

Properties: deterministic in (lineage, N, seed, params); tenant i depends only on (lineage, seed, i), so the
trace for N is a prefix of the trace for N+1 (common random numbers across load points and systems).
The README documents where every default comes from.
"""
import argparse
import copy
import hashlib
import json
import math
import random
import re
from pathlib import Path

from workload.models import MODELS, model_path

VERSION = "workload.generate@1"
HERE = Path(__file__).resolve().parent


def text_docs():
    """Prose files for --real-text traces: DJINN_BENCH_TEXT, a list of paths joined with os.pathsep."""
    import os
    raw = os.environ.get("DJINN_BENCH_TEXT", "")
    docs = [Path(p) for p in raw.split(os.pathsep) if p]
    if not docs:
        raise SystemExit("--real-text needs DJINN_BENCH_TEXT=<file>[:<file>...] (plain prose files)")
    return docs

LINEAGES = {
    # A: W1 + W2 on one model family (weights shareable).
    "A": {"agent_models": {"llama3-8b": 1.0}, "tensor_model": "llama3-8b"},
    # eval7b_20261201: lineage A's workload on a second architecture (MHA, 4x KV per token).
    # longctx (7 Dec): lineage A on Llama-3.1-8B, for prefixes beyond Llama-3's 8k context.
    "A31": {"agent_models": {"llama31-8b": 1.0}, "tensor_model": "llama31-8b"},
    "A7": {"agent_models": {"llama2-7b": 1.0}, "tensor_model": "llama2-7b"},
    # B: heterogeneous models (L1 sharing partial). A 13B member is an open decision (PAPER_PLAN 7a).
    "B": {"agent_models": {"llama3-8b": 0.5, "llama2-7b": 0.5}, "tensor_model": "tinyllama-1.1b"},
}

DEFAULTS = {
    "duration_s": 720.0,  # >= 10 min steady state after warm-up (PAPER_PLAN 6)
    "warmup_s": 120.0,
    "arrival": {"mode": "fixed", "spread_s": 5.0, "rate_per_s": 0.5},
    "tensor_fraction": 0.25,  # m2_sched2: n // 4 tensor tenants
    "agent": {
        "pause_mixture": [  # m2_sched2 PAUSES; lognormal around each median
            {"name": "tool_fast", "p": 0.6, "median_s": 0.5, "sigma": 0.5},
            {"name": "tool_slow", "p": 0.3, "median_s": 5.0, "sigma": 0.5},
            {"name": "human", "p": 0.1, "median_s": 60.0, "sigma": 0.5},
        ],
        "output_tokens": {"dist": "lognormal", "median": 120, "sigma": 0.6, "lo": 50, "hi": 500},
        "new_input_tokens": {"dist": "lognormal", "median": 200, "sigma": 0.8, "lo": 32, "hi": 1024},
        "context": {  # initial context uniform in [lo, hi]; on reaching cap the context is reset to its initial length
            "llama3-8b": {"lo": 2048, "hi": 4096, "cap": 8192},
            "llama2-7b": {"lo": 1024, "hi": 2048, "cap": 4096},
            "llama2-13b": {"lo": 1024, "hi": 2048, "cap": 4096},
            "tinyllama-1.1b": {"lo": 512, "hi": 1024, "cap": 2048},
        },
        "max_turns": 5000,
    },
    "tensor": {
        "think": {"median_s": 10.0, "sigma": 0.5},  # m2_sched2 Tensor.think
        "input_tokens": {"dist": "fixed", "value": 512},  # m2_sched2 ids512
        "hook_layer_frac": [0.25, 0.75],
        "capture_p": {"output": 0.7, "patch": 0.3},
        # patchcache_20261202: span > 0 turns a tenant into an activation-patching session: step 0
        # captures every layer of a clean run; step k >= 1 patches layers [l, l + span) from it.
        "patching": {"span": 0},
        "stateful_fraction": 0.5,
        "prefix_tokens": {"llama3-8b": 2048, "llama2-7b": 2048, "llama2-13b": 2048, "tinyllama-1.1b": 1024},
        "max_steps": 5000,
    },
}


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def int_seed(*parts):
    return int(hashlib.sha256("-".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def draw(rng, d):
    if d["dist"] == "fixed":
        return int(d["value"])
    if d["dist"] == "uniform":
        return rng.randint(d["lo"], d["hi"])
    if d["dist"] == "lognormal":
        return int(min(d["hi"], max(d["lo"], round(d["median"] * math.exp(d["sigma"] * rng.gauss(0, 1))))))
    raise ValueError(f"unknown distribution {d['dist']}")


def pause(rng, mixture):
    u, acc = rng.random(), 0.0
    for c in mixture:
        acc += c["p"]
        if u <= acc:
            return c["median_s"] * math.exp(c["sigma"] * rng.gauss(0, 1))
    c = mixture[-1]
    return c["median_s"] * math.exp(c["sigma"] * rng.gauss(0, 1))


def crossed(i, f):
    """True for the indices where floor(i * f) increments: a nested, deterministic share f of indices."""
    return math.floor((i + 1) * f + 1e-9) > math.floor(i * f + 1e-9)


def pick_weighted(j, weights, counts):
    """Smooth weighted round robin over models: nested in j, exact shares in the limit."""
    best = max(weights, key=lambda m: (j + 1) * weights[m] - counts[m])
    counts[best] += 1
    return best


def classes(lineage, n, params):
    """Class of tenant i: 'agent:<model>', 'tensor:<model>' or 'tensor_stateful:<model>'."""
    spec = LINEAGES[lineage]
    out, counts, n_agent, n_tensor = [], {m: 0 for m in spec["agent_models"]}, 0, 0
    for i in range(n):
        if crossed(i, params["tensor_fraction"]):
            kind = "tensor_stateful" if crossed(n_tensor, params["tensor"]["stateful_fraction"]) else "tensor"
            out.append(f"{kind}:{spec['tensor_model']}")
            n_tensor += 1
        else:
            out.append(f"agent:{pick_weighted(n_agent, spec['agent_models'], counts)}")
            n_agent += 1
    return out


class TextIds:
    """Real-text token ids per model: local prose documents tokenized once, sliced at deterministic offsets."""

    def __init__(self, models):
        from transformers import AutoTokenizer
        paras = []
        for d in text_docs():
            for p in re.split(r"\n\s*\n", d.read_text()):
                p = " ".join(p.split())
                if len(p) > 300 and not p.startswith(("|", "```", "#")):
                    paras.append(p)
        text = " ".join(paras)
        self.stream = {m: AutoTokenizer.from_pretrained(model_path(m))(text, add_special_tokens=False).input_ids
                       for m in models}

    def take(self, model, key, n):
        s = self.stream[model]
        off = random.Random(f"text-{key}").randrange(len(s))
        return [s[(off + k) % len(s)] for k in range(n)]


def agent_lines(tid, model, rng, rs, start, p, text):
    a = p["agent"]
    ctx = a["context"][model]
    init = rng.randint(ctx["lo"], ctx["hi"])
    tenant = {"kind": "tenant", "tenant": tid, "type": "agent", "class": f"agent:{model}", "model": model,
              "start_s": round(start, 4), "context_tokens": init, "rng_seed": rs}
    if text:
        tenant["context_token_ids"] = text.take(model, f"{rs}-ctx", init)
    lines, length, t = [tenant], init, start
    for k in range(a["max_turns"]):
        gap = 0.0 if k == 0 else pause(rng, a["pause_mixture"])
        t += gap
        if t > p["duration_s"]:
            break
        new, out = draw(rng, a["new_input_tokens"]), draw(rng, a["output_tokens"])
        if length + new + out > ctx["cap"]:
            length = init  # context compaction (m2_sched2 resets to CTX_LO)
        turn = {"kind": "turn", "tenant": tid, "turn": k, "pause_before_s": round(gap, 4),
                "context_before_tokens": length, "new_input_tokens": new, "output_tokens": out}
        if text:
            turn["input_token_ids"] = text.take(model, f"{rs}-turn-{k}", new)
        lines.append(turn)
        length += new + out
    return lines


def tensor_lines(tid, cls, model, rng, rs, start, p, text):
    tp = p["tensor"]
    prefix = tp["prefix_tokens"][model] if cls.startswith("tensor_stateful") else 0
    tenant = {"kind": "tenant", "tenant": tid, "type": "tensor", "class": f"{cls}:{model}", "model": model,
              "start_s": round(start, 4), "context_tokens": prefix, "rng_seed": rs}
    groups = int(tp.get("shared_prefixes", 0) or 0)
    if groups and prefix:
        # sharing (F, 7 Dec): tenants t{i} with equal i % groups start from one prompt
        tenant["prefix_group"] = int(tid[1:]) % groups
    if text and prefix:
        key = f"shared-{tenant['prefix_group']}" if "prefix_group" in tenant else rs
        tenant["context_token_ids"] = text.take(model, f"{key}-ctx", prefix)
    layers = MODELS[model]["layers"]
    lo, hi = (int(f * layers) for f in tp["hook_layer_frac"])
    caps = list(tp["capture_p"].items())
    lines, t = [tenant], start
    for k in range(tp["max_steps"]):
        gap = 0.0 if k == 0 else tp["think"]["median_s"] * math.exp(tp["think"]["sigma"] * rng.gauss(0, 1))
        t += gap
        if t > p["duration_s"]:
            break
        n_in = draw(rng, tp["input_tokens"])
        u, acc, capture = rng.random(), 0.0, caps[-1][0]
        for name, pr in caps:
            acc += pr
            if u <= acc:
                capture = name
                break
        step = {"kind": "step", "tenant": tid, "step": k, "think_before_s": round(gap, 4), "input_tokens": n_in,
                "hook_layer": rng.randint(lo, hi), "capture": capture, "stateful_prefix_tokens": prefix}
        span = int(tp.get("patching", {}).get("span", 0))
        if span > 0:    # same random draws as above, so think times and ids match the plain trace
            step["capture"] = "clean" if k == 0 else "patch_clean"
            step["hook_layer"] = 0 if k == 0 else ((k - 1) * span) % layers
            step["span"] = layers if k == 0 else span
        if text:
            step["input_token_ids"] = text.take(model, f"{rs}-step-{k}", n_in)
        lines.append(step)
    return lines


def generate(lineage, n, seed, params=None, isolated=None, real_text=False):
    """-> list of trace lines (header first). isolated='<class>' gives the N=1 reference trace of that class."""
    p = merge(DEFAULTS, params)
    cls = [isolated] if isolated else classes(lineage, n, p)
    if isolated:
        n = 1
    models = sorted({c.split(":")[1] for c in cls})
    text = TextIds(models) if real_text else None
    arr = p["arrival"]
    arr_rng, t_arr = random.Random(f"arrivals-{lineage}-{seed}"), 0.0
    lines = []
    for i, c in enumerate(cls):
        rs = int_seed(lineage, seed, i, c)
        rng = random.Random(rs)
        if arr["mode"] == "poisson":
            t_arr += arr_rng.expovariate(arr["rate_per_s"])
            start = t_arr
        elif arr["mode"] == "fixed":
            start = rng.uniform(0, arr["spread_s"])
        else:
            raise ValueError(arr["mode"])
        kind, model = c.split(":")
        tid = f"t{i:02d}"
        if kind == "agent":
            lines += agent_lines(tid, model, rng, rs, start, p, text)
        else:
            lines += tensor_lines(tid, kind, model, rng, rs, start, p, text)
    header = {"kind": "header", "lineage": lineage, "n_tenants": n, "seed": seed, "duration_s": p["duration_s"],
              "warmup_s": p["warmup_s"], "models": {m: model_path(m) for m in models}, "generator": VERSION,
              "isolated": isolated, "real_text": real_text, "classes": sorted(set(cls)),
              "params": {**p, "lineage_spec": LINEAGES[lineage],
                         "model_info": {m: {k: MODELS[m][k] for k in ("layers", "max_ctx", "vocab")}
                                        for m in models}}}
    return [header] + lines


def write(lines, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for line in lines:
            f.write(json.dumps(line, separators=(",", ":")) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lineage", choices=sorted(LINEAGES), required=True)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--isolated", default=None, help="class, e.g. agent:llama3-8b or tensor_stateful:llama3-8b")
    ap.add_argument("--duration", type=float)
    ap.add_argument("--warmup", type=float)
    ap.add_argument("--arrival", choices=["fixed", "poisson"])
    ap.add_argument("--rate", type=float, help="poisson arrivals per second")
    ap.add_argument("--real-text", action="store_true")
    ap.add_argument("--params", default=None, help="JSON overrides, deep-merged into the defaults")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    over = json.loads(a.params) if a.params else {}
    if a.duration is not None:
        over["duration_s"] = a.duration
    if a.warmup is not None:
        over["warmup_s"] = a.warmup
    if a.arrival or a.rate:
        over.setdefault("arrival", {})
        if a.arrival:
            over["arrival"]["mode"] = a.arrival
        if a.rate:
            over["arrival"]["rate_per_s"] = a.rate
    lines = generate(a.lineage, a.n, a.seed, over, a.isolated, a.real_text)
    write(lines, a.out)
    n_units = sum(1 for x in lines if x["kind"] in ("turn", "step"))
    print(f"wrote {a.out}: {lines[0]['n_tenants']} tenants, {n_units} units, classes {lines[0]['classes']}")


if __name__ == "__main__":
    main()
