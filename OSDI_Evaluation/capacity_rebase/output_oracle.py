#!/usr/bin/env python3
"""Output-correctness oracle for the oversized served path.

Determinism and plausible-looking text are smoke checks, not correctness. A
repetitive continuation is an easy target that several weight defects preserve --
a wrong-but-consistent slot binding, a partially stale block, a duplicated layer.
This compares Djinn's oversized served execution against an INDEPENDENTLY
implemented offloaded execution (HuggingFace Accelerate with CPU offload) on:

  * the same pinned checkpoint and the same precision
  * identical input token ids and an identical greedy policy
  * NON-PERIODIC input, so the continuation is not trivially guessable
  * generated sequences AND pre-argmax logits, since greedy argmax hides any
    disagreement that does not cross a decision boundary

## Where the tolerance comes from

Not from the observed Djinn-vs-reference gap -- deriving a passing threshold
from the discrepancy it is meant to judge proves nothing. The reference is run
TWICE under different offload splits (different layer placement, hence different
kernel selection and accumulation order). The spread between those two runs is
pure numerical noise from an implementation that is correct by construction, and
it is measured without Djinn in the picture. That is the floor Djinn must meet.

Exact greedy-id agreement is required regardless of the logit tolerance: it is
the property a user of the service actually observes. Positions where the top
two logits are within the tolerance are reported as near-ties, because a
sequence mismatch there is not evidence of a defect.

Phases run as separate processes because the reference and the Djinn worker each
hold a full copy of the weights and cannot be resident at once.

    python output_oracle.py reference --gpu-gib 20 --out ref_a.json
    python output_oracle.py reference --gpu-gib 10 --out ref_b.json
    python output_oracle.py djinn                  --out djinn.json
    python output_oracle.py compare --ref-a ref_a.json --ref-b ref_b.json --djinn djinn.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Deliberately non-periodic, ordinary prose. A repeating token cycle can be
# continued by a badly-bound model that has merely learned to copy.
PROMPT_TEXT = (
    "The committee reviewed three unrelated proposals on Tuesday morning: a "
    "revision to the drainage bylaw, a request for additional lighting near the "
    "footbridge, and an unusual petition concerning the disused observatory on "
    "Halden Ridge. The third item generated the most discussion because"
)


def _prompt_ids(model_id, revision, cap):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    ids = tok(PROMPT_TEXT, return_tensors=None)["input_ids"][:cap]
    return list(map(int, ids))


def _period(ids):
    """Smallest repeating period, to prove the prompt is not cyclic."""
    n = len(ids)
    for p in range(1, n // 2 + 1):
        if all(ids[i] == ids[i % p] for i in range(n)):
            return p
    return n


# --------------------------------------------------------------------------
def run_reference(a) -> int:
    import torch
    from transformers import AutoModelForCausalLM

    ids = _prompt_ids(a.model, a.revision, a.prompt_tokens)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, revision=a.revision, torch_dtype=torch.float16,
        device_map="auto", low_cpu_mem_usage=True,
        # Expressed in MiB so a small validation model can still be SPLIT.
        # The two reference runs must place layers differently or their spread
        # measures nothing, and at 241 MiB a whole-GiB budget cannot do that.
        max_memory={0: f"{int(a.gpu_gib * 1024)}MiB",
                    "cpu": f"{int(a.cpu_gib * 1024)}MiB"},
    )
    model.eval()
    inp = torch.tensor([ids])
    dev = next(model.parameters()).device

    with torch.no_grad():
        t0 = time.perf_counter()
        fwd = model(input_ids=inp.to(dev), use_cache=False, return_dict=True)
        fwd_ms = (time.perf_counter() - t0) * 1000.0
        logits_last = fwd.logits[0, -1, :].float().cpu()

        t1 = time.perf_counter()
        gen = model.generate(inp.to(dev), max_new_tokens=a.tokens,
                             do_sample=False, min_new_tokens=a.tokens)
        gen_ms = (time.perf_counter() - t1) * 1000.0

    generated = [int(x) for x in gen[0, len(ids):]]
    top2 = torch.topk(logits_last, 2)
    out = {
        "arm": "reference-accelerate",
        "model": a.model, "revision": a.revision,
        "gpu_gib": a.gpu_gib,
        "device_map_unique_devices": sorted({str(p.device) for p in model.parameters()}),
        "params_on_gpu": sum(1 for p in model.parameters() if p.device.type == "cuda"),
        "params_on_cpu": sum(1 for p in model.parameters() if p.device.type != "cuda"),
        "param_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
        "prompt_ids": ids, "prompt_period": _period(ids),
        "generated_ids": generated,
        "logits_last": logits_last.tolist(),
        "argmax_last": int(logits_last.argmax()),
        "top2_gap": float(top2.values[0] - top2.values[1]),
        "forward_ms": round(fwd_ms, 1), "generate_ms": round(gen_ms, 1),
    }
    Path(a.out).write_text(json.dumps(out))
    print(f"  reference gpu={a.gpu_gib}GiB split={out['params_on_gpu']}gpu/"
          f"{out['params_on_cpu']}cpu devices={out['device_map_unique_devices']} "
          f"dtype={out['param_dtypes']} period={out['prompt_period']}/{len(ids)}")
    print(f"  generated {generated}")
    return 0


# --------------------------------------------------------------------------
def run_djinn(a) -> int:
    from djinn_public_arm import DjinnPublicPathArm
    from measurement_protocol import ExperimentConfig
    import djinn_public_arm as dpa

    dpa.GHOST_FLAG = True
    ids = _prompt_ids(a.model, a.revision, a.prompt_tokens)
    cfg = ExperimentConfig()
    cfg.prompt_tokens, cfg.generated_tokens = len(ids), a.tokens
    cfg.measurement_runs, cfg.warmup_runs = 1, 0

    arm = DjinnPublicPathArm(a.model, cfg, revision=a.revision, ghost=True)
    try:
        arm.load_model()
        fwd = arm.forward_logits(ids)
        gen = arm.run_inference(max_new_tokens=a.tokens, min_new_tokens=None,
                                input_ids=ids)
        out = {
            "arm": "djinn-public-path",
            "model": a.model, "revision": a.revision,
            "client": arm.client_info,
            "worker_observations": arm.worker_observations(),
            "prompt_ids": ids, "prompt_period": _period(ids),
            "generated_ids": gen.output_ids,
            "logits_last": fwd["logits_last"],
            "argmax_last": fwd["argmax_last"],
            "logits_shape": fwd.get("logits_shape"),
        }
        Path(a.out).write_text(json.dumps(out))
        print(f"  djinn generated {gen.output_ids}")
        for line in out["worker_observations"]:
            print(f"  worker*: {line}")
        return 0
    finally:
        arm.close()


# --------------------------------------------------------------------------
def compare(a) -> int:
    import math

    ref_a = json.loads(Path(a.ref_a).read_text())
    ref_b = json.loads(Path(a.ref_b).read_text())
    dj = json.loads(Path(a.djinn).read_text())

    for name, d in (("ref-a", ref_a), ("ref-b", ref_b), ("djinn", dj)):
        if d["prompt_ids"] != ref_a["prompt_ids"]:
            print(f"  ABORT: {name} ran different input ids")
            return 1
        if d["revision"] != ref_a["revision"]:
            print(f"  ABORT: {name} ran a different revision")
            return 1
    if ref_a["prompt_period"] == len(ref_a["prompt_ids"]):
        period_note = "non-periodic (period == length)"
    else:
        print(f"  ABORT: prompt is periodic (period {ref_a['prompt_period']})")
        return 1
    if ref_a["gpu_gib"] == ref_b["gpu_gib"]:
        print("  ABORT: the two reference runs used the same split, so their "
              "spread measures nothing")
        return 1

    la, lb, ld = ref_a["logits_last"], ref_b["logits_last"], dj["logits_last"]
    if not (len(la) == len(lb) == len(ld)):
        print(f"  ABORT: logit widths differ ({len(la)}, {len(lb)}, {len(ld)})")
        return 1

    ref_spread = max(abs(x - y) for x, y in zip(la, lb))
    dj_delta = max(abs(x - y) for x, y in zip(ld, la))

    # The tolerance is the reference-vs-reference spread, widened by a stated
    # factor for the fact that Djinn's placement differs more from ref-a than
    # ref-b does. The factor is declared here, not tuned to the outcome.
    MARGIN = 4.0
    tol = ref_spread * MARGIN
    # A zero spread does NOT mean "a very tight tolerance was established" -- it
    # means the method established none. Accelerate's offload moves each layer to
    # the GPU just-in-time to compute it, so changing where weights REST does not
    # change which kernels run, and both reference runs can agree bitwise. The
    # comparison then degenerates to exact equality. That is a stricter bar, not
    # a weaker one, but it must be reported as what it is: no numerical band was
    # measured, so nothing here licenses a non-zero tolerance later.
    degenerate = ref_spread == 0.0

    seq_match = dj["generated_ids"] == ref_a["generated_ids"]
    ref_seq_match = ref_b["generated_ids"] == ref_a["generated_ids"]
    argmax_match = dj["argmax_last"] == ref_a["argmax_last"]
    near_tie = ref_a["top2_gap"] <= tol

    print(f"  prompt              : {len(ref_a['prompt_ids'])} ids, {period_note}; "
          f"vocab {len(la)}")
    print(f"  reference spread    : {ref_spread:.6f}  (ref-a {ref_a['gpu_gib']}GiB "
          f"[{ref_a.get('params_on_gpu','?')}gpu/{ref_a.get('params_on_cpu','?')}cpu] vs "
          f"ref-b {ref_b['gpu_gib']}GiB "
          f"[{ref_b.get('params_on_gpu','?')}gpu/{ref_b.get('params_on_cpu','?')}cpu])")
    if degenerate:
        print(f"  tolerance           : NONE ESTABLISHED -- the two reference "
              f"splits agree bitwise, so this run measured no numerical noise "
              f"floor and the test below is EXACT EQUALITY")
    else:
        print(f"  tolerance           : {tol:.6f}  (= spread x {MARGIN:g}, declared in advance)")
    print(f"  djinn vs ref-a      : {dj_delta:.6f}  max abs logit delta")
    print(f"  reference seq match : {ref_seq_match}")
    print(f"  djinn seq match     : {seq_match}")
    print(f"  djinn argmax match  : {argmax_match}")
    print(f"  ref-a top2 gap      : {ref_a['top2_gap']:.6f}"
          + ("   NEAR-TIE: a sequence mismatch here is not evidence of a defect"
             if near_tie else ""))
    print(f"  ref-a ids           : {ref_a['generated_ids']}")
    print(f"  djinn ids           : {dj['generated_ids']}")

    if not ref_seq_match:
        print("\n  INCONCLUSIVE: the two reference runs disagree with each other, "
              "so the reference is not a stable oracle at this length")
        return 2
    logits_ok = dj_delta <= tol
    verdict = "PASS" if (seq_match and logits_ok) else "FAIL"
    if degenerate:
        basis = ("bitwise identical to the reference (no tolerance was "
                 "established; this is exact agreement)" if logits_ok
                 else "NOT bitwise identical, and no tolerance was established "
                      "to permit a difference")
    else:
        basis = ("within" if logits_ok else "OUTSIDE") + \
                " an independently established tolerance"
    print(f"\n  {verdict}: sequence {'matches' if seq_match else 'DIFFERS'}, "
          f"logits {basis}")
    return 0 if verdict == "PASS" else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--model", default="facebook/opt-30b")
        p.add_argument("--revision", default="ceea0a90ac0f6fae7c2c34bcb40477438c152546")
        p.add_argument("--tokens", type=int, default=8)
        p.add_argument("--prompt-tokens", type=int, default=48)
        p.add_argument("--out", required=True)

    r = sub.add_parser("reference"); common(r)
    r.add_argument("--gpu-gib", type=float, required=True)
    r.add_argument("--cpu-gib", type=float, default=100)
    r.set_defaults(fn=run_reference)

    d = sub.add_parser("djinn"); common(d)
    d.set_defaults(fn=run_djinn)

    c = sub.add_parser("compare")
    c.add_argument("--ref-a", required=True)
    c.add_argument("--ref-b", required=True)
    c.add_argument("--djinn", required=True)
    c.set_defaults(fn=compare)

    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
