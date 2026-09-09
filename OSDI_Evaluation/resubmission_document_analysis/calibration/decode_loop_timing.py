#!/usr/bin/env python3
"""CALIBRATION ONLY -- decode-loop timing diagnostic. Not a performance result.

Preserved because an earlier report quoted these numbers without shipping the
harness that produced them, which made them reported rather than verifiable.

Scope, stated so the numbers are not over-read. This times ONE decode loop on
ONE model under one condition. It does NOT measure registration, RPC, admission,
KV movement, session switching, response serialization, or useful service
throughput -- i.e. it says nothing about service efficiency. "Bare forward" is a
measured reference implementation on this machine, not a universal floor.

Arms:
  bare       plain model() calls with a cache -- reference implementation
  djinn      run_generation_loop, the production path
  hf         transformers .generate() with min_new_tokens pinned to match length
  sync_off/on  run_generation_loop with the per-token EOS branch off/on, using an
               EOS id the model never emits so both run the full length

    CUDA_VISIBLE_DEVICES=0 python decode_loop_timing.py --g 128 --reps 12
"""
from __future__ import annotations
import argparse, json, random, statistics, time
from pathlib import Path
import torch, logging
logging.disable(logging.INFO)
from transformers import AutoModelForCausalLM
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from djinn.server.hybrid_executor import run_generation_loop

MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
REV = "fe8a4ea1ffedaf415f4da2f062534de366a451e6"
NEVER_EMITTED = [31999]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g", type=int, default=128)
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        print("requires CUDA"); return 2

    m = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REV, torch_dtype=torch.float16,
        local_files_only=True).cuda().eval()
    ids = torch.tensor([[1, 15043, 3186, 29889, 1128, 526, 366]], device="cuda:0")
    G = a.g

    def timed(fn):
        torch.cuda.synchronize(); t = time.perf_counter()
        fn(); torch.cuda.synchronize()
        return (time.perf_counter() - t) * 1000

    def bare():
        with torch.no_grad():
            o = m(input_ids=ids, use_cache=True, return_dict=True)
            past, cur = o.past_key_values, o.logits[:, -1:, :].argmax(-1)
            for _ in range(G - 1):
                o = m(input_ids=cur, past_key_values=past, use_cache=True,
                      return_dict=True)
                past, cur = o.past_key_values, o.logits[:, -1:, :].argmax(-1)

    arms = {
        "bare": bare,
        "djinn": lambda: run_generation_loop(m, {"input_ids": ids},
                                             {"max_new_tokens": G}),
        "hf": lambda: m.generate(ids, max_new_tokens=G, min_new_tokens=G,
                                 do_sample=False, pad_token_id=2),
        "sync_off": lambda: run_generation_loop(
            m, {"input_ids": ids}, {"max_new_tokens": G, "stop_on_eos": False}),
        "sync_on": lambda: run_generation_loop(
            m, {"input_ids": ids}, {"max_new_tokens": G, "stop_on_eos": True,
                                    "eos_token_id": NEVER_EMITTED}),
    }
    for fn in arms.values():
        timed(fn); timed(fn)                       # warm

    # Interleaved and order-randomised: a sequential A-then-B schedule attributed
    # clock drift to the arm difference in an earlier version of this diagnostic.
    order = [k for k in arms for _ in range(a.reps)]
    random.seed(0); random.shuffle(order)
    samples = {k: [] for k in arms}
    for k in order:
        samples[k].append(timed(arms[k]))

    rows = {}
    for k, v in samples.items():
        rows[k] = {"n": len(v), "median_ms": statistics.median(v),
                   "mean_ms": statistics.mean(v), "sd_ms": statistics.pstdev(v),
                   "min_ms": min(v), "max_ms": max(v),
                   "ms_per_token": statistics.median(v) / G}
        print(f"  {k:9s} median {rows[k]['median_ms']:8.1f} ms  "
              f"{rows[k]['ms_per_token']:5.2f} ms/tok  sd {rows[k]['sd_ms']:5.1f}  "
              f"[{rows[k]['min_ms']:.0f}..{rows[k]['max_ms']:.0f}]")

    d = rows["sync_on"]["median_ms"] - rows["sync_off"]["median_ms"]
    pooled = (rows["sync_on"]["sd_ms"] + rows["sync_off"]["sd_ms"]) / 2
    print(f"\n  per-token EOS branch: {d:+.1f} ms median ({d/pooled:+.2f} pooled sd)")
    print("  No equivalence is claimed: overlapping distributions and a small "
          "standard-deviation ratio do not establish equality without a "
          "predeclared comparison and uncertainty bound. The honest statement is "
          "that no difference was DETECTED under these conditions.")
    if a.out:
        a.out.write_text(json.dumps(
            {"model": MODEL, "revision": REV, "G": G, "reps": a.reps,
             "device": torch.cuda.get_device_name(0),
             "torch": torch.__version__, "dtype": "float16",
             "scope": "single decode loop; NOT service throughput",
             "arms": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
