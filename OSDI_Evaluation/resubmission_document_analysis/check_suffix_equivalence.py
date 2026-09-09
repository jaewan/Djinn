#!/usr/bin/env python3
"""Diagnostics for the suffix-with-cache continuation path. CPU only.

Four different things are checked and are NOT interchangeable:

  A. fixed-transcript segmented forward -- split a known token sequence and
     compare against one uninterrupted forward;
  B. actual generated continuation -- generate, then continue using the
     production pending-suffix contract, compared against uninterrupted
     generation. This is what the workflow performs; A cannot reach it, because
     A never has a token that was sampled but not yet attended over;
  C. cache-length accounting -- exact, asserted;
  D. token agreement -- exact, asserted.

**No numerical acceptance verdict is produced.** No approved tolerance exists
for this project, and deriving one from the observed discrepancy would fit the
bound to the result. Deltas are diagnostics; exit status comes from C and D.

Corrections, 2026-09-06, after review:
  * An earlier revision claimed "at float64 the delta is exactly 0.0, which a
    logic error could not produce". `LlamaForCausalLM.forward` contains
    `logits = logits.float()`, so returned logits are float32 whatever the
    parameter dtype: that comparison was float64-COMPUTED, float32-REPORTED,
    and is not an exact float64 proof. Higher precision is not a universal
    logic-error discriminator in any case.
  * The split-point sweep was described as showing that a position bug would
    grow. Every split uses the same cache mechanism, so a systematic error would
    appear at all cuts. Flatness is weak evidence, not exclusion.

    CUDA_VISIBLE_DEVICES='' python check_suffix_equivalence.py
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch                                                   # noqa: E402
from transformers import AutoModelForCausalLM                  # noqa: E402

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")))
from djinn.server.hybrid_executor import run_generation_loop   # noqa: E402

DEFAULT_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DEFAULT_REV = "fe8a4ea1ffedaf415f4da2f062534de366a451e6"

failures: list = []


def exact(name, got, want, extra=""):
    ok = got == want
    if not ok:
        failures.append(name)
    shown = f"{got} vs {want}" if not isinstance(got, list) else "sequences differ"
    print(f"  {'PASS' if ok else 'FAIL'}  {name:50s} {shown if not ok else 'ok'} {extra}")


def diag(name, a, b):
    d = (a - b).abs().max().item()
    same = torch.equal(a.argmax(-1), b.argmax(-1))
    if not same:
        failures.append(name + " (token disagreement)")
    print(f"  tok={'same  ' if same else 'DIFFER'} {name:44s} max|delta|={d:.3e}")


def fwd(model, ids, past=None):
    with torch.no_grad():
        return model(input_ids=ids, past_key_values=past, use_cache=True,
                     return_dict=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REV)
    a = ap.parse_args()
    if torch.cuda.is_available():
        print("refusing: run with CUDA_VISIBLE_DEVICES=''", file=sys.stderr)
        return 2

    model = AutoModelForCausalLM.from_pretrained(
        a.model, revision=a.revision, torch_dtype=torch.float32,
        local_files_only=True).eval()
    cfg = model.config
    prompt = torch.tensor([[1, 15043, 3186, 29889, 1128, 526, 366]])
    probe = fwd(model, prompt)

    print(f"model        {a.model} @ {a.revision[:12]}  (MECHANICS fixture, not the "
          "application checkpoint)")
    print(f"config       layers={cfg.num_hidden_layers} q={cfg.num_attention_heads} "
          f"kv={cfg.num_key_value_heads} ctx={cfg.max_position_embeddings}")
    print(f"precision    param={next(model.parameters()).dtype}  "
          f"returned_logits={probe.logits.dtype}  "
          f"attn_impl={getattr(cfg, '_attn_implementation', 'unspecified')}")
    print(f"cache form   {type(probe.past_key_values).__name__}\n")

    print("A. fixed-transcript segmented forward (diagnostics, no verdict):")
    tail = torch.tensor([[29901, 306, 626, 1781, 29889, 1128, 1048, 366]])
    full = torch.cat([prompt, tail], dim=1)
    ref = fwd(model, full).logits
    s1 = fwd(model, prompt)
    diag("two segments (server call shape)",
         fwd(model, tail, s1.past_key_values).logits, ref[:, prompt.shape[1]:])
    for cut in (4, 8, 12):
        c1 = fwd(model, full[:, :cut])
        diag(f"split at {cut}", fwd(model, full[:, cut:], c1.past_key_values).logits,
             ref[:, cut:])
    print("   Same cache mechanism at every split: agreement does not exclude a "
          "systematic position error.\n")

    print("B. generated continuation vs an INDEPENDENT native reference:")
    G, EXTRA = 4, 3

    def native_greedy(ids, n):
        """Greedy decode using plain model() calls only.

        Deliberately does NOT use run_generation_loop: if both arms went through
        the same helper, a shared decoder defect would cancel and the comparison
        would show agreement while both were wrong. This is a separate
        implementation of the same intent.
        """
        cur, produced = ids, []
        for _ in range(n):
            with torch.no_grad():
                o = model(input_ids=cur, use_cache=False, return_dict=True)
            nxt = int(o.logits[0, -1].argmax())
            produced.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]])], dim=1)
        return produced

    ref_ids = native_greedy(prompt, G + EXTRA)
    uninterrupted = run_generation_loop(
        model, {"input_ids": prompt}, {"max_new_tokens": G + EXTRA})
    exact("djinn decode == independent native greedy",
          uninterrupted["generated_ids"].reshape(-1).tolist(), ref_ids)
    first = run_generation_loop(model, {"input_ids": prompt}, {"max_new_tokens": G})
    kv_len = first["past_key_values"][0][0].shape[-2]

    exact("cached tokens reported == returned KV",
          first["cached_generated_tokens"], kv_len - prompt.shape[1])
    exact("returned KV covers prompt + G-1", kv_len, prompt.shape[1] + G - 1,
          "(last sampled token is pending)")

    resumed = run_generation_loop(
        model, {"input_ids": first["pending_suffix"],
                "past_key_values": first["past_key_values"]},
        {"max_new_tokens": EXTRA})
    stitched = (first["generated_ids"].reshape(-1).tolist()
                + resumed["generated_ids"].reshape(-1).tolist())
    exact("stitched == independent native reference", stitched, ref_ids)

    # --- the case the workflow actually performs: real tool tokens inserted --
    # A generates, is interrupted, and resumes with pending_suffix + TOOL tokens.
    # Neither the fixed-transcript check nor the plain continuation covers this.
    TOOL = [13, 4103, 6194, 29901, 402, 29984, 29909]      # arbitrary real ids
    first2 = run_generation_loop(model, {"input_ids": prompt},
                                 {"max_new_tokens": G})
    suffix = torch.cat([first2["pending_suffix"],
                        torch.tensor([TOOL])], dim=1)
    after_tool = run_generation_loop(
        model, {"input_ids": suffix,
                "past_key_values": first2["past_key_values"]},
        {"max_new_tokens": EXTRA})
    # Independent reference over the SAME intended transcript ids.
    intended = torch.cat(
        [prompt, torch.tensor([first2["generated_ids"].reshape(-1).tolist()]),
         torch.tensor([TOOL])], dim=1)
    exact("tool-result continuation == native over the same transcript",
          after_tool["generated_ids"].reshape(-1).tolist(),
          native_greedy(intended, EXTRA))

    dropped = run_generation_loop(
        model, {"input_ids": torch.tensor([[29889]]),
                "past_key_values": first["past_key_values"]},
        {"max_new_tokens": EXTRA})
    exact("negative control: DROPPED pending token diverges",
          dropped["generated_ids"].reshape(-1).tolist() != ref_ids[G:], True)

    dup = run_generation_loop(
        model, {"input_ids": first["generated_ids"],
                "past_key_values": first["past_key_values"]},
        {"max_new_tokens": EXTRA})
    exact("negative control: DUPLICATED tokens diverge",
          dup["generated_ids"].reshape(-1).tolist() != ref_ids[G:], True)

    print("\nWhat this does and does not establish:")
    print("  * Token agreement and cache accounting are exact, asserted checks.")
    print("  * Logit deltas are diagnostics only. Returned logits are float32 "
          "whatever the parameter dtype, so no float64 claim is made and no")
    print("    tolerance is fitted to the observed discrepancy.")
    print("  * One GQA model, CPU, greedy. Says nothing about the server, "
          "parking, admission, the GPU, or answer quality.")
    if failures:
        print(f"\nFAILED: {failures}")
        return 1
    print("\nAll exact checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
