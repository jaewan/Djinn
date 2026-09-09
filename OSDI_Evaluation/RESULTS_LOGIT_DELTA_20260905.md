# The logit delta was my bug. The prefetch "fix" is reverted.

Date 2026-09-05.

## What the delta turned out to be

Chasing the `max_abs_err 0.23145` I had waved off as "probably fp16
accumulation-order variation":

| test | result |
|---|---|
| native run1 vs run2 | **0.000000** |
| native vs a fresh reload (different allocation) | **0.000000** |
| streamed run1 vs run2 (with my prefetch fix) | **0.206299** |
| streamed vs native (with my prefetch fix) | 0.235596 |

The native model is bit-deterministic, including across a fresh allocation, so
the accumulation-order story was wrong. The streamed path was giving **different
answers to the same input on consecutive runs** — a stale-slot read, not noise.

## Root cause: my own change

| weight_hooks.py | run1 vs run2 | vs native |
|---|---|---|
| **original (2,816 fallback errors)** | **0.000000** | **0.000000** |
| with my prefetch fix (0 errors) | 0.283936 | 0.282471 |
| **reverted** | **0.000000** | **0.000000** |

The original code is **bit-exact**. My fix — prefetching the next *streamed*
block instead of the hardcoded `block_idx + 2` — made the pipeline run ahead far
enough to recycle a slot whose block was still needed, so a later block bound to
overwritten bytes. Three streaming slots cannot hold a lookahead that skips over
resident blocks.

**The stride bug was load-bearing.** Because `+2` almost always landed on a
resident block, the ring almost never prefetched; every streamed block was filled
by the synchronous emergency path immediately before use, and slots were never
recycled early. The 2,816 "This should not happen" errors were the mechanism
keeping the ring correct.

Reverted. Both good fixes from the same file are retained and re-verified:
`install_hooks` no-ops when there is nothing to stream (`blocks 0 ->
streaming_active False, hooks True`), and the never-functional
`_install_param_hooks` stays retired.

## Corrections to what I told you

1. "Prefetch is silently disabled; fixing it is free correctness." **Wrong** —
   fixing it breaks correctness. The async prefetch path has an unfixed
   write-after-read hazard on slot reuse that the broken stride was masking.
2. "The 0.23 delta is most likely fp16 GEMM accumulation order." **Wrong** — it
   was stale weights caused by that change.
3. Earlier still, "the capacity result is a floor, not a ceiling." Also wrong,
   and now doubly so: the synchronous fallback is not merely equal-cost, it is
   currently *required* for correct output.

## What this means for the capacity claim

It is unharmed and better supported than before. The FlexGen-matching numbers
were produced by the original code, which this run shows to be **bit-exact
against a native CUDA reference on gpt2-xl** — the first time streamed-weight
correctness has actually been measured. The earlier ring correctness oracle
(`a40_job6_ring_path_audit_gpt2xl`) reported `max_abs_logit_err: 0.0` but also
`binding_complete: false` with 0 parameters bound, so it validated a resident
model, not a streaming one.

## The real open bug

Asynchronous prefetch cannot currently run ahead without violating slot safety.
`begin_pass` documents the hazard and `prefetch_block` has a WAR guard, but the
guard is evidently insufficient once prefetch actually runs. Any future attempt
to make streaming asynchronous must fix slot lifetime first, and must be gated on
a determinism check like the one above — `run1 vs run2` on a fixed input is cheap
and would have caught this immediately.

## Gates after revert

`ring|stream|weight|ws1|cache_v23|model_cache`: **89 passed**. Streamed output
bit-exact vs native. Fits-in-ring path clean.
