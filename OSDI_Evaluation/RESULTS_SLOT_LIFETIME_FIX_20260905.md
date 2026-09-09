# Slot lifetime fixed: prefetch can now run ahead, correctly

> **CORRECTED — see `ERRATA_20260905.md` E5, E6.** "Bit-exact by
> construction" is **withdrawn**: slot uniqueness is one obligation among
> several, and a single-slot pool permitted a lookahead into the binding
> block's own slot. "Values above the cap are refused" was **false when
> written** (the code clamped). Both are repaired in code as of 2026-09-05.
> The supportable claim is bit-exact against a native CUDA reference in the
> tested three-slot, single-pass, gpt2-xl configuration. Original text preserved.


Date 2026-09-05.

## Root cause

`weight_streamer.py:203` assigned streaming slots as
`slot_id = block_idx % len(registration.streaming_slots)` — **raw block index**.

Streamed blocks are sparse in block-index space. Measured on gpt2-xl through a
1.5 GB ring (292 blocks, 132 streamed, 3 slots):

```
streamed block indices : 91, 93, 96, 97, 99, 102, 103, 105, 106, ...
block_idx % 3          :  1,  0,  0,  1,  0,   0,   1,   0,   1, ...
slot distribution      : {slot 0: 67, slot 1: 65, slot 2: 0}
```

Two defects in one line:

1. **Slot 2 was never used.** A third of streaming capacity was dead.
2. **Adjacent streamed blocks collided** — 99 and 102 both mapped to slot 0 —
   so prefetching ahead overwrote the block that was still binding.

That is why my earlier prefetch fix produced non-deterministic logits: it made
the pipeline actually run ahead, into a slot map that could not support it.

## Fix

`ModelRegistration.slot_for_block(block_idx, num_slots)` keys the slot on the
block's **position among streamed blocks**, not its raw index:

```
slot distribution      : {0: 44, 1: 44, 2: 44}
first 8 streamed ->      [0, 1, 2, 0, 1, 2, 0, 1]
```

Consecutive streamed blocks now always land on different slots. With that in
place the lookahead prefetch is safe and re-applied, capped at `num_slots - 1`
so the currently-binding block's slot can never be a prefetch target.
`DJINN_PREFETCH_LOOKAHEAD` can lower it for measurement; values above the cap
are refused rather than honoured.

## Verification

Determinism against a native CUDA reference (gpt2-xl, fixed input):

| build | run1 vs run2 | vs native |
|---|---|---|
| original (`+2` stride, 2816 fallbacks) | 0.000000 | 0.000000 |
| prefetch fix alone (no slot fix) | 0.283936 | 0.282471 |
| slot fix alone | 0.000000 | 0.000000 |
| **slot fix + prefetch lookahead** | **0.000000** | **0.000000** |

Capacity harness, 1.5 GB ring:

| build | fallbacks | decode |
|---|---|---|
| original | **2816** | 109.8 / 110.2 ms/token |
| **slot fix + prefetch** | **0** | **110.3 / 109.4 ms/token** |

## What it buys, honestly

**Correctness posture, not throughput.** Decode is unchanged within noise, for
the third time: at this oversubscription streaming is bandwidth-bound, so
prefetch only changes *when* a transfer is issued, not how much moves or how
fast the link is.

What does change:
- the ring uses all its slots instead of two thirds of them;
- output is bit-exact **by construction** (slots cannot collide) rather than by
  accident (prefetch almost never firing);
- 2,816 "This should not happen" log lines per run are gone, so the emergency
  synchronous path is once again an emergency path and a real future regression
  in prefetch would be visible;
- a larger slot pool can now actually be exploited, which the old mapping made
  pointless — the third slot was unreachable regardless of ring size.

## Gates

- `ring|stream|weight|ws1|cache_v23|model_cache|vmu|swap`: **103 passed**
- `asplos_m0_real_worker.py` end to end: exit 0, top-5 identical,
  `max_abs_err 0.057259` — unchanged all day
- full suite: 1844 passed / 26 failed vs 1846 / 24 baseline, with **no new
  failures outside** `test_tensor_process_vertical_slice.py`, the known
  order-dependent file whose failing set has shifted on every run today

## Method note

A two-line determinism check (same input twice, compare logits) caught a
correctness regression that 89 passing tests and a zero error count did not.
Any future change to prefetch or slot lifetime should be gated on it.
