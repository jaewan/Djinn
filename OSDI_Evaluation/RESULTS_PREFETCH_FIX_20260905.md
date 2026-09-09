# The ring prefetch bug: found, fixed, and it buys no throughput

Date 2026-09-05. A40, `.venv-a40-py311`. gpt2-xl (2.9 GB fp16) through a 1.5 GB
ring (~2x oversubscription, 292 blocks / 160 resident / 132 streamed / 3 slots).

## The bug

`_create_block_pre_hook` has two prefetch paths:

- **resident block** -> scans forward for the *next streamed block* and queues it.
  Correct.
- **streamed block** -> queued `block_idx + 2`, and only if that block was itself
  streamed.

Streamed blocks are not spaced two apart in general. On GPT-2 they are **three**
apart (`attn.c_proj`, `mlp.c_proj` per layer) — the observed misses were at
blocks 97, 103, 106, 109, 112, 115, 118, 121, 124, 127: stride 3. So `+2` landed
on a resident block, nothing was queued, and the pipeline died after the first
streamed block. Every later streamed block then took the
`"not prefetched! This should not happen"` path and its **emergency synchronous
prefetch** — a blocking load on the critical path.

**2,816 times in a single gpt2-xl run.** The behaviour is layout-dependent: on a
model whose streamed blocks happen to be 2 apart, the old code worked.

## The fix

Mirror what the resident branch already does: scan forward for the next
*streamed* block(s) rather than assuming a stride. Depth is tunable via
`DJINN_PREFETCH_LOOKAHEAD`.

## Result: correctness yes, throughput no

| config | misses | decode ms/token |
|---|---|---|
| original (broken) | **2816** | 109.8 / 110.2 |
| fixed, lookahead 1 | **0** | 109.1 / 110.2 |
| fixed, lookahead 2 | **0** | 112.5 / 113.1 |

**Fixing the bug does not make it faster.** At depth 1 it is a wash; at depth 2 it
is ~3% *slower*, because queueing two blocks against three slots makes the third
contend with the one still binding. The default is therefore **1** — the measured
value, not the slot arithmetic (`slots-1`) I first wrote.

### Correcting my own claim

Last session I argued the capacity result was "a floor, not a ceiling" — that the
FlexGen-matching number was obtained with the prefetcher broken, so fixing it
should unlock headroom. **That is not supported.** The emergency fallback was
doing the same transfer at nearly the same moment; decode at this oversubscription
is I/O-bound, exactly as `capacity_rebase/RESULTS_SUMMARY.md` already flagged
("decode uses synchronous-fallback streaming (I/O-bound)"). Prefetching one block
ahead does not overlap work that was never overlappable here.

The FlexGen-matching capacity result stands as measured. It was not
under-reported.

## Why keep the fix

- 2,816 log lines the code itself calls impossible, gone.
- The prefetch path now does what its docstring says and is layout-independent
  rather than accidentally correct for stride-2 models.
- The synchronous fallback returns to being an emergency path instead of the
  normal one, so a future real regression in prefetch will be visible.

## Gates

`ring or stream or weight or ws1` selection: **89 passed**. Full suite running;
baseline 1846/24 with known order-dependent flakiness confined to
`test_tensor_process_vertical_slice.py`.

## Limits

One model, one ring size, one slot count (3), 2 runs per config. Depth >1 may pay
with a larger slot pool — untested. No claim is made that prefetch is optimal now,
only that it is no longer silently disabled.
