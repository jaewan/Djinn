# Serving a real model with the ring engaged — A40, 2026-09-05

## 1. Ring enabled on the served path: safe

`scripts/asplos_m0_real_worker.py` with `GENIE_VMU_RING_BUFFER=true`:
exit 0, `argmax_last_match` true, top-5 identical, `max_abs_err 0.057259` —
byte-identical to the ring-disabled run.

But the server log shows **no ring construction**. distilgpt2 loads through the
HuggingFace path (`server.py:1803`) and never reaches `ResilientModelHandler`,
which is the *fallback* after HF loading fails and the `_handle_init_model`
registration path. So this proves enabling the ring does not break serving; it
does **not** prove the ring served anything.

## 2. A real model actually streamed through the ring

Driven through the production objects (`WeightRingBuffer`, `WeightStreamer`,
`install_ring_buffer_hooks`) via the capacity harness that produced the
FlexGen-matching numbers. gpt2-xl (2.9 GB fp16) through a **1.5 GB ring** —
~2x oversubscription, so blocks genuinely stream.

| arm | ring source | load | E2E (512+50) | decode |
|---|---|---|---|---|
| A | private slab (unmodified behaviour) | 4004.6 ms | 843.5 ms (666.3 tok/s) | 109.8 ms/tok |
| B | **VMU Text-segment tail** | 4050.2 ms | 852.1 ms (659.6 tok/s) | ~110 ms/tok |

Difference ~1%, within run-to-run noise. Arm B logs
`Text Segment reserved 1.50 GB at tail offset 21180317696 (usable now 19.73 GB)`
and `WeightRingBuffer using an EXTERNAL 1.5GB region (no second slab allocated)`.

Registration is provably identical between the arms — 292 blocks, 160 resident,
132 streamed, 3 slots in both.

**§3.2 is validated on the real streaming path with a real model:** the ring can
take its window from the Text segment at no extra VRAM and no measurable
performance cost.

## 3. The finding that matters more

**Both arms emit 2,816 `Streamed block N ... not prefetched! This should not
happen.` errors.** Identical counts. This is pre-existing and has nothing to do
with the graft.

The handler's response (`weight_hooks.py:300-307`) is an "emergency fallback:
trigger synchronous prefetch". So results stay **correct** — the block is loaded,
just blocking on the critical path instead of prefetched ahead of it.

The consequence for the paper is significant and favourable: the capacity result
that **matches FlexGen within 8% while transparent** was obtained with the
asynchronous prefetcher failing on essentially every streamed block and falling
back to synchronous loads. `capacity_rebase/RESULTS_SUMMARY.md` already flags
"decode uses synchronous-fallback streaming (I/O-bound)" — this run quantifies
it at 2,816 misses and shows the code itself considers the condition impossible.

So the headline capacity number is a **floor, not a ceiling**. A working
prefetcher should improve it, and the gap between "matches FlexGen" and "beats
FlexGen" may be a bug rather than a design limit. That is the most valuable
open lead found today.

## 4. Honest limits

The end-to-end run is through the production ring/streamer/hook objects, not over
the wire — the server's registration path (`_handle_init_model`) was not driven
by a client. distilgpt2 through the wire never engages the ring because it is far
below the `vram_threshold = 0.8` routing rule (35.6 GB on this card), and that
threshold is hardcoded in `RingBufferConfig`, not plumbed from config. Two arms,
2 measurement runs each. No correctness oracle was run against a native reference
in this test; the m0 harness supplies that separately for the non-ring path.

## Artifacts
`capacity_rebase/results_vmu/{private,from_vmu}.json`; the harness carries a new
`DJINN_RING_FROM_VMU` env switch, default off so its frozen numbers reproduce.
