# Bounded ring-layout pilot — 2026-09-06

Status: completed. See `RING_LAYOUT_RESULTS_20260906.md`: 4.4–5.0% lower
client latency across reversed fresh-process pairs, 5.9% fewer copied bytes,
exact output qualification, and 136 focused tests passed / 2 gated skips.
This status was finalized after capture; each capture preserves its executed
version of the plan and source. Default layout remains unchanged.
Starting HEAD: 3d4e6b7fb740779758253cd46df1bd323e3ab11d, dirty worktree.
Owner request: trace code, implement an optimization, and test it. No commits or
cleanup. Existing runtime edits, untracked harnesses, and frozen evidence remain.

## Executing path and hypothesis

`ModelCacheV23` -> `attach_ring_streaming` -> VMU Text tail reservation ->
`WeightRingBuffer.register_model` -> block partition / resident packing / slots ->
`RingBufferHookManager` -> `WeightStreamer.prefetch_block` -> CUDA ready/done
events -> parameter views -> native model forward. The executor's existing
ring marker prevents wholesale parameter placement. The client is GPU-free.

The current allocator reserves three slots, each 1.1 times the largest block.
The streamer copies exactly the block payload. Larger staging buffers consume
space that could otherwise hold weights resident across forward passes.
Hypothesis: two slots with one-block lookahead, sized to aligned payload, reduce
recurring H2D bytes enough to improve latency without changing semantics.
Counter-hypothesis: lost overlap outweighs the saved bytes. Neither is assumed.

## Scope and safety

- Keep default three-slot/legacy policy. Add explicit constructor settings and
  `DJINN_RING_STREAMING_SLOTS` (1..3), `DJINN_RING_SLOT_SIZING` (legacy/exact).
- Count resident alignment and staging alignment before choosing residency.
- Retain block granularity, slot ordinal, event ordering, prefetch-depth cap,
  checkpoint, precision, VMU ownership, wire contract and session cleanup.
- No dynamic allocation policy, finer-grained bindings, concurrency, V4 port,
  quantization, application search, or baseline implementation changes.
- Tight capacities report requested and actual slot count; zero slots refuse.
- This does not qualify mixed-dtype block packing, multiple simultaneously
  registered oversubscribed models, training, or model-switch lifecycle.

## Checks and pilot

1. CPU registration, byte ledger, alignment, capacity, defaults, invalid settings.
2. Actual hooks/streamer against an independent resident model on CPU and CUDA,
   all six slot/sizing combinations, multiple inputs and pass boundaries.
3. Existing slot, overwrite, backing, resident-binding and public-ring tests.
4. GPU-free client -> actual worker, OPT-30B pinned revision from the saved
   independent Accelerate reference; 48 nonperiodic prompt tokens, 8 output
   tokens, fp16, batch one. Compare full last-position logits exactly with the
   saved reference and generated ids on every call. No widened tolerance.
5. Same requested ring budget (34 GiB, actual capacity recorded), same VMU
   ratios (.8/.15/.05), one cold call excluded, five warm calls per process.
   Initial arms: three/legacy and two/exact; repeat in reverse order if the
   initial experiment qualifies. This is a layout pilot, not a new FlexGen claim.
6. Worker-side diagnostic wrapper records per-generation CUDA forward spans,
   actual streamer byte-counter deltas, allocated/reserved device memory and
   layout ledger. Identical instrumentation in both arms; no per-token device
   synchronization. Separate client latency, generation span and prefill/decode.
7. Refuse a busy GPU or occupied ports. Only terminate subprocesses started by
   this harness. Capture source files (including dirty/untracked harnesses),
   invocation, environment, reference copies/hashes, logs and raw results in a
   fresh directory. Retain failures. Recheck source identity after execution.

## Acceptance and interpretation

Correctness, equal observed ring capacity and explicit actual byte counts are
mandatory. A faster sample is not acceptance of a new production default.
Report all warm observations, drift and fresh-process replication. If bytes
drop but latency does not, retain the result and stop this optimization branch.
If a repeatable benefit exists, keep it opt-in pending broader workload tests.
No claim of novel offloading, statistical significance from five calls, or
specialist parity follows from this pilot.

## First-run findings and bounded amendment

The first baseline's output oracle passed, but a separate FlexGen job began
during measurement. Its timing is contaminated; the complete capture is retained
with QUALIFICATION_CORRECTION.md. The harness now monitors GPU processes
throughout execution and rejects an overlapped replicate, not just a slow call.

The worker byte counter also exposed one extra layer copy per OPT-30B forward.
Source trace: OPT registers the final norm before its layers but executes it
after them. The block-index-decrease heuristic resets the pass there, and the
resident norm prefetches an already-executed layer. A CPU regression reproduces
two pass resets per actual forward after warmup, across all three slot counts.
Amendment: begin each pass at the actual model root forward hook and skip
already-executed blocks when selecting prefetch targets. Preserve done events.
This repair applies to BOTH layouts in subsequent comparisons, which therefore
isolate layout changes rather than combining them with the pass repair.
The worker must now observe exactly G times the streamed payload for G forwards.

The first two/exact candidate passed the standalone forward oracle but failed
generation. It changes which whole blocks fit: the output head streams while
the tied input embedding stays resident. Binding the head changes the shared
Parameter's `.data`; next-pass prefetch can overwrite that slot before the
resident embedding uses it. A reproducer with the same slot-reuse geometry
fails on CPU with all three slot counts after the first forward. The registry's
default `named_parameters()` traversal also hid same-Parameter aliases.
Amendment: retain aliases during registry traversal and cache zero-copy resident
rebinds only for names with a streamed alias. Restore these before the resident
module executes; do not copy or untie weights. Both subsequent arms use this
repair. Retain exact2_r1 as failed correctness evidence, not a timing result.

FlexGen accounting correction: the installed tensor-midpoint placement policy
for OPT-30B at 66/34 implies approximately 22.97 GiB CPU / 33.53 GiB GPU weight
storage, not a literal 34% byte split. This is source-derived, not a DMA counter.
