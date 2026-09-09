# Architecture review: is the current implementation optimal?

Date 2026-09-05. Source `c83f5c6`+. Read-through of the served execution path
plus targeted experiments. **Not** an authorized campaign; no claim changes.

## Summary

No. One decision — a custom memory manager outside CUDA stream semantics — forced
a process-wide lock that caps the concurrency the thesis needs. Four of the six
findings below were already recorded in the plan and are restated only for
completeness; two are new, and three concrete defects were found and fixed while
verifying the review's own claims.

## Already in the plan (restated, not new)

1. **The global GPU lock.** `gpu_serialization.py` serializes forward, evict and
   restore through one mutex. Its docstring is exemplary: it diagnoses a real
   race (device-side asserts at N>=8 on Llama-2-7B), proves it with
   `CUDA_LAUNCH_BLOCKING`, and chooses correctness. Plan §3.5 already calls this
   "a software correctness choice, not a hardware impossibility theorem", and
   §5.1 already models service demand additively *because* of it.

   **Corrected after review.** This review originally argued that the serialized
   model imposes a ~2x structural ceiling that dominates the generality tax.
   `(C+T)/max(C,T) <= 2` is an idealized *upper bound*, and reaching it needs
   enough independent work, usable overlap, memory for both working sets, and no
   offsetting interference. None of that is established, and the bound says
   nothing about what this application actually pays, whether removing the guard
   would recover it, or whether serialization dominates the measured abstraction
   cost. It is not a reason to set `tau_max` higher or to reorder the campaign.

   Root cause is not the lock but the allocator: VMU memory is not protected by
   `record_stream`, so stream ordering cannot be relied on. The fix is
   stream-aware VMU reclamation (per-stream free lists, deferral on events), not
   removing the guard.

2. **Co-tenancy is unreachable on the served path.** §8.2 already says the proxy
   "is not evidence that normal served forwards and restores execute
   concurrently." Worth stating more sharply: the +3.5-4.2% measured under
   controlled headroom describes a capability the served path does not have,
   because the lock forbids it.

3. **GQA erosion.** §5.2 already has the arithmetic and P3 already requires a
   GQA control. The density harness used MHA (32 KV heads); current models are
   GQA (typically 8), which is the 4x that §5.2 says removes the advantage.

4. **Concurrency deferral.** §9 defers unrestricted concurrency. That is
   *coherent* with §5.1's serial cost model, not in tension with it.

## New

5. **No quantization comparator anywhere.** Weight streaming is bandwidth-bound
   — the repo's own record says decode is unchanged within noise for the third
   time, and prefetch only changes *when* bytes move. At the PCIe ceiling the
   only lever is moving fewer bytes, and int4/int8 weights cut traffic 4x/2x,
   dominating every scheduling improvement in the repo combined. "Why not int4?"
   is the most likely single-question kill shot at review, and nothing in the
   plan answers it.

6. **Streamed models cannot be CUDA-graph captured.** Verified, not assumed:
   gpt2-xl through a 1.5 GB ring (3 slots, 132 streamed blocks) fails capture
   with `AcceleratorError: operation failed due to a previous error during
   capture`. An earlier run of this test appeared to succeed and was discarded as
   vacuous — that ring had zero slots, so nothing was streaming. This is a real
   limit on a system claiming framework-level transparency and belongs in §3.7's
   exclusions rather than being discovered by a user.

## Defects found while verifying the above, and fixed

Sweeping ring capacity — rather than testing the one value the capacity harness
uses — surfaced three:

- **Zero-slot registration reported success.** A ring too small for one slot
  still marked every block streamed, installed hooks and returned normally.
  Every prefetch then failed ("No streaming slots available ... This should not
  happen"), modules kept their resident tensors, and the forward produced
  bit-exact output. The server would report streaming and measure resident-speed
  decode. This is exactly what `attach_ring_streaming`'s docstring was written to
  prevent, reachable by another route. Now refused.
- **VMU tail reservations were not start-aligned.** An odd `size_bytes` — e.g.
  `int(0.3 * 1024**3) == 322122547` — produced an odd start, and the uint8->fp16
  view raised "storage_offset() must be divisible by 2". Whole/half-GB
  capacities are even, which is why it stayed latent.
- **Slot offsets were not aligned either.** `RING_ALIGNMENT` existed and was not
  applied on that path.

After the repairs, gpt2 streams correctly and bit-exactly at 0.2 GB (2 slots, 76
streamed) and 0.3 GB (3 slots, 31 streamed), both of which previously failed;
gpt2-xl at 1.5 GB is unchanged (3 slots, 132 streamed, determinism delta 0.0).
Covered by `tests/test_resubmission_ring_contract.py`, the S2 filename, all
guards mutation-checked.

## Engineering hygiene

**39 process-global singletons.** The session-arena leak fixed in `c83f5c6` was
a symptom: identity split across a per-instance dict and process-global VMU
state, with `self.vmu = vmu or self._try_get_vmu()` meaning "adopt whatever
global exists". No injection, no ownership.

The `SessionManager` half is now fixed: an `AUTO_VMU` sentinel separates
"attach whatever global exists" from "no VMU", and a VMU-less manager allocates
no arenas, so it cannot leak ids into global state at all. The three non-test
call sites were moved to `AUTO_VMU`, keeping their behaviour byte-identical.
That removes the specific hazard behind the ordering bug; it does not address
the other 38 singletons, and this class will keep recurring until ownership is
explicit more broadly.

**Restore's device-wide synchronize — fixed.** `kv_session_manager` held the
global lock across `torch.cuda.synchronize` rather than waiting on the restore
stream's event, so a restore absorbed unrelated in-flight work while every other
tenant waited. The event already existed; only a host-side handle was missing.
Measured with unrelated matmul work in flight: **3.5 ms against 80.2 ms**. On an
idle device the two are equivalent (3.02 vs 2.98 ms) — this removes a coupling,
it does not make copies faster, and the end-to-end restore rate is unchanged at
19.76 GiB/s. Covered by `tests/test_restore_waits_on_event_not_device.py`, both
halves mutation-checked.

## What is genuinely strong

FlexGen parity — within 4-8% on OPT-30B while general rather than OPT-only with
offline conversion, and ~3x over HF Accelerate — is the best asset here and is
underweighted relative to the density story. The fail-closed discipline through
the restore path is better than most research code.

## Where the arithmetic actually favours Djinn

Llama-3-8B (32 layers, 8 KV heads, 128 dim) at 32k context: 4 GiB of KV, ~200 ms
to restore at the measured 19.9 GiB/s, against ~5.2 s to recompute that prefill.

**This is restore-versus-recompute, which is not a Djinn-versus-incumbent
speedup.** A competent interruption-aware incumbent restores the same state and
gets the same benefit; InferCept exists precisely to do so. The ratio motivates a
workload *regime* -- long context, where private state is large enough that
recomputation is not the obvious alternative -- and nothing more. It is not a
headline, and it is not evidence for repointing C2. Corrected after review; the
earlier framing invited exactly that misreading.

## Ranked

1. **Measure first.** Queueing and service demand on the selected public path,
   under the approved workload. Stream-aware VMU reclamation is the largest
   *available* change, but "largest available" is not "highest priority": fund it
   only if that measurement shows a material, recoverable loss. Ranking
   architecture ahead of the application result is how this project has
   previously spent effort without producing one.
2. ~~Replace the device-wide sync in restore with an event wait~~ — **done**;
   see above. Note this does not touch item 1: the guard is still held for the
   duration of the copy, so restores and forwards remain mutually exclusive.
3. Decide the C2 route knowing (5) and the long-context arithmetic above.
4. ~~Add a quantization arm~~ — **superseded by the owner's G0 ruling**:
   quantization is assessed *separately*, as an application alternative where
   quality permits, and must not be mixed into the abstraction-overhead
   comparison, which would confound precision with abstraction cost.
5. ~~Make VMU ownership explicit; retire `vmu=None`-means-auto-detect~~ —
   **done for `SessionManager`**; the remaining 38 singletons are untouched.
