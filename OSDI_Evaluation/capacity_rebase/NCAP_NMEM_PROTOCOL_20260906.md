# N-CAP / N-MEM protocol — PROPOSED, NOT APPROVED, NOT RUN

Predeclared before any execution. Nothing here has been run. No optimization
work resumes until this scope is approved.

Two separate questions, deliberately not merged:

* **N-CAP** — at matched whole-process resources, what is Djinn's oversized
  request latency relative to a competent offload specialist, on identical
  inputs, with output equality verified per capture?
* **N-MEM** — why does peak allocated memory grow by a fixed 8,519,680 bytes
  per warm call, and is the growth bounded?

## Preconditions (all must hold before any capture)

1. Commit handoff approved and landed; `git status` clean or its dirty set
   captured and hashed. A run is identified by the source capture, not by HEAD.
2. Exclusive machine. No other session holds the GPU. Verified by process
   ownership sampling, not by preflight alone.
3. Suite attribution for the one dirty-only failure either resolved or
   explicitly accepted as unresolved in the record.

## Shared controls (both experiments)

**Identical inputs.** One frozen prompt file of pinned token ids, non-periodic
(period == length, asserted at load), 48 tokens; 8 generated tokens; greedy,
`do_sample=False`, `min_new_tokens == max_new_tokens` so every arm does equal
work. The same integer ids are fed to every arm. FlexGen's synthetic prompt
generator is NOT acceptable: it fabricates ids, so arms would differ in content
even at equal shape. If FlexGen cannot accept supplied ids, that is recorded as
a limitation and its outputs are excluded from the oracle, not silently
compared.

**Verified checkpoint conversion.** `facebook/opt-30b` @
`ceea0a90ac0f6fae7c2c34bcb40477438c152546`, fp16. FlexGen's `.npy` conversion is
verified against the source `.bin` shards by content, not by provenance
narrative: sample >= 8 tensors spanning early/middle/late layers plus the tied
embedding, and assert exact equality against the HF checkpoint. `snapshot_download`
is called without a revision, so cache-resolution is recorded and the resolved
commit asserted equal to the pin. Unverified conversion invalidates the run.

**Output oracle, per capture.** Every capture emits generated ids and
last-position logits and is compared to the Accelerate CPU-offload reference at
the same pin and precision. A capture failing the oracle is retained as evidence
and excluded from timing. Reference-vs-reference spread is measured each session;
if it is 0.000000 the comparison is exact equality and is reported as "no
tolerance established", never as "within tolerance".

**Whole-process resource accounting.** Per capture, for every process in the
arm: peak and time-series device memory (>= 1 Hz), peak host RSS, page-cache
state before/after, bytes read from disk, and PCIe/host-to-device bytes where
obtainable. Djinn's worker and client are accounted TOGETHER; FlexGen's single
process is accounted whole. Reporting device memory alone would credit an arm
that pushed cost to host RAM or disk.

**Matched resources, stated as a budget not a layout.** Each arm receives the
same device and host budget and chooses its own placement. Djinn's ring size and
FlexGen's `--percent` are each that arm's internal decision. A separate
matched-layout control may be run to explain overhead; it is not the headline.

**Repetitions and ordering.** >= 3 replicate pairs, fresh worker per capture,
>= 5 warm calls per capture, median within capture. Arms alternate in
reverse-order pairs (A,B / B,A) to absorb drift. Cold and warm reported
separately; the registration-bearing call is never pooled with warm calls.

**Invalidation rules, predeclared.** A capture is void if: any unexpected PID
holds the GPU during it; a monitoring sample is missing; the source capture
drifts; a close call fails; the oracle fails; or actual and requested token
counts disagree. "Contaminated" is used only where that capture's own PID or
timing evidence establishes overlap; otherwise "unmatched" or "insufficiently
repeated".

## N-CAP specifics

FlexGen receives a bounded policy sweep, not one hand-picked point: >= 3
`--percent` settings spanning its feasible `w_gpu` range on this card, and its
best result is the comparator. A baseline that was never given its best
configuration is a strawman.

Recorded per arm: peak device memory actually used, weight bytes actually
transferred (counter, not inferred from percentages), prefill and decode
separated where the arm exposes them.

**Known asymmetry, stated in advance.** Djinn's generation contract rejects
batch > 1. FlexGen is throughput-oriented and designed for large-batch offload.
This protocol therefore measures single-request latency only and CANNOT settle
competitiveness in FlexGen's target regime. Any throughput claim requires
batch > 1 support first; that is a prerequisite, not a caveat.

## N-MEM specifics

Observation to explain: peak allocated bytes rise by exactly 8,519,680 bytes per
warm call, identically across layouts (ring-layout pilot). Identical growth
across configurations suggests a per-call allocation that is retained rather than
a layout artifact.

Diagnosis, cheapest first, stopping at the first that explains it:

1. Is it bounded or unbounded? Run >= 50 warm calls on a small forced-ring model
   (opt-125m) and plot peak vs call index. Linear and unbounded is a leak;
   plateauing is caching. This alone decides severity and costs minutes, not an
   OPT-30B campaign.
2. Attribute the allocation: `torch.cuda.memory_snapshot()` before/after a warm
   call, diffed by allocation site.
3. Test session teardown: the arm now closes sessions per call. Compare growth
   with close enabled vs disabled to test whether teardown actually releases.
4. Test ring/slot reuse: whether streaming slots or KV arenas are reallocated
   rather than reused per pass.

Predeclared outcome rule: if growth is bounded and plateaus, record it as a
caching characteristic with the plateau value and stop. If unbounded, it is a
correctness/stability defect that blocks long-running claims and takes priority
over any capacity measurement.

## Deliverables

One record per experiment with: predeclared scope, environment, source capture
and hashes, full commands and exit codes, per-capture raw calls and counters,
oracle results, invalidated captures retained with reasons, and a findings
section whose claims are bounded to the tested configuration.

## Explicitly out of scope

Other models or GPUs; mixed-dtype streamed packing; multi-model oversubscribed
residency; concurrency; any novelty claim; any statement that streamed execution
approaches resident execution.
