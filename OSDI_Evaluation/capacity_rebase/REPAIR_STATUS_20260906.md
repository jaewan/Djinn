# Capacity repair packet — status

Date 2026-09-06. No capacity reproduction has been run. This records what is
repaired and what still blocks a valid comparison.

## Item 1 — token accounting and length pinning: DONE

The root cause was the interface, not a formula: `run_inference(max_new_tokens)
-> float` **could not express** what happened, so `measure_decode` divided by
`config.generated_tokens` -- the request. Any arm that stopped early reported a
per-token latency it never achieved.

Replaced by `InferenceOutcome(elapsed_ms, tokens_generated, output_ids,
stop_reason)`. `measure_decode` and `measure_e2e` now divide by the **actual**
count, `min_new_tokens` is passed so arms can be forced to matched work, and a
legacy float-returning arm **raises** rather than being silently credited.
Mismatched lengths are warned about rather than averaged over.

`test_measurement_protocol.py`: 6 tests. Mutation-checked -- restoring the
requested-count denominator fails 1 test, crediting a legacy float fails 2.

Unconditional CUDA calls in the protocol were guarded so it is unit-testable on
CPU. A harness that can only be exercised on a GPU does not get exercised, which
is part of why this defect survived.

**Consequence for the historical record.** Every prior number from this harness
used a requested-count denominator. The OPT table in `RESULTS_SUMMARY.md` is
therefore not merely untested on this hardware -- its per-token figures were
computed the way this repair removes.

## Item 2 — arms

**HF arm: DONE.** Now returns actual counts and output ids. It carried a second,
silent instance of the same defect: `max_new_tokens=min(max_new_tokens, 50)`
capped generation at 50 while the denominator used the full request. The cap is
now an explicit `HARD_TOKEN_CAP`, logged when it binds.

**Djinn arm: REBUILT onto the public path.** `djinn_capacity.py` is preserved
unchanged as a frozen artifact -- its in-process `self.model.generate(...)` is
itself evidence about what the historical numbers measured. The new
`djinn_public_arm.py` runs:

    harness process        orchestrates; measures nothing itself
      |- worker subprocess  real DjinnServer, owns the GPU
      `- client subprocess  CUDA_VISIBLE_DEVICES='', real client, times the call

Generation is requested over the wire with the qualified contract
(`use_generate`, `generation_response`), so the reported count is what the worker
produced. The arm **refuses** a response with no generation contract rather than
assuming the requested count, and refuses a short generation against a pinned
minimum unless EOS was reached.

Verified on gpt2 through the repaired protocol:

| | |
|---|---|
| worker | NVIDIA A40, 44.19 GiB free at start |
| client | GPU-free, init success |
| cold call | 7,023 ms (registration + weight upload) |
| warm calls | 119.0 / 119.9 / 120.5 / 120.7 ms for 16 tokens |
| warm per token | **7.4-7.5 ms**, stable |
| protocol decode | 7.7 ms/token, generated 16, requested 16 |

Cold and warm differ by ~58x and are reported separately, per section 8.1.

## Item 3 -- OPT-30B on the public path: RAN

OPT-30B (55.80 GiB fp16) executed on a 44.45 GiB A40 through the real public
path with a GPU-free client. Not a performance result -- see the blockers below.

| | |
|---|---|
| client | GPU-free, peak RSS **0.55 GiB** (ghost); 29,955,358,720 params is a **config estimate**, not an inventory |
| identity | **NOT content-pinned in this run** -- see below |
| worker precision | not observed in this run -- see below |
| ring | 52 blocks: 13 resident (11.7 GB), **39 streamed (44.8 GB, 79.3%)**, backing=vmu_text_tail |
| cold call | 327,201 ms -- **dominated by first registration**, not a decode figure |
| worker-side execution | 20,652.7 ms (cold), 8 tokens |
| warm calls | 17,221.7 / 17,250.6 / 17,218.7 ms for 8 tokens |
| warm, per generated token | **2,152.3 - 2,156.3 ms**, spread 0.2% |

These are **completed-request latency divided by generated tokens**, not decode
latency. Every call opens a session, processes the 16-token prompt and then
generates, so the interval contains prefill as well as decode. Separating
registration removed one confounder; it did not isolate the decode loop, and
these figures must not be quoted as a per-token decode cost.

Cold and warm are reported separately, per section 8.1. The first wire call
carries registration -- reading 55.8 GiB, partitioning into blocks, copying the
resident part into the ring, installing hooks -- roughly 295 s of the 327 s.
Dividing the cold call by tokens would report one-time setup as a decode rate,
which is the defect item 1 removed; the arm now issues cold and warm calls
separately.

**Withdrawn.** An earlier draft derived an effective streaming bandwidth
(~20.8 GiB/s) by dividing a nominal streamed volume by a per-token interval, and
compared it to rates recorded elsewhere on this machine. That figure is withdrawn
from findings: the interval also contains prefill and control, the runs were
single-replicate and unmatched, and the comparison rates were obtained under
different conditions. No effective-bandwidth quantity is claimed here.

**Output.** Greedy decode on a fixed period-10 prompt cycle returned identical
ids on all four calls, and OPT-30B continues the cycle
(`6881, 11, 290, 2279, 464, 3280, 284, 1204`) where gpt2 drifts after four
tokens.

**Withdrawn:** an earlier draft claimed "mis-bound weights would not reproduce
the cycle." That does not follow. A repetitive continuation is an easy target
that several classes of weight defect can preserve -- a wrong-but-consistent
slot binding, a partially stale block, a duplicated layer. Determinism across
repetitions and plausible text are **smoke checks**, not a model-correctness
oracle. Blocker 2 is untouched by this run.

### Identity and precision were not established in this run

Two things this run did **not** pin, both since repaired in the harness; the
numbers above therefore stand as a smoke execution, not a content-pinned result,
and the run must be repeated before anything is compared against it.

**Revision.** The run was launched against commit `ceea0a90...`, and the client
log still recorded:

> Fingerprint for facebook/opt-30b uses an unresolved 'main' revision

`FingerprintPolicy._get_hf_revision` resolved identity by calling
`huggingface_hub.model_info(model_id)` -- which answers "what is main now?", not
"which commit produced these weights" -- and that call raises under
`HF_HUB_OFFLINE`, silently yielding `'main'`. Identity rested on architecture
plus parameter signature alone, so two checkpoints with identical shapes and
dtypes but different values would share a fingerprint. The resolver now prefers
the revision recorded on the loaded model (ghost metadata, then transformers'
`config._commit_hash`) and treats the network lookup as a fallback.
Test: `tests/test_fingerprint_revision_pinning.py`.

**Precision.** `effective_dtype` was read from the checkpoint config or from the
client's own request. Neither observes the worker's tensors. The field is now
named `declared_dtype`, and the worker separately reports its **observed**
parameter dtypes, devices and ring-allocation dtypes (`WORKER_DTYPE` in the
worker log).

**Session hygiene.** Each call opened a session and the arm never closed one:
four calls created four sessions and released two, so KV from earlier
repetitions stayed live across repetitions that were supposed to be independent.
The arm now closes each session **outside** the timed interval (verified: 3
created, 3 closed).

### Two mechanism defects had to be fixed for this to run at all

Both were in server code, not the harness, and both are covered by
mutation-checked regression tests.

**A. The executor defeated the streaming it had just installed.**
`HybridExecutor._ensure_model_on_gpu` moved every parameter to the device
regardless of ring streaming -- 56.5 GB onto a 44.45 GiB card, an immediate CUDA
OOM. The ring had installed correctly and logged itself active first, so the
failure looked like a capacity limit rather than a placement bug. Nothing on the
model recorded that streaming was attached; `attach_ring_streaming` now sets a
marker and the executor places buffers only, leaving parameters to the hooks.
Test: `tests/test_ring_streamed_model_not_moved_to_device.py`.

**B. Resident tensors were never bound to the ring.**
The block pre-hook skips resident blocks on the stated assumption that "all
params already point to ring buffer". Nothing established that:
`WeightRingBuffer.register_model` receives a *state_dict*, not modules, so it
copies resident weights INTO the ring and cannot repoint the model's parameters;
only the streamed path rebinds. Defect A masked this -- moving everything to the
device made resident weights work by accident. With A fixed, resident tensors
stayed on the host and the run died in the embedding lookup ("index is on
cuda:0, different from other tensors on cpu"). `install_hooks` now binds them
once, using `remove_duplicate=False` because OPT ties `lm_head.weight` to the
input embedding and the deduplicated view hides the second name.
Test: `tests/test_ring_resident_params_bound.py`.

**B-follow-up: the first fix for B was itself incomplete.** `install_hooks`
returns early when nothing streams, and that return sat *before* the bind, while
`attach_ring_streaming` marks the model either way. A model that fits entirely
in the ring therefore had its weights copied into GPU ring storage while its
parameters still pointed at host memory, and the executor skipped placement on
the strength of the marker -- the same device mismatch, now on the path that had
previously worked. Binding moved ahead of the early return; the all-resident
case is covered by a dedicated test, and the oracle for all of these is now
values and aliasing (mutate the ring, the parameter must see it) rather than a
count of bindings, which cannot tell a real rebind from a no-op and is
misleading for tied weights where two names address one Parameter.

**Scope of that conclusion, corrected.** An earlier draft said "the served
streaming path had not been executed end to end before". That is too broad:
models that FIT the device could execute perfectly well, because the blanket
move placed their weights and simply made the ring redundant. The defensible
statement is narrower:

> Earlier execution did not qualify this oversized served path. The executor
> could defeat streaming while still producing correct-looking output on models
> that fit, so neither defect had anything to surface it.

This remains consistent with the frozen `djinn_capacity.py` calling
`self.model.generate()` in process.

## Item 4 -- output-correctness oracle: BUILT AND VALIDATED AT SMALL SCALE

`output_oracle.py`. Reference is HuggingFace Accelerate with CPU offload -- an
independently implemented offloaded execution -- on the same pinned checkpoint
and precision, identical input ids, greedy policy, and a **non-periodic** prose
prompt (period 48 of 48 ids, asserted by the comparator). It compares generated
sequences AND last-position logits, because greedy argmax hides any disagreement
that does not cross a decision boundary.

**Validated on `facebook/opt-125m` @ `27dcfa74...`**, deliberately before
spending an OPT-30B pass. Two configurations were exercised, both forced through
the ring by configuration rather than by size:

| configuration | ring shape | result |
|---|---|---|
| all-resident (`GENIE_VMU_RING_THRESHOLD=0.001`) | 197 resident allocs, 0 streamed | **bitwise identical** to reference |
| fully streamed (`+ GENIE_VMU_RING_BUFFER_GB=0.1`) | 16/16 blocks streamed, 0 resident | **bitwise identical** to reference |

Both reference splits (4gpu/192cpu and 132gpu/64cpu) agree with each other and
with Djinn to the last bit, over 6197 distinct logit values.

The all-resident case is the one that matters most here: it is exactly the
regression described under B-follow-up, now exercised end to end on the device.

### The tolerance method did not produce a tolerance, and that is reported

The design was to derive a numerical floor from reference-vs-reference spread
under different offload splits, so that no threshold is ever taken from the
discrepancy it judges. **The measured spread was 0.000000.** Accelerate moves
each layer to the GPU just-in-time to compute it, so changing where weights
*rest* does not change which kernels run, and the two splits agree bitwise.

The comparator therefore reports `tolerance: NONE ESTABLISHED` and degenerates
to an exact-equality test. That is a stricter bar than a tolerance, not a weaker
one, and Djinn met it -- but nothing here licenses a non-zero tolerance later. If
OPT-30B fails bitwise, a tolerance must be established by a method that actually
varies the compute path, not by widening this one until the result passes.

The comparator has 9 tests proving it can fail: sequence mismatch, logit drift
beyond spread, mutually-disagreeing references (reported INCONCLUSIVE rather
than PASS), identical reference splits, periodic prompt, revision mismatch,
differing input ids, and the zero-spread case requiring exact equality.

**Not yet established.** This is a 125M-parameter validation of the oracle and
of the two ring paths. It says nothing about OPT-30B, where the streamed
fraction is 79% of a model that does not fit the device, and it is not a
performance statement.

### Two further defects found while validating

* **The ring capacity knob did nothing on the path that uses it.**
  `ring_buffer_capacity_gb` / `GENIE_VMU_RING_BUFFER_GB` is documented as the
  operator control and is honoured by `ResilientModelHandler`, but ModelCacheV23
  -- the primary registration path -- derived capacity from the Text budget and
  ignored it, so the ring window could not be set for an experiment. V23 now
  honours it, clamped to the Text budget as the handler does. Forcing a 0.1 GB
  ring is what made the streamed validation above possible at 125M scale.
* **The streaming-decision log misreported its own threshold**, printing
  `available_vram_gb * 0.8` while the decision used `GENIE_VMU_RING_THRESHOLD`.
  Under an override it read `(>18.3GB threshold)` for a 0.3 GB model. It now
  prints the fraction actually applied.
* **`worker_observations()` raced the observer's 2 s poll** and returned an
  empty list on short runs, silently dropping the only observation of the
  worker's real precision. It now waits for at least one line.

## Item 5 -- OPT-30B correctness: PASS, bitwise

The oracle was run against OPT-30B on the oversized served path. Result:

| | |
|---|---|
| prompt | 48 ids, non-periodic (period 48 = length, asserted) |
| reference A | Accelerate CPU-offload, 244 params gpu / 528 cpu |
| reference B | Accelerate CPU-offload, 116 params gpu / 656 cpu |
| Djinn | ring: 149 resident allocs, **624 streamed (79.3%)**, backing vmu_text_tail |
| precision | observed fp16 on every arm; ring allocations fp16 |
| revision | `ceea0a90...` on all three, resolved not assumed |
| reference spread | **0.000000** |
| Djinn vs reference | **0.000000** max abs logit delta |
| sequences | all three identical: `[21, 5, 144, 14883, 6, 19, 5, 1540]` |

**At the tested configuration, Djinn's output was bit-exact against an
independently implemented offloaded execution: OPT-30B fp16, 48-token
non-periodic prompt, 8 greedy tokens, default ring with 79.3% of allocations
streamed.** Exact agreement is established for that configuration and those
inputs; no general correctness property follows.

A prediction made before the run -- that bitwise agreement was unlikely at that
streamed fraction -- was wrong, in the favourable direction. It is recorded
because the reasoning behind it was that streaming would perturb accumulation
order; it does not, because the streamed weights are the same values placed in
the same layout and the kernels are unchanged.

As at 125M scale, the two reference splits also agree bitwise, so **no numerical
tolerance was established** and the test is exact equality. Nothing here licenses
a non-zero tolerance in future work.

**This closes blocker 2.** It is a correctness result only: it says nothing about
cost, and single-stream greedy decoding at batch 1 with an 8-token budget is not
a performance measurement.

## Item 6 -- FlexGen bring-up: VERIFIED on this machine

`flexgen` 0.1.8 (PyPI) installed with `--no-deps` alongside the existing torch
2.8.0 / transformers 4.44.2; nothing in the working environment changed and the
Djinn suites still pass. All FlexGen modules import and OPT configs resolve.

Weight conversion works offline from the existing HuggingFace cache
(`snapshot_download(..., allow_patterns="*.bin")` finds the 7 cached `.bin`
shards), which also pins FlexGen to the SAME checkpoint content as the other
arms rather than re-resolving `main`.

End-to-end GPU run on `facebook/opt-125m`, prompt 48 / gen 8 / batch 1:

    peak gpu mem 0.320 GB | prefill 0.013 s | decode 0.157 s | total 0.169 s

Two defects in the existing wrapper had to be fixed first:

* `flexgen_capacity.py` invoked `python -m flexllmgen.flex_opt`. The project was
  renamed -- the archived GitHub repo is FlexLLMGen, the PyPI release is
  `flexgen` -- so with the PyPI package installed the wrapper invoked a module
  that does not exist and the baseline could not run at all. It now detects
  which package is present and refuses explicitly if neither is.

**This unblocks blocker 1.** The comparison itself is not yet run.

## Item 7 -- FlexGen comparison: ALL RATIOS HELD, NOT REPORTABLE

FlexGen bring-up is verified (item 6). A comparison was attempted. **No
Djinn/FlexGen ratio is reported, and the earlier "1.94x" and "1.26x" figures are
withdrawn.**

Reasons, per arm:

* **FlexGen, `--percent 66 34 100 0 100 0`**: one run, no repetition, one policy.
  It peaked at 34.10 GB on a 44.45 GiB card, so a higher `w_gpu` may have been
  feasible and the policy may be under-configured. **Unmatched and
  insufficiently repeated.** A planned repetition/sweep was launched and stopped
  before producing results.
* **Djinn, default and 34 GiB ring**: three warm calls each, single replicate,
  no interleaved control, no process-ownership sampling during the runs.
  **Unmatched and insufficiently repeated.** These runs are NOT labelled
  contaminated: no timing or PID evidence establishes overlap for them, because
  no such monitoring was in place.
* One run **is** established as contaminated on its own evidence: the ring-layout
  pilot's `legacy3_r1`, whose ~1 Hz process-ownership sampling recorded a FlexGen
  launch by another session after preflight. That capture is excluded by its
  owner and retained.

Derived quantities are likewise withdrawn from findings: effective-bandwidth
figures (20.8 / 19.8 / 17.3 GiB/s), the fitted bandwidth-bound fraction, and any
implied fixed-cost asymptote. These divide a per-token interval containing
prefill and control by a nominal streamed volume, from unrepeated runs.

What remains reportable from this work is **not** a ratio:

* Djinn's default ring is `RING_SHARE_OF_TEXT` (0.75) of a Text budget that is
  half of safe VMU capacity -- about a third of a 44.45 GiB card. This is a
  configuration default. Raising the Text ratio and setting the ring explicitly
  is expressible only because of the V23 ring-capacity repair (item 4).

A prediction made before the matched-resource run (~1.06 s/token) was wrong;
measured ~1.395 s/token. The premise was wrong, not the arithmetic: a 33.16 GiB
ring yields a 29.4 GiB resident budget after a 3.8 GiB streaming-slot reserve,
and block granularity rounds residency to 28 of 52 blocks. **The usable resident
budget is not the ring size.** Recorded because the same error would recur when
sizing a ring from a target residency.

## Item 8 -- ring-layout optimization (other session): qualified pilot

Recorded from `RING_LAYOUT_RESULTS_20260906.md`; independently re-checked here.

Same A40, 33.16 GiB ring, fp16, GPU-free public client, 48-token prompt, 8
generated tokens. Two qualified replicate pairs, fresh worker per capture, five
warm measurements each, reverse-order pairing.

| layout | replicate 1 median request | replicate 2 |
|---|---|---|
| three slots, legacy sizing | 10.350 s | 10.339 s |
| two slots, exact sizing | 9.891 s | 9.820 s |

**Request-latency reduction 4.4-5.0% across the two qualified pairs, with 5.9%
fewer weight bytes transferred** (236795854848 -> 222828462080 bytes per
eight-token request). Arithmetic re-verified independently.

Replicate spread was 0.108% (legacy) and 0.718% (exact). That the effect exceeds
the observed spread is an observation about these four captures; **it is not a
statistical significance claim**, and no distributional test was performed.

All four qualified captures matched the independent reference exactly and
reported identical memory-peak sequences.

Two latent defects were found and repaired by that work:

* OPT's late-executing norm falsely triggered a pass reset and unnecessary
  copying.
* Streaming a tied output weight could corrupt the resident embedding's binding
  on the next forward. This is the case the resident bind in item 4 did **not**
  cover: that bind runs once at install and is sufficient only for fully
  resident tied weights.

The two-slot/exact policy remains opt-in; defaults are unchanged. No FlexGen
parity, novelty, capacity benefit, other-model/GPU, mixed-dtype, multi-model or
concurrency claim follows.

## Item 9 -- N-MEM: per-call memory growth diagnosed and repaired

### Cause

`HybridExecutor` created a fresh `torch.cuda.Stream()` for every request
(`hybrid_executor.py`, the `exec_stream` assignment). PyTorch's cuBLAS workspace
cache is keyed by `(handle, stream)` and is released only by
`clearCublasWorkspaces()`, so each request permanently retained one workspace.
On this build the default workspace config is `:4096:2:16:8`, i.e.

    4096 KiB * 2 + 16 KiB * 8 = 8,519,680 bytes

which is **exactly** the per-call growth in live allocated bytes recorded in
every qualified ring-layout capture, and explains why the growth was identical
across ring layouts: it never had anything to do with the ring.

### Repair

Reuse `self.stream_compute`, which is constructed once in `__init__` and was
already used by the phase-executor path. An explicit
`exec_stream.wait_stream(torch.cuda.current_stream())` was added at the same
site: inputs are staged H2D on the current stream outside the stream scope and
nothing ordered the two. Pageable source memory makes that copy effectively
synchronous, so the race is latent today and becomes live with pinned wire
buffers.

### Controlled A/B, identical configuration

`facebook/opt-125m` @ `27dcfa74...`, forced through the ring
(`GENIE_VMU_RING_THRESHOLD=0.001 GENIE_VMU_RING_BUFFER_GB=0.1`), 12 calls:

| | live `alloc` growth | as workspaces | `reserved` growth |
|---|---|---|---|
| control (fresh stream per call) | +110,755,840 | **13.00x** | +334 MiB |
| repaired (reused stream) | +17,039,360 | **2.00x** | +48 MiB |

The exact integer multiples identify the mechanism. The residual 2x is a
constant -- one workspace for the default stream and one for the compute stream
-- not a per-request term.

### The reserved-byte question

Reserved bytes, not live bytes, are what exhaust the device. Pre-repair captures
recorded `peak_reserved` rising 224,395,264 bytes (214 MiB) **per call**, ~26x
faster than live bytes. That growth had the **same** root cause: a permanent
8.5 MB block interleaved with per-call KV/activation churn forces caching-
allocator segment growth. The two effects were not independent.

Post-repair, `facebook/opt-30b` @ `ceea0a90...`, 33.16 GiB ring, 8 calls:

    alloc    delta  +17,039,360  (2.00x workspace, constant)
    reserved delta +199,229,440  (190 MiB) TOTAL, in 2 front-loaded steps
    distinct reserved values: 3 across 8 calls / 153 s

### Boundedness

The discriminating test: 39 warm calls on opt-125m, 113 samples over 30 s.

    reserved changed 2 times in 113 samples; steps 22.0 MiB, 26.0 MiB
    last change at sample 11 -> 27 s flat afterwards
    second half (57 samples): reserved +0 bytes, alloc +0 bytes

Growth is confined to warm-up and then stops. **Bounded, not a leak.**

### Limits of this result

* 39 calls over 30 s rules out a fast leak; it does not rule out a slow one over
  hours. This is not yet a sustained-service claim.
* The OPT-30B confirmation is 8 calls, not 40. The mechanism is identical across
  scales and the constant is exact, but a long-horizon OPT-30B run has not been
  done.
* No performance claim is made from these runs. Warm request latencies were
  recorded but there is no paired control, and this work changed a code path.

## Still blocking a reproduction

1. **FlexGen bring-up unverified** on this machine. It is the competent
   specialist; a naive resident baseline is not a substitute.
2. **No output-correctness check** on the executed streaming path. The interface
   now carries `output_ids`, so the plumbing exists; the oracle does not.
3. ~~**OPT-30B memory shape.**~~ **CLOSED.** The client now fingerprints
   through the ghost path (`djinn.init(intercept_huggingface=True)`), so it
   builds a metadata-only model and never materialises weights. Measured on
   OPT-30B: **client peak RSS 0.55 GiB** while declaring 29,955,358,720
   parameters (55.80 GiB fp16), against ~56 GB for the previous eager path. The
   ~112 GB two-copy shape is gone; only the worker holds weights.

   Two consequences are recorded rather than hidden:

   * Ghost interception **refuses** `torch_dtype`, because the client holds no
     weights and the worker chooses precision. The arm therefore reports an
     `effective_dtype` field per run instead of assuming the request was
     honoured. For OPT-30B the worker loads fp16 (checkpoint dtype is
     `torch.float16` and the server's causal-LM path pins `torch_dtype=float16`),
     which matches the precision the scope document requires.
   * In ghost mode the worker resolves weights from its own cache by
     (model_id, revision), so the **cold call does not include a weight upload
     over the wire** -- unlike the non-ghost gpt2 cold number (7,023 ms
     "registration + weight upload"). Cold figures from the two modes measure
     different work and must not be compared to each other.
4. Historical numbers are **A100-40GB**; this is an **A40**. Any result here is a
   new measurement on new hardware, not a comparison to the table.

No performance claim may be made until 1-2 are closed. Blocker 2 now has an
oracle, validated at 125M scale in both ring configurations; it is not closed
until it has been run against OPT-30B. Blocker 3 is closed and
blocker 4 (A40 vs the historical A100-40GB) is a permanent caveat: the run above
is a new measurement on new hardware, not a comparison to the historical table.
