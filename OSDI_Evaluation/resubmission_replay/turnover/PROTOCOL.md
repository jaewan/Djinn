# R9-AA: bounded original-axis model-turnover qualification

This is one diagnostic acquisition, not the 200-request OSDI switching campaign,
not a comparison, and not a claim about physically oversubscribing the A40.
The submitted experiment is `OSDI_Paper/Texts/Sec6_Evaluation.tex`, subsection
“Multi-Model Switching”. Its first local readiness prerequisite is safe reuse of
one worker and one constrained ring across A → B → A.

## Frozen scope

- Cached `gpt2` at `607a30d783dfa663caf39e06633721c8d4cfcd7e` and
  `distilgpt2` at `2290a62682d06624634c1f46a6ad5be0f47f38aa`.
- FP16, eager attention, evaluation mode, batch one, an explicit common token
  vector, no decoding or retokenization. The output is the full logit tensor.
- Both individual state dictionaries must fit a 0.32 GiB ring; their combined
  aligned registration footprints must not fit. This is a **controlled ring
  budget**, not physical device oversubscription. Worker observation, rather
  than config arithmetic alone, establishes those conditions.
- Explicit quiescent retirement/reactivation, not an invented cache policy.
  One same-process worker; GPU-free ghost client over the normal public wire.
  A is loaded from the checkpoint once and reactivated from retained host
  weights. A diagnostic observer retains old Python module references so that
  stale ring aliases cannot disappear merely through garbage collection.
- One normal acquisition. No statistical speedup/equivalence claim, no SLO,
  no quality claim, no capacity headline, and no automatic 80-agent claim.

## Acquisition and independent observations

1. An ordinary Hugging Face process independently loads each pinned model and
   records two deterministic full forwards. Native A and B must differ: an
   output-insensitive fixture cannot qualify model selection.
2. Publicly register A, execute A, and close the ordinary execution session.
3. Capture one real continuation checkpoint with A. Retirement over the public
   wire must refuse while it exists, without changing registrations, parameter
   binding pointers, or executing a forward. Close that session.
4. Publicly retire A. Observe no active registration/cache entry; retained
   model parameters must be CPU-bound and not alias the ring. Record actual
   parameter geometry, not just a retirement receipt.
5. Execute using the stale A registration over the public wire. It must refuse
   without another model forward. A successful stale request is a hard failure.
6. Publicly register and execute B, close it, and retire it.
7. Publicly reactivate A from its retained module, execute A again, close and
   retire it. Both A results and B must match independent native full logits.

The observer records every CPU→ring `Tensor.copy_`, including registration and
reactivation, and ring→CPU `Tensor.copy_` / `Tensor.to` during retirement. The
reducer requires nonzero retirement/reactivation movement and actual ring
binding/detachment. These are host-side copy-operation observations, not a
hardware DMA profiler. Receipt counters remain separately labeled producer
accounting. Registration/switch intervals and execution request intervals are
recorded separately. Instrumentation and retained observer references make all
timings diagnostic; they are not campaign latency estimates.

The public control is the existing REGISTER_MODEL envelope with
`model_cache_action: "retire" | "reactivate"`, `fingerprint`, and the explicit
`DJINN_ENABLE_RING_TURNOVER=1` worker opt-in. The raw transport is used so an
unrelated model-registration allowlist cannot discard the lifecycle request.
The observer's stats command performs no execution and no lifecycle mutation.
Its separate terminal stop command initiates worker shutdown after acquisition.

## Evidence and stopping rules

Fresh output directories only; preserve complete logs, full decoded responses,
full CPU logit tensors, worker observations, protocol/checkpoint identities,
actual dirty/untracked source copies, source manifest, and final complete-file
manifest. Reuse the existing continuation evidence and exclusive-GPU launcher.
The source snapshot is checked after acquisition to reject mid-run edits. That
exact path/hash vector is saved as `source_boundary.json`. Historical offline
reduction checks this saved boundary and captured copies, not today's source
tree; later authorized edits must not invalidate an otherwise intact capture.

Any missing required observation, non-finite output, changed source, unpinned
model, native repeat disagreement, insensitive A/B fixture, typed-refusal gap,
or comparison mismatch leaves the acquisition unqualified. The CPU reducer
tests mutate output, sequence, ownership, retirement, copies, worker identity,
checkpoint identity, timing completeness, and control dispatch counts.

This packet being written and CPU-tested does not establish GPU qualification.
Only a sealed capture with a successful reducer does that. A second fractional
sole-model scope is optional and must be recorded separately rather than
reinterpreting the fully-resident switching gate as a streaming test.
