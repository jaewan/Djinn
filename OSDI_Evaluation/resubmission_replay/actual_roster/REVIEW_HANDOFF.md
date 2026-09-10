# R9-AI independent reader / pre-GPU review handoff

This lane changed only `reduce.py`, `test_reduce.py`, and this record. No GPU,
network, installation, runtime edit, branch/index change or commit was performed.
The reader is separate from the acquisition source closure and seals its own
source when reducing captures. Reader-test fixtures are invented CPU metadata,
with actual architecture geometry; they are **not** actual-model GPU evidence.

## Prospective monitor revision — 2026-09-10

Two full public bodies completed under the initial policy, but the guard's
three-second GPU-summary query timed out during post-request teardown. Those
failed, unsealed captures remain failed; the separately completed original
P128 reduction and its copied reader sources remain intact. No old capture is
silently accepted against the revised policy.

The current reader requires `r9ai-actual-roster/2` and
`r9ai-exclusive-functional-guard/2`. Main will acquire fresh reference, baseline,
public and P128 captures under the same revised source identity. Numerical,
placement, ownership and resource-budget gates have not been relaxed.

The prospective monitor policy has a 30-second per-query limit and a one-second
nominal sleep, **not** a one-second observation guarantee. Independent checks
require:

- Positive ordered integer timestamps for the snapshot and both sequential
  NVIDIA queries; exact end-minus-start duration arithmetic.
- Finite, non-boolean query durations and effective timeouts. Active queries
  must use the lesser of 30 seconds and the role's recorded remaining deadline;
  even a successfully returned query fails if its measured duration exceeds
  that effective limit.
- Exact initial/census/final completed-observation interval linkage. Missing,
  false, nonfinite or altered duration/gap metadata cannot qualify.
- The active deadline equals active start plus the frozen 1,800-second role
  limit. Samples lie inside that active window; initial/final observation and
  cleanup are outside the role deadline, with their own query limits.
- No monitor failure can be discarded because the model process returned
  success. Old `/1` schemas and mixed cross-arm source identities are rejected.

The reduction reports actual maximum query duration, maximum completed-sample
interval, the outer observation window and active acquisition window. Neither
these samples nor a longer query timeout establishes continuous exclusivity or
absence of short-lived resource peaks.

Final `/2` reader validation: **25 primary CPU tests plus 175 subtests passed in
17.44 seconds**, CUDA hidden. This includes the complete G50/P128 raw positives,
rehashed raw-guard mutations, effective-deadline cases and a deliberately slow
successful-query fixture whose reported observation gap exceeds eight seconds.
No GPU qualification is implied by these tests.

## Delivered acceptance gates

- Separate full-roster G50 and P128 readers. A short control or synthetic
  architecture fixture cannot discharge the complete actual-roster obligation.
- Independent named parameter and nonpersistent-buffer equations from each
  actual configuration. Variable vocabulary is respected: Llama/Mistral32,000,
  Phi51,200. No tiny-reader globals or producer success flag supplies expected
  shapes, EOS IDs, cache geometry or numerical truth.
- Full FP32 CPU logits against repeated native outputs: all50 generated IDs and
  full final-step logits for G50; every128-position output for P128. The saved
  complete decoded-wire tensor is checked as well as the client's logits file.
  Exact equality remains the initial policy; no post-failure tolerance fitting.
- Capable pinned-host LRU reconstructed independently under25GiB of unique
  model weights. Public contiguous ring intervals are independently inspected;
  alignment is charged separately and unrelated resident parameter/model ranges
  cannot overlap. No assumption that nominal25GiB is an allocation observation.
- Complete host/device binding censuses, pinned authoritative host images,
  G50 copy-event/scalar agreement, request ownership, close KV bytes, no KV
  payload, actual worker load/execute/turnover ledgers and post-close state.
- G50 and P128 client RSS is capped at4GiB independently of the96GiB aggregate
  process-group host limit. Client serialization-tail memory is required.
- Actual guard command/scope, initial/final UUID and process ownership, complete
  sidecar log/census hashes, sampled device/host budgets and owned-group cleanup.
  Sampling is not a reservation and does not establish absence of sub-sample
  resource peaks or momentary interference.
- Source/capture seals and cross-arm captured-source identity are checked;
  copied reader source, guard sidecars and captured files are checked again
  after reduction. Old machine-specific source paths need not remain live to
  verify copied source. Checkpoint payload verification still requires the
  explicit frozen cache locations for this acquisition packet.

Missing observations are `UNEVALUATED`; contradictory observations are `FAIL`.
Both prevent qualification. Python copy-event byte accounting is not a hardware
DMA measurement. The reader never produces a comparative latency/speedup claim.

## Focused CPU validation

The original `/1` reader passed 19 primary tests plus 102 subtests. The current
`/2` result is recorded above. These demonstrate discrimination for tested
mutations, not a completeness proof.

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -m pytest \
  OSDI_Evaluation/resubmission_replay/actual_roster/test_reduce.py \
  -q -p no:cacheprovider --import-mode=importlib
```

Full raw-metadata positive controls exist for all12 G50 requests and allthree
P128 models. Negative controls alter complete native/wire tensor values,
sequence counts, placement pointers, inventory shapes/dtypes, transfer bytes,
LRU rows, session ownership, cache length/bytes, close, worker calls, client RSS
and guard observations. Mutated guard census files are rehashed deliberately
so the raw checks, not merely a seal mismatch, must reject them.

## Integration commands

Use the pinned Python3.11/cu128 environment, hide CUDA, and select fresh output
directories. All paths below are explicit deployment/capture selections, not
fixed source-tree locations.

```sh
CUDA_VISIBLE_DEVICES='' python -B -m \
  OSDI_Evaluation.resubmission_replay.actual_roster.reduce \
  --reference REFERENCE_CAPTURE --reference-guard REFERENCE.status.json \
  --baseline BASELINE_CAPTURE --baseline-guard BASELINE.status.json \
  --public PUBLIC_CAPTURE --public-guard PUBLIC.status.json \
  --out FRESH_G50_REDUCTION

CUDA_VISIBLE_DEVICES='' python -B -m \
  OSDI_Evaluation.resubmission_replay.actual_roster.reduce --p128 \
  --reference P128_REFERENCE_CAPTURE --reference-guard P128_REFERENCE.status.json \
  --public P128_PUBLIC_CAPTURE --public-guard P128_PUBLIC.status.json \
  --out FRESH_P128_REDUCTION
```

## Pre-GPU issues communicated and resolved by other lanes

1. The first protocol validator accessed `architectures` in the old equation
   dictionary where that key did not exist. Main now checks the selected model
   class independently.
2. P128 observations contain append-only ledger Prefix objects. The acquisition
   lane now normalizes them before JSON serialization and captures the client
   tail; raw JSON serialization would otherwise fail only under real observation.
3. P128 wire input accepts tensors, not arbitrary boolean kwargs. Native/public
   inputs include the same128 IDs, all-one mask and explicit positions; actual
   worker observation establishes true cache/return-dict model defaults rather
   than claiming booleans traversed an allowlist that does not carry them.

## Scientific standing

Completing these gates will establish current-build actual-model functional
readiness for the selected evaluation families. It does not recover the
submitted cloud checkpoints/prompts, establish H100 behavior, validate a
publication repetition design, or confer a C2/C3 advantage. Performance endpoint
matching and the original cloud campaign remain separate later gates.
