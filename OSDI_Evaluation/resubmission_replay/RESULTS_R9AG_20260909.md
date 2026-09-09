# R9-AG — actual13B common-endpoint comparison

Status: **functional and common-endpoint gates pass; no Djinn latency advantage
in the selected single-block pilot**. This completes the bounded comparison,
not a publication campaign or a runtime optimization. All287 captured runtime
sources remain identical to R9-AF and the live checkout. No runtime edits,
dependency changes, downloads, cloud acquisition or commits in this packet.

## Question and endpoint

The three arms are plain recomputation, a capable retained-state socket worker,
and the normal Djinn public service with a GPU-free ghost client. They use
R9-AF's resident FP16/eager Llama-2-13B at revision
`5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1`,2048-token fixture, completed-layer
cuts1/10/20/30/39, explicit positions/mask and no KV. This is not an oversized
13B run or recovery of the submitted cloud revision/input.

Every response delivers the complete `[1,2048,32000]` FP32 tensor over a real
socket to CPU:262,144,000B, or250MiB. Each episode charges two full-forward
captures, park, restore, identity resume, donor intervention, identity again,
and close. Five independent CPU outputs stay alive through close and are saved
and hashed afterward. Cold loading/registration, qualification observers and
checkpoint hashing are not inference latency. Pilot execution restores the
exact original production callable and records zero qualification events.

The baseline does not reproduce unused Djinn machinery. Retained borrows
immutable context; recompute retains CPU input recipes only. Because the donor
differs only at the final input token and the patch replaces all final-token
channels, a plain donor-input forward is a legal recompute shortcut. Its full
outputs qualify against the independent intervention reference. Changed-prefix
fixtures are refused rather than silently extending that shortcut's scope.

This is an **uncached execution-policy microbenchmark**. There are only two
distinct required outputs; memoization and known-program bundling remain legal
application alternatives outside this selected contract. Thus even a win would
not establish application necessity, best whole-program cost or new C2/C3 value.

## Qualification and hardware use

Three agents owned disjoint service/reader/remote lanes; main integrated,
scheduled local GPU acquisitions and accepted the results. Shared na1 ran only
the small40-layer functional model, not actual13B or comparative timing. Its
owned4-GiB limit and4-GiB free-headroom floor stayed prospective; existing peers
were neither stopped nor reconfigured. Actual13B and all timing used the idle
local A40 under the unchanged exclusive guard.

- na1 CPU gate:98 primary tests plus59 subtests. Each small socket arm independently
  passes74/74 saved-data checks. A retained startup preflight refused port15994
  while it was unavailable; no model/GPU acquisition occurred in that attempt.
  The refusal and subsequent successful acquisition are preserved. No shared-host
  timing ratio is used.
- Local initial/final CPU gates are preserved as `20260909_r9ag_cpu_v1`, `_v2`
  and `_v3`. Final:103 primary tests plus74 subtests, zero failures/skips, with
  source unchanged. These are focused packet tests, not a full-repository claim.
- Each actual qualification arm passes74/74 checks, with30 complete outputs,
  all five cuts,45 observed execution events and the typed no-output controls.
  Actual Djinn closure was re-audited with the tightened reader below.
- Each actual pilot arm passes74/74 independent checks, including all30 outputs
  (five cuts plus one full cut10 warmup), timing/mode/source/guard/resource gates.
  The three-arm comparison also accepts scope, source and prospective arm order.
- All six actual acquisitions exit successfully with empty final GPU censuses.
  Pilot client peak RSS is1.720GiB for both baselines and2.242GiB for Djinn, below
  the unchanged4-GiB limit. Qualification Djinn peak is2.270GiB. The worker is
  not made cheaper by moving model values to the client.

At every actual qualification cut, Djinn physically parks30,451,712B of private
state and reports zero owned device-state bytes while parked. That image
contains the full recipient hidden state/context and only the selected donor
token's hidden channels, not two full donor/recipient tensors. Complete restored
outputs, immutable state and cleanup qualify. Inert cleaned lease metadata is
allowed; this does not claim bounded metadata over unbounded session identities.

### Reader correction, without another GPU run

The original reader rejected live backing/references but could accept a
corrupted redundant primary-closure byte counter. Actual saved counters were
zero. A six-probe CPU replay on na1 preserves both the caught corruptions and
that gap. Its existing stronger helper checks all11 observed small-model Djinn
closed snapshots successfully. This remote receipt is not an actual13B receipt;
the later sealed actual13B re-audit below supplies that evidence.

After all GPU captures closed, one call to `empty_public_owner` was added to
the primary Djinn closure check. Positive-first mutations now reject nonzero
host or device counters. The focused reader suite passes13 primary tests plus
57 subtests. Final reader SHA256:
`24c7c08de2ad38f9cc3d98f42a5f7e702e4ab89fe3694091b55665c225200395`.
The former reader/source, original accepted audits and saved data remain intact.
The same actual13B Djinn qualification passes the tightened reader; all pilot audits use
that final reader. Acquisition source and later reader source are separately
captured. No GPU reacquisition or tolerance change was needed.

## Measured common-endpoint pilot

One prospective block: recompute -> retained -> Djinn. Each arm gets a complete
cut10 warmup before all five cases. Warmup outputs qualify but are excluded below.
These are observations, not statistically established ratios or equivalence.

| Completed layers retained | Recompute episode, s | Retained episode, s | Djinn episode, s | Djinn / retained |
|---:|---:|---:|---:|---:|
| 1 | 6.363 | 6.366 | 18.221 | 2.862 |
| 10 | 6.387 | 5.720 | 16.048 | 2.806 |
| 20 | 6.368 | 5.147 | 15.867 | 3.083 |
| 30 | 6.398 | 4.203 | 14.240 | 3.388 |
| 39 | 6.465 | 3.824 | 14.406 | 3.768 |

The capable retained baseline benefits from deep-prefix reuse in this uncached
history. Djinn loses at every measured cut, including against recomputation;
its full-episode Djinn/recompute ratios are2.226–2.864. Neither comparison
restores a historical white-box speedup. Differences among the five cuts are
not independent replicate trials, and the fixed arm order does not remove drift.

First restored response includes restore request start through the identity
output's CPU-client receipt. Later responses use already-restored state:

| Cut | First: retained / Djinn, s | Later donor: retained / Djinn, s | Later identity: retained / Djinn, s |
|---:|---:|---:|---:|
| 1 | 1.222 / 3.692 | 1.230 / 3.687 | 1.235 / 3.783 |
| 10 | 1.017 / 2.835 | 1.030 / 3.386 | 1.043 / 3.342 |
| 20 | 0.897 / 2.318 | 0.789 / 2.572 | 0.801 / 4.945 |
| 30 | 0.540 / 2.428 | 0.553 / 2.259 | 0.549 / 3.328 |
| 39 | 0.331 / 2.049 | 0.460 / 2.290 | 0.340 / 3.945 |

Do not treat the different donor/identity requests as repeated measurements.
The slow late identity calls remain in the record; no retry chased a lower value.

## What is localized, and what is not

Djinn's park+restore+close call spans sum to16.6–32.1ms per episode. The episode
minus the sum of its eight request intervals is below0.42ms in every arm/case.
Neither quantity explains the multi-second end-to-end gap.

At cut39, Djinn identity delivery takes2,041.03ms while the reported executor
interval is55.66ms; identity-after takes3,945.11ms versus57.54ms. This localizes
a large residual outside the reported executor interval. It does **not** prove
that all of that residual is serialization, network time or a fixed generality
tax. Existing host-return timers are not pure CUDA execution clocks. In
particular, the executor's `skeletonization` entry records nonblocking CPU-copy
issuance here; the subsequent completion wait is separately included in executor
duration. A baseline host-return subtraction cannot identify pure GPU time.

Source review identifies concrete additional work worth measuring next:

- `dtype_registry.tensor_to_bytes` creates full tensor bytes;
  `ModelExecutionSerializer.serialize_execute_response` copies those into a
  bytearray and assembles another complete bytes message.
- The server's large-response branch builds another full bytearray and bytes
  frame before `writer.write`/`drain`.
- The normal client hashes the complete response before the optional receipt
  writer can decline it; disabling receipt output alone does not skip the hash.
  Deserialization slices the payload and makes an owning NumPy copy.
- The baseline sends a memoryview and receives into one independently owned
  bytearray. It is allowed to use that competent implementation.

These are verified code paths, not measured attribution of the entire delay.
No production optimization is selected from arithmetic alone. Next is one
bounded CPU-ready/serialization/send/receive/hash/decode diagnostic at the same
full endpoint, followed by a causal intervention only if the trace supports it.
The older approximately500ms small-model worker observation is a different
boundary and is not explained by this new outside-executor residual.

## Evidence and remaining replay work

All paths below are under `artifacts/resubmission/`:

- `20260909_r9ag_actual_scope_v1`: qualifying and pilot configurations.
  Qualification scope SHA256:
  `4b7194a3a24578d4ed4f7a7e939f026339d280fb62f57728ce80ed1e6e7a1648`.
  Pilot scope SHA256:
  `e81f08eb124f9c4328623f6c9d7a1d0144b3f7a53cfda5afa70f7a0feb1e1d5b`.
- `20260909_r9ag_actual_{recompute,retained,djinn}_{qualify,pilot}_v1`:
  complete raw captures; adjacent `.guard.*` files contain guard logs/censuses.
- Corresponding `_qualify_audit_v1` and `_pilot_audit_v1`: accepted independent
  reductions. Djinn additionally has `_qualify_audit_v2` for the final reader.
- `20260909_r9ag_actual_comparison_v1/comparison.json`: authoritative three-arm
  reduction. `20260909_r9ag_closure_v1/facts.json`: raw resource/acquisition
  inventory and287-file AF/AG/live runtime identity check.
- `20260909_r9ag_na1_qualify_v1`: verified3,735-file remote bundle, including
  the startup refusal, scopes, source captures and independent small audits.
  Manifest SHA256:
  `463125e27b090fd64b74cb1225d359642fafd01520ca14c4c15f3f2a3fb668bb`.
- `20260909_r9ag_na1_review_v1`: preserved CPU mutation/closure-counter review.
  Old/new reductions remain distinguishable; it does not rewrite older captures.

Copy-only preservation uses `R9AG_CUSTODY_20260909.json`; its linked manifest,
not this prose, determines backup completion. Same-disk copies protect against
worktree loss, not device failure. Checkpoint weights remain in the existing
cache and are not redundantly backed up; the project credential is excluded.

The original-evaluation resubmission path remains selected. The next independent
preparation lane is named Llama-2-7B/Phi-2/Mistral switching and forward-overhead
scope/adapters, not a new application hunt. Existing GPT2-specific runners cannot
accept those cells through a CLI-only model-name substitution. na1 can qualify
bounded tiny architecture-specific plumbing; actual-model resource/correctness
gates and timing belong on the idle local or appropriately provisioned cloud
machine. Additional checkpoint materialization has not occurred in R9-AG.

Actual Llama-2-70B streaming/correctness is still separate from qualified OPT-30B
capacity and resident13B continuation. Its approximately128.48-GiB FP16 weight
image already exceeds this host's inspected125.49-GiB physical RAM before setup
overheads. A materialization/setup strategy and adequately resourced host must
be qualified; neither a tiny Llama test nor an H100 allocation supplies that proof.
H100/L4 campaign commands and hardware-derived profiles remain to be completed.
