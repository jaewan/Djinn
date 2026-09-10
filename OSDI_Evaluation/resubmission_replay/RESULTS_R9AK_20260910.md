# R9-AK — equal-allocation immutable-weight retirement contrast

Completed 2026-09-10 UTC. Status: **six-role bounded A40 diagnostic accepted,
103 PASS / 0 FAIL / 0 UNEVALUATED**. Opening preparation and prospective rules are
preserved below. Work order:
[RETIREMENT_WORK_ORDER_R9AK_20260910.md](campaign_readiness/RETIREMENT_WORK_ORDER_R9AK_20260910.md).
Source branch `work/retirement-a40-20260910`, opening commit `0502763`.

## Why this work, and why it does not duplicate H100

The remote owner is implementing the reported H100 response representation and
delivery repairs locally. Its review is not a fetched patch, committed handoff
or newly accepted result. This packet makes no edits to that transport,
coordinator, serializer/decoder, materialization, baseline or observer work.
Remote integration is deferred until its owner finishes and hands it off.

R9-AJ's accepted original-model switching pilot independently identifies a local
retirement cost. The new question is whether omitting immutable-weight copy-back
reduces that operation with equal host allocation and unchanged ownership/fences.
The former 77.1182 s retirement-interval gap is not a predicted recoverable saving.

## Prospective comparison (frozen before acquisition)

Both modes perform normal setup and retain independent pinned CPU parameter
views of the existing retired storage. They preserve the same 33,519,663,104 B
parameter-image inventory, including images of currently resident models.
`copy_back` copies resident weights into those destinations; `reuse_image` uses
them without that copy. Neither allocates new weight destinations during trace
retirement. Preserve nonpersistent auxiliary updates and all existing placement,
quiescence, synchronization, guard, detach and reclaim rules.

Exact execution order after CPU/source/reader acceptance:

1. Fresh independent native reference, two repeats per original model.
2. Fresh unchanged capable pinned-host native baseline, 12 requests.
3. `copy_back_0`, 12 public requests.
4. `reuse_image_0`, 12 public requests.
5. `reuse_image_1`, 12 public requests.
6. `copy_back_1`, 12 public requests.

All use the frozen Llama7B/Phi2/Mistral7B control trace, P23/G50/batch 1/FP16,
EOS-off, full generated IDs and complete final FP32 logits. New mode-specific
copy ledgers must cover actual operations; absent events alone cannot prove zero.
Hashes before/after trace, setup, output capture, final image-reference release
and full process cleanup remain accounted outside response endpoints as specified.
Releasing the image owner's views does not imply retired Parameter backing was
physically freed. Report storage union, RSS/high-water and unknown pinned
allocator reservations separately.

Use only the idle local A40 under the inherited resource/cleanup guard. Reference
and baseline precede the two public modes, with incremental acceptance before
expansion. Freeze candidate source and exact role manifest before launch; preserve
failed captures. No changed seed/order, full 200-request run, publication repetitions or
new hardware campaign is selected. A valid unfavorable result still completes
the fixed diagnostic.

## Acceptance and scope

Runtime/image, producer and independent-reader agents own disjoint files. Main
reviews their interfaces and default-path compatibility, binds the strict guard
and source scope, and accepts the actual acquisitions. At opening, main-owned
protocol/guard checks pass 62 CPU tests; combined runtime/producer/reader review
was not yet complete. No full-repository pass is claimed.

**Preparation review:** main subsequently ran 118 focused new-protocol/image/
service/guard tests and 193 unchanged turnover/baseline/switching tests, all pass.
The independent reader passes 79 CPU checks, including positive complete invented
histories in both modes before mutations, original-wire last-value checks and
mode-specific complete copy coverage. Its expected copy census also reproduces
the accepted old control's 6,854 actual events read-only; those remain old evidence,
not a new observation of image reuse. The new scopes and six-role experiment are
created under `artifacts/resubmission/r9ak_20260910/` with comparison SHA256
`d1463a9647172d33fe439d45c2a3152fc4aa0ccd79afc2d28b83d11f447852a0`.
Both service dry-runs pass with GPU execution explicitly false.

Cross-review corrected a setup double-lock on the cache's non-reentrant lock,
bound newly recorded reactivation events in the reader, and required poisoning
if reuse-mode guard installation partially mutates hooks before the older
retired marker exists. The latter failure-control test is the final runtime
freeze gate. These are preparation defects/fixes, not failed GPU acquisitions.
The runtime default remains inactive; no H100-owned path is changed.

**Final preparation gate closed:** the partial-guard control now passes, and an
in-process mutation disabling its new marker makes that test fail. The final
image suite passes 31 CPU tests (145 with unchanged turnover/baseline controls).
Across the disjoint focused files above, 391 test cases pass; repeated executions
are not added again. This is not a full repository suite. Main has read the
runtime, producer, scope/guard and independent reader; the source is selected
for the prospective six-role diagnostic. At that freeze, GPU numerical/lifecycle/
resource acceptance remained a separate gate, closed by the acquisitions below.
No active CPU review/test work overlapped the measured roles.

This packet does not isolate allocation policy versus old Djinn, measure pure
hardware DMA, establish general mutable-weight support, or create a new C2/C3
advantage. The unchanged native CPU endpoint and complete public-wire endpoint
remain distinct. Scientific gain, if qualified, is a causal implementation
contrast supporting completion of the retained original evaluation—not a new
paper thesis or an automatically competitive performance label.

## Executed result and source identity

All six acquisitions executed producer commit
`744fcf1aa7f902f84b02458d43832486b1acd2e6`, with copied execution-source identity
`e39449f6bedf30d85139d5b5f59e9b210ced0c063b14cc4247daffa561ecce23`.
The tree and selected source closure stayed unchanged through acquisition.
The independent reader captures its own source and exact inputs separately.
No GPU acquisition failed, no request was removed, and no extra trial was run.
Incremental gates passed 4, 19, 40, 61, 82 and 103 checks in the declared order.

The numerical authority is
`artifacts/resubmission/r9ak_20260910/reductions/copy_back_1/reduction.json`,
its sealed input/source manifests, and the six captures under `runs/`.
Both fresh reference outputs per model, all 12 native baseline responses and all 48
public responses qualify, including all 50 IDs and every final-logit value.
The reader also parses all 48 original public wire bodies independently.

All four public episodes retain exactly 33,519,663,104 B of independent pinned
parameter images (31.217619 GiB), including images of resident models. The 1,035
complete storage digests agree initially/finally and across both modes.
The independently reconstructed image/model/auxiliary CPU-storage union peaks
at 33,528,070,400 B in every public episode. Retired aliases are counted once.

Copy-API observations reproduce the prospective byte counts exactly:

| Per public episode | Both copy-back controls | Both reuse episodes |
|---|---:|---:|
| Setup weight H2D / D2H, each | 33,519,663,104 B | 33,519,663,104 B |
| Trace weight H2D | 67,039,326,208 B | 67,039,326,208 B |
| Trace weight D2H | 46,996,494,336 B | 0 B |
| Terminal weight D2H | 20,042,831,872 B | 0 B |
| Trace auxiliary H2D / D2H | 16,814,592 B / 8,415,744 B | same |
| Terminal auxiliary D2H | 8,398,848 B | same |
| Complete observed copy-event count | 6,854 | 4,784 |

Treatment zeros are supported by complete per-tensor operation/event coverage,
source selection, successful detachment and final physical observations—not
only a producer flag or a missing trace. These are Python copy-API bytes, not
hardware DMA counters. Setup copies remain charged in both modes.

## Timing, including the less favorable endpoints

Seconds below are sums over the same 12 requests; they are not per-token latency.
The public rows are in acquisition order. The native baseline's complete-CPU
endpoint is distinct from the complete public-wire endpoint.

| Arm | Response sum | Generation operation | Victim retirement | Activation |
|---|---:|---:|---:|---:|
| Capable native baseline | 18.3074 | 15.3714 | 0.007918 | 2.9275 |
| `copy_back_0` | 23.6950 | 16.8906 | 3.66037 | 3.1393 |
| `reuse_image_0` | 20.1539 | 16.8766 | 0.13960 | 3.1330 |
| `reuse_image_1` | 20.1062 | 16.8353 | 0.14252 | 3.1236 |
| `copy_back_1` | 23.8737 | 17.0238 | 3.70920 | 3.1360 |

The chronological A-B pair shows 14.9445% lower summed response time with reuse;
the B-A pair shows 15.7810% lower. Victim-retirement intervals fall 96.1862% and
96.1578%, respectively. This is consistent scoped evidence for omitting the
immutable-weight copy under equal retained allocation. Generation also differs
by 14.0 ms and 188.4 ms between the pairs (the latter about 1.11%), while activation
differs by 6.3 ms and 12.3 ms. Do not assign the entire response difference to DMA,
add nested intervals, or fit an irreducible floor from these observations.
The contrast also removes software copy-call/observer work.

An independent post-run read-only audit reverified the six acquisition seals
and final reduction, all 60 completed baseline/public outputs and all 48 raw wire
frames. It confirmed both paired arithmetic and equal image digests. The
remaining generation-interval excess is concentrated in Phi2: 5.9667–5.9885 s
across its five reuse requests versus 4.6682 s native (about 1.30–1.32 s excess).
That is a bounded localization, not a causal diagnosis or permission for another
flag sweep. It is separate from the H100 large-output delivery investigation.

There is no baseline victory here: reuse still takes 20.106–20.154 s against the
native baseline's 18.307 s, with distinct endpoints and only one baseline episode.
Do not present their ratio as a matched-interface frontier comparison.

Explicit public close sums are 23.45–27.79 ms. Setup, inter-request observation,
terminal integrity, source checks and guard work are outside the response sum
but remain in the following complete endpoints:

| Public arm | Setup | Complete trace episode | Setup through terminal image integrity/release | Whole guard |
|---|---:|---:|---:|---:|
| `copy_back_0` | 57.5010 s | 25.7203 s | 109.5400 s | 251.9221 s |
| `reuse_image_0` | 57.2212 s | 21.9577 s | 103.9202 s | 244.8662 s |
| `reuse_image_1` | 57.3776 s | 21.9593 s | 104.2728 s | 246.8764 s |
| `copy_back_1` | 57.7132 s | 25.9482 s | 110.1387 s | 252.5724 s |

Including setup and terminal image integrity/release, the paired improvement is
5.1304% / 5.3259%, not 15%. Terminal image checking itself adds about 24.5–24.7 s
after the inherited final snapshot. The new reader explicitly includes that
later endpoint; it does not let the earlier snapshot hide the work. These
instrumented whole-run figures include qualification/capture work, not just an
ordinary deployment request. All raw endpoints and each ordinal remain saved.

## Resources, interpretation and next decision

The 1,047 guard samples show no competing GPU process. Public sampled aggregate
GPU memory peaks at 26.4473 GiB in every episode; owned-process RSS peaks at
40.8349–40.9012 GiB. The native baseline peaks at 28.9180 GiB GPU and 44.9988 GiB RSS.
All sampled observations remain below the selected 36 GiB GPU and 96 GiB host
envelopes with declared headroom. The largest completed-sample gap is 4.4737 s:
nominal 1 Hz is not
continuous observation or enforcement. Every owned process group and CUDA
context is absent after cleanup; an additional final query found no GPU context.

Equal logical images and close sampled RSS do not prove zero host-memory cost
versus the old allocate-and-copy default. Active models now keep a host image
in both experimental modes. Freed pinned allocator reservations remain unknown;
image-view release is not physical host release while retired Parameters still
own their backing. These selected models fit aggregate physical A40 memory:
the 25 GiB controlled weight budget causes turnover, not physical oversizing.

**Decision:** retain `reuse_image` as the qualified bounded candidate for the
original immutable-model switching evaluation. Keep the general runtime default
unchanged and do not generalize to training, mutable weights, fractional
streaming or a different roster without the corresponding qualification. A
future larger switching campaign must prospectively qualify this selected mode;
old R9-AJ allocate-and-copy results are not a third matched arm. This packet
closes the scoped causal question, not publication repetitions or a new C2/C3
claim. There is no reason to run an extra sweep to make the small result larger.

Keep this topic branch separate from the remote H100 response-delivery work.
Once that owner hands off completed commits and qualification, integrate the
nonoverlapping changes deliberately, resolve source/reader identity changes,
and obtain the required combined-source functional acceptance before comparison.
The remaining paper-level work remains original cloud/campaign readiness,
prospective publication measurements and final claim/prose reconciliation.

Copy-only custody is indexed by `R9AK_CUSTODY_20260910.json`; its linked manifest
is authoritative. The backup is outside the working trees on the same disk,
not independent storage. The earlier CPU missing-evidence refusal is preserved
separately from successful GPU acquisitions. H100 sources and captures were not
modified or merged during this work.
