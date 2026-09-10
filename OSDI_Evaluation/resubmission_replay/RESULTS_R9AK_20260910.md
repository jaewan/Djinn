# R9-AK — equal-allocation immutable-weight retirement contrast

Opened2026-09-10 UTC. Status: selected implementation and focused CPU review;
no GPU acquisition or performance conclusion yet. Work order:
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
The former77.1182s retirement-interval gap is not a predicted recoverable saving.

## Prospective comparison

Both modes perform normal setup and retain independent pinned CPU parameter
views of the existing retired storage. They preserve the same33,519,663,104B
parameter-image inventory, including images of currently resident models.
`copy_back` copies resident weights into those destinations; `reuse_image` uses
them without that copy. Neither allocates new weight destinations during trace
retirement. Preserve nonpersistent auxiliary updates and all existing placement,
quiescence, synchronization, guard, detach and reclaim rules.

Exact execution order after CPU/source/reader acceptance:

1. Fresh independent native reference, two repeats per original model.
2. Fresh unchanged capable pinned-host native baseline,12 requests.
3. `copy_back_0`,12 public requests.
4. `reuse_image_0`,12 public requests.
5. `reuse_image_1`,12 public requests.
6. `copy_back_1`,12 public requests.

All use the frozen Llama7B/Phi2/Mistral7B control trace, P23/G50/batch1/FP16,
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
failed captures. No changed seed/order, full200 run, publication repetitions or
new hardware campaign is selected. A valid unfavorable result still completes
the fixed diagnostic.

## Acceptance and scope

Runtime/image, producer and independent-reader agents own disjoint files. Main
reviews their interfaces and default-path compatibility, binds the strict guard
and source scope, and accepts the actual acquisitions. Initial main-owned
protocol/guard checks pass62 CPU tests; combined runtime/producer/reader review
is not yet complete. No full-repository pass is claimed.

**Preparation review:** main subsequently ran118 focused new-protocol/image/
service/guard tests and193 unchanged turnover/baseline/switching tests, all pass.
The independent reader passes79 CPU checks, including positive complete invented
histories in both modes before mutations, original-wire last-value checks and
mode-specific complete copy coverage. Its expected copy census also reproduces
the accepted old control's6,854 actual events read-only; those remain old evidence,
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
image suite passes31 CPU tests (145 with unchanged turnover/baseline controls).
Across the disjoint focused files above,391 test cases pass; repeated executions
are not added again. This is not a full repository suite. Main has read the
runtime, producer, scope/guard and independent reader; the source is selected
for the prospective six-role diagnostic. GPU numerical/lifecycle/resource
acceptance remains a separate gate. No active CPU review/test work may overlap
the measured roles.

This packet does not isolate allocation policy versus old Djinn, measure pure
hardware DMA, establish general mutable-weight support, or create a new C2/C3
advantage. The unchanged native CPU endpoint and complete public-wire endpoint
remain distinct. Scientific gain, if qualified, is a causal implementation
contrast supporting completion of the retained original evaluation—not a new
paper thesis or an automatically competitive performance label.
