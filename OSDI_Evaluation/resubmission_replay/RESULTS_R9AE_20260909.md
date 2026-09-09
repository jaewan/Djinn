# R9-AE — five-cut CPU preparation and bounded execution-context diagnosis

2026-09-09 UTC. Authority: master plan §§14.41,14.46–14.48. HEAD `3d4e6b7`
plus the preserved dirty tree. This is preparation for the retained original
white-box evaluation, not a new application/novelty selection or actual13B run.
Runtime, dependencies, original manuscript and commits were not changed.

## Outcome

The integrated CPU capture passes **116/116 saved-data checks**. Its complete
focused suite passes **147 primary tests and 113 subtests**, no failures/skips,
in21.64s. JUnit contains147 testcase elements and reports260 tests including
subtests; these are not407 independent tests. A fresh-source gate checks516
copied sources unchanged. The seal covers610 files; all75 complete tiny outputs
are preserved. CUDA stayed hidden and uninitialized for this gate; reported
main-process peak RSS was576,344,064B, not the aggregate test-process footprint.

Three agents implemented disjoint scope/input, acquisition/baseline and
independent reduction lanes. Main froze interfaces, cross-reviewed the combined
flow, ran the complete package, and accepted saved tensors rather than producer
PASS labels. Cross-review repaired missing observation of retained authoritative
host images after restoration and a public-driver local reference that could
retain a250MiB output in the future full-size case. Mutation tests distinguish
host-only corruption while current outputs remain unchanged, and actual output
retention while the normal public flow releases tensors.

## What was qualified, and what was not

The CPU fixture is a seeded random40-layer Llama, width32/vocabulary128/seven
tokens, FP32/eager/eval/no-grad/no-KV. It exercises completed-layer cuts
1/10/20/30/39. Each cut saves15 complete `[1,7,128]` FP32 outputs: independent
native repetitions/captures/interventions; production and retained captures;
identity, final-token donor replacement and identity again. Native repeats are
exact; tiny suffix comparisons use the already declared1e-6/1e-5 bound.

Actual block visits include the expected suffix, final norm and head. State
observations cover current backing and separate retained authoritative host
images, owners, geometry, content and cleanup. The public algorithm uses the
real normal-API transport seam but is tested through modeled transport here.
It is **not real wire, actual13B, physical GPU reclamation, shared-GPU
qualification, lease/epoch concurrency or a performance comparison**.

The saved comparisons happen to have zero maximum absolute error; the
prospective tiny tolerance has not changed. Because donor and recipient share
the causal prefix and replace all channels at the final token, the patched
output is the same across these cuts. They are five structural cut checks,
not five independent application-quality instances.

Both capture implementations finish an initial full forward before publishing
the intermediate. This is captured-intermediate replay, not early stopping.
Content hashing is outside individual stage clocks; timed lifecycle statistics
explicitly cover current state only, excluding separate authoritative host
copies. Diagnostic snapshots cover those copies. No CPU timing is interpreted
as a fair service comparison or complete resource account.

The actual profile refuses with19 unresolved prerequisite entries. They include
the checkpoint-identity entry and separate input/resource fields, not19 new
owner decisions. Actual13B parameters, selected immutable revision, tokenizer,
2048-ID pair and observed hardware fit are not supplied by the tiny fixture.
The submitted revision remains unknown. A materialized checkpoint alone also
does not complete the actual GPU/public-role launchers and observation/reduction
integration. See the [package handoff](whitebox_13b/README.md).

A final read-only launch audit identified a configuration prerequisite:
runtime `GENIE_VMU_RING_BUFFER_GB=0` derives capacity, rather than disabling
ring routing. Registration tests the ring threshold against free memory after
eager Text allocation, and the default50% Text is smaller than this13B model.
The actual launcher must qualify explicit ratios/cap/routing and observed
non-ring Text bindings. Existing knobs appear sufficient; this is not evidence
of a required runtime redesign or a qualified13B placement configuration.

Declared actual geometry gives26,031,728,640B FP16 parameters and262,144,000B
FP32 logits per full output. The selected75-output matrix requires
19,660,800,000B (18.31GiB) of output payloads, before file/source/state/public
extras. This corrects the work order's obsolete10-output example. It is a
necessary storage floor, not a measured peak or proof of GPU fit.

## Independent bounded GPU diagnosis

R9-AC had already shown that ordinary and production decode bodies both inherit
approximately500ms in the same worker. Main therefore tested whether a simpler
standalone context reproduces that slowdown, rather than rewriting the loop.

One guarded local A40 process loaded the pinned GPT2 checkpoint, P23/G50,
FP16/eager, with the same model and non-default stream throughout. It ran
no-grad/inference controls before and after importing Djinn, then a reversible
wrapped/original-factory crossover. Each group has two warmups followed by four
observations; all18 visits and the first cold warmup are retained. Two reference
repetitions use HF's separate generation implementation on the **same loaded
model**, not an independently loaded checkpoint. All50 IDs and complete
`[1,1,50257]` logits agree exactly across18 visits and two references; outputs
are FP16-computed and losslessly FP32-serialized.

| Component contrast | First mean | Second mean |
|---|---:|---:|
| Before import: no-grad / inference |313.403ms|278.703ms|
| After import: no-grad / inference |331.539ms|295.077ms|
| Crossover: wrapped / original factories |330.213ms|312.038ms|

The reversible factory contrast is18.175ms,5.50% of wrapped time in this
component. The observed inference contrast is about11%. These small, bounded
observations **do not explain the whole worker gap**, predict a service speedup,
or justify global inference-mode/factory changes. The import contrast is
ordered and irreversible, not an isolated causal measurement. Two observations
per condition are not publication statistics. No runtime optimization followed.

Original reduction passes25/25 and remains sealed unchanged. Independent review
found its individual-clock checks did not reject an overlapping serial history.
The current checker adds cross-visit ordering, strict integer token IDs and a
uniform observed factory inventory. Targeted controls fail, and the **same
unchanged acquisition** now re-reduces26/26. This is a stronger audit, not a new
GPU trial or replacement of the historical verdict. Its identities and result
are saved inside the CPU capture as `context_rereduction.json`.

Guard duration10.537371s, exit0,10 census samples with no foreign GPU process
observed, empty final census. Peak live CUDA287,705,088B and process RSS high-water
1,322,885,120B are observed limits, not enforced reservations. The inner capture
does not independently record device clocks/power, complete environment or full
reconstructible parameter/factory binding inventories. Those binding assertions
ran but are chiefly saved as booleans. Nearly zero final synchronization time
is not independent CPU/GPU attribution. External guard sidecars are preserved
with the closure packet, outside the original inner capture seal.

## Evidence and next work

- [CPU summary](../../artifacts/resubmission/20260909_r9ae_cpu_v1/summary.json),
  [independent reduction](../../artifacts/resubmission/20260909_r9ae_cpu_v1/reduction.json),
  [complete test log](../../artifacts/resubmission/20260909_r9ae_cpu_v1/pytest.log).
  CPU manifest SHA256: `a62ea3848751a7738203acda56bce14915fe7663baafb97d43ef19d70f1c1198`.
- [GPU diagnostic](../../artifacts/resubmission/20260909_r9ae_context_v1/result.json),
  [strict guard](../../artifacts/resubmission/20260909_r9ae_context_v1.guard.status.json),
  [later re-reduction](../../artifacts/resubmission/20260909_r9ae_cpu_v1/context_rereduction.json).
  Original manifest SHA256: `aa6da487b73807e49b532ed1e8be1b3bccbf538b530c31adfc49e81e04e504f8`.
- [Copy-only custody receipt](R9AE_CUSTODY_20260909.json) points to the authoritative
  backup manifest outside every worktree. It is same-disk protection, not
  independent storage or a claim of publication acceptance.

All287 runtime Python sources still match the pre-diagnostic boundary. The
GPU was empty at the final read-only check. No `na1` GPU execution was needed:
most work was CPU-only and the single guarded local diagnostic was about11s.
Shared functional development remains authorized, subject to its actual
environment, checkpoint availability and peer headroom; timed arms stay local.

Next is actual13B input materialization plus bounded actual native/retained and
public-role integration, with an independent reducer lane, then one-cut and
five-cut correctness/resource gates before timing. Do not expand transparency,
restart application finding, weaken the capable baseline or present tiny
preparation as historical replay. The retained original evaluation remains the
submission route; this packet removes one dependency, not all remaining work.
