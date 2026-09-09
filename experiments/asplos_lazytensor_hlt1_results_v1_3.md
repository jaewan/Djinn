# H-LT1 confirmatory results — protocol v1.3

## 0a. Correction record, 2026-08-19

The original result below correctly establishes that **F4 fires** and therefore
that H-LT1 fails: P2 directly observes a lost mutation through a view and an
incorrect contiguity answer.  Three narrower statements are corrected without
altering the sealed artifact.

1. The reported F2 line counts are reproducible and satisfy the frozen numerical
   inequality, but F2 is **not a confirmatory baseline verdict yet**.  Protocol
   v1.1 §3 requires nine Ray-baseline prerequisites, each with a defect plant, and
   says an unverified load-bearing row forces `indeterminate`.  Protocol v1.2 §7
   requires the completed matrix and plant records in the seal.  The H-LT1 seal
   contains only the v1.2 identity plants, not the complete nine-row matrix.
   Accordingly, this record calls the F2 result a **measured marginal-code
   condition with baseline-confirmatory status indeterminate**.  F4 is independent
   of that omission and remains decisive.
2. The Djinn arm did not attempt to report stride, storage offset, or storage
   sharing.  It is therefore incorrect to call all three unobservable.  In
   particular, `LazyTensor.stride()` exists but synthesizes a contiguous stride,
   so it would be an incorrect answer for P2's transpose.  What is measured is
   that contiguity is wrong; offset and storage-sharing fidelity were not tested.
3. P3 establishes a second semantic divergence after a program containing views,
   boolean-index mutation, and in-place parameter updates.  It does not isolate
   which operation caused the divergence, so the shared-cause interpretation is
   a hypothesis pending an operator-level trace.

The corrected top-level interpretation is:

> **H-LT1 fails because F4 fires.** Djinn is bit-exact on the tested functional
> DAGs but does not preserve the tested view mutation. Ray also uses fewer
> marginal lines on the comparable functional programs; that numerical F2
> condition is supporting evidence until the frozen baseline prerequisites are
> completed.

Controlling protocol: `experiments/asplos_lazytensor_causal_advantage_protocol_v1_3.md`
(SHA-256 `38ef155a5e79429a00d061dec1d929b966c7c2506e8d308eeb59e3b7ae3539cc`).
Artifact: `artifacts/asplos/hlt1_sealed_20260819`. Status: `evidence_only`.

Pre-count commit `084a576` fixed both arms, workloads, spans and semantic results
before any count was read. Programs P1–P5 were assigned externally; I did not
select them.

## 0. Verdict

<!-- claim-gate: preserved original wording below so the dated correction is auditable -->
**H-LT1 fails. Both load-bearing falsifiers fire.**
<!-- /claim-gate -->

> **F4 fires.** Djinn does not preserve in-place mutation or view topology. A
> competent programmable Ray actor preserves both exactly.
>
> **F2's numerical condition fires.** On the programs where both arms are semantically valid, the Ray
> arm requires **less** application code than Djinn — 17 against 20 at the request
> site, 18 against 23 for complete integration. Its baseline-confirmatory status
> is indeterminate under v1.1 §3 because the complete prerequisite matrix and
> plants were not sealed.

LazyTensor is therefore **not** the architectural centrepiece. It is an ergonomic
frontend that, on this evidence, costs more application code than a competent
actor while preserving less of PyTorch's semantics.

## 1. Conditions

Inputs byte-identical across arms, **verified by digest before execution**
(`input_digests_identical_across_arms: true`). Native references re-run on CUDA so
the comparison is backend-matched; a CPU-only reference would have confounded
semantics with device numerics. One A40. No Djinn repair was attempted during the
pass, as v1.3 requires.

## 2. Semantics (decision order steps 1–4)

| program | native (CUDA) | Djinn | Ray |
|---|---|---|---|
| P1 forward/loss | 6262.8251953125 | **exact** | **exact** |
| P2 view + in-place mutation | base 1.6819802075624466, view non-contiguous, stride (1,5), offset 1, shares storage | **FAILS** | **exact** |
| P3 manual training step | loss 6262.8251953125; w1 26.193723653210327; w2 2.1395098995417356 | loss exact; **w1, w2 differ** | **exact** |
| P4 DynamicNet reps 0 | −185.17790469527245 | **exact** | **exact** |
| P4 DynamicNet reps 3 | 6069.043613433838 | **exact** | **exact** |
| P5 polynomial | 401.798828125 | **exact** | **exact** |

### The P2 failure, characterised rather than asserted

Djinn reports `base_checksum = 2.6674849037081003`. That is **exactly the
unmutated base sum**. Native and Ray both report `1.6819802075624466`, which
equals unmutated + delta (`1.681980230845511`). **The in-place mutation through
the view never reached the base.**

Djinn also reports the transposed view as **contiguous** where native and Ray
report it non-contiguous with stride `(1, 5)`. The Djinn adapter did not query
stride, storage offset, or storage sharing. `LazyTensor.stride()` would synthesize
a contiguous stride, but offset and storage-sharing fidelity are unmeasured here.

P3 reaches a related but not yet isolated divergence: the loss is bit-exact, but the
in-place weight updates leave `w1` and `w2` differing from native in the fifth
decimal, while Ray matches exactly.

The pattern is coherent but not yet a causal decomposition: **Djinn reproduces
the tested purely functional tensor DAGs bit-exactly and fails programs containing
view mutation.** Every program Djinn
gets exactly right (P1, P4×2, P5) is functional; both programs it fails (P2, P3)
mutate.

Three or more programs have equal semantics, so H-LT1 is **not** indeterminate for
scope, and F2 was read for the valid comparable programs only.

## 3. Restructuring (decision order step 5)

Counted with the AST rule imported unchanged from
`scripts/djinn_adapter_cost_measure.py`. P2 and P3 are excluded from F2 because
they failed F4; they remain in the coverage denominator.

| program | Djinn `C_D` | Ray `C_R` |
|---|---:|---:|
| P1 | 6 | 5 |
| P4 | 7 | 7 |
| P5 | 7 | 5 |
| **request sites (secondary)** | **20** | **17** |
| attach | 1 (+2 placement helper) | 1 |
| **complete integration (primary)** | **23** | **18** |

`C_R <= 1.25 * C_D` in both views — 0.85× at the request site, 0.78× for complete
integration — so the **F2 numerical marginal-code condition fires under the
frozen G4 threshold**. This is not promoted to a baseline-confirmatory F2 verdict
because v1.1's complete planted prerequisite matrix is absent from the seal.

Infrastructure, reported separately and never folded in: Ray service 209 lines,
Ray client facade 74 lines.

## 4. Why the earlier favourable number reversed

`experiments/asplos_lazytensor_f2_development_note_v1.md` recorded a discarded
count of Djinn 4/9 against Ray 11/19 — apparently a large Djinn win. It reversed
completely once two corrections demanded by review were applied:

1. setup charged **symmetrically** rather than only to Ray;
2. the Ray arm written against a **reusable client facade**, as Djinn's arm is
   written against ~1,400 lines of frontend framework.

The first number measured my accounting asymmetry. Discarding it rather than
patching it was the right call, and this is the evidence that it mattered.

## 5. Relation to G4

This reproduces G4's finding on a different axis and an externally chosen
workload. G4 measured 41 against 26 and 33 against 12 workload-specific trusted
SLOC, both against Djinn. H-LT1 now measures 20 against 17 and 23 against 18,
again against Djinn, on programs taken from the official PyTorch tutorials rather
than chosen by this project.

**Two independent studies, different axes, same direction.**

## 6. What is and is not established

Established: on five externally assigned canonical programs, Djinn preserves
functional tensor DAGs bit-exactly, fails in-place mutation and view topology,
and requires more application code than a competent programmable Ray actor that
preserves both.

Not established: anything about deployed applications, remote deployment,
performance, or concurrency. P1–P5 are canonical patterns, not applications, and
F3, A5 and A6 were never reached — v1.3 §8 already said passing F1/F2 would not
have been an ASPLOS result. The question of whether Djinn's mutation gap is
repairable is open, and is **not** answered here; v1.3 forbade repairing Djinn
during the pass.
