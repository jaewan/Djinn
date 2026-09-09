# Prospective LazyTensor causal-advantage protocol v1.1

Status: **FROZEN** 2026-08-18, before any recount, before the guarantee matrix and
plants were run, and before any corrected number existed.

Supersedes `experiments/asplos_lazytensor_causal_advantage_protocol_v1.md`
(SHA-256 `ded289bf8dc35be00c7c5a2077dbc32f6ecc6d0ddd148ffa4946cf1c7693c0eb`),
which is **preserved unmodified**. v1's results are development evidence only; see
`experiments/asplos_lazytensor_causal_advantage_results_v1.md` and
`experiments/asplos_lazytensor_f2_development_note_v1.md`.

## 0. What v1 got wrong

1. **No numerical thresholds.** v1 said lazy capture must reduce requests
   "materially" and that F2 fires if Ray needs "no more" restructuring — which
   reads as `C_R <= C_D`. Neither is decidable, and v1 never imported the
   G4/diffusion thresholds that the development note later invoked. **No verdict
   was ever available under v1.**
2. **No accounting views.** Setup was charged to one arm and not the other.
3. **The baseline was unvalidated.** Two identity defects (generation reset on
   close; receipts keyed without generation and surviving closure) were found by
   review, and no guarantee matrix or plants had been run.
4. **The freeze was not auditable.** Protocol, results, implementation and
   artifact were untracked, so "frozen before" rested on a content hash rather
   than repository history.

## 1. Thresholds, fixed now

### F1 — does capture reduce remote requests?

Batching factor `B = operations_executed / remote_requests`, counted at the
transport boundary from worker receipts. **Receipts with `operation_count == 0`
are excluded from both arms**, since a zero-operation receipt is not an execution
request; v1's headline 17× became 16× under this rule.

- **F1 fires** (capture contributes nothing) when `B_lazy < 2 * B_eager`.
- **F1 does not fire** when `B_lazy >= 4 * B_eager`.
- Between: **inconclusive**, decided by F2, never by whichever way it leans.

F1 is explicitly **not sufficient** for H-LT1. A programmable Ray program also
executes a chain in one request, so F1 only rules out a broken mechanism.

### F2 — does capture reduce restructuring against the real baseline?

AST rule imported unchanged from `scripts/djinn_adapter_cost_measure.py`.
Thresholds adopted from `djinn_g4_ray_substitution_accounting_v2.md` §8.1, now
**explicitly imported rather than assumed**:

- **F2 fires** when `C_R <= 1.25 * C_D`;
- **F2 does not fire** when `C_D <= 0.5 * C_R`;
- between: **inconclusive**, decided by the guarantee matrix and semantics, not by
  the direction of the numbers.

## 2. Three accounting views, all reported

Setup is **not** amortised by executing more requests: the developer still wrote
it. So the primary view charges it.

1. **Primary — complete application integration.** Client/framework
   initialisation, attach, session lifecycle, request submission, result
   reconstruction, cleanup. Charged to **both** arms.
2. **Secondary — steady-state request-site wrapping.** Initialisation and session
   setup excluded **symmetrically**.
3. **Infrastructure, separately.** Djinn frontend SLOC; Ray service and client
   facade SLOC; deployment configuration. Reported, never folded into either
   workload count.

**Service provisioning** — starting a Djinn worker, creating the persistent named
Ray actor — is **not** workload-specific application code. **Client attachment to
that service is.**

## 3. Baseline acceptance prerequisites

The Ray arm is not the baseline until all of these pass, and they are
prerequisites rather than results:

alias fidelity · in-place mutation visibility · exception type and diagnostic
equivalence · stale-generation rejection · receipt reuse across incarnations ·
TTL and explicit cleanup · client isolation · model-cache identity · nested result
handling.

Each carries a **plant** that must fail the check when the guarantee is removed.
A prerequisite with no failing plant counts as unverified, and an unverified
load-bearing row forces `indeterminate`.

## 4. Arm equivalence

Identical across arms: seeds, dtype, shapes, tensor programs, and outputs, with
agreement verified before counting. v1 violated all of these — Ray used explicit
float16 while Djinn's remote `randn` did not specify dtype, inputs were unseeded,
and W2 was not equivalent: the Djinn arm called `mid.cpu()` before `persist`,
materialising at the client, while the Ray arm retained `mid` on the worker. **W2
is replaced** so both arms keep the intermediate server-side.

## 5. Workloads

At least **three** representative programs, not two synthetic microprograms. Two
elementwise chains cannot support a claim about "ordinary PyTorch applications",
and no such claim may be made from fewer than three.

## 6. Freeze and seal discipline

Before any count is read: exact file hashes, function spans, workloads, guarantee
matrix, plants and counting script are frozen **and committed**, so the freeze is
auditable from repository history rather than asserted. Artifacts carry manifests
and environment provenance.

Reading a count and then altering a span makes the run development data, by
`djinn_g4_ray_substitution_accounting_v2.md` §9.3 — as already happened once here.

## 7. Standing statement of what is supported

Supported today: **LazyTensor batches a captured operation chain.**

Not supported today, and requiring everything above: **LazyTensor materially
reduces application restructuring relative to a competent programmable
Ray/PyTorch system.**
