# R9-Q: explicit activation composition, comparator-first gate

Date: 2026-09-08 UTC. Authority: master plan §14.29; broad transparency remains
deferred under §1.6. One candidate, not a renewed application search.

**Decision: REJECT_FOR_COMPARATIVE_PROTOTYPE.** The inspected composition is
mechanically plausible, but no task-required responsibility survives simple
capable-baseline factoring as an identified material advantage. This is an
informed source-level selection decision, not a measured baseline victory or
proof that every explicit-state application lacks value.

Three parallel agent reviews covered application necessity, runtime/GPU data
flow, and the smallest adequate shared-worker comparator. The parent checked
the decisive source independently. These are analytic roles, not independent
human expert endorsements. Small runtime probes were already reported before
this card was written. The diagnostic rerun below is therefore a reproduction
of known findings, **not** a blinded or preregistered discovery experiment.
The select-before-building rule itself predates these findings in §14.29.

## Scientific endpoint and sufficient state

For one clean/corrupted prompt pair, one named residual site and selected token
position, retain donor c and recipient r. For a declared coefficient grid compute
`z(alpha) = r + alpha * (c - r)` and report the patched answer-logit margin minus
the corrupted margin, including alpha=0 and alpha=1. This is per-pair residual
interpolation, not a claim to have implemented general contrastive steering.
No monotonicity, bisection guarantee or useful response curve is established.

Existing starting points are the independent one-position reference in
`scripts/asplos_native_activation_intervention.py:86–141` and IOI-shaped stimuli
in `OSDI_Evaluation/resubmission_continuation/head_patching_screen.py:28–55`. Nonzero logit delta
is not task success. R9-J's head-replacement quality result does not qualify
derived residual vectors; previously explored cases are not fresh confirmation.
No model was loaded or application-quality score produced for R9-Q.

For GPT-2 FP32, width 768 gives 3,072 B per selected-position vector. Scientific
sufficient tensor state is c and r (or r and c-r). The straightforward Djinn
expression also uses a reusable z output backing, because state-program outputs
must already be bound input handles: **9,216 B retained values** in that
construction. This excludes model workspace, working copies and intermediates;
it is not a measured memory peak or a minimum for every legal implementation.
Cases and old z values need not all remain live. There is no identified A40
memory-pressure opportunity here.

## Required history and equal-information comparator

| Event | Djinn path | Smallest adequate baseline |
|---|---|---|
| A captures c and r | Explicit capture directives persist independent snapshots and adopt handles. | Scoped NN capture; independent snapshots in `(owner, handle)` table. |
| A selects alpha | Client sends scalar and pure sub/mul/add DAG; originals stay unchanged, dedicated z is updated. | Client sends scalar and a named pure transform; worker computes temporary z then publishes its record. |
| B executes between calls | Same model, separate owner state; serialized GPU use. | Same model, separate owner table entries; serialized GPU use. |
| A patches and scores | Persistent source replaces selected positions during an ordinary full forward. | NN replacement during an ordinary full forward; return the same scores. |
| A changes alpha | Recompute from original c/r, not the last z. | Same; discard obsolete z when no longer required. |
| A closes | Explicit handle/session cleanup. | Complete issued work, remove A's entries; keep model and B. |

All coefficients known in advance may be bundled. An adaptive search can also
run worker-side. A genuinely external analyst decision would require separate
commands, but no such necessary interaction trace is supplied here; the baseline
can retain state across those commands anyway. Do not impose artificial waits,
extra model copies or needless checkpoint retention on either arm.

The concrete baseline foundation already exists under
`OSDI_Evaluation/resubmission_continuation/` in `nnsight_backend.py:40–74`,
`head_nnsight_backend.py:25–117` and `head_service.py:112–138`: owner-indexed
snapshots, tensor edits, reuse and a serialized socket dispatcher. The exact new
full-forward composition, named transform and factored helper are **proposed,
not implemented or measured**. Their construction,
validation and any completion/failure boundary must be counted once, not called
free and not charged again for each scientific transform. Full-forward NN is an
adequate substitute here, not a performance restriction/frontier. Prefix skipping
is legal if qualified with sufficient retained prefix/context state and its
additional storage/adapter cost charged; the selected 3,072 B vector alone is
not such a checkpoint. G4's old SLOC numbers
do not measure this new extension or prove universal actor substitutability.

The official [NNsight remote-execution documentation](https://nnsight.net/features/13_remote_execution/)
also supports shared values across traces in one remote session and ordinary
PyTorch computation. Its [streaming feature](https://nnsight.net/features/14_streaming/)
supports local interaction during remote execution. Neither proves releasing
GPU occupancy or persistent placement across separate NDIF jobs. Our adequate
comparator is **local NNsight/PyTorch plus an explicitly accounted shared worker**,
not an assertion that hosted NDIF already has Djinn's lifecycle contract.

## Responsibility and hardware assessment

Both sides retain the scientific site, state geometry, pure transform and quality
rule as application work. Djinn supplies an existing common store, borrow,
version/publication, admission and cleanup boundary. A serial/no-retry baseline
needs common owner lookup, independent originals, successful-compute publication,
completion and cleanup, not epochs/CAS/retry semantics merely because Djinn has
them. A failed out-of-place transform can leave its old record authoritative
until temporary z is complete. If a task needs stronger guarantees, declare that
task requirement on both sides first; do not add it to rescue this card.

Source anchors: `djinn/core/persistent_state.py:482–567`,
`djinn/server/state_program_executor.py:274–369`,
`djinn/server/persistent_state_store.py:481–605`,
`djinn/core/state_transition.py:29–44`,
`djinn/server/activation_hooks.py:294–436`,
`djinn/server/hybrid_executor.py:485–509`.

- Generic activation patching runs the **full model**, not R9's distinct
  prefix-skipping continuation path. An oversized-model trial repeats its full
  weight-streaming pass; retaining a selected vector does not remove it.
- A replacement of size X is hashed via at least X D2H plus CPU byte traversal.
  Publication stages an independent X D2D clone; it does not copy the hash's CPU
  image back to the GPU. Optional chain hashing can add another D2H traversal.
- Old backing, computed replacement and staged replacement may coexist, plus
  DAG intermediates. The bounded executor retains intermediate values until its
  return. The patch also clones the whole live activation, even for one position.
- Small vectors emphasize fixed RPC/validation/synchronization/publication cost;
  large updates emphasize additional copies. These are source-derived cost
  predictions, **not measured latency, peak memory or a numerical ratio**.
- Current patching is replacement, not addition to the live activation. Capture
  and patch on the same module in one pass are refused. True live steering needs
  a different consumer or recipient capture plus another forward. The CAA paper
  concerns additive steering on Llama 2; its quality is not inherited here.
  [Rimsky et al., ACL 2024](https://aclanthology.org/2024.acl-long.828/).

## Selection rule and non-escalation

The strong proposition was that transformed state removes a consequential
application-specific systems responsibility through Djinn's common boundary.
The source-derived serial tensor-table construction would supply the required history
without an identified nontrivial new mechanism. That is enough to **decline
funding** this candidate under §14.29, but not to claim empirically equal effort,
latency, quality or all failure guarantees. Relative to the closed static
per-case analysis, this sweep adds a pure transform and mutable working result,
but no established new task-required cross-request or cross-case lifetime.
Different mechanism composition is not consequential application-value evidence.

No comparative prototype, application CPU qualification, A40 campaign, new
adapter or general runtime rewrite is selected. A general safe client-authored
DAG/trust-domain proposition is different from this fixed-operation PoC; it is
OUT_OF_SCOPE, not a silent fallback. Existing C1 mechanics survive; strong
C2/C3 value remains unestablished. Transparency wording and future analyzer work
cannot change that evidence.

## Bounded diagnostic reproduction (known findings)

`probe_composition_seams.py --out <fresh-directory>` snapshots executed source
using the existing continuation evidence helper, then runs tiny CPU probes:

1. Actual capture hook/store plus actual frontend `_settle`; adoption transport
   is replaced by a signature-bound observer (no network or lease claim).
   Compare one and two forwards, then try the actual version-checked store borrow.
2. Raise before versus after the capture module. Observe retained entries and
   removed hooks, then explicitly close the owner and verify zero entries.
3. AST-load the **actual** state-program request-handler body. Stub compute with
   a bounded event-wait thread and stub store/session/executor authority. Use the
   real GPU guard, without GPU work; compare normal completion and cancellation.
   Observe whether another guard can enter before that worker finishes. Always
   release the worker and observe completion; `asyncio.run` shuts down the default
   executor before the capture is written. This does not exercise the socket or CUDA.

The reducer reports observations and whether the three known gaps reproduced;
exit 0 means the diagnostic and its controls ran, **not** runtime correctness.
Missing fields, broken controls or missing reproduction fail this diagnostic
confirmation. Unit mutations must change those conclusions. Repairs at the
observed seams should stop confirming the corresponding findings. A repair
inside the stubbed adoption/authority layer requires a revised probe; this one
cannot establish its absence or correctness.
Sources are copied before execution; failures remain sealed, not overwritten.

Do not generalize these checks to arbitrary operations/aliasing, owner-context
authentication, capture rollback in all request paths, cancellation-induced GPU
corruption or a permanent leak. Those would require separate qualifications.
