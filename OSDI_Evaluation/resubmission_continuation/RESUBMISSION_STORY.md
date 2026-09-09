# R9 manuscript handoff — working argument, not submission approval

The submitted source remains untouched in `OSDI_Paper/Texts/`. This document
separates a defensible revision from restoration of unsupported old sentences.
R9-5's final evidence and scientific recommendation must be read alongside it.

**Completed assessment:** `RESULTS_R9_20260907.md` recommends NARROW. The public
oversized operation is qualified, but the capable worker is faster at every
measured cut. This is a candidate bounded architecture argument, not a completed
strong-submission claim set or a recommendation to scale the old abstract.

**R9-E follow-up:** `RESULTS_R9E_20260907.md` keeps NARROW but materially improves
the oversized cost case. With identical weight placement, OPT's complete-operation
gap is 0.54–2.75% versus the retained stepwise worker in three descriptive blocks.
The earlier larger gap included placement policy. GPT-2's explicit Text cap fixes
most of its avoidable footprint, not its substantial short-operation overhead.
This strengthens the bounded architecture candidate, not a novelty or superiority
claim. The worker shares the optimized ring backend, so its capabilities are not
by themselves proof of prior art for that shared implementation.

## Thesis to evaluate

A GPU service can retain a session's analysis continuation independently of
weight residency, and use the continuation's required execution region to
schedule only the corresponding weights. The design question is whether this
is a useful reusable boundary at acceptable complete-operation cost, given an
equally capable retained-state worker—not whether prefix skipping is new.

This is a bounded architectural hypothesis. It does not assert that other
systems cannot retain activations, skip modules, bundle interventions or offload
weights. NNsight's remote sessions and skip interface constrain those claims
(primary-source links are in `C3_REUSE_ASSESSMENT.md`). R9's specialized worker
receives the same optimized ring backend and may use more of the common GPU
budget. An implementation gap in an incumbent is not a novelty proof.

## Architecture the current prototype can describe

1. A GPU-free client declares a pinned model and sends an ordinary execution or
   a supported capture/resume request through the same registration and transport.
2. The existing worker serializes admitted GPU work. Shared model identity and
   weight placement are separate from owner-private continuation records.
3. A named eager-model adapter captures an immutable hidden state and the actual
   downstream call context. It publishes handles only after a successful full
   execution. Each intervention borrows the original state and edits a working
   copy, rather than consuming or overwriting the checkpoint.
4. An ordered full/suffix region drives pass initialization, slot assignment,
   binding and bounded prefetch. Ring dependencies survive changes of region
   and intervening full executions. Normalization, projections and tied aliases
   belong to the region; transformer block indices alone are insufficient.
5. Explicit phase and close operations use existing service infrastructure.
   Generation/KV remains a second state use with specialized physical backing;
   there is no claim that the two stores form one atomic allocator or lifetime.

Named GPT-2/Llama/OPT adapters are acceptable prototype scope, but must be named
as such. The contribution cannot be presented as automatic classification of
arbitrary PyTorch operators. Controlled explicit lifetimes, one unpadded sequence,
immutable weights, eager inference and serialized GPU work are declared limits.

## What changed from the submitted paper

| Original element | Revision disposition |
|---|---|
| Remote stateful GPU service / Tensor Process idea | Retain, specified as an executable bounded contract rather than universal transparent remoting |
| Text/Data/temporary lifetime distinction | Retain declared roles and actual consumers; distinguish inferred metadata from supplied semantics |
| Automatic SRG/refcount classification | Do not restore from named adapters or a zero-node runtime path |
| White-box breakpoint analysis | Improve to immutable repeated recipient continuation, independent full-output oracle and equal-operation retained/bundled competitors |
| Larger-than-HBM execution | Retain separately qualified capacity evidence; new oversized continuation closes a composition gap, not every historical hardware claim |
| Idle-state placement | Retain observed physical lifecycle; omit useful-density/throughput superiority without a competing-demand result |
| Multi-model switching and 80-versus-48 headline | Not restored by this campaign; require their own equal-caching and completed-work evidence if selected |
| Generality or lower application effort | Use the shared/specialized responsibility map and measured cost; no SLOC-only claim and no assumption a simpler worker is invalid |

These are genuine improvements to the artifact and evaluation. They do not prove
whether an unavailable old branch produced a particular cloud result, and they
do not retroactively validate or erase that result.

## Evaluation structure

| Question | Evidence / comparator | Allowed conclusion |
|---|---|---|
| Does the contract return the intended result and preserve ownership? | Independent full-forward references; repeated public lifecycle; negative controls; tiny adapter/slot/failure matrix | Correctness within the frozen operation and configurations |
| Does the descriptor change executed work and transfers? | Observed block visits and completed copy submissions; resident-prefix and streamed-prefix cuts | Region/lifetime mechanism is causal, not decorative |
| Is the intervention nontrivial and useful in the chosen analysis? | All 16 source-order IOI cases, identity and two donor updates, effects at all cuts | Bounded analysis demonstration; not a new interpretability method or broad task benchmark |
| What does reuse save? | Same-placement retained versus full-forward recomputation worker | Mechanism benefit available to both systems |
| What does Djinn cost relative to a capable alternative? | GPU-free retained stepwise and bundled workers under the same resource ceiling | Complete-operation cost, including policy/resource effects; not pure RPC tax in the oversized case |
| How much did placement policy contribute? | R9-E legacy plus identical 37-GiB ring/block placement and small-model capped control | Most of the observed oversized gap is removed; report residual complete-service cost and reduced private-state headroom, not optimality |
| Does the model exceed physical device memory? | OPT-30B public lifecycle on the A40 with independent offloaded oracle | Oversized execution at this point; no larger-model/hardware extrapolation |
| Is there meaningful cross-workflow infrastructure reuse? | Source responsibility map plus existing KV public-path regression on the combined build | Shared infrastructure and explicit specialized obligations; not automatic universality |
| Is useful session capacity improved? | Not selected for the small-state fixture | No such claim from parking or two sessions merely fitting |

The three-block R9-5 pilot is descriptive. A selected principal result needs the
plan's fresh confirmation/precision review before promotion to a headline.
Do not divide an effect by replicate spread and call that statistical evidence.
Do not substitute the explanatory recomputation arm for the capable baseline.
The bundled worker coalesces requests but still executes interventions separately.
Intervention batching is a further legitimate known-in-advance alternative,
not measured here. Do not call the selected worker an optimal or exhaustively
tuned incumbent, or use Djinn's batch-one contract to dismiss that alternative.

## Structure of a revised manuscript, if the scientific decision supports it

- Motivation: one concrete repeated-analysis operation and its custody/weight
  scheduling needs; avoid blanket statements about stateless serving systems.
- Contract and design: separate state identity/lifetime from placement and the
  required execution region; identify existing mechanisms versus new integration.
- Prototype: named adapters and reused runtime boundaries; explicit limitations
  instead of a production-completeness claim.
- Evaluation: the questions above, all cuts, full episode costs, actual bytes,
  strong retained/bundled comparison, adverse results and resource accounting.
- Discussion: what is shared with KV, what remains specialized, what prior art
  already provides, and which original claims were narrowed or not selected.

No venue tier or acceptance prediction follows. A valid mechanism with a slower
capable-worker comparison can justify a narrower artifact/abstraction argument,
but does not by itself establish a strong systems contribution. The final R9-5
recommendation must say which argument, if any, the measurements support before
cloud experiments are funded or the old abstract is rewritten.
