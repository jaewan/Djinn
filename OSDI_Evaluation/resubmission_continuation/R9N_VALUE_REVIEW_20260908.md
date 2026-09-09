# R9-N independent value and baseline review

2026-09-08. Read-only source/evidence review; no tests, GPU work, runtime edits,
or new literature claims. This subordinate review does not supersede master
§14.26 or promote C2/C3 acceptance.

## Decision: select the bounded oversized placement diagnostic

**Claim to test:** the already qualified reusable oversized continuation
primitive can avoid unnecessary weight traffic/placement cost while retaining
its existing ownership, immutable-original, version, park/restore and completion
semantics. This is an implementation-cost question relevant to C3, not a claim
that those semantics intrinsically save traffic or that Djinn beats NN.

The six-output OPT episode is sufficient to ask this question. It is a controlled
service operation with independently checked complete outputs and actual suffix
execution. It is not sufficient to claim useful localization, an application
speedup, or increased useful session capacity. Missing OPT task adequacy therefore
does **not** make one cost diagnostic valueless; it limits what a subsequent
positive result can establish. Do not reopen application selection merely to
measure this existing operation, and do not call its fixed synthetic interleaving
an observed external-decision workload.

The diagnostic has a concrete basis: R9-I reports Djinn tail32/one-slot copying
55.133 GiB versus informed NN tail33's 51.687 GiB per episode. At cut 27, full
donor/capture/B calls occupy 92.7% of Djinn's endpoint and explicit phase/close
calls 0.94%. These are qualifying observations, not a causal decomposition.
The baseline also has substantially lower host memory. Reconcile allocation,
aliasing, staging and actual copies before selecting a repair. Keep common total
memory limits and required private-state working space; a larger ring or hidden
headroom reduction is not an optimization proof.

## Followed implementation and capable counterfactual

| Required responsibility | Djinn path | Existing informed NN/Accelerate path |
|---|---|---|
| Capture and return the original full output | `ContinuationExecutor._capture` encodes the retained hidden state and suffix context into existing persistent backing | `nnsight_qualification.capture` uses real `.trace`, saves the chosen block output and logits; wrapper retains an immutable CPU clone |
| Owner-private independent later reuse | `_get` validates owner, role, fingerprint, model object and adapter signature; store borrows expected versions | `nnsight_backend.Service.execute` indexes checkpoint/donor dictionaries by owner and handle/cut in a single fixed-model serialized worker |
| Restore without prefix recompute | Restore selected members, clone admitted working state, enter the named suffix execution region | Copy the retained original to the device, patch the copy and use actual NNsight `.skip` on prefix blocks |
| Park and close safely within the selected operation | Existing phase dispatch, physical store transitions, borrow-completion events, fenced owner close | Originals are already CPU-resident; restore is charged to resume and full logits are copied to CPU before the serialized call returns; close deletes owner entries |
| Oversized placement | Existing ring and execution-region consumers; qualified tail32/one-slot profile | Accelerate explicit tail33 map, pinned host weight map and qualified no-clear policy; no Djinn engine imports |
| Additional analysis producer | Residual and head producers share the actual store, owner metadata, admission and executor; specialized head capture/patch adapter remains | Head service supplies another specialized capture/patch implementation with owner-indexed state; current residual/head wrappers do not share one implemented lifecycle abstraction |

Sources: `djinn/server/continuation_executor.py:198-324`,
`djinn/server/persistent_state_store.py:326-434`, `nnsight_backend.py:32-100`,
`nnsight_qualification.py:44-64`, `residency_nnsight_backend.py:12-42`,
`attribution_policy.py`, `head_nnsight_backend.py`, and the completed
`R9J_C3_REUSE_ASSESSMENT.md` responsibility map.

This is a capable custom composition, not unmodified hosted NDIF. Its custom
pinning, placement and socket/state wrapper must be disclosed, not removed.
Equal semantic responsibilities do not require equal algorithms or machinery:
an immutable dictionary in a single-model serialized process need not implement
Djinn's general version/CAS/event protocol to satisfy the present legal history.
Conversely, the current comparison does not qualify the wrapper against every
concurrent publication, model replacement or cancellation case supported by
Djinn. Do not claim equivalence of unexercised contracts or demand extra baseline
machinery solely to make its timing worse.

The static known-in-advance application has cheaper legal alternatives already
recorded: reuse identity/B results, share captures and batch interventions. Keep
them visible. The six-output lifecycle endpoint measures its stated requests,
not the minimum cost of that analysis. Genuinely unknown later input prevents
advance computation in both systems; it does not itself favor Djinn.

## What remains missing for C3

The favorable fact is **real reuse of named responsibilities**, including an
executed old/new-producer isolation test on the same store. It is not just shared
API spelling. The unfavorable facts are that substantial model-specific adapters
remain, KV has separate physical backing, and the informed incumbent already
implements the selected operation at lower observed complete and host-memory
cost. The current wrapper's duplicated residual/head dictionaries are a source
observation, not evidence that factoring them would be difficult.

A comparative integration claim still needs an honest incremental-change map for
both systems from a pinned starting interface to the same second consumer, with
the same required lifecycle tests. Count model-specific algorithm work separately
from transport, ownership, placement, admission and completion. Existing source
and qualification evidence can ground this map; file length, historical elapsed
development time and Djinn's larger feature inventory cannot substitute for it.
Do not build a new general incumbent framework solely to manufacture this number.

## Losing outcome and next decision

Proceed to at most one repair only if accounting identifies a specific removable
cost under unchanged total limits and lifecycle semantics. If it finds only an
irreducible staging/headroom tradeoff, no consequential cost, or an unresolved
attribution, close this optimization branch without a placement sweep. If a repair
works, qualify affected execution and compare the complete operation against the
same informed baseline; preserve host and startup costs as well as latency.

Even parity or a small win would be bounded cost evidence, not automatic C3 or
paper acceptance. If no material comparative integration benefit is established,
retain the implementation improvement and NARROW verdict; do not advance to
cloud/manuscript on this result alone. There is no need to prove theoretical
exclusivity before investigating a real avoidable implementation cost.
