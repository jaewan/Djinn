# Complete managed head-intervention feasibility contract

Status: candidate contract and static inventory, not implemented managed execution.
The existing complete native episode and CUDA-target capture are separate probes.
The current projection benchmark is neither of them.

## Hypothesis and stop rule

Independent GPU-free clients can share immutable model/donor backing while
constructing useful intervention computations, without new worker application
endpoints for each composition. This tests framework flexibility plus model
sharing. It does not motivate parking 540 KiB per-case state or claim unique
capacity over centralized native. If a capable generic centralized control already
supplies the same composition/lifetime contract at lower cost, report convergence
and revise the differentiation claim.

## Fixed workflow and assets

Use the pinned local GPT-2 FP32/eager/no-KV revision and development case0 from
`head_episode.py` and `head_patching_protocol.json`. Client performs:

1. Capture clean donor and corrupt recipient, retaining the required logical roots.
2. Explore all 144 single-head interventions; receive two answer logits per head.
3. Rank signed effects on the client, with lexicographic tie-breaking; bind selected
   top-three sites to the returned score digest.
4. Execute the new composite and observe answer logits; retain full last-position
   logits for the numerical oracle outside primary latency when not an application
   output. Both arms must use identical timed outputs.
5. Close; surviving clients remain usable and all released private backing drains.

Preserve the existing native oracle: predeclared rtol=1e-4/atol=1e-5 for batched
single-head scores; exact full composite logits where the existing native control
establishes exactness. No tolerance relaxation after inspecting results. Revalidate
selection and originals. Capture, exploration, client decision, composite and close
are separately timed; complete episode includes cleanup. Report onboarding,
capture/compiler warmup and steady execution separately, with actual reuse counts.
The earlier 100 ms / 20 ms budgets apply to the projection slice, not automatically
to the entire 144-intervention workflow. Freeze a complete-workflow cost target
using native complete timings before a comparative acquisition.

Allow central native shared model state, persistent sessions, generic tensor
compositions, efficient batching, prefix reuse or recomputation, and overlap if
safe. Do not force the native reference's inefficient full-prefix recomputation
or layer-only batching on the comparator. Native in-process is a lower bound.
Same model/case, outputs, placement permissions and resource limits in both arms.
No artificial think time; do not extrapolate a parking gain from tiny retained
records. Record real state lifetimes and reconstructibility first.

## Static inventory and integration feasibility gate

Run `inventory_managed_application.py` against frozen capture_v9 graphs. Current
result: 172 explicit model state tensors, 160 float32 and 12 bool; 510,342,192
logical bytes (not deduplicated physical memory). Capture has 780 ATen calls and
111 tuple accesses; composite 728 and 111. Both use 17 currently unadmitted ATen
kinds. The 32-op profile would require at least 25/23 groups even if all operators
were admitted; these arithmetic bounds are not valid partition plans.

| Gap | Required decision and control before a port |
|---|---|
| Integer token IDs, Boolean masks/buffers, conversions | Explicit dtype-aware storage sizing, upload, view reconstruction, metadata and outputs; reject unreviewed casts. No global float32 substitution. |
| Embedding, layer norm, softmax, bmm/addmm, pointwise nonlinearities | Reviewed schemas, meta inference, native numerics, alias/effect and workspace tests; decompositions may change kernel selection/numerics. |
| Tuple-valued outputs and getitem | Typed result references; tuple access is not an arbitrary Python operation. No probe JSON interpreter on the public worker. |
| Expand/permute/split/unsqueeze and private copy_ | Alias geometry, internal overlap and immutable-input-write refusal, including views. |
| 487 MiB logical state vs 16 MiB default / 512 MiB hard session ceiling | Actual unique backing and peak liveness census; raising limits is not a fit proof. Include activations, outputs, copies, workspaces and host ownership. |
| 780-node capture vs 32-node groups | Evaluate generic block/region boundary before expanding limits. Avoid dozens of intermediate publication/fence boundaries by default. |
| Target-aware capture vs CPU-advertised remote wrappers | Explicit supported frontend adapter; no global device lie or post-hoc rewriting of CPU literals. |
| Hooks and Python effects | Capture tensor effects into explicit roots; external dictionary updates and hook registration stay outside replay. |
| Chosen composite changes across clients | Guard/rebuild or parameterize selected sites; do not reuse the fixed-site probe as if it covers arbitrary selection. |

The next implementation unit is one bounded transformer block with explicit model
state and typed inputs, followed by a composition across two blocks. Before coding,
write its admitted schemas, memory/alias contract and reuse decision (see
`docs/COMPILER_REUSE_CENSUS_20260921.md`). Gate: exact native outputs, explicit state
rebinding across restore, no input mutations, bounded temporary peaks, and useful
complete block latency. It is an integration feasibility probe, not a new serving
endpoint or an immediate commitment to implement the full transformer.

## Held-out client compositions after implementation freeze

Freeze implementations first; then evaluate independently specified useful donor
mixtures, alternative client-selected head sets and selected observation trees
within the admitted contract. Predeclare fixtures and selection rules before
running; distinguish compositional changes from merely new tensor values. Record
client changes, worker code changes/redeployments, refusals, outputs, cold/warm
latency and retained physical memory. Permit equivalent generic capabilities in
the central baseline. No claim from LOC alone or tailored unsupported baselines.

## Sharing/cross-host gate after complete local qualification

Reuse existing driver/worker launchers with source/configuration hashes and equal
onboarding. Independent native, capable central native and Djinn receive the same
outputs and host/GPU budgets. Measure several active fractions and actual client
arrival patterns, repeated lifetimes, survivor closure, cancellation and slow
consumers. Report useful completions, fairness, queue/service/delivery, transferred
bytes, allocator/process GPU memory, pinned bytes and host RSS. Select N from
measured physical fit, not replicated tiny private states. Existing cross-host
synthetic results do not automatically qualify this new application path.
