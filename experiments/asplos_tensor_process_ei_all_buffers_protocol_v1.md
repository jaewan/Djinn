# Tensor Process EI-all-buffers closeout protocol v1

**Date:** 2026-08-21  
**Depends on:** B4 AdaBN campaign
`experiments/asplos_tensor_process_b4_adabn_campaign_protocol_v1.md`;
expert review
`experiments/asplos_tensor_process_expert_review_all_buffers_v1.md`.  
**Status:** frozen before the run as an untracked working file. **Not a paper
result. Not two-host. Not a model hunt. Not a sealed experiment.**
**Label:** `LOCAL_LOOPBACK`

Git history does not independently prove this protocol preceded the run.
Treat the matching results as an internally confirmatory closeout. Rerun under
a committed protocol only if a paper must cite the arm.

Purpose: close the AdaBN capacity/novelty claim against the **competent**
hand-written partition, not against clone-all-weights or `requires_grad` only.

This protocol does not retcon B2/B4. B4 remains a correct demonstration that
`requires_grad` is unsafe. This run asks whether compiler-derived `BUFFER_MUTATION`
is necessary given:

```text
D = {named buffers} ∪ {parameters with requires_grad}
```

The CPU census predicted unique `D` delta 0 on this construction. That census
was taken after B4 and is **not** this confirmatory result. This run is.

## Pinned program (same as B4)

Wide-ResNet-101-2, `weights=None`, seed `20260821`, `train()`, all parameters
`requires_grad=False`, 10-way `fc` trainable, batch 2 × `3×224×224`, A40 under
`flock`. Isolation: 4 interleaved steps, mean shifts `+2.5` / `−2.5`.

## Arms

| arm | writable set | how D is obtained |
|---|---|---|
| Djinn | certificate | production capsule (reference) |
| EI-all-buffers | trainable ∪ **all** `named_buffers()` | **no** `certificate.d_groups`, **no** export |
| EI-trainable | `requires_grad` only | control; expected unsafe |

`functional_call` is an optional implementation of EI-all-buffers, not a second
hypothesis. **This run omits it.** The EI arm uses the existing
`ExplicitTensorProcessArm` install path with `writable_policy="all_buffers"`.

## Endpoints

1. Isolation vs isolated native B (all BN names): Djinn and EI-all-buffers
   **match**; EI-trainable **differs**.
2. Unique `D_bytes` / `R_bytes` / `d_names` set equality Djinn vs EI-all-buffers.
3. BN storage tokens distinct across sessions for Djinn and EI-all-buffers.
4. Adapter: EI-all-buffers must not import capsule mutation targets.

## Decision (exactly one)

- `ALL_BUFFERS_TIE` — isolation matches native; `D_bytes` equal; `d_names`
  equal as sets (up to naming). AdaBN capacity novelty **closed**.
- `ALL_BUFFERS_D_DELTA` — isolation holds but unique D differs. Record the
  byte delta; do not call it a paper win without a frozen census.
- `STOP_ISOLATION` — Djinn or EI-all-buffers diverges from native B.
- `EI_TRAINABLE_SAFE` — control failed (requires_grad did not corrupt). Recheck.

## Non-goals

40 GiB clone hunt, two-host, PT2E, new models, latency vs EI TCP, paper submit.
Do not search for a codebook buffer in this run.

## After this run

AdaBN remains a **correctness fixture** (`requires_grad` is insufficient).
It is not a uniqueness/capacity application vs a competent baseline.
Effect-opportunity census, if any, is a **separate** frozen protocol.
