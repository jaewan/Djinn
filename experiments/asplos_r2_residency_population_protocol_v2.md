# R2 immutable-residency population protocol v2

Status: **prospectively frozen before v2 phase extraction, reduction or outcomes**

Date: 2026-08-19

V2 corrects the load-bearing defects recorded in
`experiments/asplos_r2_residency_population_results_v1.md`. It does not edit or
reinterpret the sealed v1 artifact. It reuses the already frozen 18-lineage frame
and the Q1/Q3 and P thresholds, while replacing asymmetric Q2 and the hard-coded
reducer.

## 1. Scope and non-claims

Question: does this public-reference frame contain a broad population with a
natural, public-module phase structure that creates a material immutable-residency
opportunity?

This remains an opportunity screen, not a deployment census, a safe-packing result,
or a Djinn comparison. A v2 `PASS_P` authorizes only operator gate O and semantic
gate S. It does not authorize ring implementation or R3.

## 2. Frozen frame and inputs

The frame is exactly
`experiments/asplos_r2_residency_population_frame_v1.json`; no entry may be added,
removed or replaced. Use the pinned revisions and declared/default execution dtype.

Each executable entry receives three valid nonzero deterministic inputs or modes
using seeds 2026081901, 2026081902 and 2026081903. Shape/mode choices remain those
already recorded by v1. Zeros are forbidden in v2 because they can suppress
data-dependent routing. If a model requires a canonical fixed padded shape, vary
batch or content rather than violating the interface.

## 3. Architecture-neutral public phase frontier

Apply this identical algorithm to every `torch.nn.Module`, without model-name or
domain branches:

1. At the current module, enumerate immediate named children whose recursive
   parameters or persistent buffers contain at least one post-load immutable
   storage.
2. Compute each child's unique-storage bytes and the current module's complete
   immutable-storage set.
3. If exactly one child owns at least 90% of current bytes, descend through that
   child and classify every storage outside it as always-resident overhead. Repeat.
4. Otherwise stop. The storage-bearing immediate children at this first
   non-dominated frontier are the candidate public phases. Direct storages and any
   storage referenced by more than one candidate are always-resident overhead.
5. Fewer than two candidates means Q2 is false, not unavailable.

For non-`nn.Module` public pipelines, apply the same frontier to their immediate
public `nn.Module` components sorted by public component name. No domain receives a
handwritten decomposition.

The frozen 90% threshold defines wrappers rather than opportunity: a small task head
must not prevent reaching an encoder/decoder or stage frontier. It may not be tuned
after any v2 frontier is printed.

## 4. Temporal and accounting validation

For every input/mode, record pre/post call indices for each candidate using module
hooks. A frontier is phase-valid only when:

- every candidate executes at least once;
- candidate intervals are properly sequential or repeated but never overlap;
- every post-load immutable storage belongs to exactly one candidate or the
  always-resident set;
- storages shared by candidates are moved to always-resident;
- runtime-created storages never enter immutable bytes; and
- the same frontier names and storage partition hold across all three inputs.

Let `phase_bytes = always_resident + max(candidate_unique_bytes)`. The v2 Q2
opportunity is true only when the frontier is phase-valid,
`phase_bytes <= 0.75 * total_immutable_bytes`, and the A40 immutable-only packing
floor increases by at least one. This is explicitly an optimistic immutable-only
opportunity; it is never called safe packing because activations, workspaces,
allocator reservation, fragmentation and transfer are excluded.

Q1 and Q3 retain v1 thresholds. Q3 uses post-load immutable storages invoked under
the three nonzero inputs and requires both 25% relative variation and 10% of A40
absolute variation.

## 5. Required per-entry fields

Every final row includes:

- exact model/revision/runtime identity;
- Q1/Q2/Q3 and their underlying byte quantities;
- public phase frontier, always-resident bytes and temporal validation;
- typed unavailable reason, never silent exclusion;
- named strongest incumbent category;
- compile/capture outcome using `torch._dynamo.explain` with the first valid input
  where applicable: graph count, graph-break count and typed failure; and
- whether the entry was part of v1's physical six-model validation subset.

Incumbent categories are assigned before outcomes:

- Diffusers pipeline: Diffusers model/sequential/group offload plus whole-pipeline
  LRU;
- other Hugging Face module: Accelerate/device-map or explicit public-module offload
  plus whole-model LRU;
- Torchvision module: explicit public-module offload plus whole-model LRU.

## 6. Mechanically computed population gate P

The reducer derives, rather than receives, the verdict:

- `PASS_P` iff at least 6 of 18 qualify by Q1/Q2/Q3, qualifiers span at least three
  domains and three maintainers, at least four qualifiers are non-diffusion, at
  least 6 entries have valid active measurements, and no more than 6 are
  unavailable;
- `INDETERMINATE_P` iff more than 6 are unavailable, any final row is missing a
  required field, any non-vacuity plant fails, or the frozen frame/result identity
  is incomplete;
- otherwise `DEFER_P`.

The reducer must pass planted synthetic tables for each of `PASS_P`, `DEFER_P` and
`INDETERMINATE_P`, including boundary cases 6/18 and 7 unavailable. No literal final
verdict may occur in the production reducer outside the rule implementation and
tests.

## 7. Stop rule and interpretation

- `DEFER_P`: R2 stays deferred; do not run S/O or implement.
- `INDETERMINATE_P`: R2 stays deferred; repair requires a new version or a correction
  authorized before rereading outcomes.
- `PASS_P`: the public-reference opportunity premise survives. Do not implement;
  next obtain operator evidence O and freeze S against the incumbent categories.

Even if v2 passes because public components expose phase locality, that result can
weaken Djinn's semantic differential: the strongest explicit/manual baseline sees
the same components. The paper may not treat `PASS_P` as a Djinn win.
