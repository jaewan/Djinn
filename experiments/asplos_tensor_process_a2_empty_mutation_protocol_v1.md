# Tensor Process A2 — empty mutation-set admission protocol v1

**Date:** 2026-08-21  
**Program:** `ASPLOS_SUBMISSION_PROGRAM_20260821.md` Phase A2  
**Status:** prospective corrective gate. **Not a paper result.**  
**Branch:** `session/asplos-nnsight-defeater-20260818`

Constructor currently refuses any program whose decomposed graph has no
`BUFFER_MUTATION` outputs:

```text
decomposed graph exposes no buffer mutation; raw export is not authority
```

That heuristic was a witness that decompositions, not raw export, are in
charge. It also excludes `eval()`-mode BatchNorm trunks and LayerNorm-only
modules — the class Phase B needs. Completeness is already the registration
oracle: after one private step, every R group must be byte-equal to the source
slot. An empty mutation set is therefore admissible when that oracle holds.

## Change (freeze now)

1. `SelectiveCertificate` records `mutation_witness` as the exact string
   `present` or `absent`. `present` iff `mutation_targets` is nonempty.
   `absent` iff `mutation_targets` is empty. Any other value refuses.
2. `D` remains the alias-group closure of `mutation_targets ∪ trainable`.
   When the mutation set is empty, `D` is exactly the trainable closure.
   All remaining groups are `R`.
3. Do not widen `D` from the registration oracle. If R bytes change, refuse
   (`uncertified R storage`), including when `mutation_witness=absent`.
4. Train-mode TinyFrozenBackbone is unchanged: `mutation_witness=present`,
   BN buffers in `D`.
5. Raw export still cannot add `D`. Decomposed `BUFFER_MUTATION` remains the
   only buffer-to-D authority. Empty is a recorded fact, not a guess.

## Plants (CPU, before CUDA)

1. Train Tiny: `mutation_witness=present`; `bn.running_mean` in `D` not `R`.
2. `TinyFrozenBackbone().eval()`: admits; `mutation_witness=absent`; BN
   buffers in `R`; `D` is `fc.weight` and `fc.bias`; one execute; BN bytes
   unchanged; native-equivalent loss at frozen oracle tolerances.
3. Linear-only module (no buffers): admits; `mutation_witness=absent`; `D`
   is the trainable parameters; `R` may be empty.
4. Frozen-backbone LayerNorm head (no running stats): admits;
   `mutation_witness=absent`; LayerNorm parameters in `R`; `fc` in `D`.
5. Monkeypatch `_mutation_targets` to return `()` on **train** Tiny: still
   refuses. Empty witness does not bypass completeness. Refusal may be the
   registration oracle (`uncertified R storage`) or the schema-visible barrier
   (`write to protected storage`) if `num_batches_tracked` lands in `R` and
   updates via `add_`. Either is fail-closed incomplete D.
6. Existing plant 2 (omit `bn.running_mean` only) still refuses.

## Non-goals

Do not drop CAS, `_ReadOnlyStorageBarrier`, or execute the decomposed graph.
Do not treat `absent` as “raw export is now authority.”
Do not add a second application family beyond these plants.
Do not claim Phase B capacity.

## Stop

- `STOP_ORACLE_BYPASSED` — empty mutation set deploys when R bytes moved.
- `STOP_TRAIN_REGRESSED` — train Tiny loses BN-in-D or plant 2.
- `STOP_INVARIANT_WEAKENED` — any plant passes only by relaxing identity.
