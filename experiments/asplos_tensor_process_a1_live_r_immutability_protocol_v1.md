# Tensor Process A1 — live R immutability protocol v1

**Date:** 2026-08-21  
**Program:** `ASPLOS_SUBMISSION_PROGRAM_20260821.md` Phase A1  
**Status:** prospective corrective gate. **Not a paper result.**  
**Depends on:** A2 empty-mutation admission.

Registration still byte-compares R on a private destination slot. After
`detach_authoritative_images()`, production execute compared `tensor._version`
on R representatives. Measured 2026-08-21: train-mode BatchNorm `running_mean`
changes and `_version` stays 1; `_ReadOnlyStorageBarrier` does not see that
write. CUDA-graph replay never re-enters the barrier.

Shared R is one physical copy. Comparing two names after the fact aliases the
same storage. The live check must snapshot R bytes **before** compute.

## Change (freeze now)

1. Before compute (including CUDA-graph capture/replay), snapshot unique-storage
   bytes of every R representative group.
2. After compute and CUDA synchronize, byte-compare live R to the snapshot.
3. On mismatch: copy the snapshot back onto live R, then refuse
   `uncertified R storage` **before** CAS publication. Other sessions must not
   observe the failed write. Detection without restore is not fail-closed.
4. On any other exception after compute starts, restore R from the same
   snapshot (inactive D restore already exists).
5. Remove `_version` as the publication check. Barrier remains for
   schema-visible writes; it is not sufficient.
6. Capsule `execute` after compaction uses the same snapshot/compare/restore
   (source and staged R are the same objects).

Overhead is one R clone per step. Report it; do not sample.

## Plants (CPU)

1. Honest Tiny execute still matches native; R tokens and R bytes unchanged.
2. After adopt, `compute_on_staged` is patched to add 1 into `backbone.weight`
   (R) after the barrier returns. Execute refuses; `backbone.weight` equals the
   pre-step snapshot; Data versions unchanged.
3. Plant 2 (omit `bn.running_mean`) still refuses at registration.

## Non-goals

Do not drop CAS or execute the decomposed graph.
Do not clone R for compute (private R during forward would hide the bug).
Do not implement A3 (worker restart) in this protocol.

## Stop

- `STOP_R_NOT_RESTORED` — refusal leaves shared Text mutated.
- `STOP_VERSION_CHECK_REMAINS` — publication still keys on `_version` only.
