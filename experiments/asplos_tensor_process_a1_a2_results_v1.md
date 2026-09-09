# Tensor Process A2 empty-mutation + A1 live R results v1

**Date:** 2026-08-21  
**Protocols:**
`experiments/asplos_tensor_process_a2_empty_mutation_protocol_v1.md`,
`experiments/asplos_tensor_process_a1_live_r_immutability_protocol_v1.md`  
**Status:** CPU plants complete. **Not a paper result.**

## A2

`SelectiveCertificate.mutation_witness` is `present` or `absent`. Empty
decomposed `BUFFER_MUTATION` is admitted; `D` is the trainable closure;
registration oracle still refuses if R bytes move.

| Plant | Result |
|---|---|
| Train Tiny | `present`; BN in D |
| Eval Tiny | `absent`; BN in R; BN bytes unchanged after one step |
| Linear-only | `absent`; R empty; execute finite |
| Frozen LayerNorm head | `absent`; `ln.weight` in R; `fc` in D |
| Empty extractor on **train** Tiny | refuses (`write to protected storage` via `num_batches_tracked` `add_` on R) |
| Omit `bn.running_mean` only | still `uncertified R storage` |

## A1

Production execute snapshots R representative bytes before compute, compares
after CUDA synchronize, restores R then refuses on mismatch. `_version` is no
longer the publication check.

Plant: post-barrier `backbone.weight.add_` on the production 0x1E path refuses
`uncertified R storage` and restores shared Text; Data versions unchanged.

## Tests

`tests/test_compiler_selective_capsule.py` and
`tests/test_tensor_process_vertical_slice.py` — 43 related CPU tests green in
the combined A1/A2 run (including existing EI/residue plants).
