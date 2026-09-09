# Gate 4 — ResNet-18 Text sharing protocol v1

**Date:** 2026-08-21  
**Branch:** `session/asplos-nnsight-defeater-20260818`  
**Status:** prospective plant protocol. **Not a paper result.**

Design-plan item 4: multi-session physical Text sharing and `R + 2ND + W` on the pinned real application (frozen torchvision ResNet-18, trainable `fc`, batch `(2, 3, 64, 64)`). This gate is mechanism correctness on production `TensorProcessRuntime`, not an SLO, capacity claim, or equal-information baseline.

## Non-goals

- Ray / Jupyter / two-host
- Second model family
- Capacity / SLO / wall-clock timing
- Persistent `0x1F` TCP or TP-vs-TP overlap
- Dropping `_ReadOnlyStorageBarrier` to admit CUDA graphs
- Weakening plant-1 / oracle tolerances (`rtol=1e-7`, `atol=1e-8`)

## Preconditions

- Vertical-slice plants 1–18 remain green on CPU (plant 16 skipped without CUDA).
- Tiny CUDA production execute vs `_native_step` matches for 4 steps at the frozen tolerances, whether the per-D-slot CUDA graph was accepted or fail-closed to certified FX eager.
- `nvidia-smi` shows the A40 idle before CUDA plants.

## Plants

### Gate 4A — ResNet-18 two-step execute oracle

In-process `TensorProcessRuntime` on `cuda:0`:

1. `deploy_module` of frozen ResNet-18 + trainable `fc`.
2. `create_session` / `accept_epoch` / `adopt`.
3. Two `execute` steps versus a native module shadow at `rtol=1e-7`, `atol=1e-8`.
4. Ping-pong means those two steps are first visits to each D slot (capture or fail-closed eager). A later same-slot `cuda_graph_replay` must still match when exercised (Tiny 4-step plant); do not loosen tolerances.

### Gate 4B — N-session unique-token inventory

Same certificate, N in `{1, 2, 4}` sessions on one worker generation:

- `physical_inventory()["unique_text_tokens"]` is invariant in N (shared Text; does not grow with sessions)
- `physical_state_bytes == R_bytes + 2 * N * D_bytes` (construction seed not counted as steady state)
- `W_bytes` from the existing peak-allocator delta is reported separately on execute receipts; it is not folded into `physical_state_bytes`

## Executor note

CUDA graphs are an optional certified accelerator behind the same Text barrier. Acceptance requires barrier-eager capturable warmup and a post-capture restore+replay whose loss matches at `rtol=1e-7`, `atol=1e-8`. Mismatch or `RuntimeError` marks that D slot non-graph forever and publishes certified FX eager. Gate 4 runs on whichever executor survived. Capture-context D mutations are not published; the certifying restore+replay is.
