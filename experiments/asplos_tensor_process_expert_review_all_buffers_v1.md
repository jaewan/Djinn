# Expert review — all-buffers baseline vs AdaBN B4

**Date:** 2026-08-21  
**Status:** thought-experiment validation. **Not a paper result. Not a new campaign.**  
**Question:** is the assessment that EI-all-buffers is the missing strongest baseline, and that it likely ties Djinn on AdaBN WRN, scientifically correct?

## Measurement on the chosen application

Frozen B4 construction, CPU unique-storage census, seed `20260821`,
`wide_resnet101_2(weights=None)`, all parameters frozen, 10-way `fc` trainable,
`train()`:

| Quantity | Unique bytes | Count |
|---|---:|---:|
| Frozen parameters (R candidates) | 487.6 MiB | 312 tensors |
| Trainable `fc` | 80.0 KiB | 2 |
| All registered buffers | 539.3 KiB | 312 |
| BN mutating buffers (`running_*` / `num_batches_tracked`) | 539.3 KiB | 312 |
| Other buffers | **0** | **0** |
| `D` = trainable ∪ all buffers | **619.4 KiB** | |
| `D` = trainable ∪ BN mutations (Djinn / B4) | **619.4 KiB** | |
| **Delta** | **0** | |

Same delta 0 on ResNet-50 and ResNet-18 under the same construction (informal
sanity, not a frozen census). On this CNN family, every buffer is a train-mode
BN statistic. `named_buffers()` plus `requires_grad` **reproduces Djinn’s
writable set exactly**, with no decomposed graph.

## Thought experiments

**T1. AdaBN WRN, all-buffers private.** Isolation of BN is correct. Shared
Text is frozen conv + frozen BN affine (parameters, not buffers). Private
bytes match B4’s 619 KiB. Capacity slope matches Djinn. Compiler derivation
adds no packing. **Ties.**

**T2. Same trunk, `eval()`.** Djinn puts BN on Text (B3: `mutation_witness=absent`).
All-buffers still privatizes 539 KiB of now-immutable stats. Difference at
N=87 is ~2 × 87 × 539 KiB ≈ 91 MiB. Not a 40 GiB bind. Derivation is
semantically righter (share pretrained stats) and capacity-irrelevant here.

**T3. `torch.func.functional_call`.** Implements T1 with documented param/buffer
replacement. Same D. Not a second scientific hypothesis; it is T1’s
implementation.

**T4. Large non-mutating buffer (positional table, frozen codebook).**
All-buffers over-privatizes; Djinn shares if the traced forward does not
write. That is the only capacity-shaped residue vs this baseline. **It is not
the AdaBN application.** A census that hunts for such models after seeing
this paragraph would be retcon.

**T5. Mutation outside `forward` (typical EMA).** Djinn misses it
(`C0_NOT_IN_GRAPH` class). All-buffers privatizes the buffer anyway. The
conservative policy can be *safer*. Derivation is not a free win.

## Implementation claims in the assessment, checked

| Claim | Verdict |
|---|---|
| A1 clones unique R bytes per execute (~476 MiB) | **True.** `_snapshot_r_bytes` clones group representatives. |
| Text not reclaimed when last session closes | **True.** `_release_session` discards the session from `shared.sessions` and does not pop `_text` / `_programs`. |
| `expected_steady_bytes = ΣR + 2 N ΣD` is single-program | **True.** `physical_inventory` sums all programs’ R/D then multiplies by total sessions. Token inventory is the trustworthy number; B4 was one program. |
| Enforcement is certify + post-step byte compare / rollback | **True.** CUDA-graph replay skips Python barriers; A1 is after compute. |
| Capacity ≠ throughput; GPU work is serialized on the server path | **Directionally true.** Production `tensor_process_*` sits under `gpu_execution_guard`. B4 harness is in-process per-`graph.lock`, still not a concurrent-GPU demonstration. |
| AdaBN campaign is a scaled fixture (random WRN, synthetic shifts, no accuracy) | **True.** Phase 0 is a named byte-gap, not an adaptation oracle. |
| B3/B4/C0 protocols untracked | **True.** `git status` shows those files `??`. Chronological freeze is not in repository history. |
| EI-cert portability: novelty must live in certificate generation | **True.** B4 Phase 0 `PORTABILITY_TIE`. |

## Panel consensus

The assessment is **correct on the decisive gate**. Do not run two-host next.
Do not optimize Djinn next. Implement EI-all-buffers (and optionally
`functional_call`) on the **existing** AdaBN fixture and compare isolation
bytes and D bytes. The WRN census already predicts a tie. If that tie
confirms, AdaBN cannot carry an ASPLOS uniqueness claim. The architecture
(paired export, transactions, replay) remains a strong prototype.

A prospective buffer census across a frozen model population is the
follow-on *only if* one is willing to change applications. It must be frozen
before looking at deltas. It must not be used to rescue AdaBN.
