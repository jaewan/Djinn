# Tensor Process EI-all-buffers closeout results v1

**Date:** 2026-08-21 (A40 run 2026-08-22 05:33–05:34 UTC)  
**Protocol:** `experiments/asplos_tensor_process_ei_all_buffers_protocol_v1.md`
(frozen before the run)  
**Harness:** `experiments/tp/ei_all_buffers.py`  
**Artifacts:** `artifacts/asplos/tp_ei_all_buffers_20260821/`  
**Label:** `LOCAL_LOOPBACK`  
**Not a paper result. Not two-host.** `functional_call` omitted (same D policy).

Device: NVIDIA A40, idle at start and end (1 MiB, 0% util), `flock` on
`host-performance.lock` + `gpu0-a40.lock`. Same B4 AdaBN WRN construction:
Wide-ResNet-101-2, `weights=None`, seed `20260821`, `train()`, frozen except
10-way `fc`, batch 2 × `3×224×224`.

## Decision

**`ALL_BUFFERS_TIE`**

AdaBN’s compiler-derived capacity/novelty claim is **closed**. Privatizing
`named_buffers() ∪ requires_grad` reproduces Djinn’s partition, isolation, and
shared-state slope on this fixture without `torch.export` or
`certificate.d_groups`.

AdaBN remains a **correctness fixture** (`requires_grad` is unsafe). It is not
a uniqueness or density application versus a competent baseline.

## Provenance (not sealed)

This closeout is **internally confirmatory**, not a claim-bearing sealed
experiment. At run time the protocol, harness, results and artifacts were
untracked; git history therefore cannot show that the protocol commit preceded
the run. Do not describe this directory as sealed. Do not add a post-hoc
manifest that pretends otherwise.

Preserve the files as development evidence. **Rerun only if a paper needs to
cite this formally**, after committing the protocol and harness and executing
under that commit. The research conclusion (zero-byte equality on this
construction) is structural and does not depend on sealing.

The four JSON files under `artifacts/asplos/tp_ei_all_buffers_20260821/` are
the run record. Hashes in `PRESERVATION.md` were computed at preservation
commit time and do not establish prospective freeze.

## Census

| Quantity | Djinn | EI-all-buffers | Delta |
|---|---:|---:|---:|
| `D` names | 314 | 314 | 0 (set-equal to policy) |
| Unique `D` | 634216 B (619.4 KiB) | 634216 B | **0** |
| Unique `R` | 499350784 B (476.22 MiB) | 499350784 B | **0** |

Policy label on the EI arm: `all-buffers-policy` (not a certificate digest).

## Isolation (4 interleaved steps, shifts +2.5 / −2.5)

| Arm | BN tokens A vs B | Bytes vs isolated native B | `bn1.num_batches_tracked` live / isolated |
|---|---|---|---|
| Djinn | distinct | **match** (0 / 312) | 4 / 4 |
| EI-all-buffers | distinct | **match** (0 / 312) | 4 / 4 |
| EI-trainable | **identical** | **differ** (312 / 312) | **8 / 4** |

Witness `bn1.running_mean[0]`: Djinn and EI-all-buffers = isolated B =
`0.067136`. EI-trainable live = `0.005703`.

## Shared capacity slope (not a 40 GiB clone hunt)

| N | Djinn unique physical state | EI-all-buffers | `D` equal | formula `R+2ND` equal |
|---:|---:|---:|---|---|
| 1 | 500619216 | 500619216 | yes | yes |
| 8 | 509498240 | 509498240 | yes | yes |
| 16 | 519645696 | 519645696 | yes | yes |

CUDA allocated is slightly higher on Djinn (A1 live-R snapshot tax). That is
not a writable-set difference: unique `physical_state_bytes` matched exactly.

## What this does not close

Lifecycle, remote identity, fencing, replay, and shared Text remain real
prototype capabilities. They are not exclusive novelty versus Ray/actors on
this application. Effect-aware scheduling, finer-grained write sets, and
storage-level closure beyond module registration were **not** tested here.
