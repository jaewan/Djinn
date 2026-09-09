# Tensor Process capacity + ack-loss goodput protocol v1

**Date:** 2026-08-21  
**Branch:** `session/asplos-nnsight-defeater-20260818`  
**Status:** prospective local campaign. **Not a paper result. Not two-host. Not an SLO.**  
**Label:** `LOCAL_LOOPBACK` (in-process CUDA worker on one A40).

This is not a reuse of the equal-information *latency* protocol
(`experiments/asplos_tensor_process_equal_information_local_protocol_v1.md`).
That protocol already showed Djinn does not beat transport-matched EI TCP on
happy-path RTT. This protocol hunts the two edges the architecture actually
predicts: physical Text sharing under rising N, and exactly-once publication
under acknowledgement loss.

Do not drop CAS, `_ReadOnlyStorageBarrier`, or execute the decomposed graph.
Do not retune sockets. Do not treat an unshared-Text win as beating
Ray-with-cache: the equal-information arm already shares Text.

## Purpose

1. **Capacity / memory slope.** Measure unique Text tokens and
   `physical_state_bytes` versus N for:
   - Djinn production runtime (shared Text, 2D per session);
   - EI explicit **shared** Text (equal-information memory control);
   - EI explicit **unshared** Text (naive N clones of R — strawman).
2. **Ack-loss retry.** After a successful worker-side publication, hide the
   ack and retry the identical request. Compare committed Data and a native
   K-step shadow. Djinn must replay. EI TCP/explicit has no request-id table
   and must apply SGD again.

## Preconditions

- Vertical-slice plants, Gate 4, and EI local plants remain green.
- A40 idle (`nvidia-smi` ~0% util) under `flock` on `gpu0-a40.lock`.
- Programs: `TinyFrozenBackbone` and pinned torchvision ResNet-18
  (trainable `fc` only). No second model family.

## Plants (before timing or OOM)

1. Shared Text: N∈{1,2,4} unique Text tokens invariant; `physical_state_bytes == R+2ND`.
2. Unshared Text: unique Text tokens grow with N; bytes ≈ `N·R + 2ND`.
3. Ack-loss retry: Djinn second call with the same `request_id` returns
   `replayed=True` and does not increment versions. EI second `execute` increments
   versions.
4. After K intended steps with a frozen ack-loss pattern, Djinn Data matches a
   native K-step shadow at `rtol=1e-7`, `atol=1e-8`. EI Data does not.

## Campaign A — capacity sweep

In-process CUDA. Adopt-only after N=4 (one execute at N=4 to keep the path live).
Record at each N in `{1,2,4,8,16,32,64,128,256,384,512,640,768}` or until:

- CUDA OOM, or
- `torch.cuda.memory_allocated` exceeds 40 GiB (leave headroom on a 46 GiB A40).

Columns (freeze now):

| Column | Definition |
|---|---|
| unique Text tokens | `physical_inventory["unique_text_tokens"]` |
| physical_state_bytes | unique Text + unique Data tokens; construction seed excluded |
| expected_shared | `R + 2ND` |
| expected_unshared | `N·R + 2ND` |
| cuda_allocated / reserved | allocator, not NVML |
| oom | true if that arm failed to adopt N |

Decision (memory, not latency):

1. If Djinn tokens grow with N → `STOP_TEXT_NOT_PHYSICAL`.
2. Else if unshared OOMs or crosses 40 GiB at some N while Djinn and EI-shared
   still fit → `SHARED_FITS_UNSHARED_FAILS`.
3. Else if unshared bytes track `N·R+2ND` and shared tracks `R+2ND` but the
   A40 never binds → `SLOPE_HOLDS_UNSHARED_DID_NOT_BIND`.
4. EI-shared must match Djinn’s token count at every N that both completed.

An unshared failure is a strawman density picture. It is not exclusivity versus
equal-information sharing.

## Campaign B — ack-loss goodput

In-process CUDA. One session. Frozen RNG. For each intended step `k = 0..K-1`:

1. Execute once with `request_id = f"step-{k}"` (Djinn) / plain execute (EI).
2. If `Random(seed).random() < ack_loss_rate`, immediately execute again with
   the **same** id / a second EI execute (client retry after a lost ack).

Defaults: Tiny `K=32`, ResNet-18 `K=8`, `ack_loss_rate=0.5`, seed `20260821`.

Columns:

| Column | Definition |
|---|---|
| intended_steps K | client-visible new steps |
| retries | extra executes from ack-loss |
| committed_version_sum | sum of logical Data versions after the loop |
| matches_native_K | Data vs native module after exactly K steps |
| extra_applies | EI (or Djinn) SGD steps minus K |
| wall_s | client wall clock of the loop |
| correct_commits_per_s | K / wall_s if matches_native_K else 0 |

Decision:

1. Djinn matches native K and extra_applies==0, EI does not →
   `DJINN_EXACTLY_ONCE_EI_DOUBLE_APPLIES`.
2. Both match native K → `PRACTICALLY_INCONCLUSIVE` (retry pattern did not bite).
3. Djinn mismatches native K → `STOP` (replay broken). Do not weaken CAS.

Wall-clock goodput is a secondary column. The primary edge is correctness under
retry, not milliseconds.

## Non-goals

- Physical two-host
- Happy-path RTT versus EI TCP
- Dropping CAS to tie the latency arm
- vLLM / SGLang / a second model family
- Quoting these numbers as SLO or paper exclusivity
