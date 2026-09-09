# Tensor Process production vertical slice — results v1

**Date:** 2026-08-21  
**Branch:** `session/asplos-nnsight-defeater-20260818`  
**Protocol:** `experiments/asplos_tensor_process_production_vertical_slice_protocol_v1.md`  
**Status:** plant-complete on MessageType `0x1E`/`0x1F`. **Not a paper result.**

No commit was authorized. Implementation remains uncommitted in the worktree.

## Environment

- Host GPU: NVIDIA A40 (`GPU-889f95d1-3f7d-a668-d9a9-8642015a3d22`), idle at CUDA plants
- Interpreter: `/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python`
- PyTorch `2.8.0+cu128`, torchvision `0.23.0+cu128` (installed into the existing venv for plant 16; torch was not upgraded)
- This Python 3.11 build has no `_lzma`; CUDA tests stub `lzma.open` only so `torchvision.models.resnet18` can import

## Commands

```text
CUDA_VISIBLE_DEVICES='' python -m pytest -q \
  tests/test_tensor_process_vertical_slice.py \
  tests/test_compiler_selective_capsule.py \
  tests/test_tensor_process_gate4_resnet18.py \
  tests/test_storage_native_publication.py \
  tests/test_storage_graph_lifecycle.py \
  tests/test_storage_graph_m0_remote.py \
  tests/test_guard_qualified_storagegraph.py \
  tests/test_wire_transport_protocol.py \
  tests/test_nsdi_n1_runtime_contract.py

# GPU plants (GPU idle: 1 MiB / 0% util):
python -m pytest -q \
  tests/test_compiler_selective_capsule_cuda.py \
  tests/test_tensor_process_vertical_slice.py::test_plant_16_resnet18_cuda_registration_oracle_on_production_runtime \
  tests/test_tensor_process_gate4_resnet18.py
```

## Results

- CPU suite above (slice + Gate 4 skips): 29 passed, 6 skipped under `CUDA_VISIBLE_DEVICES=''`
- CUDA capsule oracle, plant 16, Tiny 4-step, Gate 4 ResNet execute + N∈{1,2,4}: 7 passed
- Tiny CUDA production execute vs native: 4 steps matched; CUDA graphs **accepted** (both D slots); steps 2–3 replayed
- Two GPU-free coordinators, two sessions, one worker generation, one certificate
- Text unique-token count is invariant across sessions on one certificate; each session holds two D versions
- Replay of an identical request is effect-free; a colliding `request_id` with different bytes raises `StateTransitionCollisionError`

## Transport identity (not an in-process guard weakening)

`CompilerSelectiveCapsule.execute()` still compares the exact `_tree_guard`.
`execute_on_staged()` (production RPC) compares dtype, shape, device,
`requires_grad`, layout, conjugation flags, and tree structure after a
SecureSerializer round trip. Stride, storage offset, backing extent, and
alias-group numbers are reconstructed as a contiguous CPU copy and are not
request identity on the wire. Values remain in `request_digest`.

The coordinator treats a lone `torch.Tensor` as one user input. Iterating it
as a sequence of rows is refused by wrapping it as a 1-tuple.

## Remaining unsupported scope (next sessions, not this slice)

- Ray / equal-information baseline
- Jupyter / ipykernel / dynamic shapes
- capacity, SLO, timing
- physical two-host
- a second model family
- `EXECUTE_STATE_PROGRAM` (`0x1D`) as Tensor Process authority
- client-uploaded callable code
- idle-time pack as a product (the CLOSE_SESSION / lease plants exist)

Plant 5’s schema-visible `add_` is the same `_ReadOnlyStorageBarrier` used
inside `0x1F` unbound execution; the dedicated add_ assertion is in-process on
that barrier.

## Performance execute path (2026-08-21, still not a paper result)

Implemented the panel’s host-path and publication sequence on the existing
`0x1F` executor. Plants remain green.

### CUDA graphs (two-phase, barrier preserved)

Retry after the prior illegal attempt (loss `0` under `autograd.grad` inside
`torch.cuda.graph`). This pass never drops `_ReadOnlyStorageBarrier`.

Shipped:

- `CompilerSelectiveCapsule.compute_capturable_on_staged`: barrier forward,
  BN `copy_`, `loss.backward()` into preallocated `.grad`, in-place SGD
  (`add_` with `-lr`), scalar into static `loss` storage. Certified FX path
  still uses `compute_on_staged` / `FunctionalSGD.apply`.
- Per inactive-D storage token: warmup → restore D/RNG → capture → restore →
  **replay** (capture-context D writes are not authoritative) → accept only
  if replay loss matches warmup at `rtol=1e-7`, `atol=1e-8`; else mark slot
  `None` forever and publish FX eager.
- Tiny CUDA production execute vs `_native_step`: **4/4 matched**; both D
  slots **accepted** graphs; steps 2–3 were `cuda_graph_replay`.

Not a paper result. ResNet-18 Gate 4 two-step execute also matched with
accepted per-slot captures; a later same-slot replay can sit ~1.2e-7 relative
off native (above plant-1 rtol) — recorded, not loosened. Gate 4 plants use
the required two steps.

### Gate 4 (2026-08-21)

Protocol: `experiments/asplos_tensor_process_gate4_resnet_sharing_protocol_v1.md`.
**Not a paper result.**

- ResNet-18 two-step production execute vs native: passed (`rtol=1e-7`,
  `atol=1e-8`); `W_bytes` on receipts
- N∈{1,2,4} unique Text token count invariant; `physical_state_bytes ==
  R_bytes + 2ND_bytes`; construction seed excluded from steady state

### Host-path wins (unchanged from prior note)

- Text fence is per unique R storage `_version`, not a per-name byte clone
- One compute-stream `synchronize()` before publication (capsule staged path
  no longer syncs)
- Lineage digest first; node walks skipped when the certified graph digest
  still matches; paired-signature correspondence stays live
- Storage-native unique-UntypedStorage D clone (`set_` views), not
  ContinuationBundle
- Failure restore is `copy_` into the existing inactive slot
- Pinned non-blocking H2D and D staging on a copy stream, then wait
- Epoch recheck immediately before flip; in-memory active-root flip, then CAS;
  CAS failure rolls the pointers back
- Slim execute ack: no `physical_inventory()` / duplicate `replay_output`;
  views on the ack are Data only
- `W_bytes` is `max_memory_allocated` delta after `reset_peak_memory_stats`

Still unsupported on this slice:

- Physical two-host (same harness later)
- Ray packaging of the TP equal-information core (Ray absent in venv; explicit
  native arm is the substitute of record for LOCAL_LOOPBACK v1)
- Dropping `d_seed` (new sessions still need an immutable D template)
- TP-vs-TP overlap / per-session compute streams; `gpu_execution_guard` stays
- `torch.compile` of a second artifact
- Capacity / SLO claims

### Equal-information LOCAL_LOOPBACK (2026-08-21)

Protocol: `experiments/asplos_tensor_process_equal_information_local_protocol_v1.md`  
Results: `experiments/asplos_tensor_process_equal_information_local_results_v1.md`  
**Not a paper result.**

- Dedicated persistent `0x1E`/`0x1F` channel (not multiplexed onto `0x1D`);
  loopback keep-alive matches production
- Explicit substitute plants: 4 passed; Ray packaging plant: 1 passed
- Tiny and ResNet-18 N=4 campaigns: Text tokens shared; `R+2ND` holds
- Vs in-process explicit: `EXPLICIT_FASTER` (lower bound)
- Vs Ray actor (equal-info substitute of record): Tiny `DJINN_FASTER`,
  ResNet-18 `RAY_FASTER` — no size-general exclusivity on localhost
- Physical two-host still outstanding; same harness

