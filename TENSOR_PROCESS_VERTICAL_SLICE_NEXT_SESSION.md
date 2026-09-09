# Tensor Process vertical slice — resume

**Date:** 2026-08-21  
**Status:** **DONE on one node.** Plant-complete on MessageType `0x1E`/`0x1F`,
committed on `session/asplos-nnsight-defeater-20260818`. Not a paper result.
Not two-host. Not an SLO.

Do **not** re-implement this slice. Do **not** start Jupyter, a second server,
`torch.compile` of a second artifact, or another localhost latency pass from
this file. **Do not start two-host from this file:** effects novelty is killed
(`experiments/asplos_osdi_salvage_inventory_v1.md`). Controlling spec remains
`experiments/asplos_tensor_process_production_vertical_slice_protocol_v1.md`.

`ASPLOS_NEXT_SESSION.md` is historical density-hero memory. Do not resume
hero/fleet/KV-parking from it.

---

## Commits (this slice)

| SHA | Subject |
|---|---|
| `d1d4a52` | freeze the production Tensor Process vertical-slice protocol |
| `971ef50` | compose the Tensor Process onto production 0x1E/0x1F |
| `b143996` | add Gate 4 ResNet-18 Text-sharing plants |
| `299970e` | record LOCAL_LOOPBACK equal-information Tensor Process results |

Predecessor: `42251bc` (`pair native execution with compiler effect authority`).

Results:

- `experiments/asplos_tensor_process_vertical_slice_results_v1.md`
- `experiments/asplos_tensor_process_equal_information_local_protocol_v1.md`
- `experiments/asplos_tensor_process_equal_information_local_results_v1.md`
- `artifacts/asplos/tp_ei_local_20260821_{tiny,resnet18}_p1/` (latest product column)

Label every artifact `LOCAL_LOOPBACK` until a physical two-host run exists.

---

## What a new session should do

**Do not start two-host from this file.** The effects investment gate failed
(`KILL_EFFECTS_NOVELTY`); the OSDI salvage inventory records
`NO_DEFENSIBLE_ASPLOS_CORE`
(`experiments/asplos_osdi_salvage_inventory_v1.md`). Two-host would validate
plumbing, not a surviving thesis.

This slice is done on one node. A new session should not re-implement it, not
draw a second catalog, and not assemble a paper. Isolated packaging nits are
allowed only if a protocol plant fails.

Do not retune sockets, drop CAS, drop `_ReadOnlyStorageBarrier`, or execute
the decomposed graph.

---

## What landed (do not rebuild)

```text
GPU-free client
  -> strict PyTorch capture and paired-lineage certificate
  -> persistent binary RPC (MessageType 0x1E/0x1F, negotiated wire v6)
  -> session/generation authority (production SessionManager + WorkerSupervisor)
  -> physically shared immutable Text (one UntypedStorage / _cdata per artifact)
  -> per-session two-version mutable Data (StorageGraph storage-native)
  -> bounded ephemeral Stack
  -> raw native ExportedProgram execution
  -> effect-authorized atomic publication (CAS + receipt)
  -> replay, resident handle or bounded result, cleanup
```

Primary physical invariant held on Tiny and pinned ResNet-18 at N∈{1,2,4}:
unique Text tokens invariant in N; `physical_state_bytes == R + 2ND`.
Equal-valued distinct storages are not sharing.

LOCAL_LOOPBACK latency (not exclusivity): after P0/P1, Tiny still loses to
transport-matched EI TCP; ResNet vs eager TCP is `PRACTICALLY_INCONCLUSIVE`;
both lose to the CUDA-graph TCP arm. Residual is the production control plane
(CAS, epoch, 0x1E/0x1F envelope), not kernels. Ray mailbox is secondary only.

P0/P1 (committed in `971ef50`): generation-pinned lineage on steady admit;
slim `0x1F` `materialize` ack (fat views stay in the CAS receipt);
`check_on_staged` token + R∩D alias; traffic SHA only if
`DJINN_TRAFFIC_RECEIPTS_PATH` is set. Full lineage digest remains at
deploy/adopt. CUDA graphs still accept only at `rtol=1e-7`, `atol=1e-8`.

---

## Architecture (keep; already decided)

The paired compiler is the corrected Tensor Process implementation, not a new
paper. Raw strict export is numerical authority. Its exact
`run_decompositions({})` is effect authority only — never execute that graph.
StorageGraph owns identity, aliases, views, versions. Transactions own staging
and CAS. Production runtime owns session, fence, residency, transport, replay,
cleanup, accounting.

LazyTensor is optional syntax for a certified functional closure. It is not
storage, mutation, lifecycle, or execution authority.

Reuse: `CompilerSelectiveCapsule`, storage-native `_Graph`, `ContinuationBundle`
v4, production `PersistentStateStore` / `SessionManager` / `WorkerSupervisor`,
`DjinnServer` / `DjinnCoordinator` / `SecureSerializer`, `gpu_execution_guard`.

Do not use as this path’s authority: StorageGraph JSON TCP, `DJINNBIN`,
`GuardedSemanticCapsule`, `GuardedCompiledCapsule`, `EXECUTE_STATE_PROGRAM`
`0x1D`, M0 `make_fx` write derivation, canonical continuation republish,
`djinn/core/tensor_process.py` (spec model only).

---

## Read first (if you must inspect)

1. This file (status only).
2. `experiments/asplos_tensor_process_production_vertical_slice_protocol_v1.md`
   — controlling spec; plants and stops still in force.
3. `experiments/asplos_tensor_process_gate4_resnet_sharing_protocol_v1.md`
4. EI local protocol + results (above).
5. `DJINN_DESIGN_AND_RESEARCH_PLAN.md` — § “Tensor Process implementation
   consolidation, 2026-08-21 — authoritative”.
6. `ASPLOS_PAPER_SKELETON.md` — § “Tensor Process implementation thesis,
   2026-08-21 — authoritative”.
7. Live code: `djinn/server/tensor_process_runtime.py`,
   `djinn/server/compiler_selective_capsule.py`,
   `djinn/server/server.py` (`_run_tensor_process`),
   `djinn/core/coordinator.py`, `djinn/core/tensor_process_wire.py`,
   `djinn/wire/transport/protocol.py` (`WIRE_PROTOCOL_VERSION = 6`, min 5).

Stops still halt work: `STOP_PAIRED_EXECUTOR_ORACLE`,
`STOP_LINEAGE_UNBINDABLE`, `STOP_EXPORT_UNBOUND`, `STOP_MUTATION_INCOMPLETE`,
`STOP_TEXT_NOT_PHYSICAL`, `STOP_DUPLICATE_AUTHORITY`,
`STOP_INVARIANT_WEAKENED`.

Paper firewall: no arbitrary PyTorch coverage; no SRG/rings/lifecycle/density
revival; Tiny and pinned ResNet-18 only until a second application is
authorized; component correctness is not a paper result; do not rewrite
protected hashes.

---

## Preserve unrelated dirty worktree

Leave these alone unless the user names them:

**Modified:** `ASPLOS_C1_BOUNDARY_ARGUMENT.md`, `ASPLOS_NEXT_SESSION.md`,
`ASPLOS_TABLE1_POSITIONING.md`, `artifacts/asplos/kv_park_probe_positive.json`,
`djinn/frontend/core/capability_manifest.py`,
`docs/asplos/capability_manifest_v1.json`,
`docs/asplos/figures/fig2_stack_cutpoints.svg`,
`experiments/asplos_lazytensor_hlt1_results_v1_3.md`,
`scripts/asplos_capability_manifest.py`, `tests/test_capability_manifest.py`,
`tests/test_claim_ledger_gate.py`

**Deleted (unrelated):** `docs/AZURE_H100_VALIDATION_PROMPT.md`

**Untracked:** mostly `artifacts/asplos/*` (not `tp_ei_local_*`), ledgers,
`OSDI_Paper/`, `.claude/`.

Protected hashes: `docs/asplos/tensor_process_contract_v0.sha256` and
StorageGraph protocol `.sha256` files — never rewrite to pass a test.

---

## Suggested first commands (inspect, do not rebuild)

```text
cd /home/anna_yoon/Djinn_asplos_A40_handoff_20260810/Djinn_asplos
git log --oneline d1d4a52^..299970e
CUDA_VISIBLE_DEVICES='' python -m pytest -q \
  tests/test_tensor_process_vertical_slice.py \
  tests/test_compiler_selective_capsule.py \
  tests/test_tensor_process_equal_information_tcp.py
```
