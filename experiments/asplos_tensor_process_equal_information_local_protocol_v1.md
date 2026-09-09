# Tensor Process equal-information LOCAL_LOOPBACK protocol v1

**Date:** 2026-08-21 (fairness revision same day)  
**Branch:** `session/asplos-nnsight-defeater-20260818`  
**Status:** prospective local comparison protocol. **Not a paper result.**  
**Label:** every artifact `LOCAL_LOOPBACK`.

This is **not** a reuse of StorageGraph Ray P2
(`experiments/asplos_equal_information_ray_p2_protocol_v2.md`). That arm already
returned `PRACTICALLY_INCONCLUSIVE` and does not speak MessageType `0x1E`/`0x1F`.

## Purpose

Validate an equal-information substitute for the Tensor Process path **before**
reading comparison outcomes. Then run a labeled local campaign on one A40 with
a CPU-only client and a spawned GPU worker over `127.0.0.1` TCP.

Physical two-host uses this same frozen harness later. It is not this protocol.

## Preconditions

- Persistent dedicated `0x1E`/`0x1F` channel (not multiplexed onto `0x1D`).
- Vertical-slice plants and Gate 4 plants remain green.
- Tiny CUDA production execute matches native for 4 steps when graphs are accepted
  or fail-closed to FX eager.
- `nvidia-smi` shows the A40 idle before timing. Do not disable
  `gpu_execution_guard` in product config; isolate the box instead.

## Equal-information substitute

The substitute receives the same information Djinn derives from the program:

- the same module init / same strict-export program boundary (TinyFrozenBackbone
  and pinned frozen ResNet-18 + trainable `fc`);
- cached immutable weights: one physical Text-equivalent storage across sessions
  of one certificate, not per-session Text clones;
- alias-faithful unique-storage Data clone (`set_` views);
- two Data versions or an honest failure-atomic equivalent;
- CPU-only client, spawned GPU worker, localhost TCP;
- no Djinn session/lineage/CAS unless the substitute implements that contract
  explicitly.

### Transport-matched primary (latency)

**Primary latency arm:** `experiments/tp/equal_information_tcp.py` +
`spawned_ei_tcp_worker.py`.

Matched with Djinn for measurement:

| Axis | Djinn | EI TCP |
|---|---|---|
| Process | CPU client + spawned CUDA worker | same |
| Transport | `127.0.0.1` TCP, persistent | same |
| Tensor codec | SecureSerializer | same |
| Timing | client wall-clock RTT | same |
| Batch | identical host shapes | same |

Intentionally **not** matched (product contract / executor):

- Djinn lineage admit, CAS, fat `views` / `text_storage_tokens` receipts
- CUDA graph replay vs eager native compute on the substitute

Wire bytes are a campaign column so residual ack-size asymmetry stays visible.

### Secondary arms (diagnostic only)

| Arm | Role |
|---|---|
| Ray `num_gpus=1` actor | Mailbox RPC; equal-information core, **not** transport-matched |
| Explicit in-process | Lower bound; full execute wall clock (stage+install+compute) |
| EI TCP + CUDA graphs | Same TCP/codec/process as `ei_tcp`, graph replay on the substitute. Compute-matched diagnostic, not the protocol primary. |

Primary `steady_step_decision` is **vs EI TCP**, not vs Ray.

## Plants (before any timing)

1. Shared Text-equivalent: N sessions of one certificate keep one unique Text
   storage token set (invariant in N).
2. Alias clone: two views over one writable storage produce one clone and retain
   stride/offset.
3. Failure does not publish: crash before publication leaves committed Data
   unchanged.
4. Native loss match at `rtol=1e-7`, `atol=1e-8` for the campaign programs.
5. EI TCP plant: adopt two sessions, one execute, inventory `R+2ND`, wire counters
   non-zero (`tests/test_tensor_process_equal_information_tcp.py`).

## Predeclared campaign columns

Freeze these before running. Do not add columns after seeing outcomes.

| Column | Definition |
|---|---|
| unique Text tokens vs N | `physical_inventory` / substitute inventory at N in `{1,2,4}` (optional 8 if VRAM allows) |
| `R+2ND` bytes | steady `physical_state_bytes == R_bytes + 2 * N * D_bytes`; construction seed excluded |
| steady step time | median wall time of steps that are **not** the first visit to a D slot (exclude capture/warmup); **client RTT** for Djinn and EI TCP |
| steady sample range | min/max (and pstdev) of steady samples; used in the decision rule |
| capture tax | first visit to each D slot, reported separately |
| wire bytes | framed request+response bytes on steady steps (Djinn estimated; EI TCP measured) |
| correctness | native loss match at frozen tolerances |

Schema: `djinn.tensor-process-equal-information-local/v2`.

## Decision language

On **steady step time** vs the **EI TCP** primary arm:

1. If sample ranges overlap → `PRACTICALLY_INCONCLUSIVE`
2. Else apply a 10% median band:
   - `DJINN_FASTER` / `EI_TCP_FASTER` / `PRACTICALLY_INCONCLUSIVE`

Report Ray / explicit decisions as secondary fields only.

A Djinn win on this protocol is **not** performance-exclusivity, not a two-host
result, and not an SLO. If Djinn loses on the memory slope (`unique Text tokens`
grow with N or bytes exceed `R+2ND`), that is a STOP for the physical hypothesis,
not a reason to retune sockets.

## Non-goals

- Physical two-host
- Second model family / Jupyter / dynamic shapes
- Capacity / SLO-goodput claims
- Dropping `_ReadOnlyStorageBarrier`
- `torch.compile` of a second artifact
- Multiplexing `0x1F` onto the `0x1D` channel
- Stripping Djinn lineage/CAS to “match” the substitute for a latency win

## Product latency (not this protocol’s primary arm)

Allowed as a **separate** production column, after the matched EI baseline:

- Pin lineage after a full digest at deploy/adopt; steady admit may fence on
  object identity and re-enter full digest if the fence misses.
- Slim `0x1F` `materialize` ack (loss + versions + `receipt_id`). Full views
  remain in the CAS receipt. `output_mode=audit` is the fat client ack.
- Do not drop `_ReadOnlyStorageBarrier`, skip CAS, or execute the decomposed
  graph.
