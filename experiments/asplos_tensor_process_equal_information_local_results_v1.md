# Tensor Process equal-information LOCAL_LOOPBACK results v1

**Date:** 2026-08-21  
**Protocol:** `experiments/asplos_tensor_process_equal_information_local_protocol_v1.md`  
**Label:** `LOCAL_LOOPBACK`  
**Schema:** `djinn.tensor-process-equal-information-local/v2`  
**Status:** transport-matched local campaign. **Not a paper result.**  
Not a two-host result.

## Fairness (what is matched)

| Axis | Djinn | EI TCP (primary) | Ray (secondary) | Explicit |
|---|---|---|---|---|
| CPU client + spawned CUDA worker | yes | yes | actor mailbox | in-process |
| `127.0.0.1` TCP | yes | yes | no | no |
| SecureSerializer codec | yes | yes | Ray pickle | n/a |
| Client wall-clock RTT | yes | yes | yes | full execute wall |
| Lineage / CAS / fat views receipt | yes | **no** (by protocol) | no | no |

Primary latency decision: **vs EI TCP**. Ray is diagnostic only.

Decision rule: range overlap → `PRACTICALLY_INCONCLUSIVE`; else 10% median band.

## Environment

- Host GPU: NVIDIA A40, idle at start (`1 MiB / 0%`)
- Interpreter: `/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python`
- PyTorch `2.8.0+cu128`; Ray `2.57.0` (secondary arm)
- `gpu_execution_guard` left enabled

## Commands

```text
python -m pytest -q tests/test_tensor_process_equal_information_tcp.py

python experiments/tp/local_campaign.py \
  --program tiny --n-sessions 4 --steady-steps 8 --arms all \
  --artifact-dir artifacts/asplos/tp_ei_local_20260821_tiny_matched

python experiments/tp/local_campaign.py \
  --program resnet18 --n-sessions 4 --steady-steps 8 --arms all \
  --artifact-dir artifacts/asplos/tp_ei_local_20260821_resnet18_matched
```

## Results (median client RTT, N=4, steady n=8)

| Program | Djinn | EI TCP | Explicit | Ray | Primary vs TCP | Wire steady (Djinn / TCP) |
|---|---:|---:|---:|---:|---|---:|
| Tiny | 5.83 ms | 1.44 ms | 0.93 ms | 7.01 ms | `EI_TCP_FASTER` | 26.9 KB / 6.9 KB |
| ResNet-18 | 21.6 ms | 7.17 ms | 5.08 ms | 15.7 ms | `EI_TCP_FASTER` | 990 KB / 808 KB |

Artifacts:

- `artifacts/asplos/tp_ei_local_20260821_tiny_matched/result.json`
- `artifacts/asplos/tp_ei_local_20260821_resnet18_matched/result.json`

Secondary (not primary): Tiny vs Ray → `PRACTICALLY_INCONCLUSIVE` (ranges overlap).
ResNet vs Ray → `RAY_FASTER` (mailbox arm; not transport-matched).

## Interpretation

- **Memory OK** on all arms (`unique Text` shared; `physical_state_bytes == R+2ND`).
- **Matched transport shows Djinn slower** once process+TCP+codec are equalized.
  Residual gap ≈ product contract + graph path vs eager (admit/CAS/fat ack), not
  “Ray’s mailbox is the fair floor.”
- Prior Ray-primary Tiny `DJINN_FASTER` was a **mismatched** comparison (and was
  already in variance range). Under v2 rules Tiny vs Ray is inconclusive; vs TCP
  Djinn loses cleanly.
- ResNet wire bytes remain higher on Djinn (fat receipts). Request tensors are
  comparable; response size is an intentional contract asymmetry — keep it in
  the wire column, do not strip receipts to chase the TCP median.
- Explicit remains a lower bound. Capture tax still separate from steady.

## Product path (2026-08-21, after matched baseline)

EI science above is unchanged (unoptimized Djinn vs `ei_tcp`). This section is
the **production latency** column: amortize verification, thin the wire ack,
keep CAS receipts fat on the server.

Shipped:

- Generation-pinned lineage: full `_validate_lineage` at deploy/adopt; steady
  `admit_on_staged` uses an object-identity fence (`_LineagePin`). Swap of
  graph objects or `_lineage_token` still fails closed (plants 3/4).
- Slim `0x1F` ack (`output_mode=materialize`): loss, logical versions,
  `receipt_id`, executor. Views / Text tokens stay in the authority-store
  receipt. `output_mode=audit` returns the fat ack for plants.

Plants: vertical slice + Gate 4 + EI TCP still green, plus
`test_steady_admit_uses_pinned_lineage_fence`.

```text
python experiments/tp/local_campaign.py \
  --program tiny --n-sessions 4 --steady-steps 8 --arms all \
  --artifact-dir artifacts/asplos/tp_ei_local_20260821_tiny_opt

python experiments/tp/local_campaign.py \
  --program resnet18 --n-sessions 4 --steady-steps 8 --arms all \
  --artifact-dir artifacts/asplos/tp_ei_local_20260821_resnet18_opt
```

| Program | Djinn before | Djinn P0 | EI TCP | Primary vs TCP | Wire (before → after / TCP) |
|---|---:|---:|---:|---|---|
| Tiny | 5.83 ms | 4.83 ms | 1.48 ms | `EI_TCP_FASTER` | 26.9 KB → 9.2 KB / 6.9 KB |
| ResNet-18 | 21.6 ms | **10.7 ms** | 6.16 ms | `EI_TCP_FASTER` | 990 KB → 819 KB / 808 KB |

ResNet RTT roughly halved; wire now matches the substitute (request tensors
dominate). Residual vs `ei_tcp` is still contract (CAS, epoch fence, CUDA
graph path, GPU guard) — not lineage reprint or fat views. Secondary: Djinn
P0 is faster than the Ray mailbox on both programs; that is not the primary
claim.

## Fair baseline campaign (2026-08-21, optimized Djinn)

Apples-to-apples **only** where process + TCP + SecureSerializer + host batch match.
vLLM / SGLang / two-host / unmatched Ray mailbox are **not** in this table.

| Arm | Fair vs Djinn? | What it isolates |
|---|---|---|
| `ei_tcp` | yes (transport) | Equal-info RPC, eager native, no CAS/lineage |
| `ei_tcp_graph` | yes (transport **and** CUDA-graph executor) | Same as `ei_tcp` plus graph replay |
| Explicit in-process | no (no RPC) | Compute + stage lower bound |
| Ray actor | no (mailbox, not TCP/codec) | Common cluster RPC; secondary only |

```text
python experiments/tp/local_campaign.py --program tiny --n-sessions 4 --steady-steps 8 --arms all \
  --artifact-dir artifacts/asplos/tp_ei_local_20260821_tiny_baselines
python experiments/tp/local_campaign.py --program resnet18 --n-sessions 4 --steady-steps 8 --arms all \
  --artifact-dir artifacts/asplos/tp_ei_local_20260821_resnet18_baselines
```

Steady median client RTT (N=4, n=8). Memory OK on all arms. Graph arm used
`cuda_graph_replay` on every steady step.

| Program | Djinn | EI TCP eager | EI TCP graph | Explicit | Ray mailbox |
|---|---:|---:|---:|---:|---:|
| Tiny | 4.82 ms | 1.42 ms | 1.17 ms | 1.72 ms | 6.61 ms |
| ResNet-18 | 10.9 ms | 6.25 ms | 3.42 ms | 5.05 ms | 14.5 ms |

Primary vs `ei_tcp`: `EI_TCP_FASTER` (both programs).
Compute-matched vs `ei_tcp_graph`: `EI_TCP_GRAPH_FASTER` (both; ranges disjoint).
Secondary vs Ray mailbox: `DJINN_FASTER` (not transport-matched; do not quote as exclusivity).

Reading: with P0, Djinn beats unmatched Ray on this box, but still loses to a
transport-matched substitute — and still loses after matching CUDA graphs.
The leftover gap is the production control plane (CAS, epoch fence, GPU guard,
0x1E/0x1F envelope), not kernels and not an unfair eager-vs-graph confound.

## Product path P1 (2026-08-21)

Still fail-closed: CAS, Text barrier, full lineage at deploy/adopt, plants 3/4.
Steady-only changes:

- Identity fence (no `_code_digest` / guard rehash on the hot path)
- `check_on_staged` token + alias check without topology digest
- Replay H2D straight into CUDA-graph static buffers
- No `asyncio.to_thread` under `gpu_execution_guard` (lock already serializes GPU)
- SHA-256 traffic receipts only when `DJINN_TRAFFIC_RECEIPTS_PATH` is set
- Per-message receive/write logs at debug

Plants: 42 passed (vertical slice, Gate 4, EI TCP/graph).

```text
python experiments/tp/local_campaign.py --program tiny --n-sessions 4 --steady-steps 8 --arms all \
  --artifact-dir artifacts/asplos/tp_ei_local_20260821_tiny_p1
python experiments/tp/local_campaign.py --program resnet18 --n-sessions 4 --steady-steps 8 --arms all \
  --artifact-dir artifacts/asplos/tp_ei_local_20260821_resnet18_p1
```

| Program | Djinn P0 | Djinn P1 | EI TCP eager | EI TCP graph | Primary vs TCP |
|---|---:|---:|---:|---:|---|
| Tiny | 4.82 ms | 3.51 ms | 1.50 ms | 0.83 ms | `EI_TCP_FASTER` |
| ResNet-18 | 10.9 ms | **6.37 ms** | 7.33 ms | 3.31 ms | `PRACTICALLY_INCONCLUSIVE` |

ResNet vs eager TCP ranges overlap (Djinn 5.85–7.37 ms, TCP 6.96–7.56 ms);
median slightly favors Djinn but the decision rule stays inconclusive.
Compute-matched graph TCP remains faster (3.31 ms, disjoint). Residual vs
graphs is still publication (CAS, epoch fence, identity digest), not kernels.

## Out of scope / next

- Physical two-host (same matched harness)
- P1 pinned input pools / TP-vs-TP overlap
- Quoting these milliseconds as SLO or paper performance
