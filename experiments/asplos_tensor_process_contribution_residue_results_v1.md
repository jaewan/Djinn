# Tensor Process contribution-substitute residue results v1

**Date:** 2026-08-21  
**Protocol:** `experiments/asplos_tensor_process_contribution_residue_protocol_v1.md`  
**Label:** `LOCAL_LOOPBACK` (in-process CUDA on one A40)  
**Status:** campaigns complete. **Not a paper result. Not two-host. Not an SLO.**

EI-cert is the paper’s strongest substitute on this slice: same capsule D/R
**and** request-id replay. The earlier capacity-crash ack-loss “win” was versus
a **non-idempotent** RPC. After replay is in the substitute, Djinn and EI-cert
tie on that plant.

## Environment

- NVIDIA A40 idle at start (1 MiB, 0% util), `flock` on `gpu0-a40.lock`
- `/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python`
- CPU plants: `tests/test_tensor_process_contribution_residue.py` — 4 passed
  (plus existing EI / capacity-crash plants still green)

```text
python -m pytest -q tests/test_tensor_process_contribution_residue.py \
  tests/test_tensor_process_capacity_crash.py \
  tests/test_tensor_process_equal_information_local.py

python experiments/tp/contribution_residue.py both --program tiny \
  --artifact-dir artifacts/asplos/tp_contribution_residue_20260821/tiny
python experiments/tp/contribution_residue.py both --program resnet18 \
  --artifact-dir artifacts/asplos/tp_contribution_residue_20260821/resnet18
```

## Campaign A — replay tie

Same frozen ack-loss mask as capacity-crash v1 (seed `20260821`, p=0.5).
Native shadow did exactly K steps. EI-cert used the same `request_id` table
shape as Djinn (identical id → no second SGD).

| Program | K | Retries | Djinn versions | Djinn vs native K | EI-cert versions | EI-cert extra SGD | Decision |
|---|---:|---:|---:|---|---:|---:|---|
| Tiny | 32 | 18 | 32 | match `1e-7/1e-8` | 32 | 0 | `REPLAY_TIE` |
| ResNet-18 | 8 | 6 | 8 | match `1e-7/1e-8` | 8 | 0 | `REPLAY_TIE` |

Do not read wall-clock (Tiny 0.184 s vs 0.026 s; ResNet 0.241 s vs 0.041 s)
as a contribution. That residual is the known CAS/epoch/envelope tax from
the latency protocol.

## Campaign B — BN isolation

Two sessions, one certificate, train mode. Snapshot B’s BatchNorm running
stats. A executes one step. Re-read B. True frozen R parameters must not
move on any arm.

| Program | Arm | D set | Unique Text tokens | BN tokens shared A/B | B BN unchanged | True R unchanged |
|---|---|---|---:|---|---|---|
| Tiny | Djinn | capsule (5 names, incl. 3 BN) | 4 | no | yes | yes |
| Tiny | EI-cert | same capsule D | 4 | no | yes | yes |
| Tiny | EI-trainable | `fc.weight`, `fc.bias` | 7 | yes | **no** | yes |
| ResNet-18 | Djinn | capsule (62 names, incl. 60 BN) | 60 | no | yes | yes |
| ResNet-18 | EI-cert | same capsule D | 60 | no | yes | yes |
| ResNet-18 | EI-trainable | `fc.weight`, `fc.bias` | 120 | yes | **no** | yes |

Decision both programs: `RESIDUE_PRESENT`.

EI-trainable Text token count is larger because BN storages sit on the shared
module (`R_trainable = R_cert ∪ BN`). That is the contamination path: session
A’s train-mode forward writes `running_mean` / `running_var` /
`num_batches_tracked` that session B aliases.

## What this does and does not show

**Shown.** After the substitute has replay, the remaining local physical
difference versus `D = {p | p.requires_grad}` is effect completeness:
certificate D includes `BUFFER_MUTATION` BatchNorm stats; a trainable-only
policy leaves them on Text. Djinn and EI-cert isolate; EI-trainable does not.

**Not shown.** Exclusivity versus a service that names those buffers in D
(EI-cert already does, and then matches Djinn). Causal SLO / capacity (59 KiB
of BN will not bind a 46 GiB A40). Two-host. A second application. A latency
win.

**Narrowing.** On these two programs the omitted set is the BN running
stats (3 names on Tiny; 60 names / 20 modules on ResNet-18). That is
comparable to writing the buffers down by hand. There was no further
alias/view residue in this campaign. Automatic derivation still *changes a
physical action* relative to `requires_grad` alone. It does not, by itself,
carry a positive ASPLOS paper.

## Artifacts

- `artifacts/asplos/tp_contribution_residue_20260821/tiny/{replay_tie,isolation}.json`
- `artifacts/asplos/tp_contribution_residue_20260821/resnet18/{replay_tie,isolation}.json`
