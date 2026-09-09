# Tensor Process contribution-substitute residue protocol v1

**Date:** 2026-08-21  
**Branch:** `session/asplos-nnsight-defeater-20260818`  
**Status:** prospective local campaign. **Not a paper result. Not two-host. Not an SLO.**  
**Label:** `LOCAL_LOOPBACK` (in-process CUDA or CPU plants).

This supersedes the *interpretation* of
`experiments/asplos_tensor_process_capacity_crash_protocol_v1.md` campaign B
as a contribution edge. That campaign remains a valid ablation against a
**non-idempotent** RPC. It is not the paper’s strongest-substitute test.

Do not drop CAS, `_ReadOnlyStorageBarrier`, or execute the decomposed graph.
Do not give the trainable arm the capsule’s D list. Do not add N after seeing
outcomes. Programs: TinyFrozenBackbone and pinned ResNet-18 only.

## Purpose

The paper’s strongest substitute receives the same export information **and**
request identity / idempotent replay in Djinn’s guarantee scope. After that,
the only hypothesized residue on this slice is effect completeness:

- Certificate D includes decomposed `BUFFER_MUTATION` targets (BatchNorm
  running stats) plus trainable parameters.
- A handwritten policy `D = {p | p.requires_grad}` leaves those buffers on
  the shared Text module.

If two sessions share that Text, session A’s step mutates session B’s BN.
Djinn classifies BN as Data (plant 2). That is a different physical layout.

## Arms (freeze now)

| Arm | Writable set | Replay | Role |
|---|---|---|---|
| Djinn | capsule D/R | production request_id | candidate |
| EI-cert | same capsule D/R | request_id table | contribution control — must match Djinn |
| EI-trainable | `requires_grad` parameters only | request_id table | residue — BN stays on shared Text |
| EI-noreplay | capsule D/R | none | historical ablation only; not a decision arm |

EI-trainable must **not** call `detach_authoritative_images` to choose D.
It may inspect `named_parameters()` / `named_buffers()` like a competent
explicit service. It may not copy `certificate.d_groups`.

## Plants (before the campaign)

1. EI-cert: identical `request_id` returns `replayed=True`, versions unchanged.
2. EI-noreplay: second `execute` without id increments versions (existing plant).
3. Two sessions, A steps once, B idle:
   - Djinn and EI-cert: B’s BN bytes equal the pre-step snapshot (`rtol=1e-7`,
     `atol=1e-8`); BN storage tokens differ across sessions.
   - EI-trainable: B’s `running_mean` differs; BN storage tokens are identical
     across sessions (shared Text).
4. Ack-loss pattern from capacity-crash protocol, K=4 CPU Tiny: Djinn and
   EI-cert both match native K; extra_applies==0.

## Campaign A — replay tie (CUDA)

Same frozen ack-loss mask as capacity-crash v1 (seed `20260821`, p=0.5).
Tiny K=32, ResNet K=8.

Decision vs native K-step shadow:

1. Djinn mismatches → `STOP`.
2. EI-cert mismatches or extra_applies≠0 → `STOP_EI_CERT_REPLAY`.
3. Both match, extra_applies==0 → `REPLAY_TIE`.

## Campaign B — BN isolation (CUDA)

Two sessions, one certificate, train mode. Snapshot B BN. A executes one
step. Re-read B.

Columns: `b_bn_unchanged`, `bn_tokens_shared_across_sessions`,
`a_text_r_unchanged` (true R parameters, not BN).

Decision:

1. Djinn or EI-cert: B BN moved → `STOP_ISOLATION`.
2. EI-trainable: B BN unchanged **or** BN tokens not shared → `RESIDUE_ABSENT`.
3. Djinn and EI-cert isolate, EI-trainable contaminates, true R tokens shared
   and byte-equal on all three arms → `RESIDUE_PRESENT`.

`RESIDUE_PRESENT` is a local physical-action result. It is not SLO, not
two-host, not a second application, and not exclusivity versus a service that
names BN in D by hand.

## Stop / narrow

If `RESIDUE_ABSENT` and `REPLAY_TIE`, automatic derivation does not change a
physical action at this boundary once replay is in the substitute. The
positive paper stays deferred. Naming three BN buffers is then comparable
burden; do not invent a larger D list to rescue the residue.

## Non-goals

- Happy-path RTT versus EI TCP
- Unshared-Text N-clones
- Two-host, Jupyter, second model family
- Dropping CAS so EI-trainable “matches” isolation
