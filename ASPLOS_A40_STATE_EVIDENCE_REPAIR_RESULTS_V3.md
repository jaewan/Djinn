# A40 explicit-state evidence repair v3 results

Date: 2026-08-15 UTC

Decision: **`R2_correct_but_no_differentiated_advantage`**

## Outcome

The v3 campaign repairs the record for the static 64 MiB explicit-state
fixture. All 20/20 fresh-worker trials, 100/100 complete result checkpoints,
20/20 complete final-state checkpoints, endpoint traffic reconciliations, and
locked cleanup checks passed. The strongest semantically matched baseline—the
server-local pinned-host actor—also matched the state/traffic semantics and was
descriptively faster than Djinn park/restore in this five-block fixture.

The result is therefore not a differentiated Djinn advantage. It establishes a
complete correctness and application-frame accounting record for this synthetic
static mechanism fixture. It does not establish transactional continuations,
recurrent state, natural-workload value, schedulable HBM, capacity, density,
GPU-hours, or economics.

## Prospective lineage and revisions

- v1 protocol: `d0b1150`; retained first-trial `R3` failure due to missing
  client capability-control receipts.
- v2 protocol amendment: `3967908`; implementation through `040f176`; retained
  first-trial `R3` failure because a decoded worker-local tensor was charged as
  request payload at the server boundary.
- v3 protocol: `5eb7de5506c8d1213b67ca43823f9cbb9ce68df3`.
- v3 implementation/evidence revision:
  `c95822fa191738b8d65be3ca07b63bb556c9e2f3`.

The v3 normalization was frozen before its code or A40 outcomes: every control
frame has zero logical tensor payload on both endpoints, while exact serialized
frame bytes remain charged. Actual tensor fields in state operations and raw
subgraph results retain their logical payload. Reconciliation also requires the
complete per-category breakdown and rejects duplicate canonical receipts.

`djinn/server/server.py` was not edited for v3, so no census-frozen source
deviation was required.

## Frozen fixture and denominator

- one contiguous 16,777,216-element `torch.float32` tensor (64 MiB), all `3.0`;
- five rounds per trial and a two-second declared idle interval per round;
- static/read-only state semantics;
- full result `state * 2`, every element exactly `6.0`;
- one selected arm per fresh worker generation;
- five paired seed blocks in the v1/v3 frozen randomized order;
- arms: resident, Djinn phase-directed park/restore, explicit client
  offload/re-upload, and server-local pinned-host actor;
- 20 acquired trials, zero invalidations, zero retries, zero crashes, zero
  timeouts, and zero exclusions.

The A40 was `GPU-889f95d1-3f7d-a668-d9a9-8642015a3d22`, 46,068 MiB as reported
by `nvidia-smi`, driver 560.35.03. Server commands used
`../.venv-a40-py311/bin/python`; clients used
`../.venv-a40-cpu-client-py311/bin/python`.

## Complete correctness and cleanup

Every round recorded exact `torch.equal` against the complete native tensor,
canonical SHA-256 over contiguous CPU bytes, and shape/dtype/stride/layout and
element-count metadata. Every result digest was
`18aff41dfd20aa3334d457ccf3b3ff5356e65aeb1bccd2756dff69e2b84928d7`.
Every trial also read and checked the complete final seed state, then closed its
handle/actor. No sampled-prefix oracle remains.

All 20 artifacts report `application_pass=true`, `returncode=0`, reconciled
traffic, and no duplicate receipts. The recorder's cleanup census, captured
while holding the canonical host/GPU locks, reports no GPU compute process and
no ASPLOS-port listener after each fresh generation terminated. No asynchronous
result store is used by this fixture.

## Traffic evidence

These are serialized application-frame and logical application-tensor bytes,
not NIC wire bytes. They exclude TCP/IP headers, retransmissions, TLS records,
and kernel copies. Values below are identical across a given arm's five trials
except for the small stated response-serialization range.

| arm | frames C->S / S->C | logical C->S | logical S->C | serialized C->S | serialized S->C median (range) |
|---|---:|---:|---:|---:|---:|
| resident | 10 / 10 | 67,108,864 (64 MiB) | 402,653,184 (384 MiB) | 67,112,393 | 402,655,299 (402,655,297-402,655,300) |
| Djinn park | 20 / 20 | 67,108,864 (64 MiB) | 402,653,184 (384 MiB) | 67,114,105 | 402,660,014 (402,660,013-402,660,015) |
| server-local pinned host | 18 / 18 | 67,108,864 (64 MiB) | 402,653,184 (384 MiB) | 67,109,026 | 402,653,346 (fixed) |
| client offload | 25 / 25 | 402,653,184 (384 MiB) | 738,197,504 (704 MiB) | 402,660,484 | 738,201,743 (738,201,737-738,201,745) |

The 384 MiB server-to-client logical payload in the first three arms is five
64 MiB returned results plus the required 64 MiB final-state check. Client
offload additionally reads the seed during each idle interval and reuploads it,
so its total logical application payload is 1,088 MiB versus 448 MiB for the
other three arms. The lineage field `state_management_payload_bytes` remains
64 MiB for resident/Djinn/actor and 704 MiB for client offload; it is not total
traffic.

Every control category has zero logical payload. State-management and
returned-result category totals match at both endpoints in every trial.

## Descriptive latency and residency

The frozen trial unit is one fresh generation plus one arm. The table reports
the median of the five trial medians; it does not treat rounds as independent
and makes no population or p99 claim.

| arm | restore ms | result ms | complete resume ms | trial wall s | idle state resident |
|---|---:|---:|---:|---:|---:|
| resident | 0.003 | 449.176 | 449.180 | 15.562 | 64 MiB |
| Djinn park | 13.553 | 398.138 | 411.134 | 15.952 | 0 MiB |
| server-local pinned host | 6.940 | 358.925 | 366.327 | 14.826 | 0 MiB |
| client offload | 673.014 | 445.028 | 1,099.951 | 22.361 | 0 MiB |

The actor and Djinn both retain only the initial state payload at the client
boundary, return the same complete results, and reduce measured idle state
residency to zero. The actor's median restore is 6.613 ms lower and its complete
resume median is 44.807 ms lower in this descriptive fixture. With only five
blocks and no equivalence margin, this is not a population performance claim;
it is sufficient to reject a differentiated-advantage interpretation.

## Artifacts

The authoritative artifact set is exactly:

```text
artifacts/asplos/a40_state_evidence_repair_v3_20260815_c95822f_b2026081301_{01_client_offload,02_resident,03_server_local_pinned_host,04_djinn_park}/
artifacts/asplos/a40_state_evidence_repair_v3_20260815_c95822f_b2026081302_{01_server_local_pinned_host,02_resident,03_djinn_park,04_client_offload}/
artifacts/asplos/a40_state_evidence_repair_v3_20260815_c95822f_b2026081303_{01_resident,02_client_offload,03_djinn_park,04_server_local_pinned_host}/
artifacts/asplos/a40_state_evidence_repair_v3_20260815_c95822f_b2026081304_{01_server_local_pinned_host,02_resident,03_client_offload,04_djinn_park}/
artifacts/asplos/a40_state_evidence_repair_v3_20260815_c95822f_b2026081305_{01_djinn_park,02_resident,03_server_local_pinned_host,04_client_offload}/
```

Each directory is read-only, contains eight manifest-covered files, and passed
exact SHA-256 plus file-set verification with zero missing, extra, or mismatched
files. The v1/v2 failures remain sealed and excluded from the 20-trial v3
denominator.

## Acceptance tests

- focused oracle/traffic/state/epoch/parking suite: 31 passed, 1 warning;
- complete non-GPU suite: 657 passed, 22 deselected, 2 warnings;
- State Census suite: 326 passed, 1 warning.

The repair test deliberately corrupts element 1,024—outside the former checked
prefix—and requires complete-oracle failure. The v3 test also proves that a
decoded worker-local tensor in a control request normalizes to zero while an
actual state tensor field retains its full logical bytes.

## Claim correction and limitations

Allowed result language:

> In five prospectively ordered fresh-generation blocks of a static 64 MiB
> explicit-state fixture, all four semantically matched arms passed complete
> output/state equality, application-frame traffic reconciliation, and cleanup.
> Djinn and a server-local pinned-host actor both removed the state from idle HBM
> without repeated client state transfer; the actor was descriptively faster,
> so the result establishes record repair but no differentiated Djinn advantage.

Forbidden interpretations include recurrent or transactional state evolution,
automatic management, streaming state, general PyTorch transparency,
application prevalence, schedulable capacity, network wire-byte savings,
GPU-hour/economic benefit, or durability. `state * 2` still reads the same seed
on every round and never installs its output as the next state.

This result does not by itself strengthen the present ASPLOS systems thesis. It
removes an evidentiary defect and shows that the competent server-local baseline
must remain in any future natural-state study.
