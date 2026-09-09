# Independent R9-AC forward-overhead review — 2026-09-09

**Verdict: this configured forward-readiness point qualifies. It is not a low
overhead result, the historical H100 result, or a publication campaign.**

This audit read the sealed native/public captures, loaded their complete raw
tensors independently, checked the worker observations and guard sidecars, and
ran the independent reducer without another model execution. CUDA remained
hidden and uninitialized. This review was written only after both acquisitions,
the main reduction and final CPU qualification had sealed; their source
snapshots and raw records were not edited.

## What actually qualifies

The pinned GPT-2 revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` executed
FP16/eager/batch-one, with the fixed 128-token input and generation disabled.
All seven native outputs and five public outputs are exactly equal at every
position of the full `[1,128,50257]` FP16 CPU tensor, including both native
oracle repetitions. All five separately decoded complete wire tensors also
agree. The reference is nonconstant (minimum −334.75, maximum 160.125); this
is not an empty or all-zero equality check. The direct independent reducer
passes 16 checks; the sealed main reduction passes those checks plus its own
source-boundary check, **17/17**, not 33 separate checks.

Both arms have two warmups and three observations. The native arm's two oracle
repeats occur afterward. Actual root hooks observe exactly one forward per
request. One model instance is retained per arm; public registration occurs
once. Parameters and buffers are actually resident on `cuda:0`, with no ring
streaming or turnover enabled in this configured profile.

Each materialization moves exactly **12,865,792 bytes of logits** to CPU. All
24 KV leaves have their exact expected names, `[1,12,128,64]` FP16 geometry and
196,608 bytes each: **4,718,592 bytes remain device-side**, rather than making an
unnecessary KV D2H trip. Native input/logits/KV tensor-object weakrefs are dead
after close. Public close ACKs identify the requested owners. The worker ends
with five cleaned, empty session tombstones, no live KV sessions and no
persistent entries. Its retained model/VMU memory is intentionally not zero.

## Exact observed costs

The three columns within each cell preserve acquisition order; no observation
has been discarded. Units are milliseconds.

| Boundary | Native retained worker | Djinn public path |
|---|---|---|
| Complete CPU-logit response | 13.195 / 7.922 / 7.700 | 104.712 / 90.357 / 91.490 |
| Root-forward CUDA-stream interval | 6.857 / 6.841 / 6.776 | 12.092 / 10.983 / 11.451 |
| Root-forward host issuance | 6.678 / 6.662 / 6.595 | 11.981 / 10.864 / 11.304 |
| Materialization CUDA-stream interval | 6.236 / 0.977 / 0.826 | 0.820 / 0.738 / 0.728 |
| Materialization host issuance | 5.397 / 0.034 / 0.025 | 0.076 / 0.087 / 0.072 |
| Observed enclosing worker execution | Not a separate service executor | 15.767 / 14.563 / 16.311 |
| Explicit request close | 0.028 / 0.027 / 0.026 | 2.167 / 2.687 / 2.800 |

The native first observation has a substantially slower materialization and
remains included. Two warmups do not establish a stable asymptote. CUDA-event
intervals include CPU launch gaps; they are not kernel-busy-time measurements.
The root pre/post event boundaries are aligned between arms, but the surrounding
execution stacks differ.

The public response interval includes complete wire transfer and decoding. It
is **not pure network latency**: most elapsed response time lies outside the
observed hybrid-executor interval, which also leaves server admission, response
construction/serialization and client work unattributed. No subtraction is
presented as a measurement of a single unnamed subsystem. Native load/place
setup is 642.769 ms; public registration is 1,163.181 ms. Those setup boundaries
are recorded separately, not labeled equivalent total deployment startup.

These full-output observations establish a payload-sensitive cost requiring
explanation, not a universal “cost of generality.” They do not explain R9-AB's
different G50/input/placement experiment or justify a causal generation-only
conclusion. Keeping all logits is the agreed endpoint: silently returning only
the last position would change the work, not optimize this comparison.

## Integrity and remaining measurement hypothesis

Native/public seals verify **507/514 files**, with 491 captured source entries
unchanged in each. The fixed source inventory is present with SHA256
`dbb804d54cb88319c48299e1cc484b317419e7799215311ca1c9f6e62da1f43b`;
all **287 runtime sources** still match the executed copies. Both captures
identify HEAD `3d4e6b7fb740779758253cd46df1bd323e3ab11d` plus their actual
source snapshots, not HEAD alone. Guard sidecars have 4/7 census rows, no
observed foreign GPU process, successful exits and empty final GPU censuses.
This does not establish exclusive CPU/RAM use of the host.

Code inspection confirms one bounded follow-up hypothesis: model response
handling in `djinn/core/coordinator.py` evaluates `frame_payload_sha256` before
calling the opt-in receipt recorder, even when receipts are disabled; the
corresponding server branch gates that work behind `_traffic`. This can add
payload-dependent client work. **Its cost was not measured here and it does
not explain the observed gap by itself.** No patch was selected or applied.
A next measurement, if this axis is prioritized, should distinguish actual
serialization, transfer/read, decode and receipt/hash work at this same
full-output endpoint before attributing the outside-executor time.

Evidence directories under `artifacts/resubmission/`:
`20260909_r9ac_forward_scope_v2`, `20260909_r9ac_forward_native_v1`,
`20260909_r9ac_forward_public_v1`, and
`20260909_r9ac_forward_reduction_v1`. Earlier scope_v1 remains preserved; this
review does not relabel it as the executed acquisition's source.
