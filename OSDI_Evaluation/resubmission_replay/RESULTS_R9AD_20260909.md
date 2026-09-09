# R9-AD — one declared 200-request switching pilot

2026-09-09 UTC. Authority: master plan §§14.41/14.45. This is a current-build
A40 pilot in the retained original switching evaluation family, not the
original H100/model-roster experiment or a publication-statistics campaign.
HEAD remains `3d4e6b7` plus preserved dirty/untracked sources. No runtime edits,
installs, downloads, remote GPU jobs, original-manuscript changes or commits.

## Outcome

Both arms completed the same 200 requests once. **409/409 saved-data checks
pass**, including the reducer's own source/input boundary. A separate reviewer
reran the underlying evaluation: 408/408 pass. All 400 responses' 50 generated
IDs and complete final `[1,1,50257]` logits from FP16 computation match the
independently acquired native references. Baseline/native stored artifacts are
losslessly converted to FP32; public artifact dtypes remain explicit.
Placement, model identity, copy accounting, owner
history, close-before-turnover and final cleanup also qualify.

The result is unfavorable. Summed complete-response time is **124.610 s for
Djinn versus 63.300 s for the capable baseline**, a 1.96856 ratio on this one
declared trace. Do not turn this observation into a population estimate,
historical refutation on different hardware, or a favorable performance claim.

## Prospective contract and execution

- Same R9-AB pinned GPT-2 / GPT-2-medium / DistilGPT2 revisions and 23 input IDs;
  G50, batch1, FP16/eager, greedy, no EOS stopping. Every response includes the
  complete final logits on CPU; Djinn additionally traverses its real socket.
- Exactly one Python3.11 `Random(20260909).choices` trace, ranks A/B/C and weights
  `1, 1/2, 1/3`, frozen before acquisition: A125/B44/C31. The literal sequence,
  generator and digest are in the sealed scope. No seed search or repeat trial.
- Empty initial device caches; all three pinned-host models prepared before
  the trace. First kernel use is charged inside it, not mislabeled as warmup.
  Separate native references are reused only because the numerical task and
  immutable model/input identities are unchanged; their short trace is not
  rewritten as a 200-request acquisition.
- A 1-GiB **logical weight ceiling**, not equal total HBM. The baseline retains
  one worker, immutable pinned host images, unique tied storage and packed
  byte-LRU. Djinn uses the actual controlled contiguous ring/turnover path;
  its legal competitor advantages are retained.
- The 8-GiB host gate is each process's observed VmHWM, not an OS-enforced cap
  or matched aggregate host allocation. Unknown complete pinned-memory
  measurements remain unknown, not zero.
- Main ran baseline then public, sequentially on the same local A40. Guard
  elapsed times were 78.968/165.710 s; 75/157 census rows report no foreign GPU
  process, both exits are zero, both final censuses empty. No host exclusivity
  or fixed-clock claim. No GPU execution on `na1` was necessary.

## Observed costs and placement

| Quantity | Capable baseline | Public Djinn |
|---|---:|---:|
| Completed requests | 200 | 200 |
| Hits / misses / evictions | 150 / 50 / 48 | 116 / 84 / 83 |
| Summed complete responses | 63.299867 s | 124.609870 s |
| Summed response-plus-close cycles | 63.311693 s | 125.094512 s |
| First request start to last close | 68.218427 s | 148.377089 s |
| Recorded host preparation | 2.729343 s | 2.673367 s |
| Weight H2D API-copy payload | 19,036,692,480 B | 41,257,103,360 B |
| Victim weight D2H API-copy payload | 0 B | 33,239,687,168 B |

Buffer copies are additional: baseline H2D729,810,288 B/D2H0;
Djinn H2D1,333,791,216 B/D2H1,308,625,344 B. These are observed API-copy
payloads corroborated against actual storage inventories, not hardware DMA
counters or measured link bandwidth. Table copy totals cover trace requests,
not host setup or terminal retirement. Final Djinn retirement is separately
recorded at 0.116765 s. All models are retired at the final inventory.

The policy counts match the prospective independent predictions. This does
not mean Djinn's LRU implementation is incorrect. Unique A+B weights occupy
958,525,952 B and fit in 1 GiB; their current ring footprints occupy
1,138,647,040 B and do not. Tied duplication changes a popular-pair fit decision
in this fixture. Contiguous fragmentation is another disadvantage: alias
deduplication alone need not recover the packed baseline's hit count. Neither
hit rate generalizes to the original untied Llama/Mistral roster.

## The largest gap is inside execution, not weight movement

The following sums use **non-overlapping enclosing operations**: public
`reactivate`, `retire`, `forward`, and `close`; corresponding baseline activation,
retirement, generation and close. Public `h2d`/`d2h` records nested inside those
operations must not be added again.

| Enclosing operation | Baseline | Djinn |
|---|---:|---:|
| Generation, including its output boundary | 62.353894 s | 114.605928 s |
| Activation | 0.892454 s | 4.224525 s |
| Victim retirement | 0.049788 s | 5.767903 s |
| Explicit close | 0.011549 s | 0.483082 s |

Generation's 52.252034-s difference is 85.2% of the observed 61.310003-s response
gap. Independently observed public worker-forward spans total 113.179706 s.
Only 1.426222 s of its enclosing generation intervals is outside that worker
span; this residual is not pure RPC time. Time outside that worker boundary
cannot explain most of the gap, while worker-internal framework/transport-related
cost remains unattributed. Hit generation also remains roughly twice
the baseline for each model. Miss/hit contexts differ; do not fit a universal
fixed execution floor from these subsets.

Merely subtracting all recorded public activation/retirement spans would leave
most of the difference. This is descriptive accounting, not a causal bound on
an implementation change that could also affect execution. Alias-aware
placement and immutable host retention are
separable potential improvements, not the dominant remedy demonstrated here.
R9-AC already found the ordinary decode body inherits the slower same-worker
context; it did not justify a production-loop rewrite. The shared execution
cost remains unattributed, and no runtime optimization was made in this packet.

This timing contrast includes public service delivery versus a native retained
worker. It measures the declared service's cost, not equal wire protocols or
an isolated network tax. One acquisition per arm is sufficient for this bounded
readiness observation, not significance, equivalence or publication CDF claims.

## Evidence overhead, tests and limitations

The old observer retransmitted every prior copy event on every observation.
The new harness-only adapter transmits each event once and records hash-checked
prefix references. The worker still scans cumulative history and the encoder
validates prefixes: **no O(N) total-CPU claim** is made.

Actual acquisition: 37,407 distinct copy records over 212 observer frames,
versus 3,741,765 entries if those same prefixes were retransmitted in full.
The decoder's final event sequence exactly equals the independently saved
worker copy trace. Invalid counters, rewritten/deleted prefixes, changed worker
identity, duplicate frames and failed sends are covered by discriminating CPU
checks; the adapter does not change model execution or placement policy.

Observer/evidence gaps inside the request episode total 4.906734 s for baseline
and 23.282576 s for public Djinn. They are outside response/service-cycle timers
but may still affect host/clock conditions. Public final result serialization
adds 7.675093 s, ledger serialization 0.546080 s, outside the last-close episode;
the full guard/acquisition duration remains preserved. Post-serialization client
VmHWM is 858,746,880 B; public worker peak3,528,241,152 B; baseline peak
3,285,389,312 B. This is not evidence of equal aggregate host cost.

The maximum observed GPU live allocations are baseline1,032,885,248 B and
public1,128,990,208 B; maximum reserved allocations are1,176,502,272 B and
1,145,044,992 B, respectively. Empty final model/session ownership does not
release Djinn's 1-GiB arena: final live bytes remain1,082,261,504 B versus the
baseline's8,519,680-B workspace. Both processes exit and leave the GPU empty.

The final focused CPU gate passes **29 primary tests and 40 subtests**, with
no failures/skips/collection errors. Its 87 primary phase reports and JUnit's
29 testcase elements/69 reported tests are kept distinct. CUDA stayed hidden
and uninitialized. All 514 captured sources, including 468 Python files,
remained unchanged. The independent reducer checks all 400 real request rows,
not only the first or last request; CPU injected tensor loaders are not used
for acquisition acceptance. No old full suite was rerun.

The reviewer also rejected eight targeted in-memory corruptions of the actual
saved evidence: final IDs in either arm, final public numerical output, final
close, final worker owner, last ledger event, coherently omitted required source,
and foreign last GPU census. These are unsealed read-only review probes; their
code/output exist in the tool transcript, not a separately saved execution log.
They are not another GPU acquisition or additions to the frozen29/40 CPU count.
Original captures
and all three input seals were verified unchanged afterward.

All 287 runtime Python files still exactly match the R9-AC prework inventory.
No runtime regressions or universal correctness claim is inferred from that
identity check or this limited model/configuration coverage.

## Decision

Close the bounded switching pilot and preserve the unfavorable result. It
qualifies current service switching and a stronger comparison path, not the
old 3.1–7.2× numbers. Retain the original evaluation family without weakening
the capable baseline or requiring discovery of a replacement C2/C3 application.

Next is actual-13B common-output adapter/input preparation. Missing checkpoint
inputs remain a gate on actual-model execution, not on writing and structurally
testing the adapter. The current capture mechanism completes the initial full
forward before publishing state; describe it as captured-intermediate replay,
and disclose initial capture/park and full-episode cost. See the separately
reviewed [13B work order](model_readiness/WHITEBOX13B_WORK_ORDER_20260909.md).

## Seals and custody

All captures below are under `artifacts/resubmission/`. Guard log/status/census
sidecars are retained beside the two GPU arms. Main independently verified each
exact manifest inventory and source boundary.

| Capture | Manifest files | Manifest SHA256 |
|---|---:|---|
| `20260909_r9ad_cpu_final_v1` |525| `2ce3ceb535a0ae7984a59b60fcef7d4c39f6f3eebcf5642c947b05b296cdb4e1` |
| `20260909_r9ad_scope_v1` |247| `03408915da285b8531e6ccf5f5a66d255c431a6e3da4d044b96710a2525c5555` |
| `20260909_r9ad_baseline_v1` |648| `f1aeb7cf8d6187e1dd3041ebe00cd0cd56a0b992b91ae4cc9432e737f6d4712b` |
| `20260909_r9ad_public_v1` |925| `06de9f9e31358212641d2ba2d28f71d6a0998dfbba5ddcf170e74b348c501ec9` |
| `20260909_r9ad_reduction_v1` |246| `fc33543e250a0b9415653e6b03a1222bdabbc1fce9210730cfb7a37675eae508` |

The reused R9-AB native manifest is
`ef36fecdf0ca51ee938868d8158ba5c42e637063bb2fff79afbe45f722005bd6`.
Final preservation is indexed by
[R9AC_R9AD_CUSTODY_20260909.json](R9AC_R9AD_CUSTODY_20260909.json), whose linked
manifest must report a verified completed copy. The approved backup is outside
every worktree on the same disk, not independent-storage replication.
