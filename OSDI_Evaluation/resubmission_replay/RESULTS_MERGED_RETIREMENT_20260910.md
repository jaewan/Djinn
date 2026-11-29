# Merged switching/retirement integration: complete bounded diagnostic

All six fresh guarded A40 roles completed at source `d85990d`. The independent
version2 reduction passes **103/103** checks, with `experiment_complete=true`
and `performance_qualified=false`. The missing owning-response scope/launch
integration is now qualified; this is not a full200 or publication campaign.

## What changed

The additive `campaign_readiness/retirement_owned` package binds a new experiment
schema, exact guard route, service entrypoint and independent reader. It installs
the existing owned receive observer rather than the legacy byte-response recorder.
All actual received buffers are preserved after service close; receive hashing
is explicitly charged inside the instrumented endpoint. The reader verifies
the original receive body independently of Djinn's decoder, full numerical
outputs, image integrity/ownership, copy history and cleanup.

No `djinn/` production code, placement policy or baseline algorithm changed.
The guard gains one explicit lane; the shared reader gains optional lane/source
parameters whose defaults preserve legacy behavior. Old schemas/captures are
not relabeled, and their timings are not combined with this observer version.

Focused CPU evidence: 161 inherited retirement/protocol/service/reader/owned-wire
cases passed; the corrected 17 new binding cases plus 31 existing guard cases
pass together (48). These are 209 distinct focused cases across commands, not
a full-repository run. The first combined run had six test-fixture failures:
relative importlib imports patched a different protocol instance from the
canonical launcher import. Canonical imports corrected the fixtures; all 17
new tests then passed. No failed GPU acquisition was rerolled.

## Frozen experiment and acceptance

Actual Llama7B, Mistral7B and Phi2, original control12 G50 trace, 25-GiB controlled
weight budget; exact inputs/checkpoint identities and accepted historical
prerequisites are in the new scopes. Both public modes retain the same
33,519,663,104-byte authoritative parameter-image payload and complete image
digests. The sole between-mode treatment remains immutable-parameter retirement
copy-back versus reuse. Auxiliary preservation, setup copying, weight H2D,
fences, physical detachment and owned cleanup remain required.

Order: fresh reference, unchanged native pinned LRU, copy_back_0, reuse_image_0,
reuse_image_1, copy_back_1. Each accepted prefix preceded the next launch;
incremental check counts were 4, 19, 40, 61, 82, 103. All 48 public and 12
baseline request outputs pass against fresh repeated native IDs and complete
final logits. Each public response has qualified original owning-wire evidence.
Public copy ledgers record 6,854 events/control and 4,784/reuse. Reuse removes
46,996,494,336 bytes of trace weight D2H and 20,042,831,872 terminal bytes;
both modes retain 33,519,663,104 setup weight-D2H bytes. Zero trace/terminal
weight D2H is established by per-tensor coverage, not an absent observer.
These are copy-API observations, not hardware traffic counters.

## Timing — retain both pairs and their variation

Seconds, sums across the 12 requests. These instrumented response endpoints
exclude post-close evidence persistence and setup/image-integrity work.

| Arm, chronological order | Response sum | Generation operations | Victim retirement | Activation |
|---|---:|---:|---:|---:|
| Native baseline | 35.2309 | 32.1734 | 0.0208 | 3.0352 |
| Copy-back 0 | 30.3928 | 23.1609 | 3.8375 | 3.3894 |
| Reuse 0 | 20.4156 | 17.1220 | 0.1394 | 3.1492 |
| Reuse 1 | 20.5330 | 17.2397 | 0.1407 | 3.1477 |
| Copy-back 1 | 23.9788 | 17.0244 | 3.7103 | 3.2390 |

The chronological pairs show response reductions of **32.83% and 14.37%**,
and retirement-interval reductions of **96.37% and 96.21%**. The first response
reduction cannot be assigned wholly to the copy decision: generation also differs
by about 6.04 seconds. Copy-back0's first three generation intervals are
5.072/2.911/2.802 s versus 1.853/1.238/1.443 s in copy-back1. The cause of this
variation is not established. Preserve the first pair; do not replace it with a
better-behaved run or pool the two into a stable speedup.

The baseline's generation sum is also much higher than the later public arms.
Although its observed response sum exceeds theirs, the baseline has one episode,
a distinct native CPU endpoint, and unresolved execution/order variation. No
stable Djinn-versus-baseline performance victory is established here. Nor do the
arithmetic interval partitions independently establish a causal explanation.

Setup-through-terminal-image-integrity/release is 191.107/145.265 s for the
first public pair and 144.826/149.406 s for the reverse pair. Setup itself is
131.349 s in copy-back0 versus approximately97–98 s in the other public arms.
Those endpoints also vary; response savings do not describe whole-acquisition
cost. The existing reader retains all per-request/phase and whole-role values.

## Resources and source custody

All public sampled GPU peaks are 26.4473 GiB; public owned-RSS peaks range
40.7113–40.8896 GiB. Baseline sampled peaks are 28.9180 GiB GPU and44.0183 GiB
RSS. These are observed episode/setup peaks, not causal memory savings or
intrinsic minimum budgets. Known image storage is identical between public
modes; total process pinned bytes remain unknown. Public monitor sample counts
are301/226/224/227, with maximum observed gap4.1016 s. Limits are sampled, not
hard enforcement guarantees. All guards report no peers, no failures and no
owned GPU/process residue. No remote machine was used.

Raw root: `artifacts/merged_retirement_a40_20260910/`. Final independent audit:
`reductions/copy_back_1/`; manifest SHA256
`4e303f32683c0171fea57f7a6c6bec1da0a58f0d8ef7466f1fda8f97182a7082`.
It records reader sources and scope/capture/guard input hashes. Captures contain
executed producer sources. Raw evidence remains local, not Git-hosted or an
independent backup. This result document postdates the frozen acquisitions.

| Role | Capture manifest SHA256 |
|---|---|
| reference | `ef4ab0c6725189f89da1414b053188c6f76e0a7078a674000d8d2ecc5e26406a` |
| baseline | `a52dadafd69d9def2f0fc9906fe5b21e28d2246c04134ff9790fe7cb01860701` |
| copy_back_0 | `372537b62f97b0c4d33e230bb26b2cb839edbedafe201b46c6fb5f4815f8c7e0` |
| reuse_image_0 | `78d661fd37106b95aadaabf3b723d52347b14ead99ab97cb6fbede9f0620c533` |
| reuse_image_1 | `1a96ecb07ef1041971097585aad56c123413174211aea3196c88f6f3e78a7109` |
| copy_back_1 | `463790b8591831903e1733fe08574b7f310ee018f009e99ad9b3349899839085` |

## Decision and next work

Close the merged owning-capture migration and bounded AB/BA work order. Retain
the qualified immutable-image candidate without changing the production default.
The concrete result is omitted redundant copies with preserved correctness and
substantially shorter retirement intervals, not a new abstraction or application
claim. No additional same-trace optimization sweep is selected.

For resubmission, white-box now has a merged three-arm pilot and switching has
this merged short-trace qualification/contrast. Remaining work is the prospective
selected-policy original/full200 campaign and target-hardware repetitions,
explicitly accounting for the observed generation/order variation before stable
ratios are asserted. Actual70B Djinn correctness/resource qualification is the
largest remaining original-evaluation readiness gap. Keep that lane separate
from supplemental idle-signal pressure work and from manuscript claims.
