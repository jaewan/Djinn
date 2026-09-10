# Merged A40 white-box comparison: bounded pilot completed

The fresh three-arm comparison is accepted. All three five-cut qualifications
and all three pilots pass 74/74 independent checks each. The final reader accepts
common scopes, executable source identity and the prospective arm order. This
completes a pilot, not publication repetitions or an application-value claim.

## Scope and source

Source HEAD `80b5a03`, plus the prospectively written and captured
`whitebox_13b_timing/MERGED_A40_WORK_ORDER_20260910.md`. No runtime or harness
implementation changed. Each acquisition preserves its actual source files,
source manifest, tracked patch and worktree status. Source/checkpoint boundary
checks passed throughout; this report and subsequent plan edits postdate them.

Local A40 UUID `GPU-889f95d1-3f7d-a668-d9a9-8642015a3d22`, driver 560.35.03;
Python 3.11, Torch 2.8.0+cu128, Transformers 4.44.2. Actual Llama-2-13B at
`5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1`; same deterministic 2048-token fixture
and fresh merged native5/audit5 references as the functional qualification.

All outputs are complete `[1,2048,32000]` FP32 owning CPU tensors (250 MiB each),
received over sockets. Five outputs stay alive through each episode's close,
then are saved. Setup, checkpoint validation and evidence persistence are outside
the episode. Pilot order: recompute, retained, Djinn; one complete cut10 warmup
per arm, then cuts 1/10/20/30/39, one observation each. No score-dependent reruns.
All six guarded roles returned zero, without foreign GPU users, and released
their owned processes and GPU contexts. The 900-second deadline was unchanged.

Both native policies use fresh pinned output allocation and completion fencing.
All 30 output metadata entries in each baseline pilot report actual pinning.
The qualified Djinn output path is unchanged; its metadata does not expose that
same pinning field. No historical pageable baseline is used for these ratios.

## Complete episode results

Milliseconds; an episode includes two full captures, park/restore, three resumes
(identity/intervention/identity-after), and close.

| Completed-layer cut | Recompute | Retained | Djinn | Djinn / retained | Djinn / recompute |
|---|---:|---:|---:|---:|---:|
| 1 | 5478.16 | 5475.40 | 5969.93 | 1.0903 | 1.0898 |
| 10 | 5468.26 | 4875.67 | 5062.00 | 1.0382 | 0.9257 |
| 20 | 5499.31 | 4180.46 | 4375.46 | 1.0466 | 0.7956 |
| 30 | 5467.89 | 3442.97 | 3642.01 | 1.0578 | 0.6661 |
| 39 | 5514.63 | 2795.19 | 2994.22 | 1.0712 | 0.5430 |

Djinn is slower than the capable retained worker at every cut in this block.
It is faster than recomputation at cuts 10–39, but slower at cut1. The depth
trend is consistent with retained arms executing less suffix work; this is not
a new causal profile or a claim that only Djinn can reuse a prefix.

Do not hide request-level costs inside the two full captures: at cut39 the
identity response is 224.27 ms for Djinn versus 148.98 ms retained (about 50.5%
higher), while recompute is 1104.80 ms. Restore-inclusive first response is
230.16 / 151.16 / 1104.95 ms respectively. The episode ratio of 1.0712 is not a
universal 7.1% abstraction tax. Other operations and cuts have different costs.

## Resources and limits

Reported worker CUDA peak reserved is 25.824 GiB recompute, 26.451 GiB retained,
and 28.133 GiB Djinn. Worker lifetime peak RSS is about 9.885 / 9.885 / 26.175 GiB;
client lifetime peak RSS about 1.708 / 1.701 / 1.742 GiB. These observations
include setup/history and allocator reservations; they do not isolate live state
cost or establish an intrinsic memory requirement. All declared resource checks
passed. This pilot does not establish a Djinn memory advantage.

One fixed-order block cannot establish statistical significance, equivalence,
stable ratios or eliminate order drift. The recompute policy legally exploits
the fixture's equal prefix and final-token all-channel replacement. Output
memoization is excluded equally; the repeated known history could admit it as
an application policy. Consequently the result is about uncached execution
policies, not best possible application latency or a new comparative C2/C3 edge.
This is A40 evidence, not reconstruction or certification of an old H100 run.

## Gates and evidence

Focused timing CPU gate: 103 primary tests plus 74 separately counted subtests,
zero failures/skips. No full-repository suite was run. All qualification and
pilot audits accept 74/74 each, including complete output/reference comparisons,
source/resource/endpoint checks; qualification adds lifecycle/refusal controls.
The final cross-arm reader sets `accepted=true`, `statistical_significance=false`
and `application_benefit_established=false`.

Local root: `artifacts/merged_timing_a40_20260910/`. Each scope, role, audit and
comparison is preserved; raw evidence is local and is not committed to Git or
claimed independently backed up. Comparison manifest SHA256:
`db03e23bd713a18f5b7cde103841cbf3e0396c5e7f42ca835cdb298bb20e2647`.

| Capture | Manifest SHA256 |
|---|---|
| qualify_recompute | `00f275bfc5552978ac40bd09057d70cdee1792223262e5ff4ff3a41274a06560` |
| qualify_retained | `bba2d7d01e16936351207fc57507eb1e57a26dcce300fd737d36cc4ea85bb5fa` |
| qualify_djinn | `46a28b140986165317286c87191e505ceeb6450db698daa11ca01e2c97ad3219` |
| pilot_recompute | `1c402a199928bd8c2174cbd25ffb16ab192d32fefd890d73e58914ec51169767` |
| pilot_retained | `36235e80a945755f14caa4ed7f0e90d2c189f05644f73d4fb2a2c8e72620583a` |
| pilot_djinn | `9b8faf0fcf5f421fd1c32752441c06766676f783c23c490eb714fba1821e0f29` |

## Decision

Close this bounded work order: the missing fresh comparison now exists. Retain
both the reuse benefit relative to recomputation and the loss to retained.
Do not reopen a broad transport/placement optimization campaign from this one
block. Next local priority is merged switching capture/launch qualification for
the already selected immutable-image policy. White-box publication work is a
prospectively repeated target-hardware campaign, with per-request as well as
episode reporting. Capacity qualification remains a separate unresolved cell.
