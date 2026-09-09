# R9-N / N0 — one claim, one bounded placement diagnostic

Decision: **SELECT_BOUNDED_DIAGNOSTIC**. Primary purpose: C3 implementation-cost
evidence for the existing reusable oversized continuation primitive. C2 useful
application performance/capacity and overall submission acceptance remain open.

**Operation and evidence.** Use the supported six-output OPT-30B lifecycle at
the existing cut 27: donor/capture, park, another owner B, independent resumes
from A's original checkpoint, and close. Actual requests, placement, full outputs
and selected suffix work were qualified in R9-I; later J preserved the operation
while repairing completion and observing all-operation peaks. The interleaving
is controlled, not a measured human trace. This is a useful service primitive,
not an established localization/application-quality result. GPT-2's held-out
head-analysis findings are not evidence of OPT task quality.

**Proposed benefit.** Djinn should not require avoidable duplicate resident
storage or extra weight transfers merely to expose the existing reusable
lifecycle boundary. Investigate whether an identified layout cost can be removed
under the same whole-GPU/host limits and lifecycle semantics. No intrinsic
algorithmic exclusivity, latency win or integration-effort saving is assumed.

**Capable alternative.** Existing actual NNsight/Accelerate tail33, pinned host
weights and no-clear policy, independent requests and original-state retention.
Its immutable dictionaries and serialized calls may satisfy this history without
Djinn's general event/version machinery. It retains all legal reuse and placement;
do not add machinery solely to equalize internals or worsen the comparator.

**Why this diagnostic.** R9-I's 55.133 versus 51.687 GiB episode movement has a
specific one-layer-times-three-full-calls difference. Full donor/capture/B calls
occupy 92.7% at cut 27; explicit phase/close calls occupy 0.94%. These select the
placement investigation rather than RPC tuning; they do not causally decompose
the measured 8.28% latency gap. Host memory and startup peaks must remain visible.

**N1 question and gates.** Reconstruct exact unique resident payload, alias copies,
whole-block staging and unused bytes in both captured layouts. Check whether one
narrow repair can change relevant movement or memory cost without reducing required
private-state budgets, relaxing the 40-GiB live-GPU / 112-GiB host ceilings, or
redesigning the streamer. A derived single layout is not a size sweep. If changing
an internal ring cap is proposed, derive it from bytes before execution, retain
the same whole limits and Data/Stack settings, and compare a fresh unrepaired
control at that same cap. A ring increase alone is not repair evidence.

**Prospective N1 refinement (before GPU execution).** One derived ring cap is
42,682,716,160 B (39.75137710571289 GiB), leaving 266,956,800 B below the
unchanged whole-GPU ceiling for all other allocations. This is a fit calculation,
not a measured peak. The first proposed interpretation (legacy tail32 versus
exact-alias tail33 at this same cap) was wrong: actual registration order puts
`lm_head` last. Legacy first-fit selects 33 layers then streams the head; exact
alias sharing retains the same layers and the already-resident shared head.
Hence also qualify a fresh original 39.5-GiB legacy tail32 control, whose total
episode traffic is lower than the derived-cap legacy control. The four arms are
old best Djinn, same-cap unrepaired Djinn, candidate Djinn, and unchanged informed
NNsight tail33. This is one derived candidate, not a cap sweep. No performance
claim may rely solely on the unfavorable new-cap control. Exact sharing is an
opt-in fractional-layout change; fully-resident exact mode refuses before writes.

**Losing outcome.** Close the latency-repair branch if the proposed change cannot
alter movement under legal resources, requires a second independent architecture
change, or yields no decision-relevant cost improvement. Do not repair aliasing
merely because it sounds efficient, claim an allocation estimate is a measured
peak, or acquire extra cells until one wins. If one candidate survives, qualify
it on CPU, then run one development-case/cut diagnostic with actual copies and
the independent full-output oracle before selecting any complete comparison.

**What a positive result buys.** A lower cost for the same primitive strengthens
the affordability evidence; it does not establish C3 by itself. Relative
incremental integration responsibilities remain to be substantiated (see
`R9N_VALUE_REVIEW_20260908.md`). No new application, pressure campaign, cloud,
manuscript, commit or broad hardening is selected. The fixed-head projection
preflight gap is not on this original residual-continuation path and remains
recorded rather than folded into this repair.
