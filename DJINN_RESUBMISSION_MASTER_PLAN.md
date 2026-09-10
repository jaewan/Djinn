# Djinn resubmission: research charter and gated execution specification

**Actual70B public readiness, 2026-09-10 — two distinct blockers exposed.**
The new public final-logit adapter and repaired TinyLlama G4 route pass28
checks, including bit-exact native logits and observed fractional placement.
The first70B attempt hit a300-second inner transport cap despite a2410-second
registration budget. Commit `a31a758` repairs that propagation for registration
only;129 focused CPU tests pass. The second attempt hit the unchanged112GiB
RSS guard before generation: owned RSS120,426,921,984 bytes, available host
RAM129,380,982,784 bytes; worker peak was overwhelmingly file-backed, with
473,083,904 anonymous bytes. This is not evidence of physical host exhaustion
or failed pinned allocation. Actual70B public correctness remains unqualified.
Both captures are preserved. The second guard's immediate cleanup check failed;
later process/GPU checks were empty, recorded separately without rewriting it.
See `OSDI_Evaluation/resubmission_replay/capacity_a40/RESULTS_DJINN_READINESS_20260910.md`.
Next: prospectively settle host-budget accounting for clean mapped checkpoint
pages, qualify bounded teardown, then resume the short gate. Retain raw RSS and
common safety limits; no retroactive PASS or automatic widening. G50 additionally
requires an explicit end-to-end execution-budget qualification. No new latency,
capacity advantage or C2/C3 claim; the original replay remains the priority.

**Actual70B readiness screen, 2026-09-10 — not GPU-qualified.**
Production meta block/selection logic gives 127,161,139,200 bytes of pinned
streamed backing for a 15.5 GiB legacy-three-slot ring, exceeding the existing
112 GiB guard before other host allocations. Explicit 34/36 GiB exact-two-slot
candidates reduce that payload to 104,914,124,800/103,202,816,000 bytes, but
actual VMU reservation and loader/registration peaks remain unmeasured. Nine
CPU tests pass; no GPU work or runtime change. The next gate is a source-bound
public adapter retaining final generation logits, tiny-model route qualification,
then one guarded actual70B loading/correctness attempt—not a performance sweep.
See `OSDI_Evaluation/resubmission_replay/capacity_a40/DJINN_READINESS.md`.

**Current execution frontier, 2026-09-10 — merged retirement diagnostic closed.**
Source `d85990d` adds the explicit owning-response scope/guard/service/reader
route without changing production Djinn. All six fresh A40 roles and the final
103/103 independent checks pass. All48 public outputs and the12 baseline
outputs match fresh repeated native references; owned receive evidence, image
integrity, copy inventory and cleanup pass. See
`OSDI_Evaluation/resubmission_replay/RESULTS_MERGED_RETIREMENT_20260910.md`.
Both pairs omit46,996,494,336 trace and20,042,831,872 terminal weight-D2H bytes
with equal33,519,663,104-byte host images. Retirement intervals fall about96%;
response reductions are32.83% and14.37%, not a stable causal speedup: first-arm
generation/setup variation is large and unexplained. The single native baseline
also has slower generation; no baseline victory is established. This closes the
owning-capture migration called pending below. Next priorities are actual70B
Djinn correctness/resource readiness and prospectively scoped original/full200
selected-policy/target-hardware campaigns, with generation/order variation
accounted for before stable ratios. Do not replace those with another short-trace
optimization sweep or new application search. No production-default change.

**Current execution frontier, 2026-09-10 — merged white-box pilot completed.**
The fresh actual13B three-arm qualification and timing block now pass: 74/74
checks per arm per mode, with accepted source-bound cross-arm comparison.
At cuts1/10/20/30/39, Djinn episode ratios versus capable pinned-output retained
are1.0903/1.0382/1.0466/1.0578/1.0712; versus recompute
1.0898/0.9257/0.7956/0.6661/0.5430. One ordered A40 block is not publication
statistics, equivalence, an H100 result or a new application-value claim.
At cut39 the individual identity response is224.27ms versus148.98ms retained;
the smaller episode ratio must not hide that request-level cost. See
`OSDI_Evaluation/resubmission_replay/RESULTS_MERGED_A40_TIMING_20260910.md`.
No runtime changes were needed. Older entries calling this comparison pending
are execution history, superseded by this result. Next local priority is the
merged switching owning-capture scope/launch qualification for the selected
immutable-image policy; then its bounded comparison. White-box publication
repetitions/target hardware and actual70B qualification remain open. Idle-signal
pressure work is supplemental, not a new prerequisite for original replay.

**Deferred evidence diagnostic completed, 2026-09-10:** source `7fdfe7b` moves
bounded copy-marker persistence outside phase service intervals without changing
production placement or fences. One fresh A40 capture passes the corrected
reader: 23 base checks, all 32 deferred markers, physical placement and cleanup;
40 focused CPU tests pass. Warmed server park is 38–40 ms and restore 25–28 ms.
These are diagnostic observations, not a paired runtime speedup. The original
reader's return/session-schema error and failed audit are preserved. See
`OSDI_Evaluation/resubmission_fleet/idle_signal/DEFERRED_PROFILE_20260910.md`.
Next: qualify a mixed immediate/tool schedule and a capable demand-eviction or
recompute policy before pressure comparison. Separate physical qualification
from client journaling/sampling in service timing. Pure-tool policy equivalence
and the absence of comparative C2/C3 evidence remain unchanged.

**Phase attribution correction, 2026-09-10:** two real warmed profiles and a CPU
probe locate substantial critical-path cost in the evaluation shutdown observer:
four real fsync calls around each placement copy. The actual marker takes about
67 ms for its two fsyncs. The prior 250-ms tool expiry therefore is not a runtime
break-even or negative application result. Source/pure-tool policy equivalence
remains valid. See `OSDI_Evaluation/resubmission_fleet/idle_signal/PHASE_ATTRIBUTION_20260910.md`.
Next: bounded deferred evidence persistence with separate service/durable
endpoints and a new observer qualification, retaining fences, physical checks
and ownership. No runtime optimization, corrected latency or speedup is claimed.

**Idle-signal benchmark correction, 2026-09-10:** the owner selects testing the
framework's advance knowledge of tool/idle phases, with hard-coded PoC signals
allowed. Before another full ready-round comparison, bind and qualify the small
staggered schedule in `OSDI_Evaluation/resubmission_fleet/idle_signal/WORK_ORDER.md`.
The real two-agent signal and request-boundary diagnostics now pass 25 checks
each at `f00965d`; 28 CPU tests pass, including saved-evidence mutations. See
`OSDI_Evaluation/resubmission_fleet/idle_signal/RESULTS_20260910.md`. Both policies
made the same decisions, and both synthetic 250-ms tools expired before parking
plus observation returned. No pressure or performance benefit is established.
Next isolate warmed phase/control/observation costs before pressure comparison;
do not reinterpret ACK latency as pure DMA or lengthen tools to manufacture a win.
The existing two-round
fleet remains a throughput/retention test. Pure tool transitions cannot distinguish
framework signals from parking at request completion. Signals-off resident mode
is not a competent demand-eviction baseline: current admission only releases
unused allocator cache, not live KV. Preserve capable baseline batching and
measure actual useful work enabled under pressure before claiming signal value.

**Fleet continuation, 2026-09-10:** fresh merged fleet qualification is selected
in `OSDI_Evaluation/resubmission_fleet/merged_replay/WORK_ORDER.md`. The old
decoder observer misses owning model responses; its replacement observes actual
receive buffers and complete decoded values. CPU controls pass; the fresh
one-session acquisition and independent reader now qualify source `652784b`:
both visits, native/FP32 witnesses, 469,819,392 bytes physically parked/reclaimed,
and clean shutdown. See `OSDI_Evaluation/resubmission_fleet/merged_replay/RESULTS_20260910.md`.
Projected 80-session source/resource qualification and comparison remain next.
No updated fleet performance result is available yet. Historical gates remain
unchanged; the capable LMCache policy retains batching and its 2-GiB KV setting.

**Local continuation, 2026-09-10:** capacity source/custody is committed at
`bf835cf`. The opt-in owning-response capture/independent reader passes 240
focused CPU cases (25 new, including250MiB receipt); the legacy recorder remains
unchanged. Retirement still needs a versioned scope/launch binding before GPU
use. Fresh merged-source actual13B qualification has now passed: cut10 32/32,
then all five cuts136/136 with75 full outputs (§14.59). Historical H100 raw evidence is needed to verify
historical results, not to block fresh A40 acquisition. See retirement's
`OWNED_CAPTURE_WORK_ORDER.md`. No new comparative performance claim is made.

**Integration update, 2026-09-10: owner-authorized source consolidation on
`work/h100-integration-20260910`.** The branch combines A40 49b11723 (through
review commit 4280c6d) and H100 497fc582 with no textual conflicts (merge `b1f6226`). Combined CPU checks pass 468 cases;
a fresh clone verifies 169 imports without CUDA and repeats 166 passing tests. This is a
local development merge; fresh selected actual13B GPU qualification subsequently
passed as recorded in §14.59, not a publication performance campaign.
The original-wire retirement recorder still requires a versioned owning-response
adapter; H100 raw evidence remains unavailable locally. Historical acceptance
below does not qualify the merged source. See
[the integration report](OSDI_Evaluation/resubmission_replay/RESULTS_H100_A40_INTEGRATION_20260910.md).
The capacity-A40 package is now copied into this branch; the original dirty
checkout remains untouched. Actual70B Accelerate P48/G50 completed at GPU36GiB
(758.223s including prefill); GPU32GiB was resource-aborted at the frozen
256MiB global-swap-growth limit. Cross-placement consistency is unestablished.
This is not an L4 result or completed comparative qualification. See
`OSDI_Evaluation/resubmission_replay/capacity_a40/STATUS.md` and its custody record.

Updated: 2026-09-10 UTC. Revision: **H100/A40 source merged; fresh actual13B five-cut136/136; retirement versioned launch migration and comparative timing remain pending**.
**Current authority: §14.41, with resource scheduling in §14.47 and selected checkpoint download in §14.49; completed handoff: §§14.42–14.52; retained experiments: §14.53; source-publication prerequisite: §§14.54–14.55; actual-model qualification: §14.56; completed pilots: §14.57; active local work and remote collision boundary: §14.58.** The owner confirms that OSDI'26 was accepted,
retracted for administrative reasons, and cleared for ASPLOS resubmission.
Reuse of the original contribution, accurate prose and benchmark families is
selected; finding an additional contribution is not a prerequisite. This does
not reinstate withdrawn numbers or override contradictory evidence.
**Section 14 governs; §§14.17–14.40 preserve execution history. R9-Z qualifies:
capable LMCache completes 160 responses/320 numerical positions below the
20-GiB observed envelope (18.830 GiB peak;118.784s service). The old 41.36-GiB
baseline reservation is not intrinsic. The bounded C3 repair also qualifies:
167 CPU tests, six GPU tests and an actual failure-fence control. Overall NARROW;
strong comparative C2/C3 remains unestablished.**
**Current decision (§14.41):** retain the selected C2/C3 negative findings and
close those application branches, but supersede their blanket stop on original
evaluation replay. Select R9-6 bounded multi-model turnover and parallel
readiness work for original capacity, white-box and overhead evaluations.
C3's finite effect, cancellation and completion repairs establish validity,
not comparative value. **R9-AA bounded turnover is now qualified:** one real
public A→B→A acquisition, independent complete-output oracle, corrected 53/53
saved-data checks, and 250 final focused CPU tests. Tiny common-endpoint
white-box checks pass 18/18 on CPU and separately 18/18 on A40. Original
comparisons are still incomplete. **R9-AB's short three-model G50 acquisitions
have completed:** both arms'12 outputs match independent native IDs and full
final logits, with actual placement and cleanup independently inspected.
Formal saved-data reduction passes31 grouped checks; the sealed mutation audit
detects42 specified corruptions (§14.43). Its instrumented resident hits are
roughly2× slower than the baseline despite zero model movement. Same-worker
observer and execution-mode controls qualify53/53 and48/48 correctness checks,
respectively, but do not explain that gap: the observer effect is small and the
mode sequence has strong order variation. The selected bounded same-worker
plain/production-loop comparison has now completed under R9-AC below;
this is not another application hunt. R9-AB final focused integration
passes382 tests plus26 separately counted subtests, with no failures/skips;
failed runner-collection captures remain preserved. All287 captured runtime
files are unchanged. Copy-only custody is indexed by the R9-AB receipt below;
no production optimization, new comparative win or publication-ready verdict
follows. **R9-AC completed (§14.44):** attribution102/102, full-forward17/17,
and finalCPU115 primary tests plus24 subtests pass. Both decode bodies inherit
approximately500ms inside the same worker. Full128-token CPU-logit delivery is
90.4–104.7ms public versus7.7–13.2ms native; this output contract does not support
a small fixed tax. No runtime optimization is selected from these observations.
The scoped cache audit lacks actual13B/70B inputs; the legacy white-box prompt
constructs1031 tokens with the available mirror tokenizer, not2048. Original
checkpoint correctness and H100/L4 replay remain unqualified. **R9-AD completed
(§14.45):** both200-request arms qualify409/409 saved-data checks, with29 primary
CPU tests and40 subtests. Djinn has116hits versus150 and124.610s summed response
time versus63.300s for the capable baseline. Generation intervals contain85.2%
of that observed gap; this is descriptive accounting, not causal attribution.
No model/policy weakening or runtime optimization followed. **R9-AE completed
(§14.48):** the five-cut tiny CPU preparation qualifies116/116 saved-data checks,
with147 primary tests and113 separately counted subtests. All75 complete outputs
are retained. Separate authoritative host images and current backing are checked
for immutability; the real public algorithm is exercised through modeled
transport only. A bounded standalone GPU diagnostic finds an18.175ms reversible
factory contrast, insufficient to explain the approximately500ms worker
observations; no runtime optimization follows. **R9-AF completed (§14.49):**
the owner-authorized Llama-2-13B safetensors/tokenizer/config download completed
at immutable revision `5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1` (26,034,162,834B).
Full payload/config/input preparation passes. Actual native/retained and real
public execution on the local A40 qualifies all five cuts with136/136 independent
checks and75 complete FP32 outputs. Each cut physically parks30,451,712B of
private state, restores/intervenes correctly and releases owned resources;
inert cleaned lease metadata remains explicitly observed. Small shared-functional
qualification on na1 independently passes136/136, not13B or performance evidence.
Final CPU gate:79 primary tests plus96 subtests, zero failures/skips. All287
runtime files remain unchanged; no runtime repair or optimization was needed.
The original failed small public capture is retained with its measurement-
contract correction. The earlier CPU runner remains deliberately tiny-only.
**R9-AG completed (§14.50):** shared-na1 small functional and actual13B local
qualifications pass74/74 per arm. One ordered recompute/retained/Djinn pilot
also passes74/74 per arm and the independent three-arm gate, with90 complete
pilot outputs including warmups. FinalCPU:103 primary tests plus74 subtests.
Djinn takes14.240–18.221s per episode versus3.824–6.366s retained; per-cut
Djinn/retained ratios2.806–3.768 are a negative single-block observation, not
statistical claims. Atcut39 identity, client delivery is2,041ms versus55.66ms
reported executor time. The large outside-executor residual is not attributed
to a cause yet; parking/restore/close take only16.6–32.1ms per Djinn episode.
All287 runtime files remained unchanged in R9-AG. **Historical next step
(§14.51, now completed by R9-AH):** one bounded full-output
delivery-path diagnostic, with original-roster switching/overhead preparation
in parallel. Do not repeat13B functionality or reopen application discovery.
Qualification instrumentation and checkpoint hashing are not inference latency.
Submitted input/revision, H100/L4 timing and remaining original-model cells
are still unqualified; actual13B functionality is not a restored speedup.
Unresolved cost is not an indefinite replay gate; publication readiness is not
implied by successful mechanism qualification.
**R9-AH completed (§14.52):** response-copy attribution led to one wire-compatible
single-Tensor serializer optimization. Both actual13B captures pass 29/29
independent checks; one instrumented pair observed 14.190s → 12.902s per episode,
not a statistically established speedup. Parallel tiny Llama/Mistral/Phi G50
switching qualifies 34/34 on na1 using the captured pre-optimization runtime.
**Historical R9-AH boundary:** actual original-roster checkpoints and public GPU
P128 were then unqualified. R9-AI has now closed those selected A40 functional
cells (§14.56): G50 36/36 and P128 13/13 independent checks pass.
**Those pilots and the bounded retirement contrast have closed (§§14.57–14.58).**
The local reuse candidate is qualified on its selected original-roster trace.
Keep the unfinished H100 response-delivery work separate, then integrate completed
source deliberately and finish the retained evaluations. No new C2/C3 advantage
follows, and no publication-level speedup is inferred from this small diagnostic.
R9-Z remains a baseline-only observation, not a new paired ratio. Source/backup
custody is recorded separately from scientific acceptance.
**R9-Y completed:**746 CPU tests/34 subtests; all320 numerical positions per
arm and all required lifecycle/evidence/process gates qualify under1,618 frozen
sources. No runtime/X source edits, GPU repeats, new numerical extension or
remote GPU use. Immediate immutable CPU snapshots precede service completion;
evidence-durable and full episode remain separate. Resumed-worker/placement time
increased while client waits fell, so no causal speedup/kernel-regression claim.
Three agents implemented/reviewed disjoint pieces; main integrated, acquired and
accepted. Both na1 handoffs were verified/incorporated selectively. Owner permits
idle na1 GPU overflow without disturbing others; local resources sufficed.
**Resource update (§14.47):** the owner permits bounded functional GPU tests and
development on shared `na1` while other jobs retain memory. This is not an
exclusive-device qualification or permission to interfere with those jobs.
Performance measurements remain on the idle local A40 under the strict guard.
§§14.41–14.53 supersede older "next" pointers below. Cloud purchase remains unapproved;
claim-specific replay preparation no longer depends on a new C2/C3 advantage.
**Historical R9-W outcome:** the fleet retains80 distinct generated host images and
completes81 responses, not80 two-visit histories. Its terminal epilogue drains
all pinned-host reservation to zero with actual worker/client exit. Pressure
refuses before execution, then parking releases1,879,277,568 live device bytes;
the unchanged controller reclaims cached segments and the identical same-owner
request generates and continues correctly. The failed first pressure audit is
preserved; corrected CPU-qualified reduction of the SAME acquisition passes.
Final focused CPU gate:418 passed,17 subtests passed, four existing gated skips.
Exactly two runtime files change for the false lost-KV retry defect;283 remain
unchanged. Next: complete opt-in80-history qualification and one fresh capable
offload/recompute comparison, not another general allocator diagnostic (§14.35).
**Historical owner authorization:** R9-W bounded public shutdown and generation-pressure
work with parallel agents, on this machine; `na1` only if local resources overflow
(§14.35). Local resources suffice, so no remote work is selected. Full campaigns and
repeated trials are unnecessary at this stage. R9-T's bounded pilots are closed
with copy-verified custody (§14.32). The below R9-S authorization/status is
historical and not authority to restart pressure_v3.
**R9-V outcome:** 198 focused CPU tests and 13 subtests passed. Three pinned-host
allocation/teardown probes and one real-KV pressure probe pass independent raw
reduction and unchanged monitoring. Explicit host release drains measured
40/70-GiB reservations; the new cached baseline passes too, so no timeout repair
is claimed. Parking releases 1,879,277,568 live device bytes and the existing
controller then completes the same 3,758,555,136-B restore it previously refused.
Separate pointer-range reuse is observed. All 285 runtime files remain unchanged
in this packet. Next: real public-worker quiescent shutdown/transfer qualification,
then one public pressure witness, before a small matched comparison (§14.34).
Overall NARROW; component success does not supply the comparative core.
**R9-U outcome:** 201 focused CPU tests passed, two existing gated tests skipped;
one ten-call public smoke and its independent raw-data reduction passed.
Long delivered outputs match the sealed native reference; G1/EOS/full-forward
contracts, actual KV placement and cleanup pass. Projection remains opt-in;
default/full admission can be stricter, not its output contract. Public large-pool
shutdown and generation under pressure remain unqualified; R9-V closes only
component gates. Overall
NARROW; see §14.33 and its bounded next decision, not another full campaign.
**Earlier owner authorization:** proceed with the numerical-policy work and
actively parallelize expert review/implementation. The binding prospective
[R9-S protocol](OSDI_Evaluation/resubmission_fleet/PROTOCOL_R9S.md) separates strict
same-backend transfer correctness from an explicit 0.05-nat per-token likelihood
contract against an offline FP32 reference. It does not rewrite R9-R's failure.
Calibration/confirmation precede any pressure comparison; no new result is
implied by this selection. Overall NARROW remains.
**Closed R9-S status:** calibration, repaired confirmation v4 and original
80-case workload v2 passed under matching Python freezes. Workload v1
stopped because a no-offload reuse check wrongly excluded legal recomputation;
its failed capture is preserved. Both S3 matrices stopped on monitoring timeouts:
v1 after10 validated cells, v2 after21. No third matrix is selected and no
comparative ratios are admissible. Qualification remains passed; comparative
performance remains incomplete. Measurement reliability is the immediate next
gate, ahead of the separate workspace/admission investigation. See §14.31 and
the [R9-S record](OSDI_Evaluation/resubmission_fleet/RESULTS_R9S_20260908.md).
**2026-09-08 owner authorization:** connect real public continuation correctness
to the original many-live/few-active scenario. R9-R is a descriptive fleet
experiment, not reopening the rejected white-box candidates or restoring
80-versus-48. Qualification precedes pressure/timing; the capable offloader may
cache, recompute and batch. [Frozen packet](OSDI_Evaluation/resubmission_fleet/PROTOCOL_R9R.md).
**R9-R bounded execution closed:** R1 public-path and R2 actual vLLM/LMCache
qualifications passed at N=2 for both 512/8,192-token contexts. The expanded
N=80 native reference fails the exact-token gate at one 8K visit; the disagreement
reproduces without Djinn. **R3 pressure matrix NOT RUN.** No 80-agent or density
claim follows. Next priority is a prospective numerical-oracle policy, not a
runtime optimization. [R9-R result](OSDI_Evaluation/resubmission_fleet/RESULTS_R9R_20260908.md).
Overall NARROW remains.
HEAD remains `3d4e6b7`; executed R9 work is source-captured and uncommitted.
**Owner decision, 2026-09-08: defer broad transparency engineering.** Keep bounded
model-source/residency transparency; applications may supply explicit lifecycle
operations and named adapters. §1.6 records the resubmission wording and what an
unimplemented analyzer cannot establish. **R9-Q has now executed §14.29's
comparator-first gate:** reject per-pair residual interpolation as a strong
comparative prototype; no application/GPU pilot selected. Three known lifecycle
seams reproduce in bounded CPU diagnostics, not a composition correctness PASS.
See the [R9-Q result](OSDI_Evaluation/resubmission_composition/RESULTS_R9Q_20260908.md).
This closes one candidate, not every possible application or the research project.
Status remains **NARROW / strong comparative core unestablished**.
**Historical R9-J recommendation:** NARROW, with manuscript/cloud deferred at
that stage; §14.41 now governs replay selection. **R9-J's
implementation, decision experiments and verified copy-only custody are complete
(115 captures).** The new application is qualified, but five fresh paired comparisons
do not establish a reliable Djinn advantage. The owner delegated scientific
scope/acceptance choices to the coding/research agent; that changes decision
authority, not the evidence required for a strong resubmission core.
**R9-K experiments and 16-capture copy-only custody complete (§14.23).** The adaptive instance
does not establish capacity value. A separate growing-batch prototype reduces
native development-map latency 26.47%, with captures charged and independently
checked outputs. Actual NNsight can express the same schedule on CPU.
**R9-L symmetric service integration/comparison is executed (§14.24).** All four
configurations qualify and all twenty complete 48-case runs pass the frozen
task/precision/resource/source gates. Growing/fixed latency geomeans are 0.92953
(Djinn) and 0.90782 (NN), with block ranges crossing one. Growing Djinn/NN is
1.22996, not a comparative win. Final focused CPU gate: 207 tests + 72 subtests;
actual NN CPU: 2 tests. Copy-only closure verified 45 captures.
**R9-M counterfactual and attribution packet is executed (§14.25).** The 24
development singleton maps qualify without saved deep prefixes: 960 observed
block-row evaluations per case, maximum error 0.0001526 nat against 0.05.
Final focused CPU gate: 71 tests + 96 subtests. Fresh independent reviews verify
the raw results; all 283 runtime files stayed unchanged. Closure copy-verified
21 captures, with the final tracker preserved separately. No timing or full fused-application
claim follows. Close this static map as a persistence-necessity candidate.
**R9-N (§14.26) COMPLETE; placement optimization closed.**
The qualified exact-alias/derived-ring profile moves 6.25% fewer weight bytes and
has 5.18% lower observed complete-episode latency than the fresh original Djinn
profile over three paired blocks. It uses 269,914,112 B more ring storage.
Candidate/NN latency ratios reverse across blocks (GM 1.0044); no NN win or
equivalence is established. Host/GPU costs remain higher than NN. Close placement
optimization, retain the restricted opt-in profile and remain **NARROW**. The
biggest resubmission obstacle remains unestablished C2/C3 value.
Cloud/manuscript remains deferred; strong resubmission core still unestablished.

**Earlier evidence: R9-O comparative C3 assessment COMPLETE (§14.27).**
**R9-P (§14.28), bounded execution COMPLETE.** Two small runtime
repairs are tested: fixed-head clone admission and ordinary issued-work failure
fencing. The latter has an actual A40 failed-read witness (pre-fix-method control
reads 2 instead of 3; repaired method reads 3, twice each). This is not a corrupt
successful-response observation or public-server qualification. Focused CPU
checks: 144 passed, 2 explicit real-weight skips; no full-suite claim. Both P1
candidate cards close as **NO_CONSEQUENTIAL_CANDIDATE**; P2 selects no C2/C3
prototype or comparative pilot. Keep **NARROW**; P3/P4 are NOT SELECTED and P5 is
deferred. See the [R9-P record](OSDI_Evaluation/resubmission_continuation/R9P_WORK_RECORD.md).

The R9-O head producer genuinely reuses the unchanged persistent
store and existing owner/borrow/admission/cleanup interfaces. Both sides still
need specialized model/analysis code. For the exercised immutable serialized
history, straightforward incumbent factoring remains a legitimate alternative;
no substantial comparative integration advantage is established. The meaningful
head task does not require its qualification's parking/deep-state lifecycle, and
its result cannot be combined with OPT's separate cost cell into useful oversized
analysis. Five source captures verified; 283 runtime files unchanged; existing
CPU checks pass (23 Djinn tests; 2 actual-NNsight tests). **Close the present C3
argument as an unestablished strong-core candidate; retain NARROW.** R9-P has now
executed the bounded baseline-first screen: existing white-box and compiler
adaptation instances do not supply a new consequential conflict. Do not repeat
that screen or open another optimization/model/hardware hunt automatically.
Further expansion needs a newly selected scientific proposition or an explicitly
narrower objective. Affected public paths require requalification before new
claim-bearing measurements; §14.28 records this boundary and the closed queue.

**Historical performance result: R9-I improves Djinn, but does not defeat the informed incumbent.**
The qualified 39.5-GiB, tail32, one-slot profile reduces paired episode latency
20.02% / 9.74% / 10.06% at cuts 15 / 27 / 39 versus the fresh 37-GiB control.
It remains 8.01% / 8.28% / 8.22% slower than NNsight/Accelerate tail33.
All 192 qualification and 180 measured + 36 warmup v2 episodes pass the independent
checks. A real cancellation/teardown race was reproduced and repaired; its failed
v1 campaign is preserved and excluded. Subsequent review reproduced a distinct
timeout-cleanup cancellation race. R9-J repairs it and applies the all-operation
peak gate in acquisition and independent qualification; these are not retroactive
failures of the clean R9-I runs. Explicit Data/Stack budgets fall 60%; this
is not a shared-session capacity improvement. All observed GPU peaks fit 40 GiB,
but complete startup peaks cannot be reconstructed for R9-I. New R9-J captures
use a reset-aware PyTorch allocator observer installed before worker construction.
§14.21 records the historical
corrected memory reduction, evidence and custody status.

**Application assessment changes the precision interpretation, not acceptance:**
all six existing numerical variants choose the same largest-signed-effect cut
in 32/32 case-update decisions per model, despite weak sign/total-order changes.
Every choice is the deepest tested cut; this does not establish useful localization.
R9-J now has a nontrivial independent head-patching screen: development selects
three heads in layers 7–8, and all 24 disjoint confirmation cases pass the frozen
effect criterion against random/deepest controls. Both real services qualify the
new head operation. The first fp16 development timing screen is numerically
unresolved at the frozen 0.05-nat resolution; the fp32 revision passes without
widening it. Five complete-analysis pairs against device-retaining informed NN
give Djinn/NN ratios 0.9702–1.5411 (geomean 1.3273), not a reliable Djinn win.
Useful retained state is only 58,424–79,928 bytes per case; the selected all-head
batch needs the initial prefix, not deep checkpoint reuse. Final-build checks
pass: 194 focused CPU tests, 96 original public continuation cases, and 13 KV
lifecycle obligations. This is application/implementation evidence, not C2/E5
capacity, pressure, a full circuit, or restoration of the original abstract.
Historical R9-H/R9-G results remain intact and are not pooled into R9-I.

## 0. Authority, scope, and immediate decision

This is the single planning document for rebuilding the withdrawn/retracted OSDI '26 submission, **Djinn: Transparent GPU Disaggregation with Semantic Awareness**. An implementation phase is binding only within its owner-approved scope, source baseline, and task packets. The coding agent owns implementation and measurement execution; the project owner owns scientific scope and acceptance, with independent review. Within an approved packet, routine engineering decisions may proceed; the agent must not choose a more favorable scientific comparator, weaken an oracle, or invent missing endpoint semantics.

For the approved resubmission scope, this document supersedes earlier strategy recommendations, not historical evidence, original manuscripts, or executable behavior. If code or artifacts contradict it, preserve the discrepancy and correct this document. It cannot make a feature implemented or a result established by declaration. The older `DJINN_DESIGN_AND_RESEARCH_PLAN.md` now points here; its dated verdicts and historical section 7 are not current submission gates. Updating evidence does not retroactively authorize work or permit conflicts with another owner's active edits.

**Reading route:** read this status, section 0, §§14.1–14.9 (the research contract),
§14.17 (source/stage ledger), and **§§14.41–14.47 (current authority, execution
and handoff)**. For the completed fleet work and its decision, read §§14.30–14.40.
Read the completed stage and raw records named by the selected packet before
using its results. §§14.10–14.40 are execution history, not parallel active queues.
Consult sections 3 and 6 for implementation/evidence details and section 8 for
evidence practices. Sections 7, 12 and 13 do not restart S0, G0 or closed pilots.

**Precedence:** R9 section 14 governs the new continuation workstream where it differs from earlier application selection, G0 thresholds, prototype completeness, packet order, or measurement defaults. It does not erase historical owner decisions or reinterpret their results. In particular, the previous requirement that document-analysis KV service carry C2 is not imposed on R9; a proprietary trace, customer SLO, ten-minute run, or blanket production-readiness certificate is not a prerequisite for a bounded descriptive PoC experiment. Scientific outcome claims still require an appropriate comparator and predeclared endpoints. The submitted manuscript authority is **`OSDI_Paper/Texts`**, as confirmed by the owner; recovering another draft is not a prerequisite.

### Research direction and current decision

Preserve the original framework-level disaggregation direction around the
**existing public worker**, not a wholesale V4 migration. R9 has now implemented
and compared reusable white-box continuation, including streamed execution and
a capable retained-state alternative; do not rebuild those as unfinished work.
The missing result is a useful comparative outcome from the composition.
§14.28 tests whether a specific task makes state lifetime, execution region and
memory placement jointly consequential before funding another mechanism.
KV and ordinary larger-than-memory generation remain supporting evidence.
This is selective reconstruction plus improvements and corrected evaluation,
not permission to reuse the original numerical headlines. If the bounded screen
finds no consequential gap, narrow or stop this route rather than manufacture
one with a weaker baseline.

### Baseline and evidence language

- Primary repository: `/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/Djinn_asplos`.
- Original R2 inspected committed baseline: `31f41657f7196bb20ad46c9744a242a534d87202`; retained as historical identity, not today's executable build.
- R3 inspection HEAD: `3d4e6b7fb740779758253cd46df1bd323e3ab11d`. Tracked edits and untracked harnesses/results remain. Recent captures identify their executable build by copied source, patch, settings and manifests, not HEAD alone. A next run must pin its own source identity; do not assume the entire dirty tree was approved by a previous packet.
- Related V4 repository: `../Djinn_v4_integrated_data_plane`, inspected HEAD `17a7b17dc26c6e27253c5849a79d90e4fcd29673`; original independent V4 audit baseline `ea5747c9c567887922e60f79a9eefbf3d850a023`.
- Git status was recorded before authoring. The worktree already contained tracked modifications, a deletion, and untracked material. In particular, evaluation records and density/co-tenancy harnesses were being edited concurrently. They are not silently part of the committed baseline above.
- **Observation:** supported by inspected code or a specifically bounded artifact. Code reachability alone does not prove successful execution.
- **Inference:** a reasoned consequence of those observations, with assumptions identified.
- **Hypothesis:** a proposition requiring a new experiment or implementation.
- **Historical result:** evidence about its original version/configuration, not automatic evidence for today's service.
- **Proposed requirement:** behavior this plan asks the implementation to provide; not a description of current guarantees.

### Authorization and change discipline

**R9 preparation authorization (historical):** the owner first requested this ultimate plan after the implementation assessment. Only this planning document changed in that preparation. Roles are already settled: coding agent = implementation and measurement execution; project owner = scientific scope and acceptance; independent review = scrutiny of both. Routine decisions inside an approved packet do not need repeated approval. Do not carry a past GPU grant across a materially new campaign or manufacture an owner-selected performance threshold.

**R9 execution authorization (2026-09-07):** the owner subsequently said, "go ahead. then work as planned. i grant you to work for a long time as needed to get this done". Execute the dependency-ordered bounded CPU and sequential idle-A40 packets; preserve the plan's scientific review checkpoints. The completed R9-0/1 packet changed only this plan and the new `OSDI_Evaluation/resubmission_continuation/` package plus fresh artifacts. The owner then approved the R9-1 checkpoint and routine continuation; R9-2's bounded runtime changes and qualification are recorded in §14.12. No dependency installs, commits, cloud spending or external messages are implied or reported.

R6 records the owner's instruction to "update and execute the plan thoroughly" after the bounded original OSDI/UT reconciliation was proposed. This authorizes the reconciliation in section 13.6, subordinate analysis/diagnostic code and tests, and targeted replay qualification on the existing development environment where source identity, oracle, resources and the decision to be answered are ready. It does not authorize a wholesale historical campaign, a new application family, a C2 route/threshold change, unrelated runtime work, commits, cleanup, dependency installation, or external communication. Historical R3/R5 document-only wording does not revoke separately approved work. Routine engineering inside this packet may proceed without another strategy review; a new scientific bet may not.

R7 records the subsequent owner instruction to "go ahead work on next works
thoroughly" after the C2 task/incumbent qualification and useful C3 actor
comparison were proposed. It was interpreted as authority for those bounded
pilots, their diagnostic code/tests, sequential A40 execution and isolated
incumbent dependencies outside the pinned Djinn environment. This is not an
owner-selected SLO, permission to filter successful tasks, a new C2 route, or
an approved useful-goodput campaign. The packet changed no Djinn runtime code.
Its execution corrections, failed attempts and results are recorded in
section 13.7; the narrower historical R6 installation restriction remains the
record of R6, not a claim that no later installation occurred.

R8 records the owner's instruction to "sharpen the plan and work on it" after
the comparison-plausibility prerequisite was proposed. It authorizes that
bounded screen within the existing document-analysis and activation-reuse
scope, source/artifact inspection, subordinate diagnostic code/tests, and
targeted sequential A40 checks of a decision-changing unknown. It does not
select an application SLO, promise a positive outcome, authorize a new
application family, or reopen all original OSDI mechanisms. Further quality
and precision qualification is conditional on the screen below. Preserve
prior captures; no commits, external messages, or environment changes follow
automatically. Routine engineering within the packet remains agent-owned.

Do not delete, rename, overwrite, or reinterpret frozen negative evidence to improve the story. Preserve dirty user work. Before changing overlapping files, establish who owns the ongoing change. Maintain one planning authority: update decisions and progress here; subordinate endpoint schemas, test protocols, and immutable artifact manifests may be linked from it. Those are execution specifications, not competing roadmaps. Record approval against a Git revision or an external versioned copy and SHA-256. A material change to approved scope, resources, oracle or acceptance requires approval of that delta; an evidence/status correction neither broadens scope nor revokes completed work. This instruction is not authorization to commit.

## 1. Thesis, contribution, and publication judgment

### 1.1 Proposed thesis

> A framework-level tensor process separates persistent application state from accelerator residency, allowing interactive tensor programs to share immutable model state, relinquish private GPU memory while idle, and execute within bounded GPU memory, without requiring each supported workflow to become a bespoke serving engine.

The thesis is a research hypothesis, not an established summary of all current behavior. Its most important phrase is **without requiring each supported workflow to become a bespoke serving engine**. Offloading and sharing alone are not sufficient novelty.

The proposed paper must establish three linked claims:

1. **C1 — useful and correct interface:** a bounded tensor-process interface preserves the behavior of meaningful interactive workflows across residency changes, with explicit ownership and support limits.
2. **C2 — application value:** at equal resources and declared service requirements, the served implementation improves a useful outcome over a competent alternative, or provides a materially valuable capability at an acceptable measured cost.
3. **C3 — affordable reuse:** the same state-management infrastructure supports more than one meaningful state use without disproportionate application-specific machinery, while remaining competitive with an equally informed specialist.

The strongest expected performance outcome is more useful interactive work within a GPU/host budget and latency target, not a faster matrix multiply. A broader, demonstrably useful interface with near-specialist efficiency can be a contribution; a collection of slower mechanisms with a generic API is not automatically one.

### 1.2 What is potentially original

Candidate originality lies in the **specific implemented boundary and the consequences of reusing it**:

- A persistent tensor object can retain logical identity while its backing changes placement, and computations can consume it on the worker without routing its contents through the client.
- Shared immutable model state, private persistent state, and execution-local temporaries can be managed through explicit, different lifetime rules at the framework boundary.
- Temporary values can become persistent through a meaningful application operation such as capture; the interface handles this promotion without pretending that an operation name determines lifetime.
- Specialized physical execution can remain specialized while the supported workflows reuse ownership, placement, accounting, and materialization machinery.
- A validated implementation can expose the tradeoff between capacity, resume delay, and execution throughput rather than hiding it behind a static memory-admission number.

These are candidate contribution ingredients. None is asserted to be the first instance in the literature. Final novelty requires source-level comparison to the closest systems and measured evidence of what this particular combination enables.

### 1.3 What is not novel by itself

GPU sharing, remote execution, weight deduplication, CPU offload, KV eviction, CUDA copy/compute overlap, tensor handles, reference counting, versioning, and Text/Data/Stack terminology are not sufficient individual contributions. Nor is a larger runtime or more passing tests.

Primary-source overlap establishes concrete constraints:

| Prior system | Established overlap relevant to Djinn | Required distinction or comparison |
|---|---|---|
| [PipeSwitch, OSDI '20](https://www.usenix.org/conference/osdi20/presentation/bai) | Model-aware pipelined transfer/execution and unified memory management for GPU time-sharing | Do not claim layered streaming or multiple streams as new; identify the persistent-workflow boundary and its measured value |
| [InferCept, ICML '24](https://proceedings.mlr.press/v235/abhyankar24a.html) | Interruption-aware augmented LLM inference and memory reclamation for more requests | KV parking during tools alone is occupied; compare the selected service behavior and policy fairly |
| [FlexGen, ICML '23](https://proceedings.mlr.press/v202/sheng23a.html) | Resource-aware larger-than-GPU generation using GPU/CPU/disk resources | Match precision, capacity and endpoints; distinguish interactive latency from its throughput-oriented objectives |
| [ServerlessLLM, OSDI '24](https://www.usenix.org/conference/osdi24/presentation/fu) | Fast loading, live migration, and locality-aware placement | Cold-start improvement alone is not sufficient; compare only where startup/migration is part of the claim |
| [NNsight/NDIF remote execution](https://nnsight.net/features/13_remote_execution/) | Remote model intervention and selective result retrieval | Remote activation patching alone is occupied; verify whether persistent cross-call custody/residency creates a relevant difference |

This is a targeted prior-art boundary, not an exhaustive novelty clearance. Before freezing the manuscript, check current versions and relevant intervening work. Lack of a keyword in a paper does not establish lack of a capability. Lack of a documented feature does not establish a measured deficiency.

### 1.4 What remains valuable from OSDI '26

The original research direction remains plausible: interactive, stateful tensor workflows need not keep all session resources resident throughout human or tool idle time. Framework-level information can expose more useful resource-management units than an opaque GPU process.

The audit does not establish the original blanket transparency, automatic SRG classification, headline agent density, or uniformly negligible overhead. The paper cannot be repaired solely by changing numbers while preserving all of those promises.

Enough implementation exists to justify a bounded revision campaign. Enough verified evidence does **not** yet exist to treat the original abstract as ready for resubmission. Prior acceptance is relevant publication history, not an implementation oracle or a prediction of acceptance elsewhere.

### 1.5 C3 must name the reused implementation

The two selected workflows do **not** currently establish a universal state manager. Their public phase handler calls separate KV and explicit-tensor stores. Sharing a Python entry point or the word "Data" is insufficient evidence of shared ownership, placement, or reclamation implementation.

| Responsibility | Existing KV path | Existing activation path | Initial C3 treatment |
|---|---|---|---|
| Model lookup / forward execution | Public service and model cache | Same service, with activation directives | Candidate shared implementation; demonstrate identical model identity/backing where claimed |
| Phase signaling | Coordinator, public phase endpoint, agent handler | Same orchestration | Shared control surface; do not count as a shared physical placement engine |
| Private-state representation / host placement | KV manager and specialized swap pool | PersistentStateStore | Specialized implementations; report both, including maintenance and accounting obligations |
| Capture, snapshot, patch | Not the KV representation | Activation hooks and execution borrows | Application-specific adapter over explicit-state storage |
| GPU guard / admission | Normal forward and KV placement callers | Forward and explicit restore callers; lazy restores need audit | Partially common infrastructure; qualify call coverage before claiming uniform enforcement |
| Release, retry, retained references | Endpoint-specific | Endpoint-specific | No common guarantee by implication; use section 3.8 |

**Selected initial C3 hypothesis:** the public service reuses model execution, phase control, and enough residency/accounting infrastructure across KV and explicit captured tensors to make the second workflow materially less bespoke, at acceptable measured cost. Whether the existing reuse is sufficient remains a scientific decision. Do not describe this as a unified placement implementation unless code changes and evidence establish one.

The C3 deliverable is a call-site map plus an integration-delta table: shared functions actually called, specialized functions, new runtime code, application adapters, trusted premises, and maintenance/test obligations for each workflow. Compare this with an equally capable shared-worker implementation. Lines changed are supporting evidence, not a proof of reduced complexity. Two successful applications without this comparison satisfy coverage, not C3.

**Falsifier:** if both workflows require substantially separate custody, failure, placement, and admission logic, and the common layer adds cost without meaningful integration savings, C3 is not established. Narrow the claim or stop; do not force incompatible stores together simply to pass this gate.

### 1.6 Owner-selected transparency boundary for resubmission

**Decision, 2026-09-08:** defer broad transparency engineering, not the supported
runtime's correctness or the need for comparative value. A research PoC may use
named model adapters, explicit lifetime declarations and fixed profiles. It need
not support arbitrary PyTorch or implement a universal analyzer.

**Bounded resubmission wording:**

> Djinn separates the logical lifetime of designated tensor state from accelerator
> residency. Our prototype supports selected stateful workflows through explicit
> lifecycle operations and model-specific adapters, without requiring edits to
> the supported model implementations. The runtime manages retained-state ownership,
> placement and execution lifetime within each qualified endpoint's contract.
> Automatic state discovery for unrestricted PyTorch programs is outside the
> evaluated scope.

Attach the actual model/mode/endpoint qualifications to that wording. It does not
claim unchanged application code, arbitrary alias/RNG/Python semantics, automatic
idle prediction, exact universal workspace planning, or one implemented lifecycle
across native continuation, KV and compiler-owned Data. Describe the bounded
compiler mutation analysis separately until any claimed composition is qualified.

Adapter-supplied metadata can establish that a representation and its runtime
consumer work; it cannot establish automatic metadata discovery or the application
effort saved by a missing analyzer. For load-bearing metadata, record its producer
(declaration/adapter/compiler/profile/oracle), when it becomes available, trusted
premises and validation. Hindsight branch choices, future requests or observed
peaks are not free online inputs. A future analyzer is future work, not a measured
contribution or permission to revive the submitted SRG's blanket claims.

This narrows the original realization, not the three-lifetime architectural goal.
C1–C3 still require evidence. For performance, give the capable baseline equivalent
available information; for abstraction value, account for both sides' custom
integration and reusable infrastructure rather than providing either side free
bespoke engineering. Do not count hypothetical future automation as a C3 saving.

## 2. The actual challenges

### 2.1 Logical lifetime versus physical residency

A session may wait for seconds or minutes while its next compute burst lasts much less. Logical persistence should not force device residency. However, moving private state consumes host memory, transfer bandwidth, and time. An idle session is not resource-free: shared weights, service metadata, retained outputs, and host state still cost resources.

### 2.2 Roles are lifetime contracts, not tensor types

Weights can be shared only while immutable under the admitted application contract. Private state must survive relevant calls. Temporaries may be reclaimed only when no future supported computation or retained result requires them.

An activation captured for later patching becomes private persistent state. An embedding operation is not intrinsically persistent; an activation-producing operation is not intrinsically ephemeral. Aliases and retained references can extend backing lifetime beyond the apparent end of an operation.

### 2.3 Publication, completion, and reclamation differ

A CPU function returning does not imply all GPU reads have completed. Publishing a new logical value does not imply the old physical allocation is reusable. A socket disconnect does not imply the session is dead, nor does it imply the worker survived.

The supported implementation must specify which events make copies complete, outputs observable, borrows releasable, and slots reusable. Retry behavior must be stated per endpoint. There is no blanket exactly-once or worker-loss durability claim.

### 2.4 Capacity and bandwidth are coupled

Evicting private state may free HBM but add restore queueing. Shrinking resident weights may free HBM while creating repeated H2D transfers on every decode forward. A policy that maximizes admitted images can reduce useful completions or violate interactive latency targets.

### 2.5 Generality has a cost

Interposition, serialization, validation, staging, and common state machinery all impose costs. Some specialized backends require fixed addresses or restricted topology. A generic store cannot be substituted underneath a captured execution by changing one pointer in a registry.

### 2.6 Sharing requires an honest trust boundary

Application-level tenant ownership is not hostile-code isolation. The current cached model path relies on a read-only weight contract; `eval()` and `no_grad()` do not prevent all in-place mutations. Do not advertise secure execution of arbitrary tenant code or durable recovery from worker loss without implementing and testing those boundaries.

## 3. Architecture: current implementation and intended resubmission path

### 3.1 Do not conflate the implementations

| Implementation family | Current role | Resubmission disposition |
|---|---|---|
| Public model service, model cache, weight ring, KV manager | Main application execution and capacity mechanisms | Primary implementation path |
| Explicit persistent-state store and activation hooks | Worker-local non-KV state, capture/patch, phase-driven placement | Reuse for bounded non-KV workflow |
| Compiler-selective capsules / `TensorProcessRuntime` | Separate exported execution path with shared R, private D images, and publication receipts | Keep separate unless a selected requirement demands integration |
| V4 authority, sealed programs, specialized KV backends | Research runtime with explicit transition/publication boundaries | Not a prerequisite and not the source of the original capacity results |
| Legacy SRG/heuristics and breakpoint continuation | Mixed old mechanisms and partial paths | Do not revive or cite as general correctness without new validation |

Similar names do not imply a common authority, allocator, lifecycle, or wire protocol.

### 3.2 Public execution path

```text
CPU client / supported frontend operations
          |
          v
Coordinator and request serialization
          |
          v
server.py: dispatch, session/epoch checks, model execution
          |
          +--> ModelCacheV23 --> resident shared Text
          |                 \-> ring attachment --> layer hooks + streamer
          |
          +--> KVSessionManager <--> HostSwapPool
          |
          +--> activation directives <--> PersistentStateStore
          |
          v
normal forward / KV placement guarded GPU work --> result materialization

SIGNAL_PHASE --> AgentPhaseHandler
                  +--> KV eviction / restoration
                  \--> explicit persistent-state parking / restoration
```

This describes observed call relationships, not a claim that every branch has been jointly qualified. The public server dispatch is in [server.py](djinn/server/server.py); client phase signals route through [coordinator.py](djinn/core/coordinator.py) and [agent_handler.py](djinn/handlers/agent_handler.py).

### 3.3 Shared model state and bounded weight execution

[ModelCacheV23](djinn/server/model_cache_v23.py) registers and looks up server-side models. Its resident Text path supports content-addressed sharing under a read-only contract. Sampled digests are not sufficient to decide sharing. Model identity, checkpoint identity, and runtime registration identity must not be conflated.

The streaming branch calls [attach_ring_streaming](djinn/server/ring_buffer_model_cache.py), which obtains a per-device ring/streamer and installs [weight hooks](djinn/backend/runtime/weight_hooks.py). [WeightRingBuffer](djinn/backend/runtime/ring_buffer.py) and [WeightStreamer](djinn/backend/runtime/weight_streamer.py) implement the physical slot and transfer mechanisms. Slot assignment now uses streamed order rather than raw block index. The one-slot configuration has no prefetch lookahead.

The ring reserves a tail region of the VMU Text segment. As of `136bc01`+ the wire path no longer silently falls back: a failed reservation on a card that *has* a Text segment is fatal, because a private slab beside it double-books the Text budget invisibly. A private allocation is taken only when no VMU exists on the device at all, and that branch logs at WARNING; `DJINN_RING_REQUIRE_VMU=1` refuses even that. The selected branch is reported by `WeightRingBuffer.backing` (`"vmu_text_tail"` or `"private"`) and in the attach log line, so a run claiming VMU-backed unified storage records the actual backing rather than assuming it. A shared ring window is not itself proof of checkpoint deduplication across every streamed model registration.

Within-forward weight prefetch can overlap computation. This is distinct from concurrent execution of independent sessions. Repeated passes, model switches, tied parameters, slot scarcity, and hook interactions require independent correctness qualification.

**2026-09-06 executing-path update:** the executor respects the ring marker and does not move all parameters onto CUDA; installation binds resident parameter views, including duplicate names for tied weights. Pass bookkeeping now starts at the actual model-forward boundary, not a decreasing registration index: OPT's late final norm previously caused an extra layer transfer. When a streamed name aliases a resident parameter, the resident hook restores its cached ring view before use; a correct standalone forward had not guaranteed correct subsequent generation.

The ring budgets aligned staging before admitting resident weights. `DJINN_RING_STREAMING_SLOTS` selects 1–3 slots; `DJINN_RING_SLOT_SIZING` selects `legacy` or `exact` (aligned maximum block payload). Defaults remain **three/legacy**. **Two/exact is opt-in**, qualified only at the scope in section 6. Report resident payload, staging, unused bytes, backing and actual copied bytes, not just the requested ring size. This does not qualify mixed-dtype packing, multiple oversubscribed models sharing the ring, concurrency, or unbounded service duration.

### 3.4 Private state: two existing placement paths

**KV path.** [KVSessionManager](djinn/server/multi_tenant/kv_session_manager.py) owns session KV references and uses [HostSwapPool](djinn/server/host_swap_pool_v2.py) for host backing and reconstruction. The server binds restored KV before a decode and refuses a failed required restore rather than intentionally continuing without history. Cache formats and growing lengths remain compatibility obligations.

**Explicit tensor path.** [PersistentStateStore](djinn/server/persistent_state_store.py) owns designated tensors with versions, ownership checks, bounded host placement, and execution borrows. Parking publishes the host placement after copying succeeds; a failed move leaves the relevant state authoritative in its previous placement. Multi-entry placement can be partial and must be reported honestly. Borrowed or externally retained backings can outlive a registry placement change, so reported logical movement is not automatically newly available physical memory.

[Activation hooks](djinn/server/activation_hooks.py) capture an independent snapshot into this store and borrow it for later patching. The application need not download the activation to preserve it. The existing [activation-patching harness](scripts/asplos_m0_activation_patching.py) exercises a bounded remote workflow but explicitly does not park between its two passes.

The explicit phase handler invokes both placement families. Timeout-based idle wiring in [server_main.py](djinn/server/server_main.py) registers KV callbacks; do not assume every idle detector covers generic state identically.

### 3.5 Admission, scheduling, and accounting

[gpu_serialization.py](djinn/server/gpu_serialization.py) supplies the process-wide guard used by normal forward and KV placement paths. [gpu_reservation.py](djinn/server/gpu_reservation.py) provides physical-memory admission checks and workspace high-water tracking for callers using that guard. This is a conservative starting implementation, not a proof that all server endpoints participate, nor a globally optimal scheduler.

A single GPU can overlap some compute and transfer work. Serialization is a software correctness choice in this implementation, not a hardware impossibility theorem. Do not disable the guard merely to improve concurrency measurements: shared scratch and allocation lifetimes must first be made safe.

The VMU, torch allocator, specialized KV pool, generic persistent host backing, output retention, and ring fallback allocations must all appear in physical resource accounting. A component's ledger is not the whole machine. [ResourceReporter](djinn/server/resource_report.py) is useful infrastructure, but its explicit-state host view alone is not a complete report of every host allocation family.

### 3.6 Other state authorities are not drop-in placement backends

[TensorProcessRuntime](djinn/server/tensor_process_runtime.py) deploys [CompilerSelectiveCapsule](djinn/server/compiler_selective_capsule.py) programs through a separate public endpoint. It holds live tensors, inactive Data images, and captured execution slots; its publication path uses transition receipts. Its trusted premises and supported mutation model differ from ordinary model execution. Parking another store's registry entry does not automatically free these buffers or preserve captured-address validity.

V4 further separates program sealing, execution, physical preparation, logical publication, and terminal-event lifetime. Its worker-local effect-once and specialized representations are useful research assets, but its public lifecycle and application coverage do not replace the original service. The known V4 small-model tax is not a universal cost constant, and the original service's capacity results do not validate V4.

### 3.7 Proposed minimum application contract

| Boundary | Required supported behavior | Excluded unless separately implemented |
|---|---|---|
| Model | Worker-owned, revision/precision identified, immutable shared parameters | Arbitrary tenant mutation of shared weights |
| Private state | Explicit identity, owner, lifetime, supported dtype/shape/layout; snapshot semantics where capture is used | Arbitrary Python heap persistence or inferred lifetime of every tensor |
| Execution | Supported normal forwards, KV continuation, and named capture/patch operations | General suspended Python frames or arbitrary mid-kernel continuation; **CUDA graph capture and `torch.compile` of a streamed model** -- block hooks mutate parameter storage mid-forward, and capture of gpt2-xl through a 1.5 GB ring (3 slots, 132 streamed blocks) fails with `AcceleratorError: operation failed due to a previous error during capture`. A resident model is unaffected. Verified 2026-09-05; see `OSDI_Evaluation/ARCHITECTURE_REVIEW_20260905.md` |
| Placement | Completed copies, honest partial failure, restore before use, bounded host/GPU use | Zero-cost dormancy, unconditional prefetch success |
| Results | Clearly specified snapshots/handles, lifetime, materialization and traffic accounting | Blanket zero-copy or unlimited retained output |
| Failure | Explicit per-endpoint errors, tested fencing and cleanup | Cluster fault tolerance or universal exactly-once external effects |
| Concurrency | Many logical sessions with declared execution granularity and queue policy | Continuous batching or arbitrary concurrent forwards by implication |

Unsupported behavior must be rejected where enforceable; residual trusted premises must be documented. Narrowing the contract is legitimate only if the remaining workflow is useful.

### 3.8 Selected lifecycle contract: target behavior and gap classification

This is the **historical lifecycle target**, not a certification of current code. Its G0/S1 references belong to the earlier workstream; R9 uses sections 14.4–14.6 for its contract and packet-local decisions, without reopening G0. The first lifecycle uses immutable captured snapshots and serialized requests per session. No concurrent WRITE_STATE, arbitrary user mutation, worker restart recovery, or transparent retry of model execution is included. Another session may execute only through the normal guarded path. Test deliberately invalid concurrency separately from the admitted workload.

Logical states for one private object are `RESIDENT`, `PARKED`, and `RELEASED`; `COPYING` and `DRAINING` are internal activities, never evidence of reclaimed capacity. A successful copy is not necessarily physical reclamation: active borrows, CUDA events, temporary copies, and external views may retain the old allocation. Track those facts separately. Placement changes must preserve value and logical version.

| Operation / condition | Required observable result | Authority and allocation consequence | Legal next action |
|---|---|---|---|
| Capture during successful forward | Return owner-bound identity, shape, dtype and snapshot metadata | Independent snapshot; source mutation cannot change it; capture must not change model output | Patch, materialize, phase idle, or release |
| IO_WAIT after the session's request completed | ACK only after relevant copies completed; distinguish full success from partial failure | Each successful item has valid host backing; report actual GPU capacity separately from logical moved bytes | Serve B, then COMPUTE / restore and execute A |
| Park while a read-only borrow remains | Refuse parking while an active borrow exists; after borrow release, drain its recorded device events before moving state (R5's selected conservative behavior) | Never invalidate a borrowed allocation or count it as reclaimed; the earlier copy-while-borrowed target was not implemented | Finish borrower, then retry parking and establish reusable capacity |
| Host reservation or copy failure | Typed failure and per-item outcome; no overall "fully parked" success | Failed item stays authoritative in prior placement; successful items may stay parked; reservations balance | Retry placement of remaining items or restore placed items; no implicit all-or-nothing rollback promise |
| Explicit COMPUTE / restore under insufficient HBM | Refusal before allocation for the refused item/request, using the selected admission boundary | Host copy and version remain usable; no context-free substitute | Retry after capacity becomes available or close |
| Patch borrows a parked activation | Restore under admission accounting before use, or refuse before modifying application-visible state | No unaccounted transient restore; source remains immutable; hooks removed on success and failure | Return result or explicit error; no fallback to unpatched output |
| Release with active borrow/device work | Mark draining; reject new borrows; complete release only after prior uses finish | Exactly one destruction of owned backing and reservations | Repeated release reports absent; read/patch reports missing |
| Foreign owner or stale session epoch | Refuse without changing the victim's state | No new alias, copy, version change, or release | Correct caller identity; never silently adopt |
| Lost response from ordinary model execution | Report outcome unknown to the harness; do not automatically replay | No effect-once guarantee is borrowed from capsules/V4 | Stop that measured episode and preserve evidence; owner decides recovery scope |

For session close, drain outstanding admitted operations before acknowledging completion; if the existing endpoint has asynchronous cleanup, expose and test its completion event rather than mislabeling request acceptance as release. For multi-item placement, record item IDs and outcomes, not just aggregate bytes. Exact wire error codes and existing-code gaps are pinned by packet S1; the table does not authorize adding a new RPC or changing schemas without engineering-owner approval.

**Earlier implementation questions:** explicit-state `park_session` versus retained borrows; admission accounting for lazy restore in `_begin_borrow_locked`; public generation versus capsule receipt behavior. Consult the later repair records and current code before treating these as still-open defects. A required fix outside a packet's write scope stops that packet for owner review.

**Numerical oracle:** storage movement preserves bytes exactly for the admitted dtype/layout. Model output comparisons use the same checkpoint, dtype, attention implementation, input and generation rules. Prefer deterministic greedy fixtures; compare complete logits/KV or captured state at selected boundaries, not top-k alone. Kernel-induced numerical tolerances must be justified and fixed by the measurement/scientific owners on independent native controls before examining a proposed fix's output. Never call an unexplained delta "FP16 noise."

## 4. Applications, benefits, and limits

**R9 application order:** section 14.2 now selects reusable white-box continuation as the proposed main experiment, with capacity composition, and retains KV as a secondary/conditional use. The R2–R8 roles below are preserved to explain earlier decisions, not to mandate document-analysis tuning before R9.

### 4.1 Historical R2–R8 primary application: intermittent KV-bearing sessions

Use the existing prefill/decode service with real model execution, actual retained KV, and a declared pattern of tool/human idle intervals. The desired benefit is more useful completions at a fixed resource budget and latency target, not just more session objects.

The application must supply or justify its idle distribution and useful work per visit. Explicit phase signals are acceptable. If signaling blocks until eviction completes, include the resulting delay before the tool starts. Do not assume idle time perfectly hides all movement.

Long idle periods and large private state can create a benefit. Small KV from GQA, short idle time, high compute demand, or expensive restores can remove it. A competent offload/recompute policy may already attain the same benefit.

**R3 status:** this is still the selected performance hypothesis, not a selected successful application. The tested five-document local-search instance is closed as a primary candidate in its corrected feasibility record (section 6). Keep its calibration evidence; do not repair its workload into a favorable headline by adding delays, unnecessary state, or larger contexts. Any replacement instance needs scientific approval and an independently justified use case. No automatic new-family search is authorized.

### 4.2 Existing reuse application: activation capture and intervention

Use the existing capture/patch workflow, not a new application family. Capture a meaningful intermediate value, retain it through an idle interval, run another session, then patch a subsequent forward without transferring the captured activation to the client.

Its principal role is to test non-KV state and reuse of the interface. It need not independently demonstrate a large density gain. Do not retain unnecessary activations to manufacture memory pressure. Compare with a resident native oracle and an appropriate remote intervention baseline or matched implementation.

Capture/patch is not the same as resuming a partially executed model. Claims of avoided prefix computation require an actual, correct suffix-execution path and must remain separate.

### 4.3 Capacity application: bounded execution of a large model

Measure public-path streaming under an explicit GPU budget. A smaller model forced through a small ring establishes path reachability and boundary behavior on A40. A model physically larger than the available device budget establishes the separate capacity claim. Match model revision, precision, inputs, output lengths, warm/cold status, and device/host budgets across implementations.

Capacity is useful only at a tolerable latency/throughput point for the target use. Producing one token after an arbitrary delay is not sufficient industrial value.

### 4.4 Potential industry impact

If C1-C3 hold, a shared service could support intermittent model sessions and model-intervention workflows without requiring a GPU assignment per user or separate residency infrastructure for every workflow. Benefits could include higher useful GPU utilization, lower GPU-hours per completed task, reduced client data transfer, and less application-specific state-management code.

These are conditional benefits. Report host/pinned-memory consumption and CPU overhead alongside GPU savings. Do not claim cost, energy, security, or reliability improvements without corresponding measurements and fault boundaries. The target is not replacement of high-throughput batched serving for workloads it already serves efficiently.

## 5. Feasibility and governing arithmetic

### 5.1 Capacity is necessary, not sufficient

For a simplified homogeneous workload, let `M` be usable device memory, `T` resident shared weights, `W` workspace/output reserve, `S` private bytes per session, `n_hot` resident sessions, and `H_host` the host budget available for parked private state. Necessary bounds include:

```text
T + W + n_hot * S <= M
(N - n_hot) * S <= H_host
```

Actual accounting must add staging images, allocator reservations, growth, caches, pinned input/output pools, and any duplicated backing. Allocation bounds do not imply scheduling feasibility.

Under the current conservative serialized execution model, a first service-demand approximation is:

```text
d = compute time + restore time + eviction time + serialized control time
offered utilization ~= arrival_rate * d
```

Note the shape of the additive `d`, and the limits of what it implies. For two
demands that could in principle overlap, `(C + T) / max(C, T) <= 2`, so a
serialized implementation is bounded away from an overlapped one by at most a
factor of two. That is an **idealized upper bound, not a measured penalty**.
Approaching it requires enough independent work to overlap, usable overlap on
the device, memory to hold both working sets, and no offsetting interference or
dependency. None of those has been established here.

Specifically, this arithmetic does **not** show that the selected application
pays 2x, that removing the guard would recover it, that serialization dominates
the measured abstraction cost, or that stream-aware VMU reclamation should
precede the application experiment. Do not set `tau_max` to accommodate it, and
do not cite it as a reason to reorder the campaign. Measure queueing and service
demand through the selected public path first; fund concurrency work only if that
measurement identifies a material and recoverable loss.

This is a planning model, not a substitute for queueing measurements. For closed-loop clients, overload manifests as longer response cycles and waiting, not necessarily an unbounded arrival queue. For asynchronous implementations, replace the additive model with measured resource-specific demands and dependencies.

### 5.2 Illustrative thought experiment, not measured evidence

Assume usable GPU memory 40 GiB, shared weights 14 GiB, workspace reserve 2 GiB, private state 0.5 GiB, and host budget 96 GiB. An all-resident service holds 48 states. A 192-session service with one active image needs 95.5 GiB for the remaining parked states.

Assume each visit uses 50 ms compute, 25 ms restore, 25 ms eviction, and 5 ms control. At 105 ms serialized service demand, service capacity is about 9.52 visits/s. With 30 s idle per session, the no-queue offered rate is about 6.38 visits/s and utilization about 67%; a useful region is plausible but no tail SLO is proven. With 2 s idle, offered demand is about 91.2 visits/s; waiting dominates. If private state shrinks fourfold, all 192 states fit resident and the capacity advantage disappears.

This demonstrates why the density and GQA curves must be application-aware. The chosen numbers are illustrative and must never appear as experiment results.

### 5.3 Reuse-weighted memory decisions

Reclaiming 1 GiB of resident weights may admit two 0.5-GiB private states. If those weights must then be transferred on each of 50 forwards, the decision adds 50 GiB of H2D traffic. At an illustrative 20 GiB/s this is 2.5 s of transfer-service demand, not necessarily added wall time. One private-state restore moves only 0.5 GiB in that direction.

The implication is not that weights must always stay resident. It is that displacement cost depends on reuse frequency, sharing, deadlines, recomputation alternatives, and transfer direction, not just bytes freed. Separate H2D and D2H demands and possible overlap in the actual model.

## 6. Current evidence and allowed claims

The following is a bounded audit summary. Exact numbers belong to their pinned artifacts; this file is not a replacement raw-results database.

| Evidence family | What it supports | What it does not support / required disposition |
|---|---|---|
| Historical OPT capacity tables | A promising lead that Djinn can approach a specialist at some capacity/latency points | Historical decode endpoints were not consistently matched; reproduce with output verification before using as a headline |
| Recent small-ring gpt2-xl work | Streaming is reachable in tested component/integration configurations; tested numerical equality after slot repairs | Not all models, all slot counts, model switches, or a full oversubscribed socket application |
| Public KV mechanics, 2026-09-06 | [Final bounded capture](artifacts/resubmission/20260906T012742Z/verdicts.json): 13 obligations pass, including independent continuation, worker-observed cache boundary, host image and isolated device-allocation reduction, required-restore refusal and post-close absence | One TinyLlama fixture, synthetic A/B ordering; not real workload opportunity, useful capacity or a general failure guarantee. Pending-token controls distinguished cache lengths, not generated tokens |
| Oversized public OPT-30B and client identity/footprint | The served path executes fp16 weights larger than the A40's 44.45 GiB, with independent numerical checks and a GPU-free ghost client. Captured client footprint is about 0.55 GiB. The pinned offline revision path was repaired | GPU-free does not mean weightless in every frontend. The fingerprint resolver still permits an unresolved `main` fallback; this is not universal content verification. Latest exact oracle scope is last-position logits before generation and generated IDs on every measured call, not all intermediate tensors |
| Ring-layout pilot, 2026-09-06 | [Qualified record](OSDI_Evaluation/capacity_rebase/RING_LAYOUT_RESULTS_20260906.md): two fresh processes/layout, five warm calls/process, reversed pair order; two/exact reduces client request latency 4.4–5.0% and copied weight bytes 5.9% at the same 35,606,495,232-byte ring capacity | Both arms contain the pass/alias repairs; their speedups are not separately measured. One model/shape/device, no FlexGen parity claim. The initial 8,519,680-byte increments are historical observations; R4's [N-MEM record](OSDI_Evaluation/capacity_rebase/NMEM_RESULTS_20260906.md) identifies native-stream workspace caching and a bounded tested tail, not universal leak freedom |
| FlexGen 0.1.8 and completed R4 capacity comparison | [Qualified N-CAP result](OSDI_Evaluation/capacity_rebase/NCAP_RESULTS_20260906.md): identical supplied IDs, independent oracle, declared resource ceilings, bounded placement screen and three fresh-process pairs. Djinn/FlexGen warm-request ratios are 1.130047 / 1.139149 / 1.132656 | Replaces the old unpaired 1.94x/1.26x estimates, not a C2/S5 application comparison. Different public/native API endpoints remain explicit; policy percentage is not measured residency. No throughput claim, acceptable-cost verdict or historical speedup validation |
| Document-analysis feasibility | [Corrected findings](OSDI_Evaluation/resubmission_document_analysis/feasibility/FEASIBILITY_FINDINGS.md) and [native observations](OSDI_Evaluation/resubmission_document_analysis/feasibility/multiturn_probe.json): about 63–87 MiB KV at local tool intervals of 1.2–1.5 ms; transfer estimates 6.2–8.5 ms. Retain as calibration/short-tool evidence | Record closes this instance as the primary performance candidate: output changed in 3/3 but no correct answer was shown to require history; the probe omitted the pending token. Not faithful continuation qualification or measured offload benefit. This does not invalidate the separate public mechanics capture or all possible stateful workloads |
| Session-density sweep | State-image admission and selected restore operations under declared geometry | Not sustainable agent density; the N=241 point had 192 parked states and 48 restores, not all dormant sessions exercised |
| Co-tenancy proxy (settled `136bc01`) | Under pinned headroom, concurrent weight streaming plus KV restore completes the same bytes 3.5-4.2% faster than sequential (3 trials, spread 0.008 on an effect of 0.040) | Original aggregate added rates from different intervals and is withdrawn; the +3.3% follow-up rested on an un-normalised allocator baseline and is also withdrawn. The gain is not spare link capacity -- cotenant aggregate (21.02 GiB/s) stays below the weight stream alone (21.50); it recovers KV restore's 7.5% small-transfer shortfall. Bounded by that shortfall, so it cannot grow much. Still a proxy, not the public execution schedule |
| Activation capture/patch harness | A bounded real worker/non-KV path and native-reference comparison | Its existing scenario excludes parking between passes; not general continuation or broad application coverage |
| V4 terminal-frontier qualification | Specific event/publication/lifetime behavior in its qualified configuration | Not whole-service lifecycle or durable worker-loss recovery |
| Restore-versus-headroom envelope (closed `136bc01`) | Nothing: the hypothesis is disproved | Restore is flat at ~19.9 GiB/s from 22 down to 17 GiB free and then fails at 16; there is no degradation band. Do not re-open this without a new mechanism -- the earlier apparent envelope, the 15.2 GiB/s baseline and the "~29% host-side restore gap" were all one allocator artifact |
| V4 dense window | A genuine negative matched-performance result; original gate failed | Do not hide it, transfer it to all model scales, or assume optimization diagnostics replace the frozen run |
| V4 SAE, reconnect, SAM2 records | Bounded training/abort, resident loopback reconnect, and application-admission limits | Not useful multi-tenant training, released HBM on reconnect, or a successful SAM2 deployment |
| Architecture review (`ARCHITECTURE_REVIEW_20260905.md`) | A read-through of the served path with verified sub-claims: streamed models cannot be CUDA-graph captured; three ring registration defects found and fixed | Not an authorized campaign and not a performance measurement; its ranked list is advisory, and the C2 repointing it discusses is a G0 decision it does not make |
| Shared-session defeater and post-HLT1 audits | Historical negative evidence about abstraction costs and unsupported mechanisms | Not disposable obsolete material; a changed implementation warrants only explicitly justified new tests |

Relevant local evidence includes [original reviews](OSDI_Paper/reviews.txt), [capacity summary](OSDI_Evaluation/capacity_rebase/RESULTS_SUMMARY.md), [density record](OSDI_Evaluation/expB_session_density/RESULTS_A40_SWEEP_20260905.md), and [correction record](OSDI_Evaluation/ERRATA_20260905.md). The latter is being edited; use a pinned version for any final citation.

The V4 evidence remains in the sibling repository, including `experiments/v4/terminal_frontier_qualification_record_v1.md`, `a1_dense_window_record_v1.md`, `a1_sae_training_gpu_record_v1.md`, `a1_sae_step_duration_record_v1.md`, `a1_cpu_v4_reconnect_record_v1.md`, and `a1_sam2_working_set_audit_v1.md`, plus `experiments/asplos_shared_session_defeater_results_v1.md` and `experiments/asplos_post_hlt1_osdi_mechanism_audit_v1.md`.

### 6.1 Claim standing and evidence boundaries — updated through R7

| Resubmission claim | Current standing | What would change it |
|---|---|---|
| C1: useful, correct interface | **Partially established, with meaningful non-KV coverage added.** R7's selected causal-patching task executes through the public worker with native vector equivalence, physical parking and cleanup. R6's legacy suffix exclusion remains | Complete the admitted workflow contract; do not generalize the small GPT-2 fixture to every model, execution mode or failure domain |
| C2: useful application outcome | **Not established; no qualified primary performance instance.** ConvFinQA calibration gives 17/42 correct turns and 2/12 wholly correct conversations at bf16. A current vLLM/LMCache MP path is now qualified on one prompt, including fresh-engine external restore | Qualify task quality and the chosen precision through Djinn; declare useful outcomes, pressure/load and service requirements before a competent comparison |
| C3: affordable reuse | **Not established; useful execution and cost are now measured.** R7 reuses existing service/capture/store APIs without runtime additions, but its isolated public analysis medians are 82–85 ms versus 29–40 ms across the actor variants. KV and explicit placement remain specialized | Owner assessment of integration value and acceptable cost; do not label the existing small actor comparison near-specialist or a density advantage. No automatic optimization or larger-model search to dilute the ratio |
| Separate larger-than-memory claim | **Bounded execution and cost point established.** R4 measures 13.0–13.9% higher warm-request latency than the selected FlexGen configuration; N-MEM explains the tested memory tail | Sections 13.4 and the N-CAP/N-MEM records close this packet. Useful generality or acceptable cost remains a scientific question, not permission to repeat the capacity screen or substitute it for C2/C3 |

**Observation:** four qualified layout captures (`legacy3_r4`, `exact2_r2`, `legacy3_r5`, `exact2_r3`) under `artifacts/resubmission/ring_layout_20260906/` preserve source copies, inputs/oracle, counters, logs and manifests; their strict reducer was re-run read-only during review. Controls have median requests 10.350/10.339 s; candidates 9.891/9.820 s. Failed, interrupted and contaminated captures remain excluded with explicit reasons, not erased.

**Inference:** some measured cost is physical placement policy, not an inevitable cost of the public interface: the interface and ring budget were held constant while transferred bytes and latency fell. **Hypothesis, not result:** finer or alias-aware placement might save more transfers. It is not an approved optimization branch or a claim of novel offloading.

The capacity ledger must distinguish unique model bytes, duplicate/tied storage, resident payload, staging, KV/workspace, allocator reservations and whole-process peaks. FlexGen's installed `init_weight_list` chooses whole tensors by cumulative-position thresholds; `66/34` is not a measured 66% resident point. Its CLI supplies its own padded prompt. Equal sequence lengths and small client-minus-worker time do not alone establish equal work, resources or total abstraction cost. Do not divide old FlexGen timing into the new layout capture and label the quotient a matched result.

For a bandwidth hypothesis, count actual transferred bytes and measure bandwidth independently over comparable intervals. `B = W_s/T` substituted into `T >= W_s/B` is circular validation. Historical unit/endpoint reconciliation remains required. The newly repaired public-path bugs also do not establish the cause of historical A3's "zero params" finding: the old capacity harness uses in-process `model.generate()`, so that attribution requires the old audited path and source. Preserve the old withdrawal.

## 7. Execution plan: bounded work, explicit decisions

**Historical R2–R8 execution plan.** Preserve these approvals, estimates, and outcomes. For R9 use section 14's packet identifiers and decision fields instead. Do not treat the old missing service SLO or document-analysis instance as a blocker for authorized continuation correctness or descriptive cost experiments. This is not an authorization to run either plan.

### 7.1 Staffing, timing, and acceptance criteria

Roles are already assigned in section 7.2: the coding agent executes engineering and measurement; the owner sets scientific scope and acceptance; this review session provides independent review. Result review must explicitly separate implementation assumptions from experiment interpretation. Parallel work is useful only after interfaces and file ownership are agreed; no implicit authorization to spawn agents or overlap active edits.

`T0` is the owner's approval of this plan and the selected implementation baseline. The estimates below are planning budgets, not promises or permission to run workloads. At T0, convert them to calendar dates and name an owner for each phase. Do not let an elapsed deadline silently turn a failed performance campaign into a different paper.

Before pilot timing, select an application latency target, intended arrival/idle distribution, resource budget, minimum practically meaningful improvement, and maximum acceptable generality tax. These are currently **unset**. Set them from the application's needs and baseline behavior, not by choosing thresholds after seeing Djinn's result. Statistical significance alone is not materiality, and one universal throughput ratio is not appropriate for every claim.

| Phase | Initial budget after prerequisites | Main output | Gate |
|---|---|---|---|
| P0: scope and baseline | 1 owner-led working day for decisions; baseline bring-up separately bounded | Completed section 7.2, packet scopes, and baseline smoke protocol | G0: owner approves bounded scope |
| P1: correctness boundary | 3-5 experienced-engineer working days, re-estimate after S1 | Component regressions and endpoint contract, without public lifecycle/performance claims | G1: selected component obligations pass under the section 8.7 comparison unit; no known blocking corruption |
| P2: application integration | Up to 5 working days | Public A→B→A lifecycle with complete resource accounting | G2: same path serves and is measured |
| P3: comparative A40 pilot | Up to 5 working days | Native/incumbent/specialist/Djinn comparison and application outcome | G3: proceed, narrow, or stop performance claim |
| P4: final A40 evaluation and optional bounded improvement | 5-10 working days if G3 supports it | Repeated trace/capacity/reuse evaluation and justified ablations | G4: claims stable across independent runs |
| P5: second-platform qualification and manuscript | Budget after G4 based on hardware access | Cross-platform evidence, rebuilt paper, independent reproduction | G5: submission readiness |

P0-P3 are the first bounded bet, not a commitment to fund P4-P5 regardless of results. If a phase overruns, report the specific unresolved dependency and request one explicit continuation decision. No automatic application-family pivot.

These are investigation budgets, not junior delivery commitments. The engineering owner estimates approved task packets after inspecting fixtures and unresolved failures. Correctness dependencies are `S0 -> S1 -> (S2, S3) -> S4`; S6 requires both S4 and S5. Baseline source inspection in S5 may proceed earlier with approved, non-overlapping ownership, but G3 timing cannot start until public integration and baseline qualification pass. P1's A→B→A tests are component-level; P2 establishes the public lifecycle. Do not require P2's result to exit P1.

**R3 progress rule:** these are the original dependency definitions, not an instruction to rerun S0 or restart the clock. Bounded mechanics and capacity packets have executed under separate approval; they discharge only their evidenced obligations. Section 13.3 states remaining work and research decisions. A feasibility inspection or separate capacity comparison does not require inventing the missing application SLO; conversely, finishing either does not approve S6.

### 7.2 G0 decision record: scientific decisions and packet-specific authority

`UNSET` blocks the dependent implementation/campaign, not all project activity and not "use a reasonable default." Approved inspection and preparation may propose choices without deciding them. Scientific choices stay with the owner/reviewer; routine scoped engineering stays with the coding agent. Prior explicit bounded authorizations are not replaced by a blanket G0 prohibition.

**Owner recommendations recorded 2026-09-05** (marked **[OWNER]**). They were given as recommendations for approval, not as authorization, and recording them does not itself start a campaign. Several settle the *shape* of a decision while explicitly leaving its numbers open; those rows stay `UNSET` on the open part, because the owner's own text says a threshold still needs an application requirement or a deliberately chosen engineering target. **G0 remains incomplete**: see the closing note.

| Decision | Current selection / proposal, with historical identity retained | Approval needed |
|---|---|---|
| Source baseline and active edits | Original inspection `31f4165`; current R3 HEAD `3d4e6b7` plus dirty/untracked source. Qualified ring captures contain the executed sources and manifests. Preserve other owners' edits; no automatic checkout or commit | Next packet pins commit, selected patch/source copies and ownership; HEAD alone is insufficient |
| Environment | Existing `/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python`; used by recent public GPU captures. Environment identity is in those manifests, not inferred from R2's directory check | Recheck versions, device availability and free ports for the next approved run; do not repeat S0's historical checks as proof of present readiness |
| Integration fixture, not capacity evidence | Existing `distilgpt2` revision `2290a62682d06624634c1f46a6ad5be0f47f38aa`; activation `transformer.h.3`, position 3, existing clean/corrupt token lists | Approve same-precision native oracle and local checkpoint hash |
| Streaming fixture | gpt2-xl remains historical small-ring coverage. Latest bounded fixture: OPT-30B `ceea0a90ac0f6fae7c2c34bcb40477438c152546`, fp16, prompt 48 / generation 8 / batch one, observed ring 35,606,495,232 bytes, three/legacy vs two/exact | Prior layout experiment completed; any new comparator run has its own protocol and approval. Two/exact is not the default |
| Workflow family | **[OWNER] DECIDED 2026-09-06.** Multi-turn, tool-assisted **document analysis** with private session context and resident shared weights. What remains open is the *workload instance*, not the family | Closed |
| Primary capacity workload | **[OWNER]** OPT-30B remains the separate capacity point; the bounded served-path matched comparison is complete in R4/N-CAP (not a replay of every historical capacity cell). Document-analysis calibration used Qwen2.5-7B-Instruct `a09a35458c702b33eeacc393d103063234e8bc28`, five pinned documents and explicit questions. That instance is **not promoted**: its record closes it as a performance candidate. No qualified primary session-capacity instance exists | Scientific owner decides whether an independently justified replacement exists or the performance route should stop/change; checkpoint availability is not justification |
| Request granularity | **[OWNER]** Greedy visits over the existing completed-response RPC; measure **visit-completion latency**. Excluded from the first pilot: token-streaming protocol, speculative prefetch, automatic retry. **Two configurations must not be conflated** (reconciled 2026-09-06): the historical *mechanics* configuration ran a **fixed length** with `stop_on_eos` off, which is how prior throughput numbers were produced; an *application* policy stops on **EOS with an output cap**, so a visit's length becomes data rather than a constant. Prior fixed-length numbers are not comparable to EOS-terminated ones. **Output cap still UNSET** | Owner pins the cap and states which configuration each measurement used |
| Phase behavior | Explicit IO_WAIT after completed visit; no predicted-resume hint in first pilot; include ACK delay before tool starts | Engineering owner approves section 3.8 and exact error/schema mapping |
| C2 route | **[OWNER] Retain the performance route**: useful intermittent-session service under resource and latency constraints. Do **not** pivot to a capability paper, and do not repoint to a long-context headline on arithmetic alone — the ~26x restore-versus-recompute figure is not a Djinn-versus-incumbent speedup (section 5.1, `ARCHITECTURE_REVIEW_20260905.md`) | **Decided.** No further approval needed to hold this route; the pilot still needs the rows below |
| Comparison | **[OWNER]** Arms are: **shared resident control**, **one competent interruption-aware incumbent**, and an **equal-information specialist**, against the native oracle. **Quantization is assessed separately as an application alternative where quality permits — do NOT mix different precision into the abstraction-overhead comparison.** This supersedes the earlier proposal to add int8/int4 as a comparator arm: the question it answers ("why not quantize instead of stream?") is an application question, and folding it into the overhead measurement would confound precision with abstraction cost. Exact revisions and incumbent identity remain **UNSET** | S5 feasibility record and scientific review before timing; owner names the incumbent |
| Resources | S0 recorded A40 44.45 GiB, driver 560.35.03 and disk availability; these are historical observations, not reservations. Latest layout used one worker and identical ring/VMU settings with monitored GPU exclusivity. Pinned/ordinary host budgets, CPU allocation, queue bound and application timeout remain **UNSET** | Next packet checks actual device/ports and pins identical applicable whole-process GPU and host limits; do not equate ring reservation with process peak |
| Primary outcome and threshold | **[OWNER]** Primary metric is **correct useful completions meeting a declared client-visible response objective**. Matched-specialist overhead is reported **separately**, never folded into the headline. `tau_max` must **not** be raised to accommodate the serialization bound, which is an unmeasured upper bound (section 5.1). *Numeric* `delta_min`, `tau_max` and the response objective remain **UNSET** | Owner's own condition: these numbers need an application requirement or an explicitly owner-chosen engineering target. Cannot be supplied by inspection |
| Load | **[OWNER] Closed-loop clients** for the interactive-session claim, reporting **achieved rate and full cycle time** (not an alleged open-loop stability result). Add a **controlled synchronized-return burst** to expose queueing. Synthetic idle sweeps explain sensitivity only and do not establish a workload distribution. Concrete distribution/trace still **UNSET** | Measurement owner pins the trace/hash consistent with this shape |
| Oracle | Exact placement bytes; numerical protocol per section 3.8. OPT layout fixture passed an independent exact last-position-logit oracle and generated-ID checks; this is not a universal tolerance. Application semantic grading remains unqualified | Reuse existing oracle where inputs/dtype/path apply; reviewer approves any new numerical calibration and task-success rule before comparison |
| People / time | **[OWNER] DECIDED 2026-09-06.** The coding agent owns implementation and measurement *execution*; the project owner owns scientific scope and acceptance; the review session provides independent review. A verifier is not the reviewer — `verify_s0_baseline.py` is a drift detector and discharges no review role. Only the **stop date** remains open | Closed. This was listed UNSET after the decision had already been made; treating a settled item as a blocker stalls work for no reason |

**G0 status, reconciled 2026-09-06.** Decided in full: C2 route, load shape, comparison-set structure, request granularity, **staffing**, and **workflow family**. The last two were carried as `UNSET` after they had already been decided; a stale blocker halts useful preparation for nothing, and the correction is recorded rather than quietly applied.

Genuinely open: the **service objective and numerical thresholds** (`delta_min`, `tau_max`) and a **qualified workload instance**, including transcript policy, task-success rule, real resource opportunity and comparator configuration. The checkpoint/corpus preparation is no longer missing; it produced a negative candidate assessment, not a selected deployment. Do not relabel this as waiting only for a numerical SLO. A replacement must have an independently justified application need; thresholds need an application requirement or an explicitly chosen engineering target. Neither can be fitted to the observed Djinn result.

A campaign remains unapproved. Preparation that does not depend on the thresholds may proceed.

**Non-negotiable validity gates:** zero unexplained state/output corruption; zero silent fallback counted as success; no missing repetitions; no unapproved budget excess; unknown outcomes and refusals remain in denominators. A skipped required test is missing coverage, not a pass. Artifact or oracle failure invalidates the run even if throughput looks good.

**G3 performance decision:** compare maximum useful completion rate meeting the approved latency/error objective under matched budgets, using the predeclared workload. Proceed only when the practical gain meets `delta_min`, the uncertainty assessment supports it, and C1/C3 pass their independent checks. For abstraction tax, compare matched work at matched load/policy; do not compare two arms at different saturation points and call the ratio overhead. If evidence is too imprecise, report inconclusive and request one bounded replication decision. A capability-route evaluation needs its own preapproved capability, comparator and acceptable cost; do not replace a failed performance threshold after seeing results.

### P0 — Pin the question and stop architectural ambiguity

Tasks:

1. Record status and commit in both repositories; identify user-owned active edits. Select a baseline without discarding them.
2. Confirm the exact worker/client interpreter and dependency versions. Inspect the intended A40 environment, rather than relying on whichever `python` is on PATH. Separate CPU diagnostics, mocked tests, and real-worker tests.
3. Select one KV model/workflow and the existing activation-patching workflow. Record revision, precision, call granularity, input/output shapes, state growth, and phase signal behavior.
4. Define the supported contract from section 3.7 as an actual compatibility table, including trusted premises, supported mutations, and refusal cases.
5. Select relevant incumbent configurations and a matched specialist; determine source availability and required semantics before a port. Do not assume undocumented optimizer or residency behavior.
6. Fill in the application SLO, improvement target, generality-tax limit, and stop date. Keep the original V4 dense gate separate.
7. Confirm publication/withdrawal history with the authors and destination venue as necessary; do not infer eligibility from this plan.

G0 exit: section 7.2 is filled and signed by the named owners; S0/S1 specify exact operation, endpoint, benefit, comparator and failure condition; the first implementation packets have explicit write scopes. Source-available but unbooted baselines are marked pending S5, not qualified. If G0 is incomplete, stop runtime work and present only the specific unresolved decisions.

### P1 — Correctness and physical lifetime before more optimization

Primary files: `djinn/backend/runtime/{ring_buffer.py,weight_streamer.py,weight_hooks.py}`, `djinn/server/{ring_buffer_model_cache.py,model_cache_v23.py,persistent_state_store.py,activation_hooks.py}`, and the existing tests covering these modules.

Tasks:

1. Complete ring regressions for sparse streamed indices, zero/one/two/three slot handling where reachable, invalid lookahead overrides, pass boundaries, A→B→A switches, tied weights, and capacity refusal. Test invariants independently of model-sized GPU tests where possible.
2. Validate ordering obligations: copy readiness before binding/use; last device read before overwrite; no stale binding across reuse. A same-input determinism check is useful but must accompany an independent native oracle and a meaningful intervention/control.
3. Establish capture semantics: snapshot independence, supported layout/dtype, owner checks, no mutation of shared Text, explicit materialization behavior.
4. Exercise phase placement failures: host exhaustion, device admission refusal, active borrow, release/close, and partial multi-state placement. Verify logical state and actual retained allocations separately.
5. Test the selected KV cache formats and growth behavior. A failed restore must not silently turn continuation into a context-free forward.
6. Reproduce relevant test failures on the unmodified selected baseline under the same interpreter and order. Passing in isolation does not establish that a suite failure was pre-existing or harmless.

Existing starting tests include `tests/test_ws1h_ring_buffer_offset_reuse.py`, `tests/test_ws1e_weight_streamer_war.py`, `tests/test_asplos_m0_activation_hooks.py`, `tests/test_asplos_m0_persistent_parking.py`, `tests/test_gpu_reservation.py`, and `tests/test_gpu_serialization.py`. Their presence is not evidence that the new combinations are covered.

G1 exit: S1-S3's selected component obligations have independent oracles, required refusal cases are covered, and no known corruption blocks integration. This does not assert that the public lifecycle has passed; that is G2. Unrelated failures may be documented; failures touching the selected path block promotion.

Judge all of the above on the **per-file comparison unit defined in section 8.7**, not on a whole-suite pass count. The suite is currently order-dependent: roughly 25 tests pass in per-file runs and fail in a full run, the failing set is not stable between two runs at the same commit, and adding a single new file changed it. A whole-suite failure count is therefore not admissible evidence for or against G1 in either direction -- it can neither block a correct packet nor clear an incorrect one. Section 8.7 also specifies the pollution check every new test file must pass before it counts toward an obligation.

### P2 — Close one complete public-service lifecycle

Tasks:

1. Drive the actual client/server protocol with a GPU-free client. No direct backend invocation in place of the headline service path.
2. Execute A, save its real state, signal idle, establish completed placement and released reusable capacity, serve B, restore A, execute A again, and compare against native semantics.
3. Run the sequence first with resident weights, then a forced small-ring configuration. If both mechanisms are claimed to compose, verify both are active in that combined run.
4. Extend the existing activation-patching harness with the idle/B/resume sequence. Preserve the old scenario; record the new experiment as a new capture rather than modifying historical outcomes.
5. Record ring backing origin, active hooks, streamed bytes/blocks, slot counts, KV/persistent bytes, workspace, outputs, torch allocated/reserved bytes, physical device availability, pinned pools, and host RSS. Account for peak overlap during movement, not only steady endpoints.
6. Enumerate allocation-bearing endpoints and guard coverage. Do not assume all paths are safe because normal forwards use one lock. Audit lazy restore inside execution and fallback allocations explicitly.
7. Ensure state bytes do not unintentionally travel worker→client→worker. Record application frames and actual materialization, not inferred savings from object size.
8. Make the application lifecycle test exercise every session it claims to exercise; record the exact set of restored IDs and completed operations.

G2 exit: the public client drives the claimed mechanisms and receives correct application results, with one comprehensible accounting picture. If only direct component tests pass, the service claim remains unestablished.

### P3 — Run a small decisive comparison, not a broad benchmark campaign

Tasks:

1. Use identical workloads and resource budgets for native/resident, competent incumbent, informed specialist, and Djinn as applicable. Several arms may be configurations of the same code; they need not be four new systems.
2. Measure a long-idle case expected to benefit, a short-idle case expected to lose, and a low-private-memory case such as GQA. These are explanatory controls, not permission to select only the favorable cell for the headline.
3. Use actual compute and real private state. Synthetic idle time is acceptable for controlled sensitivity if labeled; computation must not be replaced with a sleep for application claims.
4. Separate interface overhead, policy effects, and caching/streaming effects with a minimal ablation. Give the specialist the same information and physical policy when measuring abstraction cost.
5. Report useful completions, client-visible latency, queueing, refusal/error counts, state correctness, host/GPU costs, and actual output work. Record tool-start delay if phase acknowledgment blocks it.
6. Compare the non-KV workflow for meaningful behavior and integration cost, not an artificially constructed density win. Inspect the existing NNsight/substitution negatives before interpreting new results.

G3 decisions:

- **Proceed:** an application benefit or material capability survives the right comparison and the supported interface has a credible, affordable reuse story.
- **Narrow:** only a bounded regime or capability survives. Rewrite the claim to that regime and assess whether it remains important; do not retain the broad abstract.
- **Stop the current performance claim:** the competent alternative matches the benefit and the interface offers no demonstrated compensating value, or required integration exceeds the approved scope. Preserve the implementation and evidence. A capability/experience paper is a separate explicit decision, not the default consolation track.

### P4 — Establish the result and, only if justified, improve policy

Tasks:

1. Rebuild the capacity harness endpoints in `OSDI_Evaluation/capacity_rebase/measurement_protocol.py`, `djinn_capacity.py`, `hf_capacity.py`, and `flexgen_capacity.py` so all arms report the same work. Repair harnesses under authorization before producing fresh artifacts.
2. Reproduce public-path larger-than-budget execution with independent output validation. Include a forced small-ring test and a genuinely capacity-constrained deployment; label them differently.
3. Evaluate sustained sessions over a declared trace or documented workload distribution. Include burst arrivals, a range of state sizes and idle intervals, and enough duration to expose queue growth, allocator high-water behavior, and repeated placement.
4. Measure capacity/latency tradeoffs, not just maximum successful admission. Preserve failures, refusal rates, and useful-throughput losses.
5. Qualify cross-model switching and shared-model sessions separately. Do not infer multiple-model behavior from multiple sessions of one model.
6. If measurements justify it, compare a simple existing policy with one bounded improvement from section 9. Give an informed specialist that improvement too, then distinguish policy value from abstraction overhead.
7. Have a reviewer independently recompute headline reductions from raw data and audit the call path without relying on logs or prose.

G4 exit: the selected claims survive independent runs and reductions; results can be traced to exact source and configurations; the final operating envelope and important losses are visible.

### P5 — Hardware generalization and resubmission

Develop and close semantic/integration issues on A40 first. H100 or another platform is subsequent validation, not a substitute for a coherent implementation.

Tasks:

1. Record actual topology, host memory, interconnect, device memory, driver, CUDA, framework, model revision, and precision. Distinguish PCIe systems from coherent CPU/GPU platforms.
2. Repeat the headline application, capacity point, and a predicted failure case. Report how larger memory or a faster link moves the operating boundary; do not assume the A40 density ratio persists.
3. Preserve public-path equivalence and correctness checks. If a platform requires code changes, create a new source identity and rerun the necessary A40 regression subset.
4. Rebuild the manuscript from validated claims, address the original reviews, and clearly distinguish original evidence, subsequent repairs, and new results.
5. Provide an executable reproduction entry point, exact artifact mapping, and an independent arithmetic review.

G5 exit: section 11's readiness checklist is satisfied. No venue deadline changes the evidence standard.

## 8. Measurement and evidence rules

### 8.1 Comparable work and endpoints

- Pin checkpoint revision, dtype/quantization, prompt tokens, actual generated tokens, sampling/determinism settings, batch/concurrency, cache state, and placement budgets.
- Measure TTFT from a consistent client-visible origin. Separate registration/loading, prefill, first token, and subsequent decode.
- Decode latency must refer to the same interval and token denominator in every arm. Do not divide full prefill-plus-generation by requested tokens in one arm and decode-only time by actual tokens in another.
- Early EOS, output caps, and rejected work must be visible. Requested tokens are not completed work.
- Report warm and cold behavior separately. Equal output schemas and materialization requirements are necessary for wire comparisons.
- Throughput, latency, and correctness measurements must correspond to the same execution path. A native oracle with the ring disengaged cannot validate a streamed execution unless it is compared against that execution's actual outputs.

### 8.2 Bandwidth and concurrency

- Compute aggregate traffic over a common interval from bytes attributed to that interval. Never add rates measured over different windows.
- Retain per-repetition counts/timestamps, not just independent medians. Account for in-flight transfers crossing a window boundary; completed-chunk counters can have boundary quantization error.
- Identify whether timing covers CPU issue, device completion, or client response. Use completion evidence appropriate to the claim.
- A GPU-wide synchronization can include unrelated work. Include that effect or use correctly scoped events; do not treat synchronization cost as automatically attributable to one tenant.
- **For isolated bandwidth/free-memory sensitivity diagnostics, normalize allocator state and pin free device memory before each independently prepared interval.** The earlier diagnostic observed 22.3 GiB free on one repeat and 14.4 GiB on another; those were not matched conditions. Such a diagnostic may use `empty_cache()` and controlled background allocations, with `mem_get_info` and the target recorded. **Do not transplant that procedure into every request of a stateful service experiment.** R9 service runs preserve normal allocator evolution after a declared initialization/warmup, observe allocated/reserved/driver-free bytes, and include any deployed pressure-triggered recovery in measured latency. Per-request cache flushing or resetting retained state solely to improve a result is forbidden.
- Do not infer a memory-pressure effect from uncontrolled repeats. Under normalised allocator state, KV restore of 16.0 GiB of destinations is flat at ~19.9 GiB/s across 22, 20, 18 and 17 GiB free and then fails outright at 16 GiB: a cliff where the working set stops fitting, with no degradation band before it. The apparent degradation seen before normalisation was allocator state, and an entire family of derived figures -- a 15.2 GiB/s restore baseline, a "~29% host-side gap" and a "~6 GiB/s idle link" -- came from it. Treat an unexplained bandwidth difference between repeats as a harness defect until the allocator and free-memory context are pinned.
- Report transfer direction and units. `1024**3` is GiB, not GB.
- The existing co-tenancy proxy is diagnostic. It is not evidence that normal served forwards and restores execute concurrently.

### 8.3 Repetitions and interpretation

- Preserve randomized/interleaved run order, seeds, warmups, repetitions, and failures. Treat independent runs as experimental units; do not disguise correlated token samples as independent trials.
- Report uncertainty using a method appropriate to the design, along with raw run-level values. A sample p95 is not a confidence interval.
- Common-denominator normalization can illustrate drift; it is not automatic causal correction. A subtraction-based overhead projection is not a proven optimization ceiling when stages overlap.
- Separate allocation capacity, admitted sessions, exercised sessions, completed sessions, and sustainable service capacity.
- Define fairness, deadlines, and starvation metrics before claiming fair or unfair service. Unequal slowdown alone is not a complete fairness specification.

### 8.4 Artifact custody

Each new result must identify source commit, dirty patch/hash if applicable, harness and reducer hashes, environment, model/package hashes, complete command/configuration, raw repetitions, errors, and output/state oracle. Name the exact execution path and active mechanisms.

Fresh experiments get new artifact identities. Corrections preserve original bytes and state why a prior interpretation is invalid. Ignored/untracked artifacts require an explicit backup and manifest; a prose record committed to Git is not a backup of its raw JSON or tensors. No cleanup is authorized by this plan.

### 8.5 Executable pilot protocol and result schema

These are historical R2 service-campaign defaults. They remain the protocol for captures that selected them. **R9 section 14.8 supplies the new bounded-PoC defaults**, including finite episodes and descriptive curves without a customer SLO; the old ten-minute and repetition floors do not automatically apply to R9. Evidence identity, denominator honesty, and independently checked outputs still apply. Neither set of defaults supplies a missing application-value judgment.

**Wire endpoint decision:** ordinary multi-token EXECUTE_MODEL currently returns a completed response, not incremental token delivery. Use request/visit completion latency as the first public-service metric. A one-token request may separately measure client-visible one-token completion, labeled with its call granularity. Worker first-token timestamps are diagnostic. True streaming TTFT is excluded unless a separately authorized protocol change implements and qualifies delivery. The capacity harness's internal TTFT is not interchangeable with public-client latency.

**Timing events:** each request records client submission, server enqueue, service admission, compute start/end with appropriate completion evidence, response completion, and client receipt. Each phase signal records submit/ACK; each visit records tool-start/tool-end. Each move records object/session ID, direction, bytes, copy completion and reclamation evidence. Use monotonic clocks within a process; do not subtract timestamps across machines without a clock-alignment method. Client latency includes serialization, queueing and transfer. Device events explain device work but do not replace client timing.

**Work and denominators:** store requested and actual output tokens, completed visit IDs, session IDs, arrival time, refusals, timeouts, unknown outcomes and oracle failures. Goodput counts only correct useful completions satisfying the predeclared service objective. Report all offered work and completion/error rates alongside latency of successful work; an arm cannot improve p95 by dropping difficult requests unnoticed. Never reset timed state between steps if the application is meant to continue it.

**Run design:** initial pilot uses at least five independent fresh-worker repetitions per selected cell; final headline confirmation uses at least ten. These are floors, not power guarantees. Randomize arm order within matched repetition blocks and preserve the schedule/seed. Load/registration occurs outside the warm-service window and is measured separately. Approve a fixed warmup count from untimed calibration; if allocation or latency has not stabilized, stop and explain rather than trimming timed samples afterward. Each timed run lasts at least ten minutes and two intended idle cycles; choose a longer fixed duration at G0 if needed. Short A→B→A correctness episodes are not service-capacity runs. Count offered IDs near cutoff and drain for a fixed, predeclared interval, recording unfinished work as censored/failed according to the chosen SLO; do not wait indefinitely to turn them into successes.

**Load interpretation:** an open-loop trace uses scheduled arrival times and a bounded queue; report queue refusal and growth. A closed-loop population naturally throttles when clients wait; report complete cycle time and achieved rate, not an alleged open-loop stability result. Controlled synthetic idle periods explain sensitivity, but the primary application claim needs documented workload provenance. Five convenient sleep durations are not an application trace.

**Reduction:** preserve raw per-request and per-run data. Publish each independent run's goodput and tail latency, plus paired run-level contrasts. Use a predeclared paired run-block bootstrap (10,000 resamples, recorded seed, 95% interval) for the primary performance contrast; use the same independent unit for other uncertainty summaries. With too few completed visits to estimate the selected tail reliably, lengthen the campaign through an explicit decision; do not substitute pooled correlated tokens. Report instability/sensitivity of the estimate rather than treating the default repetition count as proof of precision. No adaptive stopping when an interval first crosses the desired threshold.

**Required files for each newly authorized capture:**

| File | Minimum content |
|---|---|
| `manifest.json` | Schema version; capture ID; source commit/patch; complete commands; harness/reducer hashes; environment and model hashes; approval/config identity; file hashes |
| `config.json` | Filled G0 workload, budgets, endpoint semantics, oracle rules, SLO, thresholds, load schedule and repetition design |
| `events.jsonl` | One structured event per request/move/phase with session and request IDs, units, clock domain and timestamps |
| `runs.jsonl` | One record per repetition/arm, start/end status, offered/completed/refused work, failures, resource peaks and output-oracle summary |
| `oracle/` | Independent reference outputs or reproducible hashes plus tolerances and complete comparison results; include negative controls |
| `stdout.log`, `stderr.log` | Unedited run output; logs are diagnostic, not mechanism proof |
| `reduction.json` | Reducer identity, included/excluded IDs with reasons, raw run metrics, contrasts and uncertainty |

S6 implements and validates the schema before the comparative run. Missing/corrupt files make a capture incomplete. The exact storage location is selected in S0; suggested convention is a fresh `artifacts/resubmission/<UTC>-<source>-<packet>/` directory with `exist_ok=False`. No existing evidence directory is reused or cleaned. Hash and back up raw artifacts to an owner-approved destination, then verify the copied manifest; record that destination without exposing credentials.

### 8.6 Evidence index and supersession rules

S0 creates a bounded index for evidence relevant to C1-C3 and capacity, not a whole-repository cleanup. Each row records `claim_id`, record path and revision/hash, raw artifact path/hash, producing source/patch, harness, reducer, environment, exact supported statement, limitation, and disposition. Unknown provenance is explicitly `UNVERIFIED`; a prose summary cannot fill a missing raw artifact.

Start with section 6's capacity, ring, density, activation, NNsight/substitution, and shared-session negatives. Pin the original co-tenancy capture separately from its erratum and subsequent captures. Map each replaced claim to its old evidence and the new experiment that warrants the change. Do not relabel a negative as superseded solely because runtime code changed. V4 evidence is indexed only where discussed in the manuscript or used as a design constraint; it is not merged into public-service performance aggregates.

### 8.7 Test comparison unit: the suite is order-dependent

**Root cause found and fixed (`675bd26`+).** One mechanism is closed: session
identity lived in both `SessionManager.sessions` (per instance) and the VMU's
per-session arenas (process-global), and `close()` released only the monitor
thread, so every id a manager created stayed allocated globally and blocked a
later manager from recreating it. `SessionManager.__init__` maps `vmu=None` onto
whichever global VMU exists at construction time, so whether an instance leaked
depended on what ran before it -- the same constructor call meaning two
different things. Constructing a `HostSwapPool` calls `get_vmu()`, which is why
swap tests were the trigger. `close()` now frees those arenas; all four ordering
reproducers pass, and the five affected tests no longer fail in a full run.
A **residual, unrelated** instability remains in
`test_tensor_process_vertical_slice.py`, whose failing members rotate between
runs while the file passes alone. Everything below therefore still stands.

**Observation, `136bc01`.** `pytest tests/` is not a deterministic measurement. About 25 tests pass in per-file runs and fail in a full run; the failing set differs between two full runs at the same commit; and adding one new file moved five previously-passing tests into the failing set. Full-suite counts observed: 45 at the pre-session baseline worktree `2daf3c4` (about 20 of those are worktree artifacts from untracked documents), 25 at `136bc01` without the two new test files, and 29-30 with them. Details and a two-command reproducer are in `OSDI_Evaluation/KNOWN_ISSUE_TEST_ISOLATION_20260905.md`; the mechanism is not yet identified.

**Consequence for every gate in this document.** A whole-suite failure count is not admissible evidence in either direction. It cannot block a correct packet, and -- more dangerously -- a green or unchanged count cannot clear an incorrect one, because the number moves for reasons unrelated to the change under test.

**The comparison unit is the per-file run.** For each file touching a selected obligation, run that file alone, at the baseline revision and again after the change, under the same interpreter. A new failure in that comparison blocks; a change in the whole-suite count does not. Where a file is itself order-sensitive, use process isolation (`pytest-forked`, or one process per file) and record which mode was used.

**Pollution check, required for every new or renamed test file.** A test file that changes other files' outcomes is defective even when its own assertions are correct and even when it is not the root cause. Before a new file counts toward an obligation, run it immediately ahead of the files it could plausibly disturb:

```
pytest <new_file> <candidate_victim_file> -q
pytest <candidate_victim_file> -q
```

Both must agree. Note that pytest orders files alphabetically, so a file's *name* determines which tests it can affect: `tests/test_ws1d_*` sorts after most victims and hid this fragility for months, while `tests/test_kv_restore_*` sorts before them and exposed it. Do not resolve a pollution failure by renaming the new file -- that restores the concealment. Fix the shared global state, or record the finding and proceed with the finding attached to the packet.

**Standing engineering item.** Until the mechanism is identified and fixed, no claim in this document may rest on a full-suite result, and section 7.2's "a skipped required test is missing coverage, not a pass" extends to "a test that passes only in a favourable order is not coverage either." Bisecting the ordering dependence is a prerequisite for any future gate that wants to use a whole-suite signal.

## 9. Improvements over the OSDI draft: priority and restraint

| Improvement | Category | Recommendation and evidence required |
|---|---|---|
| Correct ring slot lifetime, hook reachability, and configuration refusal | Mandatory engineering repair | Complete regressions and qualify through the public path; do not call the repair a new algorithm |
| Actual pass boundary, streamed/resident alias rebinding, aligned staging budget | Bounded repairs and layout pilot completed, 2026-09-06 | See section 6: exact OPT oracle plus focused 136-pass/2-gated-skip suite, not whole-repository qualification. New slot policy remains opt-in. Multi-model switching, mixed dtype and sustained memory lifetime are not implied |
| Repeated-request memory accounting | Original per-request stream/workspace growth investigated and bounded N-MEM checks completed in R4; longer selected application service still needs its own lifetime qualification | Preserve the original 8.125 MiB/call observation and the later stream-reuse/plateau evidence separately. Neither peak-reserved growth alone nor a short plateau establishes universal leakage or leak freedom; no per-call cache clearing to conceal growth |
| Device-derived budgets and observable backing source | Mandatory operational repair -- backing reporting landed, accounting still open | `WeightRingBuffer.backing` now names the actual slab and the silent wire-path fallback is closed. Still required: account for all allocation families and remaining fallback branches, and avoid claiming one arbiter solely because one ring uses VMU memory |
| Restore's device-wide synchronize | Mandatory bounded repair -- **done** | `kv_session_manager` held the process-wide GPU lock across `torch.cuda.synchronize`, which drains every stream on the card, so a restore also absorbed a previous forward's trailing kernels and any weight-streaming copies in flight -- and stalled all tenants while doing it. `restore_and_copy` now exposes its completion event and the caller host-waits on that. Measured with unrelated work in flight: 3.5 ms against 80.2 ms; with an idle device the two are equivalent (3.02 vs 2.98 ms), so this removes a coupling rather than making copies faster. End-to-end restore rate unchanged at 19.76 GiB/s |
| Explicit VMU ownership; retire `vmu=None`-means-auto-detect | Mandatory bounded repair -- **done for `SessionManager`** | `__init__` read `vmu or self._try_get_vmu()`, so `vmu=None` silently meant auto-detect and the same constructor call meant different things depending on what had already called `get_vmu()`. An `AUTO_VMU` sentinel now carries that intent, `None` means no VMU, and the three non-test call sites were moved to `AUTO_VMU` so their behaviour is byte-identical. A VMU-less manager allocates no arenas and so cannot leak ids into process-global state at all -- the order-dependence is structurally impossible for it, not merely repaired. **Still open:** the other 38 process-global singletons; this fixed the one that caused a known bug, not the pattern |
| Stream-aware VMU reclamation | Deferred, consistent with the concurrency row below | The process-wide lock exists because VMU memory is outside `record_stream`, so stream ordering cannot be relied on. The serialized-versus-overlapped gap is bounded above by 2x, but that bound is unmeasured and its realizability here is unknown (section 5.1). **Do not fund this before the application measurement.** It becomes a candidate only if measured queueing and service demand on the selected public path show a material, recoverable loss |
| Explicit promotion of captured temporaries to persistent state | Recommended design clarification / bounded mechanism | Demonstrate snapshot, ownership, placement, and reuse; replace unsound automatic-lifecycle claims |
| Worker-local retained state across separate calls | Recommended application improvement | Demonstrate capture→idle→other session→restore→patch with native equivalence and traffic accounting |
| Capacity/SLO operating envelope | Recommended evaluation improvement | Measure useful work, host cost, queueing, GQA, and short-idle losses |
| Reuse-aware Text/private-state budgeting | Optional research improvement | Implement only after a material deficiency in a simpler policy is measured |
| Bounded restore admission or deadline-aware ordering | Optional engineering/policy improvement | Show that a defined tail or starvation problem exists and improves without breaking correctness |
| Dynamic ring resizing, unrestricted concurrency, continuous batching | Deferred | Large new lifetime/execution obligations; not required merely to resemble a modern serving engine |
| General SRG classifier, arbitrary Python continuation, broad V4 integration | Out of scope by default | R9 instead plans a bounded model/request-level lifecycle and execution-region descriptor plus supported suffix adapters. This does not reopen universal operator capture, arbitrary Python suspension, or V4 migration |
| Worker-loss recovery, durable exactly-once, multi-worker fabric policy | Out of scope unless selected application requires it | Loopback reconnect or in-memory receipts do not establish these properties |

The most interesting optional insight is reuse-weighted displacement: a byte of frequently reused shared Text can be much more expensive to evict than a byte of long-idle private state. This may become a contribution only if the implemented policy and comparison establish something beyond familiar caching and offload decisions.

## 10. Original review response and manuscript reconstruction

The original [reviews](OSDI_Paper/reviews.txt) valued the framework abstraction but depended on claims that require repair. Respond to their questions with executable definitions and evidence, not stronger wording.

| Review concern | Required revision |
|---|---|
| A/D: classification correctness and completeness | Define the admitted subset and promotion mechanism; show alias/mutation/refusal tests; withdraw unsupported automatic coverage |
| A: explanatory example | Use one real capture/idle/restore/patch sequence showing state identity, bytes, and consumers |
| B: batching and concurrency | State execution granularity and guard behavior; distinguish many sessions from concurrent GPU computation |
| B: dynamic KV allocation | Document supported cache formats, growth, reservation, and failure behavior |
| B: vLLM allocation contrast and InferCept comparison | Compare actual semantics and resource policies; do not portray inference incumbents as inherently stateless |
| B/D: density evidence and real arrivals | Supply public-service completion/SLO curves, not allocation proxies or sequential model switching |
| B: serverless comparison | Include it only where startup/migration is claimed; otherwise explain scope rather than listing an absent baseline |
| C: SRG consumers, active frontier, and locks | Describe live consumers and exact boundaries; explain why the implementation serializes rather than inventing a hardware limitation |
| C: terminology and related work | Credit established lifecycle/caching/pipelining ideas; remove inflated semantic and zero-overhead language |
| C: ring sizing | Explain hardware-derived configuration, minimum safe slots, actual backing, and sensitivity |
| D: caching confound | Add a cache-aware baseline and equal-information policy control |

### Proposed paper structure

R9's current paper/figure and experiment mapping is in sections 14.2 and 14.7. The outline below is the prior organizing structure, not a demand to preserve its original KV-primary ordering.

1. **Introduction:** the supported interactive workload, the specific abstraction gap, and only validated takeaways.
2. **Workload and requirements:** real session state, application boundaries, incumbent behavior, and service objectives.
3. **Tensor-process interface:** ownership, promotion, placement, materialization, and explicit exclusions.
4. **Implementation:** public worker, shared model state, ring execution, private-state paths, admission, and physical lifetime.
5. **Correctness and scope:** native equivalence, alias/lifetime obligations, errors, and supported-program table.
6. **Evaluation:** useful service capacity, matched larger-than-memory execution, non-KV reuse, overhead attribution, and failure envelope.
7. **Related work and limitations:** distinguish the implemented contribution from prior mechanisms and from deferred ambitions.

A paper's headline figures should be drawn from a small coherent set: a useful-capacity/latency curve, a matched capacity comparison, an end-to-end lifecycle/resource trace, and a reuse/correctness comparison. Add a coordination ablation only if coordination is part of the contribution. Do not reconstruct the headline by stitching incompatible V3/V4, hardware, precision, or endpoint results.

## 11. Submission decision and administrative boundary

### Readiness checklist

- [ ] C1 is supported by a clear application contract and independent correctness evidence.
- [ ] The same public service path produces application outputs and headline measurements.
- [ ] C2 survives a competent application comparison under declared resources and service requirements.
- [ ] C3 is demonstrated through meaningful reuse and a measured, acceptable generality cost, not just API similarity.
- [ ] Any capacity claim uses matched endpoints, actual outputs, and a real constrained deployment.
- [ ] Composition claims are measured jointly; independent component wins are not added together.
- [ ] The failure envelope, host cost, guard/queue behavior, and important negatives are visible.
- [ ] Every headline can be independently reduced from preserved raw artifacts tied to executable source.
- [ ] Original claims withdrawn or narrowed are explicitly accounted for; later repairs are not retroactive validation.
- [x] Owner confirmed administrative retraction of the accepted OSDI'26 paper and eligibility to resubmit to ASPLOS (2026-09-09 conversation; §14.41).

The owner has resolved the administrative question for this ASPLOS resubmission.
This is an owner-supplied fact, not a tool-verified venue decision or authority
to contact chairs. Do not reopen it as an engineering blocker. Authors remain
responsible for accurate disclosure, authorship and applicable AI-use policies.
The older C1/C2/C3 checklist above applies to claims actually retained: it does
not require a newly discovered advantage beyond the original contribution.
Use §14.41's claim-specific readiness gates for the selected draft-led track.

Venue choice follows the established contribution. A systems abstraction with practical evaluation may fit OSDI or ASPLOS; a networked-systems claim requires evidence beyond placing a socket in front of a worker. No venue is an automatic fallback for missing novelty or invalid comparisons.

## 12. First authorized work session and decision log

### Next session checklist

**R9 takeover:** follow section 14.10 instead. The numbered checklist below is retained as the earlier R3–R8 handoff.

1. Read sections 6.1, 7.2 and 13.7; record fresh status/HEAD and active file ownership. Pin current source separately from immutable past captures.
2. Do not rerun completed S0 or public KV mechanics to appear to advance a gate. Carry forward exact qualified scope and list only missing obligations.
3. At N-SCOPE, decide whether the performance route has a justified next instance. The coding agent can prepare evidence, but cannot choose an advantageous idle distribution or invent demand/SLOs.
4. Complete only separately approved N-CAP/N-MEM closure work and N-REUSE preparation. CPU inspection is not GPU permission; an unfilled application SLO need not block the independent capacity question.
5. Review C1/C2/C3 together before further optimization or a broad campaign. A capacity result cannot silently replace the selected C2 route. Record proceed/narrow/stop and the next packet's scope; do not automatically start another application family.

### Current decisions and unfilled approvals

| Item | State as of this revision |
|---|---|
| Primary implementation | Existing public worker: the executed path in separately authorized mechanics/capacity work. No V4 migration required |
| Application roles | KV for capacity; existing activation capture/patch for non-KV reuse |
| V4 dependency | None by default |
| New scheduling research | Conditional on a measured remainder. **[OWNER]** Concurrency stays deferred; fund stream-aware VMU work only if measured queueing/service demand on the selected public path shows a material, recoverable loss |
| Selected model/revision and workload trace | OPT-30B separate capacity remains qualified at section 6's scope. The older local-document instance stays closed. R7 executed a fixed ConvFinQA/Qwen calibration and GPT-2 intervention pilot; neither supplies a measured pressure/idle trace or selected C2 instance |
| Latency target, materiality target, generality-tax limit | **[OWNER]** Metric decided (correct useful completions against a declared client-visible objective; specialist overhead reported separately). Numbers still UNSET and need an application requirement or an owner-chosen engineering target. `tau_max` must not be raised for the serialization bound |
| Engineering owner / measurement owner / reviewer | **[OWNER] DECIDED:** coding agent owns implementation/measurement execution; project owner owns scope/acceptance; review session supplies independent review. Do not carry staffing as a blocker |
| T0 and first stop/review date | Prior packets retain their own dates. Next review is N-SCOPE before another application campaign; calendar deadline and bounded continuation budget require owner selection |
| Document revision authorization | R7 records the executed bounded next-work packet and its current dependencies; historical approvals retain their own scope |
| G0 contract / experiment approval | Application campaign incomplete: justified workload instance, task-success rule, service objective/thresholds and matched comparator/resource configuration remain open. Staffing and preparation checkpoint selection are not the blocker |
| GPU execution authorization | R7 task/baseline/C3 qualification runs executed under the owner's next-work instruction. No blanket authorization for a new pressure campaign or scientific scope change is inferred |
| Cleanup authorization | Not granted |
| Current publication judgment | Credible bounded revision path; not submission-ready. **[OWNER]** Performance route retained; move toward an application result rather than further architecture ranking |

Append dated, short decision entries here as evidence changes. Each entry should state the question, observation, decision, and affected claim. Keep detailed measurements in versioned artifacts rather than expanding this file into a second results database.

**2026-09-05 — R2 execution review.** Question: can a junior independently execute R1? Observation: R1 left central scientific choices, reuse evidence and endpoint semantics unresolved. Decision: preserve the research scope, add selected target semantics, explicit G0 decisions, a wire-aligned pilot protocol and scoped task packets. No new result, runtime change or phase approval. Affected claims: C1's test boundary, C2's gate, C3's actual reuse claim. Earlier document SHA-256: `febede18eeec2e05376e82dff42a91b1e5326f441234d551fea5bc212de50e9c`.

**2026-09-05 — measurement-validity and gate repair (`136bc01`).** Question: are the co-tenancy and restore figures, and the gates that would admit them, sound? Observation: two independent harness defects, not one. Beyond the known interval-summing bug, the CUDA caching allocator was never normalised between repeats, so free VRAM drifted (22.3 GiB, then 14.4) and invalidated a whole family of derived numbers. Separately, `pytest tests/` is order-dependent -- ~25 tests pass per-file and fail together, the set is unstable between runs at one commit, and one new file moved five passing tests into the failing set. Decision: added section 8.2's allocator/headroom rule and section 8.7's per-file comparison unit plus pollution check; rewrote G1 and the S2/Class C acceptance criteria to stop using whole-suite counts as evidence. Affected claims: C2's co-tenancy input (now +3.5-4.2%, mechanism corrected to KV's small-transfer shortfall rather than spare capacity); the restore-headroom envelope is withdrawn entirely; G1 is now decidable. No new performance claim and no phase approval.

**2026-09-05 — architecture review and ring registration repairs (`c83f5c6`+).** Question: is the current implementation optimal, and does the answer change the plan? Observation: four of six review findings were already recorded here (the serialization guard §3.5, the co-tenancy proxy caveat §8.2, GQA erosion §5.2, the concurrency deferral §9) — the plan was more careful than the review initially credited, and its additive service model in §5.1 already prices the serialized design. Two were genuinely absent: no quantization comparator anywhere, and no statement that streamed models cannot be CUDA-graph captured (verified: gpt2-xl through a 1.5 GB ring fails capture; an earlier apparent success was a vacuous zero-slot configuration). Verifying those claims by sweeping ring capacity — instead of the single value the capacity harness uses — surfaced three defects, all fixed: a zero-slot registration that reported streaming while silently keeping the model resident and returning bit-exact output; unaligned VMU tail reservations; unaligned slot offsets. gpt2 now streams bit-exactly at 0.2 and 0.3 GB, which previously failed. Decision: added the execution exclusion to §3.7, a quantization arm to §7.2, two bounded repairs plus stream-aware VMU reclamation to §9, and the generality-tax arithmetic to §5.1. Affected claims: C1's contract gains a real exclusion; C2 gains a comparator and an unresolved route question. Deliberately not decided: whether to repoint the headline from agent density to long-context capacity/latency, where the arithmetic is ~26x rather than eroding — that is a scientific-owner G0 call.

**2026-09-05 — owner G0 recommendations recorded; two overclaims withdrawn.** Question: what does the owner's review of S0 (`e43c9c0`) change? Observation: every testable point in that review reproduced — the verifier failed its own HEAD check one commit after being written (35/36), it required `artifacts/resubmission/` to stay absent, its docstring claimed document-presence checks that only 2 of 7 groups performed, the capture set was 31 files not 19 (11 CSVs missed), the defeater is in six worktrees not three, and §13 makes S1 depend on G0 so S0 confers no authority. Decision: recorded seven owner recommendations in §7.2 marked **[OWNER]** — retain the performance C2 route; useful completions against a declared client-visible objective with specialist overhead kept separate; OPT-30B as a separate capacity-reproduction point and one real existing KV workflow for session capacity; closed-loop clients with a synchronized-return burst; resident control plus an interruption-aware incumbent plus an equal-information specialist, with quantization assessed separately rather than mixed into the overhead comparison; fixed-length greedy visits over the existing completed-response RPC; and a three-role structure in which a verifier is not the reviewer. Withdrew the 2x serialization argument (an idealized upper bound, not a measured penalty, and not a reason to reorder the campaign) and the ~26x restore-versus-recompute framing (not a Djinn-versus-incumbent speedup). Affected claims: C2's route is fixed; the comparison set changed shape; `tau_max` guidance reversed direction. Not resolved, and not resolvable by inspection: the application's service requirement and staffing. G0 remains incomplete; S1 is not authorized.

**2026-09-06 — mechanics closed; G0 reconciled; efficiency claim narrowed.** Question: is the bounded mechanics milestone closable, and what does the efficiency diagnostic actually support? Observation: the public-path qualification reached 13/13 with placement AND physical reclamation observed on a deterministic bracket -- live CUDA allocation fell by exactly the 1,576,960-byte host image while reserved allocation stayed flat, as permitted. That closes the agreed qualification **on this fixture**; it certifies no other model, concurrency pattern or failure mode, and the four historical section 9 repairs rest on their own evidence, not on this generation test. Decision: close mechanics; stop polishing the fixture. Two G0 rows were stale -- staffing and workflow family had already been decided and were still carried as blockers, which stalled preparation for nothing; both are now marked DECIDED, leaving the service objective/thresholds and the workload *instance* genuinely open. Section 7.2's request-granularity row now distinguishes the historical fixed-length mechanics configuration from an application policy that stops on EOS under an output cap, because prior throughput numbers came from the former and are not comparable to the latter. Efficiency: the decode-loop diagnostic is now preserved as `calibration/decode_loop_timing.py` with raw output, having previously been quoted from throwaway shell runs. It covers ONE decode loop and says nothing about registration, RPC, admission, KV movement, session switching, serialization or service throughput. Corrections to this author's own three successive readings of the per-token EOS sync: +2.1% (sequential, clock drift), then "no measurable difference" (noise floor ~50 ms buried a ~27 ms effect), and finally, interleaved with sd ~2 ms and disjoint ranges, **+26.6 ms at G=128 (+13.9 pooled sd)**. Only the last has a preserved harness. Affected claims: "no inefficiency" is withdrawn as unsupported scope; "now I know there isn't one" was wrong twice over. Next: one bounded application-feasibility packet, not a campaign.

**2026-09-06 — R3 evidence/authority reconciliation after the capacity pilot.** Observation: oversized public OPT execution and an independent oracle now exist; the ring-layout pilot measures 4.4–5.0% lower request latency and 5.9% fewer bytes at equal ring capacity. It also exposed a pass-boundary defect and a tied-weight correctness failure; both are repaired in the compared arms. FlexGen bring-up is not yet a matched repeated comparison. The document-analysis feasibility record now closes its instance and discloses a missing pending token; output sensitivity did not establish useful dependence on history. Decision: update architecture/evidence, preserve failed and historical captures, keep two/exact opt-in, reconcile staffing and source identity, and replace obsolete next-session directions with section 13.3. No new experiment, scope pivot or cleanup authorized. Affected claims: stronger bounded C1 and separate capacity evidence; C2/C3 still unestablished. Historical `NO_DEFENSIBLE_ASPLOS_CORE` is preserved, not treated as a current gate derived from the older plan's section numbering.

### Final research judgment

Djinn has enough real machinery to attempt a substantially stronger version of the original paper. It does not need another speculative runtime to begin. The strongest path is to make the useful framework boundary precise, demonstrate its complete lifecycle through the actual service, and show where that reusable boundary buys something a competent alternative does not provide as effectively.

The campaign succeeds only if that application and abstraction argument survives. Correct swapping, correct streaming, and honest measurement are necessary foundations; they are not, by themselves, the finished contribution.

R3 has reduced a real scientific validity gap: served execution and measured execution now coincide in the qualified oversized fixture. It has not yet established why a user should prefer this boundary to a competent alternative. Further engineering is submission work only when it discharges a named correctness, comparison or reuse obligation. Better latency alone must not become an indefinite substitute for C2/C3.

## 13. Execution packets and cold-start runbook

### 13.1 Packet rules and environment verification

An approved packet records owner, reviewer, source identity, dependencies, exact write scope, approved command class, budget, expected result and artifact destination. Stop on an out-of-scope dependency, unexplained corruption, changed baseline, missing oracle, port conflict, or incompatible dependency. Report the specific fact and options; do not silently install packages, choose another model, widen tolerances, disable admission, or run another application.

The absolute candidate interpreter is `/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python`. Do not rely on shell activation. Run commands from the primary repository. R2 used read-only source/status inspection and document checks; no dependency inventory, runtime tests or GPU commands were executed. The entries below are a future runbook, not authorization.

**Class R — inspection, no runtime imports or dependency changes:**

```bash
pwd
git status --short --untracked-files=normal
git rev-parse HEAD
git -C ../Djinn_v4_integrated_data_plane rev-parse HEAD
test -x /home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python
/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python --version
/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python -m pip list --format=json
```

Expected: repository/commit match approved identity; interpreter exists; versions are recorded, not upgraded. Missing dependencies block runtime qualification. Record exact environment values relevant to execution, without dumping secrets or the entire process environment.

**Class C — approved CPU/mocked tests only:**

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python -m pytest -p no:cacheprovider -q tests/test_gpu_reservation.py tests/test_gpu_serialization.py tests/test_asplos_m0_activation_hooks.py tests/test_asplos_m0_persistent_parking.py
```

These files are starting coverage, not proof of GPU lifetime or service correctness. S0 first inspects test configuration/fixtures for external effects and pins the collected node IDs. Preserve baseline failures, skips and warnings. Expected after a scoped fix: its new regression passes, and the section 8.7 per-file comparison shows no new failure in the selected files. Do not compare whole-suite failure counts (see section 8.7: the suite is order-dependent, so that number moves for reasons unrelated to the change). Do not run the full suite as a substitute for knowing which tests exercise the obligation.

**Class G — GPU authorization required, even for tests:** `tests/test_ws1h_ring_buffer_offset_reuse.py`, `tests/test_ws1e_weight_streamer_war.py`, the real-worker activation harness, model loading, sanitizer runs, and all performance captures. The two ring test files have CUDA requirements; skipping them under Class C is not qualification. After approval, a starting command is:

```bash
/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python -m pytest -p no:cacheprovider -q tests/test_ws1h_ring_buffer_offset_reuse.py tests/test_ws1e_weight_streamer_war.py
```

S0 records the exact approved device environment and resource envelope for Class G. Run only one GPU campaign at a time on this development machine unless the owner explicitly schedules co-tenancy. Do not kill another process to obtain a free GPU. Tests must demonstrate that the hazard was reached; a skip or a test that never streams is not a pass.

### S0 — Baseline, evidence index and configuration proposal (P0)

- **Owner:** engineering owner; scientific choices are escalated to the scientific reviewer. **Inputs:** current document, committed baseline, original reviews and relevant evidence.
- **Write scope after approval:** this document's G0/decision fields and a new subordinate evidence index; no runtime, existing harness, environment, artifact or Git-history edits.
- **Actions:** execute Class R; map active file ownership; inventory Class C collection; locate local model checkpoints and exact revisions; pin environment and candidate ports; fill section 8.6's evidence rows; identify which prior negatives bear on each comparison. Do not infer hashes or provenance from names.
- **Deliverable:** filled G0 proposal, evidence index, baseline test plan, exact packet scopes and fresh artifact root. Existing activation harness ports are 15990-15993; reserve/check them with the owner before use and fail on collision, not silently choose another worker.
- **Acceptance:** owner approves G0 or explicitly lists unresolved cells. Scientific blanks cannot be marked complete with "reasonable default." A baseline report is evidence of environment state, not proof of a clean suite.
- **Budget/stop:** one owner-led day to identify decisions; if baseline data is missing, name the missing fact and estimate only that recovery task.

### S1 — Endpoint contract and mechanism-to-claim map (P1)

- **Dependencies:** S0 and G0 approval. **Write scope:** subordinate contract/test specification and this plan's coverage map; no runtime changes yet.
- **Actions:** map section 3.8 rows to exact handler/store functions, existing wire error codes, and tests; classify each as implemented-and-tested, implemented-unqualified, missing or outside scope. Map C3 using section 1.5; inspect the actual allocation path for lazy restore and the actual acknowledgment boundary for release/close.
- **Thought experiment:** capture X, hold a read borrow, park X, attempt capacity admission for B, then release the borrow. Required: X's value stays stable, and B is not admitted against bytes still pinned. Repeat with partial host exhaustion and a failed restore. Write expected states and responses before coding tests.
- **Deliverable:** per-transition expected state/version, response, bytes held, and legal next action; list of required fixes with file ownership. Include session lease expiry assumptions during long idle periods.
- **Acceptance:** engineering owner ratifies all admitted transitions and refusal behavior. A function name, log or docstring is not coverage. If target semantics require a new RPC, captured-graph support, or cross-worker recovery, stop for scope review.

### S2 — Ring correctness packet (P1; original scope, progress below)

- **Dependencies:** S1 ring obligations. **Original write scope:** `tests/test_resubmission_ring_contract.py` (now exists) and, only for reproduced failures, `djinn/backend/runtime/{ring_buffer.py,weight_streamer.py,weight_hooks.py}`. Later bounded packets also changed the registry/server path under separate approval; that is not permission for further edits outside the next packet.
- **CPU cases:** streamed raw indices `[2, 5, 8]` with three slots must map by streamed ordinal to `[0, 1, 2]`; resident blocks must not consume streamed ordinals. Lookahead for 1/2/3 slots is 0/1/2 without an override. Negative, non-integer and above-cap overrides refuse; zero explicitly disables prefetch. For zero-slot registration, select and test clear refusal unless a separately verified no-stream path applies.
- **Ordering cases:** use small fake event/slot fixtures to assert copy-ready before use and last-use before overwrite; use a deliberately incorrect test double as a negative control. This tests the test's ability to reject bad ordering, not CUDA execution.
- **GPU cases, separately approved:** qualify the existing WAR/offset tests, repeated passes, tied weights, and cross-model A→B→A with independent native outputs. Record slots/blocks reached. A test that merely stays resident does not discharge a streaming obligation.
- **Acceptance:** exact mapping/configuration assertions pass; GPU evidence is separate from CPU evidence; independent output oracle and repeated-input checks pass; no new per-file regression under section 8.7, and the new file clears section 8.7's pollution check. Do not repair a test by loosening tolerance or removing an exercised configuration.
- **R3 progress:** mapping/lookahead/refusal coverage predates this revision; later registration tests and the layout record cover bounded small-slot, actual pass-boundary and tied mixed-residency cases. Do not list them as wholly unstarted. Review `tests/test_ring_layout_policy.py`, `tests/test_ring_actual_forward_boundary.py`, `tests/test_ring_tied_mixed_residency.py` and the section 6 record. Cross-model oversubscribed A→B→A, mixed dtype and sustained memory boundedness are not discharged by those results; only pursue them if the selected claim requires them.

### S3 — Explicit-state lifecycle packet (P1)

- **Dependencies:** S1 endpoint contract. **Write scope:** new `tests/test_resubmission_state_lifecycle.py`, approved extensions to `tests/test_asplos_m0_persistent_parking.py`; reproduced fixes only in `persistent_state_store.py`, `activation_hooks.py`, `agent_handler.py`, and the approved admission caller. Existing files retain their owning directories; S0 records exact paths.
- **CPU fixtures:** capture a known tensor/view, mutate the source, verify the saved snapshot is unchanged; hold a borrow through parking/release; inject a copy failure; set host capacity to fit only one of two states; inject device reservation refusal; attempt foreign-owner access. Do not use sleep timing as proof of device completion.
- **Assertions:** successful movement preserves value/version; failed placement preserves authoritative value and balanced reservations; partial outcomes name both objects; draining rejects new borrows; release waits for admitted uses; hooks are removed on every exit. Persistent placement stats alone do not prove HBM reclamation.
- **Lazy-restore test:** a parked activation needed by a patch must be accounted for before allocation, or execution must refuse without returning an unpatched success. If the existing forward workspace estimate cannot cover it, propose the minimal admission repair for owner approval; do not enlarge the reserve until a test happens to pass.
- **Acceptance:** all section 3.8 selected cases have executable expected outcomes; CPU and GPU completion obligations are separately labeled; remaining gaps block only the dependent packet, not an unrelated rewrite.

### S4 — Public A→B→A lifecycle (P2)

**R3 progress:** the KV episode has a completed bounded public mechanics capture (section 6); reuse it instead of writing another equivalent harness. The original proposed filename below is not the executed harness: actual work is under `OSDI_Evaluation/resubmission_document_analysis/public_path_qualification.py`. The non-KV episode and joint streaming/private-state composition are separate, unclosed obligations. Separate successes cannot be relabeled a joint S4 pass.

- **Dependencies:** G1, approved Class G, pinned checkpoints, ports, source and native oracle. **Write scope:** new `scripts/resubmission_lifecycle.py`, its small schema/reducer tests, and reviewed fixes within the S1 gap list. This is a proposed harness, not an existing runnable command.
- **Reuse:** use `scripts/asplos_m0_activation_patching.py` as the starting worker/client/oracle implementation. Preserve its historical scenario. It owns worker startup and a GPU-free client subprocess; do not instantiate a direct backend and label it public service. Its current reference uses different precision, so qualify a matched-precision oracle rather than inheriting its tolerance unchanged.
- **Resident episode:** CPU-only client A executes a fixed greedy KV visit; record real KV, outputs and identity. A sends IO_WAIT without predicted-resume hints. Wait for completed placement and actual reusable capacity evidence. B executes and completes. A sends COMPUTE and continues with its prior KV; compare to uninterrupted native continuation. Record all IDs and versions, not only hashes of the last token.
- **Non-KV episode:** A captures the existing clean activation, parks it, B runs, A restores and patches the corrupt input. Compare with a matched native capture/patch sequence; verify snapshot bytes and selective traffic. This is another forward, not suffix continuation. Identity-patch and cross-owner refusal are mandatory controls.
- **Streaming episode:** repeat the relevant lifecycle with the pinned small-ring fixture and prove hooks, streamed blocks and slot reuse were active. Start with two sessions sharing one checkpoint; test two-model switching separately before claiming it. Do not require a large model merely to demonstrate wire reachability.
- **Resource oracle:** correlate store states, retained borrows/events, allocator/VMU ownership and a successful admitted B operation within the same approved budget. Torch reserved bytes need not fall when storage becomes reusable; conversely a registry's resident counter falling does not establish reuse. Track complete host and device overlap peaks.
- **Acceptance:** correct A/B/A outputs, exact saved state preservation, no unsolicited state round trip, no hidden direct path/fallback, complete packet artifacts. Establish correctness with a short episode; do not call it sustainable capacity. S4 must publish its exact launch command and expected report fields before G2 promotion.

### S5 — Comparator bring-up and matched-work qualification (before P3 timing)

**R3 progress:** FlexGen 0.1.8 already executes OPT-30B. N-CAP below closes matching/repetition for that separate capacity question; do not reinstall or report bring-up as unstarted. The application incumbent remains unselected because there is no qualified primary performance instance. FlexGen is not a substitute for that application comparison.

- **Dependencies:** approved comparison choices; source inspection can precede G2. **Owner:** measurement engineer with scientific review, not a junior choosing the easiest opponent.
- **Write scope:** new baseline adapters/configuration and reducer tests; existing capacity harness edits only where the approved comparison uses them. No changes to an incumbent algorithm or memory policy solely to handicap it.
- **Arms:** resident shared-worker control isolates parking; actual incumbent establishes application value; equal-information specialist isolates abstraction cost. Native execution supplies the oracle. Where one implementation fills two roles, explain which settings differ. Same idle hints, precision, useful work and resource limits apply to a policy comparison.
- **Actions:** pin source/revision/build command; run an authorized smoke case; verify state preservation, output work, error behavior and metric origin. Match output materialization requirements. Incompatible unsupported operations require an explicit capability comparison, not marking the incumbent OOM or treating missing software as a performance win.
- **Thought experiment:** the specialist copies Djinn's policy/layout and matches capacity. The comparison must still expose the reusable infrastructure and its measured cost; if it exposes only API syntax, C3 remains unestablished. Review existing substitution negatives before proposing another adapter.
- **Acceptance:** each timed arm has a runnable command, independent oracle, complete resource accounting and matched-endpoint table. Source availability alone is not acceptance. Repair token denominators/endpoints before pilot timing if the affected harness participates; P4 extends coverage, it does not retroactively repair invalid pilot data.
- **Budget/stop:** approve a separate bring-up budget per selected incumbent (initial proposal: at most three experienced-engineer days). On incompatibility or overrun, report the named dependency; no substitution with isolated workers without scientific approval.

### S6 — Comparative pilot, reduction and decision (P3)

- **Dependencies:** G2, S5 acceptance, all section 7.2 fields approved, and separate timing authorization. **Write scope:** new load driver, manifest/event schema and pure reducer tests; no performance-path optimization during the capture campaign.
- **Actions:** implement section 8.5; validate reducer on tiny hand-computed fixtures including early EOS, dropped request, timeout, corrupted output, a missing repetition and two differently timed bandwidth windows. Fixtures must reject invalid aggregation rather than silently discard bad data.
- **Capture:** selected primary cell plus short-idle and low-private-state controls. The primary workload is not chosen after the controls run. Run the approved order and duration; preserve every attempt. Any runtime change creates a new capture/source identity and the necessary correctness rerun.
- **Deliverable:** C1/C2/C3 result matrix, paired run metrics/uncertainty, materiality comparison, cost of reuse, failure envelope, and independent reduction review. Report exact unsupported cases and raw artifact backup verification.
- **Acceptance:** scientific reviewer chooses proceed, narrow, inconclusive-with-bounded-replication, or stop against the predeclared gate. Junior implementers report facts; they do not issue a new project-wide verdict from one diagnostic.

### 13.2 Completion report template for every packet

```text
Packet / owner / reviewer / approved revision:
Baseline commit and permitted patch; fresh status checked:
Authorization class and commands actually executed:
Files changed (or read-only); overlap with other owners:
Obligation -> test node / artifact -> observed outcome:
Independent oracle and negative control:
Pass / fail / skip / incomplete counts; all exceptions:
Source, configuration, model, harness and reducer identities:
Artifact manifest and verified backup location:
Remaining dependency and whether inside approved scope:
Requested gate decision (reviewer decides; no inferred approval):
```

### 13.3 Proposed next-work queue at R3 — retained history

This queue supersedes the original next-session checklist, not frozen packet evidence. **These are proposed bounded scopes, not new implementation/GPU authorization.** Use the current interpreter, per-file regression discipline, artifact custody and exclusive-device checks already specified. The agent may resolve ordinary engineering details within an approved scope; scientific acceptance, workload selection, resource expansion and a changed oracle stay with the owner/reviewer.

| Item | Paper question and concrete output | Dependency / stop condition |
|---|---|---|
| **N-SCOPE — first research review** | Does C2 have an independently justified application instance after the local-document candidate closed? Owner supplies or approves the actual user operation, why history/state is needed, resource pressure and representative idle/return behavior. Record either a bounded qualification target or no selected instance | One review session before another application campaign. No manufactured waits/state, automatic new-family search or SLO chosen to fit Djinn. If no instance exists, pause C2-dependent implementation; a changed paper route requires an explicit decision |
| **N-REUSE — C3 preparation** | Trace the existing KV and activation paths using section 1.5: shared functions actually called, specialized stores, ownership/admission/release gaps, and integration/maintenance delta versus an equally capable shared worker. Identify one meaningful capture→idle→B→restore→patch operation and what retained state enables | Source-level preparation need not await an application SLO. Proposed budget: one engineering/review day. No new generic state manager. Only if the map supports a plausible reuse claim, scope the missing S3/S4 tests; no GPU work follows automatically |
| **N-CAP — close the existing capacity question** | Same OPT checkpoint/converted weights, supplied token IDs, precision, generation/cache/mask rules and output checks across Djinn and FlexGen. Report client request, worker request, prefill and decode separately; registration outside warm timing. Pin common GPU/host limits, actual weight/staging/KV/workspace bytes and allocator peaks. Repeat both arms in fresh processes with reversed order and retain every attempt | Does not need the document-analysis SLO. Before timing, freeze exact configurations, run count/order, oracle and matched-resource table. Qualify baseline placement under that common budget; no unlimited policy search. A latency estimate may be reported without an acceptability threshold, but not called "competitive" or a C2 pass |
| **N-MEM — bounded-service validity** | Explain the observed per-call peak growth: instrument before request, after response and after acknowledged close; distinguish current live bytes from peaks/reservations, retained outputs/KV, intentional caches and VMU ownership. Repeat a fixed declared sequence in a fresh worker and identify owners of any residual bytes | Share source/accounting with N-CAP where practical. Before a sustained-service claim, explain/bound growth or preserve it as a blocking failure. Do not clear caches per call merely to hide it. Diagnosis first; any fix must be scoped, regression-tested and produce a new capture identity |

**Combined engineering cap:** propose at most two engineering days for N-CAP/N-MEM after prerequisites and GPU availability, followed by a review whether complete or not. This is a planning estimate for owner approval, not a promise or an automatically renewed budget. Record the actual stop date when authorizing; a missing dependency is a specific report, not permission for another optimization branch. N-SCOPE/N-REUSE should not wait for the capacity number to become favorable.

**Thought experiments for the review:**

1. A specialist adopts identical residency/layout and matches Djinn's bytes/latency. Then offload policy alone is not the differentiator; C3 must show useful supported operations and materially reusable implementation at an acceptable cost. Syntax changes alone do not suffice.
2. A session has long tool waits but no pressure or queued useful work. Parking may preserve semantics yet buy nothing. Conversely, shorter waits do not alone refute capacity value if released memory avoids more expensive queueing/recomputation. Demand and the competent policy decide C2, not the idle/copy ratio in isolation.
3. KV and activation examples both work but each rebuilds custody, placement and failure handling. That is coverage, not a demonstrated common state manager. Narrow C3 to actual shared infrastructure and compare its value, or leave C3 unestablished; do not fund a unification rewrite merely to make the diagram true.

**Required next research deliverable:** one C1/C2/C3 evidence matrix plus a short paper argument (problem, implemented distinction, closest competent alternative, result or missing experiment). If N-CAP reaches parity but no meaningful application benefit or reuse argument survives, report a successful engineering/capacity reproduction, not a ready submission. If capacity reveals a material distinct advantage worth making central, propose that scope change explicitly; historical "secondary mechanism" wording neither forbids it nor approves it. No further ring tuning, new scheduler, V4 integration or hardware campaign follows from a green microbenchmark alone.

**R3 stopping point:** verify references, arithmetic, preserved evidence and internal consistency of this document update; make no runtime changes or new experiments. The next project decision is the scoped research review and approval of the relevant closure packets, not restarting S0 or silently declaring G0 complete.

### 13.4 Authorized closure packet and current state — R4

The owner's subsequent instruction, "go ahead take a stab yourself. work on
them all one by one," authorized the preceding safety, N-MEM, N-CAP and
C3/application-value packet. Its execution record is
`OSDI_Evaluation/capacity_rebase/RESUBMISSION_CLOSURE_WORKLOG_20260906.md`.
This supersedes R3's document-only stopping point for that packet, not the
scientific acceptance rules. No commits, external messages, new application
family, generic state-manager rewrite, or venue decision are inferred.

| Item | Actual R4 state | What remains / what must not be inferred |
|---|---|---|
| Unsafe fractional multi-model registration | Guard rejects a different checkpoint before ring writes when either registration is fractional; tested in both orders and across lifecycle flags. Same-checkpoint reuse and disjoint fully resident placement remain | Containment, not a multi-model allocator. Swapped flags alone do not retire outstanding views. Do not claim two oversized models share this ring safely |
| Unsupported generation inputs | Non-None masks, explicit positions/cache positions and invalid single-sequence shapes fail before the decode forward. The real wire check refused four mask/position inputs and passed the two bracketing unpadded requests | This is explicit refusal, not batching or padding support. The wire check and CPU/GPU function tests qualify different boundaries |
| N-MEM | Production stream reuse has a stable observed tail in 64 warm OPT-125m calls and eight warm OPT-30B calls; independent output oracle passes. The fresh-stream control cycles through 32 native streams and plateaus | Bounded fixtures, not a universal leak-free service. Do not extrapolate the initial reserved-memory slope into a 200-request OOM. See the accounting distinctions below |
| N-CAP | Completed: qualified 50/60/66 screen followed by three fresh-process pairs, with preflight/observer interruptions preserved. Djinn/FlexGen ratios 1.130047 / 1.139149 / 1.132656; geometric mean 1.133944, under the declared common resource ceilings | A measured 13.0–13.9% warm-request cost in this batch-one configuration, not a performance win, acceptable-tax verdict, C2 pass or historical A100 comparison. No further ring tuning follows automatically |
| N-REUSE / C3 | Shared infrastructure mapped; a real ring/activation/store CPU composition test passes, including foreign-owner refusal, park/borrow/patch and cleanup | Not a public GPU activation lifecycle or application result. KV and activation placement still have specialized managers. Useful differentiation against a competent actor remains unestablished |
| N-SCOPE / C2 | The local-document candidate remains closed; no independently justified replacement instance is selected | Do not manufacture delays, private state, task success or a customer SLO. No new application campaign follows from N-CAP or the composition test |
| Venue eligibility | Human-author facts/questions prepared in `OSDI_Evaluation/capacity_rebase/VENUE_ELIGIBILITY_OWNER_PACKET_20260906.md`; nothing sent | Exact archival/withdrawal/retraction history and policy applicability require human facts and venue guidance. This gates venue commitment, not safe software repairs |

**N-MEM interpretation.** The other coding session's stream-reuse change was
already present; this packet independently qualified it and corrected the
unbounded-growth explanation. The counterfactual uses 32 distinct native pool
streams, with a final extra live allocation of exactly
`31 * 8,519,680 = 264,110,080` bytes versus reuse. Both its allocated and
reserved tails plateau in the tested sequence. Production reuse uses one
native compute stream, shows no observed allocator retries/OOMs, and clears
the tested session KV entries. Compare identical before-execute phases:
idempotent close observations can occur at different retained-result lifetimes.
The large fixed VMU arena is not a per-request leak. These synchronized probes
are not latency results. Full evidence and preserved failed attempts are in
`OSDI_Evaluation/capacity_rebase/NMEM_RESULTS_20260906.md` and
`artifacts/resubmission/20260906_closure/`.

**Baseline placement correction.** Do not model FlexGen's percentage as an
arbitrary byte-level split. Its installed layer initializers place complete
tensors using cumulative midpoint rules. At policy 66/34, observed OPT-30B
weight homes are CPU `24,663,224,320 B` and CUDA `36,006,555,648 B`; the old
estimate of approximately 19.2 GiB streamed is not measured evidence. Converted
weights are checked against eight complete pinned source tensors, not the
entire checkpoint. Exact supplied-ID and first-logit agreement qualify the
tested computation; neither proves a new offloading mechanism or universal
correctness. The completed matched/repeated result is recorded in
`OSDI_Evaluation/capacity_rebase/NCAP_RESULTS_20260906.md` and
`artifacts/resubmission/20260906_closure/capacity_campaign_reduction.json`.
The final assembled capture preserves seven validated prefix captures and the
last pair's fresh executions in `capacity_campaign_final_r2/`; stopped attempts
remain alongside it. Do not present the campaign as uninterrupted.

**Capacity-cost interpretation.** Actual named-weight residency is 54.09% for
Djinn and 59.35% for FlexGen's nominal 66% policy. Djinn moves 1.129356x the
weight bytes per pass; both arms have similar derived weight-volume/request-time
rates. This is consistent with placement explaining most of the latency gap,
not proof of a faster DMA engine or a universal fixed compute floor. Sampled
whole-GPU peaks are close (34.527 versus 34.469 GiB), but setup-inclusive host
RSS peaks differ materially (Djinn 73.80–87.84 GiB versus FlexGen 37.80–39.10
GiB across pairs). Retain complete host accounting. The first-forward spans,
seven decode steps, worker generation and client/native request intervals are
separately reported; request time divided by eight is not steady-state decode.

**C3 decision.** Read
`OSDI_Evaluation/capacity_rebase/C3_APPLICATION_VALUE_ASSESSMENT_20260906.md`.
NNsight already supports server-side state across multiple traces in a remote
session; a retained-model actor can also store CPU activations. The remaining
candidate concerns reclaimable state across completed, separately admitted
requests, not merely hooks, no egress, or many clients sharing weights. There
is no supplied practitioner operation/trace showing that this distinction
improves useful completed work under pressure. Do not fund a new activation
capacity campaign or a storage unification rewrite merely to make C3 true.

**Research status:** C1 has bounded public-path/oversized mechanism evidence;
C2 remains unselected; C3 has source-level reuse and a CPU composition check,
not established useful differentiation. The present work improves validity and
narrows the unanswered questions. It is not yet a defensible ASPLOS/OSDI/NSDI
core, and that is not a proof that no future valuable Djinn workload exists.
The authorized safety/N-MEM/N-CAP/C3-assessment packet is now closed at its
stated scope. Require an explicit scientific scope decision before another
optimization, scheduler or hardware campaign. In particular, a real operation
needing retained state across completed jobs and useful competing demand must
precede an application comparison; absent that input, keep C2-dependent work
paused. Do not restart S0 or rerun the capacity screen to postpone this decision.

**Custody and handoff.** Final targeted tests, source and all accepted/failed
captures are under `artifacts/resubmission/20260906_closure/`. The copy-only
backup receipt there (`backup_receipt.json`) points to the authoritative
manifest under the owner's existing outside-worktree backup root. Inspect its
status and hashes; this does not supply independent-storage replication. No
commits or external correspondence were made. Focused tests and independent
oracles do not establish a full-repository no-regression result.

### 13.5 Authorized red-team follow-up — R5

The owner's request to work thoroughly on the read-only assessment authorizes
this bounded repair/verification packet. Its source-linked record and test
limitations are in
`OSDI_Evaluation/capacity_rebase/REDTEAM_REPAIR_RECORD_20260906.md`.
R4 captures are preserved for their original build; R5 does not retroactively
upgrade their coverage or rerun their comparative timing campaign.

**Changed implementation boundaries:** missing streamed backing or failed
fallback refuses instead of running stale weights; streamed `state_dict()`
exports refuse rather than returning staging contents; non-default nucleus/beam
options refuse before generation; ring-backed unregister/clear refuses before
discarding metadata. Text free-space and aggregate usage now reflect actual
slab ownership, including the ring tail and unretired regions. No liveness-safe
model reclaimer or multi-model scheduler was implemented.

Parking refuses active borrows and drains completed borrowers' CUDA events
before moving their state. The allocation preflight releases unused allocator
cache **only under pressure**, then checks actual driver-free memory again.
It never treats reserved-minus-live bytes as guaranteed capacity. Explicit-state
copies and activation capture/patch temporaries now reach known-size allocation
checks, including implicit restore. These are not a total model-workspace bound,
an actual preallocated reservation, or one enforced joint host-memory quota.

**Research interpretation:** focused GPU activation composition supplements R4's
CPU evidence but does not establish C2, affordable C3 reuse, or general service
efficiency. Current LMCache hidden-state storage and KV editing constrain a
non-KV/editable-state novelty claim; see the updated C3 assessment and primary
links there. Separate optimized stores are acceptable; actual shared obligations
and equivalent integration costs, not the number of stores, decide C3.

**Next acceptance decision:** retain the existing performance-route choice and
require an actual practitioner operation or trace, needed state, competing
demand, and declared service requirements before an application comparison.
Do not fabricate delays or retain unnecessarily large state to obtain a win.
Safe model retirement requires its own view/lease/event design if that operation
needs model turnover. Do not replace the missing C2 decision with another ring
optimization, a uniform-state rewrite, or an H100 measurement campaign.

**R5 closure evidence:** 196 focused CPU passes / 26 skips; 71 GPU-visible
focused passes (including CPU controls); related per-file CPU checks recorded
404 passes plus seven historical frozen-hash refusals, whose rejected paths
match the preserved starting bytes. These overlapping counts are not a unique
suite total or full-repository no-regression certification. Public generation
refused eight unsupported inputs/options between two successful greedy calls.
Public DistilGPT-2 activation patching passed the existing independent reference
check. A separate final oversized OPT-30B public run matched full last-position
logits and two eight-token sequences exactly, with measured streaming, completed
session closes, no source drift and no contamination flag. The GPU was left
idle. No comparative performance result or C2/C3 acceptance follows. Raw evidence,
source copies, limits and reproduction commands are in the R5 repair record.

### 13.6 R6 — reconcile original OSDI and UT experiments before selective replay

**Why this step exists.** The original paper and the later UT machine campaign
contain switching, oversized execution, white-box resume, framework overhead,
real-KV fleet and client-footprint experiments. They are not all represented by
the September capacity and mechanics packets. Conversely, August A40 successors
already repaired or defeated several of them. "Only find a new application" and
"replay everything" both miss this lineage. UT here names the historical machine
campaign, not unit tests.

**Execution owner:** coding agent. **Scientific acceptance:** project owner and
independent review, as already decided in section 7.2. R6 is a bounded evidence
reconciliation, not a replacement research charter. The packet lives in
`OSDI_Evaluation/resubmission_replay/`; its record is subordinate to this plan.

For each experiment, record original claim/source/configuration, available raw
evidence, later successor, current-path coverage, comparator/oracle validity,
disposition, and the specific decision a new run could change. Follow source
and raw artifacts, including adverse attempts, rather than taking a result memo
or an old PASS at face value. Check later A40 Job 2/Job 5/state-evidence repairs
before deciding that a UT result is unexplored.

Three different activities must retain different labels:

1. **Historical reproduction:** original source and environment, with original
   limitations. A run on different hardware/source is not this.
2. **Current served-path revalidation:** existing public implementation and an
   independent oracle. A component probe is explicitly narrower.
3. **Comparative evaluation:** equal semantics/resources, declared endpoint,
   repeated measurement and appropriate alternatives. Neither (1) nor (2)
   automatically establishes this.

Every row ends in one disposition: **covered within stated bounds**, **targeted
replay**, **harness/comparator repair first**, **unsupported current path**, or
**withdrawn/no longer informative**. A row may retain a valid mechanism result
while withdrawing its comparative interpretation. No September repair validates
a December or August artifact retroactively.

**Order and bounded stopping rules:**

1. Reconcile the original paper, UT records, August successors and R4/R5. Start
   with real-KV fleet and white-box resume; capacity is already bounded by N-CAP.
2. Re-reduce available records on CPU where that can settle a claimed result.
   Distinguish execution completions, deadline-qualified completions, correct
   useful completions and rates. Missing task/output evidence stays unevaluated.
   Test reducers with deliberate bad inputs; never overwrite source artifacts.
3. For an unanswered surviving mechanism, first run a small independent output
   diagnostic through its actual implementation. No throughput sweep before it
   passes. Prefix recomputation, H2D-only copy, and restore-plus-suffix-to-result
   are different endpoints and cannot share a speedup denominator.
4. Run a targeted current-path GPU pilot only when it changes a named open
   decision and its path/oracle/resources are ready. Use a fresh source snapshot,
   exclusive GPU access, bounded cleanup and the existing environment. Do not
   create another model family, scheduler, runtime or baseline just to keep a
   historical row alive. A failed semantic diagnostic stops that row's timing;
   report the precise prerequisite and whether fixing it matters to this paper.
5. Update this section with actual dispositions and the next dependency, not
   another unexecuted proposal. N-SCOPE can proceed in parallel with this review;
   full historical replay is not a prerequisite for selecting a justified
   application. No automatic promotion of synthetic idle or copied state into C2.

**Publication boundary:** C1 may gain current correctness/coverage evidence;
N-CAP remains a separate capacity result. C2 still needs a justified application
and a competent comparison. C3 needs useful non-KV reuse at an acceptable cost,
not a mandatory second independent memory-density win. Source reuse and a
successful toy composition alone do not establish affordable application reuse.
Venue eligibility remains an owner action; this packet does not contact chairs
or resolve publication status by inference.

**Execution status — completed within R6 scope (2026-09-06):** source lineage,
historical re-reduction and CPU replay-readiness diagnostics executed. Detailed
sources, commands, adverse outcomes and the original-to-current matrix are in
`OSDI_Evaluation/resubmission_replay/RECONCILIATION_20260906.md`. Artifacts:
`artifacts/resubmission/20260906_r6_reconciliation.6UKsfn/`. No runtime repair,
GPU campaign, dependency installation, commit or external communication occurred.

| Original evaluation family | Executed reconciliation / current disposition | What happens next |
|---|---|---|
| Multi-model switching / semantic versus LRU | Original cache-asymmetric speedup is not a semantic advantage; current shared fractional-ring turnover remains unsupported | No replay for its own sake; a required turnover application and equal-cache comparator must justify reopening |
| Oversized capacity / UT OPT matrix | R4 N-CAP covers one current served-path matched cost point, not every prompt-512/HF/capped/66B historical cell | Retain bounded result; additional scaling cells only for a named paper claim or application decision |
| UT real-KV fleet → August A40 Job 2 | Re-reduced 37 historical source cohorts. UT Djinn N=64–128 cohorts do not meet their 30-second p95 SLO. Separately, August's 20 N=34 cohorts retain 680 clients / 7,480 saved native-matching output signatures under their own synthetic workload and 120-second objective | Retain historical bounded correctness, not useful goodput or today's fleet certification. No wholesale old sweep; select a justified current workload and comparator first |
| White-box breakpoint suffix resume | CPU diagnostic: GPT-2 4/4 exact; Llama 0/4 within fixed tolerance. Diagnostic controls isolate missing final norm and keyword mask for the tested eager-attention case. Original three baselines also stop at unequal endpoints | Timing stopped at correctness gate. Repair/refuse the affected path before use; fund a public suffix qualification only if this distinct operation remains required. Modern activation patching is not this path |
| Framework overhead / client installation-startup | Existing correctness and interval accounting do not constitute a fresh universal overhead or deployment-value curve | Targeted measurement only for a selected claim's endpoint; retain CPU-wheel and setup/steady-state distinctions |
| Synthetic image density / static explicit state / activation intervention | Image counts are not sustained useful density. August v3's 20 saved state trials re-reduce correctly; server-local actor median complete resume 366.327 ms versus Djinn 411.134 ms, descriptively. Job 5/R5 intervention evidence remains narrower than C3 acceptance | No repeated static-state value search. Compare an actually needed non-KV operation and its reusable implementation against the matched actor/intervention alternative |

Validation: 41/41 selected original manifests verify full file sets and hashes
(Job 2 reference + 20 fleet trials + 20 static-state trials). This is not an audit
of every artifact named in the historical matrix. Thirteen reducer tests pass;
five mutations of a saved real cohort are detected. Related fleet tests pass
3/3 alone and the combined new-plus-related run passes 16/16, with no pollution
observed in that selected comparison. Historical plotting labels were corrected
from "goodput" to reported completion counts; rendering remains unverified
because the pinned environment lacks matplotlib. Old figures remain historical.

**Next executable dependency:** N-SCOPE/application-value selection, informed by
this reconciliation, not another unrestricted application-family search. Within
the owner-selected document-analysis family, inspect an actual practitioner
operation/trace for joint needed-state bytes, idle/queued lifetime and competing
memory/compute demand. Record the declared response objective and the strongest
feasible baseline before a performance pilot. Missing trace/SLO facts remain
owner/practitioner inputs, not defaults. C3 evaluation may proceed when a useful
capture/park/restore/patch operation is independently justified; it need not
show a separate density win. The old suffix-resume repair is conditional, not
an automatic replacement for C2. Venue eligibility remains an owner action.

R6 closes an evidence-reconciliation packet, **not the resubmission plan**. C1
has stronger bounded evidence and a newly explicit legacy exclusion. C2 and
affordable C3 remain unestablished; no new claim of submission readiness follows.

**R6 N-SCOPE follow-up after the owner's instruction to proceed (2026-09-06).**
Executed one source-only document-analysis candidate check and incumbent-path
inspection; see `OSDI_Evaluation/resubmission_replay/APPLICATION_SCOPE_20260906.md`
and `artifacts/resubmission/20260906_application_source_probe/`. ConvFinQA's
development split has 421 conversations / 1,490 turns with aligned program/answer
annotations, but no runtime arrivals, idle observations, KV residency, competing
demand or SLO. It is a task-content candidate, **not a selected C2 instance** or
a measured practitioner workflow. No model quality claim or GPU run follows.

The inspected vLLM token-ID completion protocol and LMCache connector support a
plausible fair baseline path. Both are absent from the pinned Djinn environment;
the inspected LMCache build targets a different torch version, so deployment
qualification must use an isolated, justified version pair. No install was made.
Seven CPU tests passed, including two controlled executions of pinned LMCache
scheduler methods: its request gap is launch-relative, not a post-completion
idle interval. Do not import that generator's configured gap as an observed
parking opportunity or copy its timing policy into the first application pilot.

The next decision remains with the scientific owner: provide/identify an actual
workflow and response requirement, **or explicitly approve a controlled benchmark
with declared engineering load/response targets** as allowed by section 7.2.
A proprietary production trace is not mandatory for all systems research;
invented timing and post-hoc targets are still forbidden. The follow-up does not
choose those targets, reopen the closed local-document instance, change the C2
route, or promote a static/constructed benchmark into deployment evidence.

### 13.7 R7/R8 — executed pilots and comparison screen; decide the remaining bet

**Historical queue, superseded for planning by R9 section 14.** The observations and stopping decision below remain valid for the inspected instances. R9 is a newly specified bounded continuation/composition question, not a reclassification of these results as successes. No R9 experiment has been executed by authoring this document.

**Completed packet, not completed resubmission.** The owner's next-work
instruction led to the bounded protocol and actual attempts in
OSDI_Evaluation/resubmission_pilot/PROTOCOL.md. Detailed results, call-site reuse
map, adverse attempts and reproduction boundaries are in
OSDI_Evaluation/resubmission_pilot/RESULTS_20260906.md. Raw executing sources,
outputs, environments and independent reduction:
artifacts/resubmission/20260906_r7/. No runtime edit or commit in this packet.

| Dependency from R6 | Actual R7 disposition | Consequence |
|---|---|---|
| C2 task-content qualification | First 12 ConvFinQA dev conversations, all 42 turns, fixed source order. Native bf16/raw-greedy: 17 correct turns, 2 wholly correct conversations, 41 valid expressions. Native fp16 controls are materially worse; numerical cause not isolated | Not a selected C2 instance. Do not select only successful conversations, call full-transcript recomputation a residency measurement, or quietly substitute bf16 for the fp16 public worker |
| Competent incumbent deployment | Separate CPython/torch/vLLM/LMCache environment. Legacy connector restored incorrect output and is disqualified. Recommended external MP connector passes cold/GPU-hit/external-restore/fresh-engine-restore on one pinned prompt, with actual external-hit counters and native-equal token IDs | Baseline mechanics is no longer wholly absent. This is not HTTP, multi-turn quality, normal optimized service or a load comparison; do not use the failed configuration as a weak comparator |
| Useful non-KV C3 operation | Sixteen declared causal-patching cases, three selected layer states; independent SDPA oracle and real GPU-free clients. All 96 final executions across three arms/two runs qualify; actual device/host state and close are observed | C1 coverage and concrete reuse advance. Only 4.5 KiB is retained per analysis; no density headline or new ML method follows |
| Reuse cost and integration | Existing Djinn APIs compose without new runtime code. Isolated per-run median request-interval sums: Djinn 85.094/82.231 ms; actor 31.594/36.481 ms; bundled actor 29.225/40.100 ms | Not a near-specialist result. Do not substitute the cheaper component-only numbers, infer affordable C3 without a requirement, or equate zero runtime additions with lower total integration/maintenance cost |

Correctness uses saved complete output vectors, not producer PASS flags.
The reducer validates actual tensor files, physical placement, typed-state
refusal evidence, cleanup and measured intervals. Nineteen new tests and 58
related activation-preflight/claim-ledger tests pass together (77 total); the
58 related tests also pass without the new files. Mutation
coverage is bounded, not a completeness claim or a whole-suite regression
clearance. One exploratory timing sequence overlapped a host CLI import;
its correctness remains, but the table above uses a new exclusive-host/GPU
sequence with no parallel imports/tests/builds. Variation remains in the
isolated runs, so no precise universal overhead ratio is asserted.

**Next work, in dependency order (R8 clarification):**

1. Review C2/C3 acceptance against these actual outcomes. The current evidence
   does not close either claim; venue eligibility is still a separate owner
   action. Before further task tuning, produce a comparison-plausibility
   screen: name the useful operation, strongest feasible alternative, actual
   implementation difference, a plausible resource/capability consequence,
   and the observation that would defeat it. Give the alternative the same
   history, shared model, supported offload/caching, and normal batching.
   For C3, allow selected-state storage and bundling unless the real operation
   requires a later external decision. Quantify existing task/state geometry
   where possible; do not mistake constructed sensitivity for observed demand.
   This requires a plausible remaining difference, not advance proof of a win.
   Resolve a decision-changing unknown with a bounded diagnostic rather than
   another application catalogue. Do not repeat S0, historical UT sweeps, the
   16-case mechanics test or the one-prompt cache smoke merely to add passes.
2. If document analysis remains the owner's bet AND that screen identifies a
   plausible remaining difference worth testing, execute an authorized bounded
   task-quality packet: preserve the entire calibration set, predeclare any
   prompt/model change and a separate validation set, and specify what counts
   as useful completed work. Do not optimize a performance benchmark around
   the two successful conversations. A proprietary production trace is not
   mandatory, but constructed load/idle assumptions must be explicit.
3. Once that task is qualified, verify the selected precision/decoding contract
   through Djinn and the real incumbent client path. The prepared isolated MP
   environment is reusable; its one-prompt qualification is not the full
   application baseline. Enable/qualify normal incumbent optimizations before
   timing; do not disable batching/graphs to match Djinn's limitations.
4. Only then declare the joint private-state/idle-or-queue/competing-demand
   workload and service objective, delta_min and tau_max, and run the small
   equal-resource useful-outcome comparison. No pressure sweep was run in R7.
5. Reopen C3 optimization only if a named application requirement makes its
   measured service cost worth reducing. The current actor can perform the
   task, including bundling; no stronger-capability claim follows. Keep the
   shared model/phase/close layer distinct from specialized KV and tensor
   placement implementations.

**R8 bounded stopping rule:** this screen closes with an evidence table and
one of: (a) a named plausible difference and a fixed qualification/comparison
packet, (b) a specific unresolved premise and its smallest diagnostic, or
(c) no selected difference for the inspected instances. It is not an
automatically renewed research phase. Case (c) pauses dependent quality/load
work and requests a scientific scope decision; it does not prove that every
application or the whole Djinn direction is impossible. Do not turn an absent
operator trace into an absolute prohibition on declared constructed workloads.
Safety remains independent: incorrect advertised behavior must be repaired
within an approved scope or explicitly refused, even if it earns no paper
credit. Final workload and acceptance criteria are frozen before comparative
timing; they must not be fitted to a favorable Djinn result.

**R8 executed disposition (2026-09-06–07 UTC):** the owner-approved screen
was executed, not just added to the plan. Full source/control details are in
OSDI_Evaluation/resubmission_pilot/RESULTS_R8.md; raw sources and results are
in artifacts/resubmission/20260906_r8_opportunity/. No runtime edits, package
changes or commits. 87 selected tests pass; failed native-output gates remain
failed and preserved. This is not a whole-suite regression certificate.

| Premise | Executed finding | Scientific disposition |
|---|---|---|
| Current QA content creates useful private-state pressure | All 42 saved turns give potential KV sizes of 33.3–120.3 MiB; the 12 last-visit images sum to 0.840660 GiB if retained together. No actual joint demand/idle/SLO was measured | Geometry only; increasing population would be a declared controlled experiment, not observed operator need or a unique offload advantage |
| Calibration history can be appended directly to Djinn KV | 28/30 inter-turn prefixes are compatible; two text-reformatted continuations rewrite 4 and 2 already-cached tokens | Any future adapter must preserve token IDs or explicitly recompute changed history. This is not a defect in the already qualified suffix API |
| Cached incumbent state necessarily pins admission capacity | Installed metadata/block-pool CPU controls show cached blocks reusable after reference release; source follows asynchronous transfer completion into freeing | Do not compare Djinn's reclaimed allocations against vLLM's reserved arena as if all arena blocks remained pinned |
| Exact KV avoids a large inherent incumbent tail | On four continuations, external chunk 256 leaves 179/226/29/89 old-prefix tokens; chunk 16 leaves 3/2/13/9. Actual external counters and server retrieval logs agree | Smaller chunks execute; no comparative timing was run, and chunk overhead remains. No material exact-KV application advantage selected |
| Multi-turn incumbent output equivalence is already qualified | Both chunk variants match saved native HF on 4/5 turns, FAIL. Both match a separate no-connector cold vLLM control on 5/5; the fifth discrepancy also exists without restoration | Keep the two oracle questions separate. Do not promote a one-prompt smoke to full application/numerical equivalence or treat the mismatch as a Djinn win |
| Human idle retention follows from short mechanics runs | Actual KV cleanup bodies with a virtual CPU clock retain ages 59/60, close the parked session and host image at 61, and retain after explicit access refresh. Default threshold is 60 seconds | New explicit support limit; not a real long-idle wire test. A selected human-idle workload needs a retention/access contract, not an unannounced timeout increase |
| Existing C3 task needs a stronger runtime to obtain value | R7's selected-state actor already performs it; its unfavorable service-cost evidence is unchanged | No repeated C3 mechanics or automatic optimization; a real integration/capability benefit is still needed |

**Decision: NO_SELECTED_DIFFERENCE_FOR_CURRENT_INSTANCES.** This is the
research assessment, not a machine-computed theorem. The R8 packet is closed;
do not execute steps 2–4 merely because the preparation is available. The
immediate next step is a scientific scope decision: supply a named useful
operation and plausible remaining difference against the competent alternative,
or explicitly approve a specific unresolved tradeoff as controlled sensitivity
with a bounded endpoint. Changing the central contribution or application is
not a trivial implementation default. No broad application search or original
feature-restoration campaign is implied. Existing C1/N-CAP evidence survives;
this outcome does not establish impossibility for all document analysis or
for Djinn, and it does not make a proprietary trace universally mandatory.

This is progress toward an evidence-backed resubmission decision, not evidence
of a strong submission yet. C1 and comparator readiness improved; C2 value and
affordable C3 remain the research bottlenecks. Capacity/UT results keep their
previous limits and are not promoted to fill those gaps.

## 14. R9 — current authoritative bounded-PoC resubmission plan

### 14.1 Purpose, authority, and the research bar

**Current goal (§14.41):** faithfully realize and re-evaluate the retained
OSDI'26 Tensor Process contribution, selectively restoring missing mechanisms,
correcting comparisons and strengthening the evidence. The reusable parked
continuation below was the earlier selected extension and remains a qualified,
bounded implementation, not a mandatory replacement thesis. This is selective
reconstruction, not reproduction of every old feature, a promise of favorable
ratios, or productionization.

**State at initial authoring (historical):** document only; all `R9-*` packets
were **NOT STARTED**. Execution history is in sections 14.17–14.40;
§14.41 governs current selection and handoff. The transparency scope decision
in §1.6 remains binding.
Sections 14.10–14.16 retain the earlier stage-specific records.
The preceding inspection/CPU probes are inputs to planning, not
completed packet gates. Runtime HEAD was `3d4e6b7` plus existing tracked and
untracked changes. This plan's pre-R9 SHA-256 was
`438096fec9c5c58a430aaca50f7e0cf37a478079f6bdc57a1389d85462acc3c3`;
that identifies prior document bytes, not a runnable source snapshot or backup.

**R9 refinement (2026-09-07, document only):** the implementation handoff now
specifies intervention semantics, checkpoint publication/failure cleanup,
independent execution-region observations, and reuse of existing continuation
representation code where appropriate. No packet has been executed by this
refinement; it does not promote an older probe into R9 evidence.

The owner requested a research PoC. The relevant standard is faithful execution
of the claimed mechanism and a valid experiment, not full implementation of
the envisioned service. The coding agent owns routine implementation and
measurement within approved packets; scientific scope and acceptance belong
to the project owner, including the later delegation recorded in §14.22.
A junior developer must surface an ambiguous semantic choice to the responsible
research role rather than inventing a successful-looking behavior. Delegation
permits prospective choices, not retrospective changes to frozen criteria.

| Acceptable R9 simplification | Required disclosure / boundary |
|---|---|
| Named architectures, explicit layer schedules and continuation adapters | Report model-specific code; do not claim arbitrary PyTorch continuation |
| Fixed device/host budgets and a fixed residency policy | Record actual allocations and padding; do not call the policy adaptive |
| Serialized jobs, conservative event waits | Charge the waits; do not claim concurrent kernels or hidden transfers |
| Explicit phase signals and controlled return schedules | They test a mechanism/envelope, not prediction accuracy or observed human demand |
| Experiment-controlled lifetimes, explicit close, disabled background expiry | Pin this before the run; no indefinite-retention or automatic-expiry claim |
| Explicit persistence declarations or conservative unknown-state retention | Establish the mechanism separately from automatic inference coverage |
| Bounded repetitions and finite episodes | No sustained-service, tail-precision, or production-reliability claim beyond the run |

**Never acceptable:** incorrect outputs, silently executing a full forward
while counting suffix-only work, fabricated automatic classification, omitting
baseline caching/reuse, claiming reclamation from an ACK, hidden resource
overcommit, or choosing tolerances/instances after favorable results. A PoC
can simplify a policy; it cannot substitute the answer for the mechanism.

**Scope/authorization:** writing this document does not authorize implementation.
When execution is requested, record the approved packet(s), command class
(inspection / CPU / GPU), resources, file owner, and next review checkpoint.
A broad instruction to execute this plan follows the dependency order; it does
not authorize optional new application families, cloud purchases, commits,
external communication, destructive cleanup, or changes to scientific criteria.
GPU work still requires applicable resource approval and exclusive scheduling.
Subagents may be used only when explicitly authorized and with disjoint work;
they are not required to execute this plan.

### 14.2 Paper thesis, contribution, and selected operation

Working title: **Djinn: Lifecycle-Aware GPU Virtualization for Interactive
Tensor Programs**. This is a working title, not a venue or eligibility decision.

> Interactive tensor programs benefit from separating shared-model lifetime,
> private-state lifetime, and individual execution lifetime. A framework-level
> runtime can use these boundaries to preserve interactive computation and
> multiplex device memory, including internal interventions and models larger
> than HBM, without a separately engineered residency system for every workflow.

The proposal preserves OSDI's Tensor Process direction. It replaces universal
transparency with measured supported coverage and tests integrated behavior
rather than assembling a headline from separate demonstrations.

| Claim | Required evidence | Insufficient substitute |
|---|---|---|
| C1: a useful, correct bounded Tensor Process interface | Supported full/continuation operations preserve independently checked outputs through placement and interleaving | Tags in a diagram; tests of a copied decode/suffix loop |
| C2: useful resource or execution benefit | A complete operation has a worthwhile outcome under declared resources versus a capable alternative; report where it loses | Fits-in-memory arithmetic, admission count, or speedup solely versus discarded state |
| C3: affordable reuse | Same implementation of named lifecycle/execution responsibilities supports multiple meaningful state uses at measured cost; count adapters honestly | Two unrelated stores behind one endpoint; client SLOC alone; a capability matrix without execution |

**Earlier R9-1–5 main operation (retained bounded coverage, not the sole current
paper gate):** reusable recipient-checkpoint intervention. Run a complete
initial forward, capture its hidden state at a supported cut, return the initial
result, and retain the checkpoint on the worker. Later interventions modify a
working copy of that checkpoint and execute only the suffix. Park between
visits and permit another logical session to execute. The initial forward
finishes normally: no suspended Python frame, blocking human wait, or arbitrary
mid-kernel checkpoint is needed.

For selective donor patching, the recipient's whole continuation state and the
selected donor value are different objects. Retaining a 4.5-KiB donor slice does
not supply a complete recipient checkpoint. Retain only the state the operation
actually needs and price all of it. Later interventions at earlier cuts or on
changed prompts require their own compatible checkpoint or explicit recompute;
do not silently reuse an incompatible prefix.

Two workload modes remain separate:

1. **Known-in-advance analysis:** the baseline may batch/bundle all interventions.
   This is a useful controlled ML experiment, not evidence of required external
   decision latency.
2. **Later-decision analysis:** an actual external decision can require another
   request. A deterministic decision computable on the worker does not by itself
   prohibit bundling. Synthetic interleaving is labeled controlled, not a human
   trace. A real trace is optional, not a universal prerequisite.

KV generation is secondary coverage and a conditional sharing study. It is not
required to win for this new white-box question to be evaluated. Conversely,
the R7/R8 document-analysis and actor results remain negative for their tested
instances; they are not rescued by renaming them. C2/C3 publication acceptance
is still open. A generic actor need not be incapable of programming the task:
the question is the value and cost of the reusable implemented boundary.

### 14.3 Architecture and implementation disposition

The following is the **target composition**, not a claim that every edge exists:

```text
GPU-free client: model identity, supported request, state handle, phase
                              |
              bounded lifecycle / execution-region descriptor
                    (derived facts + declarations)
                              |
        public worker: identity, ownership, GPU guard, resource checks
                 /                     |                     \
       shared model Text         private state Data       working state
       cache + weight ring       persistent store / KV     PyTorch allocator
                 \                     |                     /
           full forward / supported intervention + suffix adapter
                              |
                   completed result + retained handle
```

Keep specialized KV and tensor representations. Unify the contract where the
selected operation needs common ownership, close, execution borrowing, and
observations; do not rewrite both stores into one allocator for appearances.
Execution-local memory may remain under PyTorch's allocator. No claim of exact
meta-simulated peak memory, VMU Stack reclamation, or zero fragmentation follows.

| Existing source / asset | What it supplies | R9 action / limit |
|---|---|---|
| `djinn/server/server.py`, `djinn/core/coordinator.py`, `djinn/core/model_execution_serializer.py` | Public dispatch, model identity, sessions, request/result transport | Reuse; trace any new field through both client and server allowlists. Add a narrow execution mode instead of a second server |
| `djinn/server/hybrid_executor.py` | Guarded caller's ordinary execution, ring-aware placement, compute stream, activation directives, output handling | Integrate continuation dispatch without bypassing the normal GPU guard/reservation/completion path |
| `djinn/server/activation_hooks.py` | Captures independent snapshots and applies patches through the store | Extend narrowly for required continuation context; ordinary patching still executes the prefix |
| `djinn/server/persistent_state_store.py` | Owner-checked tensor state, parking, borrows, versions, release | Own reusable checkpoint tensors; do not add a third tensor placement store |
| `djinn/core/continuation_bundle.py`, `djinn/server/registered_transition.py` | Existing storage/view metadata and stored-continuation transition representation | Inspect before inventing duplicate schemas. These are not the R9 native-model suffix operation; reuse a relevant representation/helper only if it preserves worker-local tensors and its copying/validation costs are accounted for. A generic bundle/transition migration is not required |
| `djinn/server/breakpoint_executor.py`, `djinn/backend/runtime/breakpoint_hooks.py` | Legacy suffix logic and collector | Reference/repair source, not a drop-in lifetime protocol. Current resume is one-shot; collector misses keyword context; Llama tail fails the R6 diagnostic |
| `djinn/backend/runtime/weight_hooks.py`, `weight_streamer.py`, `ring_buffer.py` | Qualified full-pass binding, slot ownership, transfers and events | Add bounded execution-region scheduling; preserve tied-weight and completion protections |
| `djinn/server/gpu_serialization.py`, `gpu_reservation.py` | Serialized GPU work and allocation checks | Reuse the existing boundary; unknown workspace remains observed, not magically predicted |
| `djinn/server/state_cache.py` / encoder-stage endpoint | Separate encoder/decoder handle precedent | Not a qualified decoder-only continuation store. Reuse concepts only if useful; do not silently inherit another lifecycle |
| `djinn/frontend/core/srg_view.py`, `djinn/optimizations/graph_local_lifecycle.py` | LazyTensor tooling; separate bounded exported-ATen experiment | Ordinary tensors yield no LazyTensor SRG. General per-ATen lifecycle management is not required for R9 |
| `OSDI_Evaluation/resubmission_replay/whitebox_probe.py` | Existing independent CPU suffix diagnostic and localization controls | Preserve old failures; extend references rather than copying production execution into the oracle |
| `OSDI_Evaluation/resubmission_pilot/c3_wire.py`, `c3_components.py` | Real-client selected-state worker and bundled-baseline harness | Reuse capture/transport/observation scaffolding, but implement equivalent continuation semantics in the baseline |
| `OSDI_Evaluation/capacity_rebase/ring_layout_pilot.py`, `djinn_public_arm.py` | Real oversized worker/client, source capture and byte observations | Reuse launch and observation helpers; old generation oracle is not a continuation oracle |
| `tests/test_c3_streamed_activation_custody.py`, `tests/test_redteam_gpu_state_lifecycle.py` | Composition and physical-lifetime controls | Starting tests, not proof that the new public oversized sequence passed |

**Keep:** ghost loading and pinned identity, resident/streamed binding repairs,
tied-weight repair, stream reuse, aligned slots, device-derived budgets,
physical accounting, explicit-state snapshots and borrows, pending-token/EOS
contracts, fail-closed unsupported behavior, and independent oracles.

**Defer:** V4 migration, whole Fabric integration, general alias/mutation repair,
training, arbitrary Python suspension, graphs/compile on ring-mutated parameters,
continuous batching, a dynamic unified allocator, and multiple oversized models
sharing a ring. R9 initially uses one registered streamed model with many logical
sessions. Existing exclusive-registration and retirement refusals remain.

**Inspection findings to reproduce where relevant:** an ordinary tensor output
produced zero SRG nodes; the CPU eight-layer/320-byte-ring composition returned
correct suffix output using fallback loads; applying the full-forward reset
before the suffix copied 400 bytes for 320 bytes of suffix payload. These are
small CPU diagnostics, not GPU speedups or a general suffix failure. The earlier
expiry probe showed refreshed KV could still be closed by a previously selected
cleanup. R9 must avoid that schedule under its declared controlled lifetime or
repair it before testing expiry; no production durability work is implied.

### 14.4 Minimum continuation and execution-plan contract

All names in this subsection describe **proposed interfaces**. R9-0 binds them
to the existing wire/schema conventions before code is written. Do not claim
these classes, fields, commands, or files already exist.

**Prototype support envelope:** immutable-weight inference; one unpadded full
sequence per request; deterministic declared decoding/attention configuration;
named model adapters and valid module-output cuts; serialized jobs on one GPU.
The white-box operation does not carry autoregressive KV across its suffix.
Ordinary KV generation retains its separate qualified contract. Padding, beam
search, training, arbitrary recurrent model state and prefix-changing edits are
outside the first continuation packet. No unsupported argument is silently ignored.
For the white-box full forward and suffix, explicitly select `use_cache=False`
and the same inference/attention settings in all arms. Do not inherit a model's
generation defaults or change the existing generation endpoint to obtain this
behavior. The normal white-box result is the declared forward result, not a
partially specified generation/pending-token contract.

**Worker-owned continuation record:** a small metadata object may reference
multiple tensors in `PersistentStateStore`; it is not a new backing allocator.
Record at least:

- schema version, worker/session identity, checkpoint ID and version;
- model/checkpoint identity, adapter version and valid cut module/output slot;
- recipient hidden-state handle, shape, dtype and sequence geometry;
- required attention mask, positions/rotary context, and other adapter-declared
  tensor/non-tensor inputs, preserving keyword arguments where necessary;
- attention backend, execution precision and cache mode;
- allowed intervention form and explicit release/retention policy.

Capture context actually used by the supported forward. Do not reconstruct a
general continuation from sequence length alone. Regeneration of a deterministic
context value is allowed only when the adapter's tested contract establishes it.
Immutable metadata remains worker-owned or validated against the worker record;
client-supplied model/cut metadata cannot silently redefine an existing handle.

**Intervention semantics, frozen in R9-0:** identify the recipient case and cut,
selected tensor/output slot, exact token/channel indices, update rule, and donor
value or donor-handle provenance. Start each resume from the original recipient
snapshot, not the previous intervention's output. The first supported update is
the existing selective donor replacement; include identity and two distinct
replacement specifications. Reject out-of-range indices and incompatible shapes
or dtypes instead of broadcasting, casting, or dropping an update implicitly.
Any additional update rule is a declared adapter extension. The independent
reference applies the identical update at the identical cut. Donor creation and
storage are charged or explicitly amortized over measured uses in every arm.
Nontriviality is checked on full output values, not required argmax divergence;
that control alone is not evidence of a scientifically useful analysis result.

**Operations and observable behavior:**

| Operation | Required behavior |
|---|---|
| Capture during normal forward | Store an independent recipient snapshot plus sufficient context; return the normal result and a handle. No retained activation payload in the claim-bearing response unless explicitly requested/measured |
| Park | Publish completed host placement; report failures and actual remaining residency. ACK alone is not physical reclamation evidence |
| Resume/intervene | Validate identity/context; borrow all needed state; make a working copy if modifying; execute suffix/tail; return the defined result; keep the original checkpoint unchanged |
| Repeated resume | Reuse the same original checkpoint for at least two distinct interventions without recapture. This is not the old consume-once breakpoint API |
| Release/close | Release continuation metadata and backing after outstanding execution completes; later use fails. Explicit close controls the finite experiment |
| Invalid request | Reject wrong owner/model/cut/version/shape/dtype or unsupported context without replacing state or silently doing a full forward |

**Publication and failure boundary:** publish a usable handle only after all
required checkpoint/context tensors are retained and their producing work is
complete. If capture or the remainder of its initial forward fails, return no
successful checkpoint and clean up only that attempt's unpublished state.
Previously published checkpoints stay intact. A resume failure releases working
copies, hooks and borrows after device use completes, but does not consume the
original checkpoint. Test a failed resume followed by a valid one. Explicit
close is idempotent at the declared response level; all checkpoint/context
members must be absent after completed close. This is bounded in-process
cleanup, not a new durable transaction or exactly-once protocol.

Use the existing request guard/admission boundary exactly once; do not acquire
a second non-reentrant execution guard inside an already guarded suffix call.
Account for simultaneously live restored state, context and working copies.
Record any experiment-controlled expiry/cleanup exclusions for both KV and
explicit state; merely recording a timeout value does not disable its sweeper.

No automatic retry or exactly-once execution claim. A timeout has an unknown
outcome until resolved by the declared experiment cleanup/observation protocol;
do not blindly repeat it and count only the successful attempt.

**Execution-region descriptor:** identify `full` or a supported `suffix`, the
adapter-defined ordered blocks actually needed, and required final normalization,
head, buffers and alias bindings. It must govern pass initialization and prefetch,
not merely be logged. Block registration order is not always execution order;
OPT's final norm and tied head are explicit regression cases. Preserve previous
slot completion events across jobs. Prefetch only a bounded number of future
blocks in this region; one slot means no lookahead. A prefix checkpoint may
eventually permit an early-stop region, but initial full-forward capture avoids
requiring that additional feature.

**Lifecycle facts and provenance:**

| Fact | Permitted source | Actual consumer to demonstrate |
|---|---|---|
| Shared read-only model state | Supported immutable model contract / identity | Model cache and ring registration, not one weight copy per session |
| Persistent recipient checkpoint | Explicit capture request and inferred tensor metadata | Persistent-store ownership, placement, borrow and close |
| Temporary working state | Supported execution boundary; graph-local proof only where implemented | Release after execution completion using the actual allocator |
| Required weight region | Supported adapter plus validated cut | Ring pass setup, binding, prefetch and executed blocks |
| Phase/return information | Explicit phase or declared controlled schedule | Placement/scheduling policy; no automatic-prediction claim |

Each emitted decision records `derived`, `declared`, `conservative`, or
`unsupported`, its origin, and the action it caused. Compare with a manual
reference. Do not claim automatic classification of a fact supplied by the
fixture. Annotations can establish the usefulness of the policy independently
of inference coverage. Unknown aliases are retained conservatively or refused;
the prototype does not need a general remote storage/effect system.

### 14.5 Scope freeze and fixtures

R9 does not resurrect the old G0 document-analysis blockers. The following
fields are resolved in a **packet-local** protocol before the dependent action.
No runtime action is authorized by an empty placeholder or a proposed default.

| Field | R9 proposed default / resolution rule | Blocks what? |
|---|---|---|
| Staff | Coding agent executes; owner accepts science; independent review checks evidence | Already settled; never invent a staffing blocker |
| Source | Current checkout plus selected dirty source, copied with manifest | Any run must pin its actual build; do not equate HEAD with the build |
| Environment | Existing `../.venv-a40-py311/bin/python` from the repository root; torch/transformers versions verified at launch | Missing dependencies block only their dependent run; no in-place upgrade |
| CPU controls | Existing tiny GPT-2/Llama definitions, inputs and seeds from `whitebox_probe.py`; add a tiny OPT control for its new adapter | Correctness tests; these are not application-quality results |
| First resident public fixture | `gpt2` at `607a30d783dfa663caf39e06633721c8d4cfcd7e`; reuse all 16 R7 IOI cases and cuts 3/6/9 | Freeze token IDs, model defaults and complete task protocol before running |
| Forced-streaming fixture | Same supported model where safe; derive ring size from actual aligned block payload and 1/2/3-slot feasibility | Must genuinely stream relevant blocks. Record threshold override and actual backing; a ring-size knob alone may not activate streaming |
| Oversized fixture | OPT-30B at `ceea0a90ac0f6fae7c2c34bcb40477438c152546`, fp16; record actual backend | Requires OPT continuation adapter and independent offloaded reference, not just its generation oracle |
| Large-model input/cuts | Re-tokenize the declared complete case list for that tokenizer; validate rather than silently filter. Use valid early/middle/late cuts fixed before timing | If the linguistic task is invalid, retain failures and propose a new protocol; synthetic value tests still qualify mechanics only |
| Output | Complete defined logits/reduction at the same endpoint; full reference vectors saved in correctness qualification | No argmax-only proof; timed reductions must be the same in both service arms |
| Lifetime | Explicit bounded experiment lifetime and close; background-expiry setting recorded before runs | Correctness across intended waits; not an indefinite service claim |
| Budgets | Equal applicable whole-GPU/host limits; N-CAP's 40-GiB GPU / 112-GiB host ceilings are a starting proposal, not proof enough room remains | Physical budget must include weights, staging, checkpoints, working copies, context, framework and workspace |
| Outcome | Descriptive complete-operation latency, memory, traffic and controlled throughput curves first | Customer SLO, `delta_min`, `tau_max` may be null for these measurements |
| Publication acceptance | Owner reviews materiality, comparison fairness and reuse evidence; any numerical go/no-go threshold is frozen prospectively | Required for a numerical win/acceptability claim, not for a diagnostic |
| Work authorization | Packet IDs, command class, resource window and file owner | Required before execution; no cloud spending or commits by implication |

The GPT-2 case set is a calibration/controlled analysis fixture, not proof of
model-independent task quality. At large scale, same semantic operation does
not mean blindly reusing another tokenizer's IDs. Use held-out cases for an
application-effect claim; no filtering to cases where Djinn or its model succeeds.

### 14.6 Executable work packages and gates

The R9-0/1 package now exists at
`OSDI_Evaluation/resubmission_continuation/`. It holds the frozen protocol,
independent references, capable baseline, wrappers, tests and reducers. R9-2's
resident runtime exists and is qualified (§14.12); R9-3's streamed integration
and R9-4/5 execution were subsequently completed (§§14.13–14.14).
The packet descriptions below are acceptance specifications,
not a substitute for their current execution ledger.
Runtime mechanisms belong in `djinn/`, not
in a benchmark-only alternate executor. Paths for new files are proposed;
inspect for ownership conflicts before creation. Runtime write scopes exclude
all unrelated dirty edits. No task is discharged solely by a test count.

```text
R9-0 scope/source/protocol
          |
R9-1 native reference + capable baseline
          |
     scientific hypothesis / scope checkpoint
          |
R9-2 reusable resident continuation
          |
R9-3 execution-region streaming + bounded lifecycle consumers
          |
R9-4 public A -> park -> B -> resume A twice -> close
          |
R9-5 equal-operation A40 comparison and controlled envelope
          |
     scientific proceed / narrow / stop
          |
R9-6 optional original axes       R9-7 H100/L4 + manuscript
```

Baseline inspection may proceed alongside non-overlapping CPU implementation
when authorized; GPU runs are sequential. This dependency diagram does not
authorize subagents or parallel imports/tests during timing. Initial capture
and the small reference should not wait for a complete general classifier.

#### R9-0 — Freeze the operation and actual build

- **Purpose:** make the next packet executable without another broad strategy
  session. Do not rerun S0's historical census.
- **Actions:** inspect current status and ownership; preserve selected source;
  fill section 14.5 into a versioned `protocol.json`; record supported adapters,
  cases, cuts, interventions, full-output reference, resources, error outcomes,
  lifecycle mode, command classes and future test node IDs. Name the two state
  uses and concrete shared responsibilities proposed for C3; do not postpone
  discovering that they share only an endpoint until after the timing campaign.
  Bind every obligation to its producer observation, independent check, expected
  failure/control and artifact field. Record exact launch/test commands as they
  become executable; distinguish proposed commands from commands actually run.
- **Write scope:** planning document plus new continuation protocol/scaffolding
  in the package directory; no runtime edits in this packet.
- **Output:** `WORKFLOW_SPEC.md`, `protocol.json`, source manifest and a
  source-to-obligation map. These subordinate files implement this plan; they
  are not competing strategy documents.
- **Exit:** another engineer can identify each model, input, boundary, expected
  output, baseline behavior and allowed simplification. No command refers to a
  nonexistent implemented driver as if it had already run.

#### R9-1 — Independent native reference and capable baseline first

- **Dependencies:** R9-0; CPU authority for tiny controls, GPU authority for
  actual checkpoints. No Djinn runtime change is necessary for this package.
- **Actions:** implement an independent full-forward hook reference that
  recomputes the recipient prefix, applies the same intervention at the cut,
  and reaches the same final output. Save complete outputs, original checkpoint
  and context. Build the shared-worker retained-checkpoint/suffix arm separately;
  do not call Djinn's production suffix helper from the oracle or baseline.
- **Controls:** identity intervention, at least two nontrivial interventions,
  unchanged recipient checkpoint, early/middle/final cuts, masks/positions where
  admitted, and final norm/head. Wrong context/cut must either be rejected or
  detected by the oracle. A perturbation need not change argmax; compare values.
  Compare each retained resume with a fresh full-forward reference, including
  resume two; matching a cumulatively modified baseline does not prove reuse of
  the original checkpoint. Keep numerical agreement, update sensitivity, and
  task usefulness as separate verdicts.
- **Reuse:** `whitebox_probe.py`, `c3_components.py`, `c3_wire.py` scaffolding.
  Preserve their historical references and outputs; use fresh source/artifacts.
- **Exit:** the operation itself is correct and meaningful, and the baseline
  performs equivalent reuse. Tiny random models establish mechanics only.
  If the proposed operation cannot support the intended analysis, stop before
  building a large-model runtime around it. If the baseline is already cheap,
  report that; do not cripple it or abandon it after Djinn timing.
- **Scientific checkpoint before R9-2:** record in `WORKFLOW_SPEC.md` the
  remaining application/resource or implementation-reuse hypothesis, why the
  capable baseline's result does not already settle it, and the bounded
  comparison that could reject it. Separate the mechanism hypothesis (avoided
  prefix computation/weight traffic) from the framework hypothesis (a useful,
  reusable boundary at acceptable cost versus an equally capable worker).
  Correct suffix execution or a win over recomputation alone settles neither
  comparative value nor C3. The owner records `PROCEED`, `NARROW`, or `STOP`
  with a reason before runtime integration. If no differentiated hypothesis
  remains, proceed only on an explicitly approved bounded descriptive question,
  not by automatically implementing the remaining queue. This is not a new
  application search, production-trace requirement, or demand for an advance
  numerical win; the selected operation remains fixed unless the owner changes
  scope. Routine engineering choices remain with the coding agent.

#### R9-2 — Reusable resident continuation in the actual service

- **Dependencies:** R9-1 correctness reference, protocol and recorded scientific
  checkpoint permitting this scope; named write owner.
- **Suggested new code:** `djinn/server/continuation_contract.py` and
  `djinn/server/continuation_executor.py`; minimal integration in `server.py`,
  `hybrid_executor.py`, `activation_hooks.py`, and
  `core/model_execution_serializer.py` / `coordinator.py` as needed. Reuse the
  store's current API where possible. Extend it only for a reproduced missing
  obligation, not for a general-state rewrite.
- **Actions:** capture on a normal completed forward; retain tensor handles and
  context; add supported model-specific suffix/tail adapters; validate incoming
  request identity; run through the existing guard/admission/completion path;
  borrow and preserve the original checkpoint; close metadata with its backing.
  Implement section 14.4's publication/cleanup boundary without importing the
  legacy consume-once lifetime or forcing a generic bundle round-trip. Trace the
  request mode and falsy options through both allowlists and the real response.
- **Avoid:** the singleton `_restored_activations` scratch as a new per-request
  contract, consume-once checkpoint release, guessed positions, bare-call
  fallback after a signature error, and implicit whole-model recomputation.
- **Tests to add:** `test_continuation_contract.py`,
  `test_continuation_native.py`, `test_continuation_lifetime.py` (proposed names).
  Test two resumes of the same checkpoint, intervening session, modified working
  copy versus original, full model/cut binding, exception cleanup, foreign owner,
  explicit release, and payload/context round-trip through real serializers.
  Inject failure after one context member is retained and after a working copy
  is modified. Verify no partial handle is returned, no unpublished member is
  orphaned, and a previously valid checkpoint still resumes correctly. Test
  duplicate close and that closing A leaves B's private state and shared model
  intact. These target the selected serialized path, not arbitrary fault recovery.
- **Exit:** tiny CPU controls and a real resident GPU/client sequence meet the
  fixed oracle and show state remains reusable until explicit release. Copied
  loop tests and a resident-only component pass do not close the public gate.

#### R9-3 — Execution-region streaming and causal lifecycle decisions

- **Dependencies:** R9-2 resident semantics; R9-1 baseline supports the same
  skipped work. GPU validation requires its own approved resource window.
- **Write scope:** new continuation descriptor/adapter plus bounded changes to
  `weight_hooks.py`, `weight_streamer.py`, and `ring_buffer.py` if required.
  Preserve the already qualified full-forward mode and all guards.
- **Actions:** initialize a fresh execution epoch for the declared region;
  prefetch only its future blocks; retain slot-completion dependencies; include
  tail modules/buffers and tied resident/streamed aliases; report actual block
  execution and transfer bytes. Explicit per-model schedules are acceptable.
  Any nonfatal synchronous load must be counted and charged; a swallowed bind
  failure or full-forward fallback is not acceptable.
- **Lifecycle integration:** emit the section 14.4 fact provenance and route
  capture/park/borrow/working-copy release through the named consumers. A
  parameterized plan must alter real actions. Do not merely attach labels to a
  hand-executed benchmark. Ordinary temporary memory stays in PyTorch unless a
  separately tested allocator change is genuinely necessary.
- **Tests to add:** `test_continuation_ring_regions.py` and
  `test_continuation_lifecycle_plan.py`. Cover 1/2/3 slots where feasible,
  consecutive different cuts, another full forward between resumes, late
  normalization, tied head/embedding, repeated passes, missing backing, and
  failure cleanup. Expected transfer counts must include legitimate resident
  hits and any disclosed boundary prefetch, not assume every prefix byte streams.
- **Exit:** small forced-streaming GPU outputs match the independent reference;
  the executed region and copies agree with the descriptor; disabling region
  selection or persistence changes the corresponding work/retention. The
  zero-SRG-node path is not represented as an automatic per-ATen memory planner.
  Independently observe module visits and actual copy submissions/completions;
  an expected region reconstructed from the producer's own descriptor is not
  an execution trace. A mutation that runs the full prefix and returns correct
  outputs must fail the skipped-work obligation. A disabled prefetch path that
  falls back to correct synchronous loads is charged, not mislabeled corruption.

#### R9-4 — Qualify the complete public oversized lifecycle

- **Dependencies:** R9-3; qualified architecture-specific reference; fixed
  input/cut protocol and resource envelope. No comparative timing yet.
- **Driver:** use the real GPU-free client and worker. A finishes a full forward
  while capturing a recipient checkpoint; A parks; B executes a different input
  on the same model; A resumes from that original checkpoint with intervention
  one, parks again, and resumes with intervention two; both close. Repeat in a
  second fresh worker. A and B share one model registration; their private state
  remains owner-separated. This does not require two oversized models to share
  the ring, and does not qualify the deferred multi-model switching path.
- **Observe:** full response payload, worker-owned context/versions, selected
  checkpoint bytes, no unexpected client activation traffic, actual host mapping,
  device live-allocation/reuse evidence, model identity, block/transfer counters,
  completed copies, unchanged checkpoint, result vectors and post-close absence.
  Reserved allocator bytes need not fall for a device allocation to be reusable.
- **Controls:** wrong checkpoint/model/cut; missing backing; released handle;
  context mismatch; altered checkpoint or reference output; required session or
  response missing. Rejecting a legitimate unsupported configuration is not an
  output pass. Do not rely on token divergence to prove all context obligations.
- **Reuse:** `ring_layout_pilot.py` / `djinn_public_arm.py` launch, logs and
  source/ownership observation. Supply a new continuation reference; the old
  eight-token OPT generation reference cannot qualify a new intervention.
- **Exit:** two clean public captures establish the whole selected operation
  with the model physically exceeding available HBM. Component results cannot
  be added together to claim this gate. Record any checkpoint/working-copy
  memory that makes the declared configuration infeasible; do not shrink state
  without changing and re-freezing the operation.

#### R9-5 — Equal-operation comparison and useful controlled envelope

- **Dependencies:** R9-4, qualified service baseline, and frozen measurement
  protocol. Reuse the resident baseline observations to decide which cells are
  worth the expensive oversized comparison; preserve the selection rule.
- **Required comparisons:** same-state/same-offload retained worker; full
  recomputation as an explanatory arm; relevant NNsight implementation where
  qualified. Include bundled baseline for known-in-advance analysis. Separate
  native numerical reference from the timed baseline.
  Separate two conclusions in the reducer: suffix versus recomputation tests
  the mechanism's benefit; Djinn versus equally capable suffix execution tests
  the framework's cost/value. Neither contrast can substitute for the other.
- **Outputs:** complete-operation cost, physical memory, transferred weight and
  checkpoint bytes, executed regions, and implementation-reuse map. Add a bounded
  two-or-more-session pressure/return sweep only with declared cases and offered
  work, not gratuitous retained tensors or fabricated observed waiting.
- **Useful-capacity claim gate (E5):** claiming improved private-session capacity
  or a memory-sharing benefit requires a controlled competing-demand experiment where
  placement changes completed correct work or its latency/resource envelope.
  Compare keep-resident versus park and the equally informed/offload-capable
  worker under the same offered work and resource budget. A lifecycle sequence
  where A and B both fit without parking does not establish increased useful
  capacity. Without this evidence, claim physical reclamation and lifecycle
  composition only; any superiority over the baseline needs its own observed
  difference. A bounded pressure experiment suffices; no production trace or
  customer SLO is required. E5 remains conditional on retaining this benefit
  claim, and is separate from E4's larger-than-memory model capability.
- **C3 evidence:** compare two declared meaningful state uses, initially the
  existing generation/KV path and the new recipient-continuation path. Trace
  shared ownership, execution guard, placement, borrowing, completion and close
  responsibilities to actual call sites; identify specialized and duplicated
  code explicitly. Two interventions on one handle do not by themselves prove
  cross-workflow reuse. Requalify affected existing behavior on the combined
  build when necessary; this is not a new KV application search or a requirement
  that KV parking win. If material reuse is absent, narrow C3 rather than
  constructing a new generic layer merely to make the table look unified.
- **Ablations:** full forward versus suffix, resident versus streamed weights,
  keep-resident versus park, and shared versus unshared model storage where
  useful. Not every ablation needs a separate headline. Control information and
  offload opportunity are equal in the strongest baseline.
- **E3 causal contrasts:** use the existing cut/residency matrix to include
  (a) a skipped prefix whose weights are resident and (b) a skipped prefix
  containing weights actually streamed by the full-forward control. Within
  each contrast, hold the operation, placement policy and budgets fixed between
  full forward and suffix; give the capable worker the same suffix opportunity.
  Record executed regions, actual weight transfers (including staging and
  legitimate prefetch), and checkpoint/working-copy costs. Cut depth alone is
  not avoided traffic. If one contrast cannot be qualified within the declared
  scope, mark it untested and narrow the causal claim rather than inventing
  retained state or silently changing resources. Apply section 14.8's overlap
  rule; this is not a separate broad campaign.
- **Exit verdict:** `PROCEED`, `NARROW`, `INCONCLUSIVE`, or
  `NO_DIFFERENTIATED_RESULT_FOR_THIS_OPERATION`, with the responsible scientific
  review. A result against recomputation alone cannot establish an advantage
  over retained-state execution. Comparable capability/cost can support an
  abstraction argument only with meaningful reuse evidence; code size and API
  syntax alone do not close C3. No endless ring tuning after a negative result.

#### R9-6 — Original axes, separately selected (turnover selected by §14.41)

This packet is **not a prerequisite** for R9-1 through R9-5.

- **KV coverage:** reuse the existing generation contract and compare ordinary
  generation with a qualified offload-aware incumbent if a KV benefit is
  claimed. Repair/disable expiry consistently with the declared finite lifetime.
  Do not repeat ConvFinQA tuning or old UT image-count sweeps automatically.
- **Multi-model switching:** if retained in the paper, implement a known-model,
  quiescent switching protocol with no live views into reassigned ring ranges.
  A synchronous PoC is acceptable; disabling `RING_EXCLUSIVE_STREAMING` is not.
  Compare equal caching/pinned backing with an LRU control. Charge retirement,
  rebinding and synchronization; do not hide worker restart inside a warm switch.
- **Additional automation:** only if the paper requires it, extend derived
  lifecycle coverage for the selected program closure. Functionalization or
  exported-graph work needs its own small feasibility gate; it is not presumed
  to solve arbitrary cross-call alias/lifetime behavior.
- **Exit:** qualified bounded evidence or removal/narrowing of the associated
  paper claim. Do not reopen every historical branch to restore feature count.

#### R9-7 — Hardware scaling and manuscript reconstruction

- **Dependencies:** the exact retained claim's operation and measurement paths
  qualify on A40 where feasible; §14.41's replay matrix identifies what the
  hardware run must establish, and the
  owner approves a bounded cloud budget. Original H100/L4 instances are gone;
  new hardware captures are new experiments. UT is a recovery/evidence source,
  not authority for current source or proof of original cloud results.
- **Before renting:** freeze source, required packages/model revisions, RAM/disk
  requirements, artifact retention destination, launch commands, oracle and
  case matrix. Qualify the same commands locally where possible. Do not infer
  the paper's 70B correctness from a smaller model's pass.
- **Run:** reproduce only retained claims, including appropriate resident and
  genuinely oversized points. A smaller ring on a large GPU is controlled
  oversubscription, separately labeled from a model physically exceeding HBM.
  Record link/hardware differences, precision, warm/setup costs and all failures.
- **Manuscript:** use section 14.7's mapping. Explain original claims retained,
  corrected, narrowed, or excluded. New results do not retroactively validate
  old experiments. Owner confirmation resolves ASPLOS eligibility (§14.41);
  cloud spending and external communications still need their own authority.
- **Exit:** executable artifact and reviewed claim-to-evidence table; no claim
  depends on an unexecuted feature, unmatched endpoint, or undocumented fallback.

### 14.7 Evaluation matrix, baselines, and paper organization

| ID | Question / endpoint | Required baseline or control | Gate / proposed figure |
|---|---|---|---|
| E1 | Does supported lifecycle information cause correct retention/release and execution selection? | Independent native output, manual fact reference, conservative retention and mechanism-off controls | R9-2/3; coverage/provenance and actual-action table |
| E2 | What does reusable interactive continuation cost/save? | Capable retained worker and full recompute; qualified NNsight, allowing bundling/skipping | R9-1/2/5; complete-intervention latency and output agreement |
| E3 | Does continuation avoid work and weight traffic for an oversized model? | Equally offloaded retained worker with the same suffix opportunity; resident-prefix and streamed-prefix contrasts | R9-3/4/5; latency, executed regions, weight/state bytes and memory together |
| E4 | What is ordinary larger-than-memory generation's efficiency? | HF Accelerate and FlexGen where model/configuration are supported | Existing N-CAP is one bounded point; R9-7 scaling only where claimed |
| E5 | Under controlled competing demand, when does placement help completed work? | Keep-resident control and equal-information/offload-capable shared worker; vLLM + LMCache for any ordinary-KV claim | R9-5 useful-capacity claim gate or optional R9-6; throughput/latency/resource envelope including losses |
| E6 | Is the boundary meaningfully reusable at measured cost? | Equivalent worker integration and bundled alternatives | R9-5; shared/specialized call-site map, adapter obligations, endpoint tax |

**Baseline roles, not a requirement to deploy every named system in every cell:**

- The **capable shared worker** is mandatory for E2/E3/E6: one retained model,
  worker-local CPU state, same lifecycle information, same skipped work,
  equivalent offload opportunity and result endpoint. Start from the existing
  actor harness. It need not implement unused Djinn durability/fabric features.
  Report its actual transport; a local call is not a matched remote service.
- **NNsight** is the relevant intervention system. Its remote sessions can
  combine traces, and its skip API bypasses modules. Qualify the selected
  offload/backend composition; do not claim missing persistence or mandatory
  client activation transfer from absence of a documented example.
  [Remote sessions](https://nnsight.net/features/13_remote_execution/),
  [module skipping](https://nnsight.net/features/11_skip/).
- **Accelerate/FlexGen** answer the capacity/execution-efficiency question, not
  every service-lifecycle question. FlexGen targets throughput; batch-one
  latency is valid within scope but cannot establish better batched serving.
  Give batched incumbents normal batching opportunities in sharing comparisons.
  [Accelerate inference](https://huggingface.co/docs/accelerate/usage_guides/big_modeling),
  [FlexGen paper](https://proceedings.mlr.press/v202/sheng23a.html).
- **vLLM + LMCache** is the prepared ordinary-KV alternative. Its recommended
  multiprocess integration provides external KV reuse; pin the connector and
  independently qualify it. R7/R8 smoke tests are not full application coverage.
  [LMCache integration](https://docs.lmcache.ai/getting_started/quickstart.html).
  TokenCake and MORI constrain any agent-parking novelty claim; compare directly
  where reproducible or explain the source-level distinction and unavailable
  experiment, never label a home-built imitation as the published system.
  [TokenCake](https://arxiv.org/abs/2510.18586),
  [MORI](https://arxiv.org/abs/2606.00866).
- **Equal-cache LRU** is mandatory if the original multi-model switching axis
  returns. Reload-every-request is an explanatory cold control, not the strongest
  application baseline. Add specialized switching systems if claiming superiority
  over that literature; no such superiority is presumed here.

Do not require identical kernels across different systems solely to force
bit-exactness. Separate storage/continuation correctness against each engine's
own cold/full control from cross-engine numerical/task equivalence. Preserve
both results. A legitimate backend difference is neither a Djinn win nor
permission to silently widen the common task criterion.

**Proposed manuscript:** (1) interactive-state problem and supported operation;
(2) Tensor Process interface and bounded lifecycle information; (3) execution
regions, storage placement and completion; (4) prototype and hard-coded limits;
(5) E1 correctness/coverage; (6) E2/E3 main integrated result, E4 capacity,
conditional E5 sharing and E6 reuse; (7) prior art, limitations and reproducible
artifact. Lead with one complete application result if it is established, not
with a collection of component speedups. State which SRG facts are inferred and
which are declarations. Remove zero-overhead dormancy, arbitrary transparency,
unmeasured concurrency/density, and incomparable resume crossover claims.

### 14.8 Measurement protocol and evidence acceptance

**Endpoints:** initial capture/full-forward completion; each complete
intervention response; total active analysis time (sum of its specified
requests and phase calls); and full cycle time including declared waits. Do
not interchange them. Charge snapshot creation and amortize it only over the
reported number of actual reuses. Worker device spans explain client latency;
they are not client-visible TTFT. Show both stepwise and bundled job endpoints
when bundling is legal. No comparison of a transfer-only timer to a final result.

**E3 attribution and overlap:** report avoided computation (executed regions and
device work), avoided transferred bytes, and added snapshot/working-copy/state
movement costs separately alongside complete-operation latency. Use R9-5's
matched contrasts to distinguish compute savings from weight-transfer savings.
Compute and DMA may overlap: their spans are not additive latency components.
Do not infer an exact fixed floor or bandwidth-bound fraction from two timing
points, sum overlapping spans, or subtract unrelated runs as a causal breakdown.
Any fitted cost model must state its assumptions and be checked against further
matched observations; unidentifiable components remain unseparated.

**Numerical qualification:** start with the R6 fixed CPU criterion where that
exact configuration applies (`atol=1e-6`, `rtol=1e-5`, finite float32 outputs).
For same-backend deterministic GPU paths, use full-output exact comparison
where justified by controls. Otherwise a prospective numerical contract must
be calibrated independently and recorded before comparison. Include identity
and nontrivial interventions; observe original state immutability. A shape,
finite-value or argmax check alone cannot qualify the suffix. The oracle must
not import Djinn's suffix adapter. Failed original captures remain failed.

**Geometry and fairness:** same semantic inputs, checkpoint, precision, required
output and useful work; record backend differences. Equal applicable whole-device
and host budgets include setup peaks separately from warm working sets. Count
unique storage and named/tied weights separately; report staging/padding. Count
resident checkpoint, host image, masks/context, donor slice, working copy,
temporary outputs and allocator/framework overhead. Do not reserve unused fake
state merely to cause the baseline to OOM. Quantization is a separate quality
tradeoff, not an equal-precision overhead arm.

**Placement proof:** collect before/after samples bracketing the exact transition,
worker state and backing, and an allocation/reuse observation appropriate to
the claim. Preserve samples across short-lived sessions or use explicit probes;
do not reroll until a sampler happens to see them. Allocator reservation need
not shrink. A completed logical move, physical release and productive reuse
are three different observations.

**Timing and resource discipline:** one GPU measurement at a time, under the
existing shared host-performance/exclusive GPU lock convention, with preflight
and ongoing process observation. Do not kill competing jobs. No parallel full
tests, heavy imports, baseline sweeps or builds during a timed arm. Restore
byte rates and weight rates share an interval before being added. Use bytes,
GiB and monotonic clock domains explicitly. If IO_WAIT is acknowledged before
the tool starts and after eviction, include that copy delay; do not claim it
was hidden by the tool. Warm state evolves naturally; no per-request cache
flush or hidden checkpoint reset for cleaner numbers.

**Bounded defaults, to freeze in R9-0/5:**

- Correctness: complete all declared cases, then two fresh public worker
  captures of the full R9-4 sequence. This is not a reliability probability.
- Initial descriptive cost pilot: three fresh-process matched arm blocks,
  order reversed/seeded across blocks; five complete measured episodes per
  arm/block after a fixed warmup chosen from untimed calibration. The independent
  unit is the fresh process block, not each tensor/token/episode.
- Confirmation: at least five independent matched blocks for the selected
  principal contrast, with a fixed case matrix and precision review before
  execution. More runs may be needed; the floor is not proof of statistical power.
- Controlled pressure: freeze population, arrival/return schedule, checkpoint
  reuse count, cut/context geometry, warmup, finite offered-work count and
  timeout/drain policy before timing. A completed finite trace is acceptable;
  no universal ten-minute requirement. Do not call it long-run sustainable load.
- Report each block and paired contrast with appropriate uncertainty. For small
  pilot samples emphasize raw values/ranges; no significance claim from
  effect/spread division. Tail curves include sample counts, refusals and
  unfinished work; a tiny sample p95 is not a stable tail estimate.
- Descriptive curves may have `service_objective`, `delta_min`, `tau_max` null.
  Do not label them SLO-goodput or a preaccepted win. If numerical acceptance
  thresholds are used, freeze them before comparative timing. Do not enlarge
  a threshold after a loss. A constructed benchmark is disclosed as constructed.

**Capture contract:** use a fresh
`artifacts/resubmission/<UTC>-<source>-r9-<packet>/` directory; never overwrite
old artifacts. Capture `manifest.json`, `protocol.json`, actual executed source
(including untracked driver/reducer files), `events.jsonl`, per-arm/per-block
results, full stdout/stderr, worker resource samples, reference/output tensors,
and `reduction.json`. Required schema fields include packet/version, source and
environment identity, model/input/context identity, intervention/cut, engine,
execution region, lifecycles/roles and origin, copy counts, status, timestamps
with clock domain, resource limits/peaks, and explicit nulls for unmeasured facts.
Exact field names/schema are frozen in R9-0; none are claimed implemented here.

Bind every reducer input to the manifest, including model config, tokenizer,
corpus/case data and required transfer logs. A digest without the underlying
executed source is not reconstructibility. Copy/hash raw evidence to the approved
backup destination; same-disk backup is not independent-storage replication.
Inspect only scoped metadata; never dump environment secrets.

**Reducer tests:** mutate actual saved input copies/in-memory records to change
a resumed vector, remove a response/session, alter a cut/model/context, invent
reclamation, omit required transfers, fail close, or bypass the selected region.
Each must invalidate the relevant obligation, not merely alter a printed count.
Report `PASS`, `FAIL`, `UNEVALUATED`, `INCOMPLETE`, and `CONTAMINATED` separately.
Producer PASS flags and matching test totals do not substitute for independent
reduction. Mutation coverage is evidence of discrimination, not completeness.

**Code verification:** run the relevant existing files plus new regressions
per file in the pinned environment, recording node IDs and outcomes. Use
`PYTHONDONTWRITEBYTECODE=1` and `pytest -p no:cacheprovider`; CPU-only runs set
`CUDA_VISIBLE_DEVICES=''`. Inspect fixtures before assuming they are CPU-only.
A GPU skip does not pass a GPU obligation. Compare actual failure identities
and input/fixture availability, not whole-suite totals; preserve order-dependent
failures and new regressions separately. No clean-tree reset, dependency upgrade,
or hash-tripwire update merely to obtain green output.

### 14.9 Decisions, stopping rules, and claim restoration

**Do not convert a sequence of engineering passes into scientific acceptance.**

| Observation | Required decision |
|---|---|
| The supported continuation cannot match the independent reference | Repair within the packet or narrow/refuse that adapter; no timing claim |
| It matches only because a full forward ran | Mechanism gate failed; fix execution-region selection |
| It saves prefix work, but the capable baseline saves the same work at lower cost | Preserve the result; assess actual reuse/integration value. No headline versus recompute alone |
| Only an artificially restricted baseline or unnecessary retained state creates a win | Reject the comparison; do not run a larger hardware campaign to amplify it |
| Parking releases memory, but no controlled competing-demand result shows more completed correct work or an improved latency/resource envelope | Retain the lifecycle/reclamation result; do not claim increased useful session capacity or sharing benefit (R9-5/E5) |
| A controlled resource/latency tradeoff is useful but no production trace exists | Report the controlled envelope honestly; a trace is not mandatory for the bounded claim |
| Outcome is comparable and second-workflow reuse is genuinely material | Candidate abstraction result; owner evaluates value, cost and novelty. No automatic acceptance from API breadth |
| Outcome is uncertain or dominated by noise | One explicitly bounded replication/diagnostic decision, not optional stopping until positive |
| Selected instances have no differentiated result | Close/narrow this bet; preserve C1 and capacity evidence; no automatic application catalogue or rewrite |

**Historical claim disposition:**

- Original shared-model/remote-execution/capacity mechanisms are retained within
  their qualified scope. The new public integration improves the artifact; it
  does not prove every original cloud experiment was correct or nonexistent.
- Original automatic SRG/refcount inference is replaced by a declared supported
  mechanism and measured automation coverage. Correct manually supplied roles
  can test policy value but cannot restore the automatic-inference claim.
- Original white-box functionality is reconstructed selectively with common
  endpoints; the old prefix-recompute/transfer-only/suffix comparison is not
  reused as a speedup result.
- Original multi-model caching gains require equal-caching comparison if revived.
- Original 80-versus-48 and later image-density statements are not restored by
  object counts; a sharing claim needs completed correct work and its resource/
  latency context. Old UT fleet evidence remains bounded historical evidence.
- Existing N-CAP's approximately 13.4% extra warm request cost versus FlexGen is
  supporting evidence for its captured build/configuration, not current
  continuation performance or a universal tax. R7/R8 negative results remain.

**Before resubmission:** C1 contract is executed; the main E2/E3 operation and
strong baseline are qualified; C2/C3 judgment is explicit; the retained hardware
claims and figures have source-pinned captures; original review concerns are
answered; PoC limitations are visible; authors have resolved venue eligibility.
Any useful session-capacity/sharing improvement claim also meets the R9-5/E5
gate; a standalone oversized-model result does not substitute for it.
No particular venue, acceptance, speedup, density ratio, or completion date is
promised by this plan.

### 14.10 Historical cold-start handoff and decision ledger

**Historical handoff through R9-G, not the latest queue.** Section 14.17 records
source/stage status; **§14.28 governs the next handoff and work order**.
In particular, the improved incumbent and headroom pilots
below have since been executed; do not restart them from an old "unmeasured"
entry. R9-J's review repairs and application-value experiment are complete;
§14.22 records the NARROW disposition and conditions for any new core experiment.

The following was the handoff at this historical stage; use §14.28 for new work:

1. Read sections 0 and 14. Confirm which R9 packet and CPU/GPU class are actually
   authorized. Do not revive an old S0/G0 checklist as the active queue.
2. Record `pwd`, HEAD, relevant dirty/untracked paths, active file owners and
   interpreter identity without changing the tree. Check applicable AGENTS.md.
3. Read the packet's named source, existing reference and tests. Preserve
   selected source and fill its protocol before changing overlapping files.
4. R9-0 through R9-5, R9-E and the bounded R9-D packet are complete. Read
   §§14.14–14.16 and their results before new work. Do not restart qualification,
   repeat the pilot until favorable, or automatically open R9-6. Actual NNsight
   composition qualifies the capability; the stock-composition latency gap is not
   an advantage over the capable shared-ring worker. Next resolve the useful
   analysis endpoint and numerical/task-resolution contract for a legitimate
   batched/memoized alternative. The short resident case remains expensive.
   Owners accept science; manuscript work stays deferred.
   R9-7 preparation exists, but cloud spending and manuscript promotion remain
   separate. Routine fixes inside a subsequently selected packet need no renewed
   permission; they do not retroactively alter the completed captures.
5. Use the bounded completion report below; update only actual packet state in
   this document. No percentage-complete based on line counts or test totals.

| Packet | State at this historical stage | Then-next dependency / decision |
|---|---|---|
| R9-0 | COMPLETE | Frozen source/protocol/cases: §14.11 |
| R9-1 | COMPLETE | Reference and capable baseline qualified; owner approved proceeding 2026-09-07 |
| R9-2 | COMPLETE | Tiny CPU and repeated resident public qualification: §14.12 |
| R9-3 | COMPLETE | Tiny 1/2/3-slot GPU matrix, two 48-case forced-streaming public captures, refreshed 19-mutation audit, 83 CPU and 100 regression tests (§14.13) |
| R9-4 | COMPLETE | Two 48-case OPT-30B public captures, exact repeats, independent reference and 19-mutation joint audit (§14.13) |
| R9-5 | COMPLETE; NARROW RECOMMENDED | 384 qualification cases; 432 audited pilot episodes, 192 mutation checks; 13/13 KV regression and 191 per-file tests (§14.14) |
| R9-E | COMPLETE; NARROW, OVERSIZED COST CASE IMPROVED | 432 fresh qualification cases; 486 audited pilot episodes, 216 row mutations; 164 CPU tests, 191 per-file regressions, 13/13 KV (§14.15). Explicit cap and matched-placement attribution, not new novelty or E5 evidence |
| R9-D | BOUNDED PACKET COMPLETE; NARROW, CAPABILITY EXCLUSIVITY REJECTED | Actual NNsight/offload 96 exact case/cut qualifications; actual batch-three 96 exact same-checkpoint replay cases but original cross-batch contract differs; 324 audited pilot episodes, 960 row mutations (§14.16). Analysis-outcome/batched comparison remains open; not best-incumbent superiority |
| R9-F | BOUNDED EXECUTION COMPLETE | Commit/evidence ledger (§14.17), attribution, numerical/analysis comparison and reuse assessment (§14.18); closure `20260907_r9f_closure_v1`. No runtime change or new Git commit; optimized complete incumbent lifecycle remains unmeasured |
| R9-G | BOUNDED EXECUTION COMPLETE | §14.19; 288 qualification + 324 pilot episodes independently audited; small OPT cost edge over improved NNsight, higher memory counters, resident negative. No manuscript promotion |
| R9-6 | OPTIONAL / NOT SELECTED | Specific retained original claim and separate scope |
| R9-7 | NON-SPENDING PREPARATION COMPLETE | Story/cloud handoffs supplied; owner scientific promotion, resource purchase and venue eligibility remain separate |

**Completion report:** packet and approval; source/patch identity; files changed
and preserved user edits; exact commands; expected and observed behavior;
independent oracle and negative controls; passed/failed/skipped/unevaluated
obligations; copied-source/raw-artifact/backup paths; resource contamination;
remaining limitation; affected paper claim; next dependency. Report errors and
abandoned attempts before the final verdict. Never equate a document update,
an unrun driver, or an agent's assessment with executed evidence.

Report the claim ladder separately: (1) correct outputs, (2) mechanism actually
executed, (3) useful outcome under the tested demand/resources, (4) comparison
against equivalent reuse, and (5) reusable boundary/novelty judgment. A pass at
one level does not close the next. The coding agent reports evidence and routine
engineering choices; the owner decides scientific promotion, narrowing or stop.

**Decision at this historical stage:** reference and public Djinn continuation are qualified in
resident, forced-streaming and physically oversized configurations. R9-5 found
no Djinn latency advantage against the capable worker under the common resource
ceilings. R9-E isolates placement: the oversized matched-control gap is only
0.54–2.75% here, while the resident cost remains substantial. Preserve the working
artifact and real integration reuse, but narrow the scientific argument.
R9-D now qualifies actual NNsight/offload intervention: capability exclusivity
is not defensible. The oversized stock-composition cost advantage disappears
against the equally capable ring control; actual batching remains a legitimate
alternative despite different floating-point results. Resolve the analysis and
numerical endpoints next (§14.16). Do not substitute a recomputation or stock-
offloader speedup for differentiation or treat a larger GPU campaign as a
solution to missing novelty. Manuscript work remains deferred.

### 14.11 R9-0/1 execution record and next scientific decision

The executable packet and detailed command/evidence map are
[`WORKFLOW_SPEC.md`](OSDI_Evaluation/resubmission_continuation/WORKFLOW_SPEC.md)
and [`protocol.json`](OSDI_Evaluation/resubmission_continuation/protocol.json).
The source at each run is copied, not identified by HEAD alone. Runtime HEAD
remained `3d4e6b7`; pre-existing runtime edits were not changed by this packet.

| Evidence | Result | What it establishes |
|---|---|---|
| `artifacts/resubmission/20260907_r9_scope_v1/` | All 16 existing IOI cases, exact token IDs, cuts 3/6/9 and numerical criteria frozen; CPU only | R9-0 executable scope, not model quality |
| `artifacts/resubmission/20260907_r9_tiny_v1/` | 18/18 architecture/seed/cut rows | Tiny GPT-2/Llama/OPT references and retained suffix; actual masks/positions, final norm and OPT projection |
| `artifacts/resubmission/20260907_r9_gpt2_reference_v1/` and `20260907_r9_gpt2_reference_v2/` | 48/48 rows in each fresh process; every saved tensor reproduced exactly | Pinned GPT-2 fp16/eager A40 reference and baseline, all three updates and complete logits |
| `artifacts/resubmission/20260907_r9_wire_stepwise_v1/` and `20260907_r9_wire_bundled_v1/` | 48/48 rows each, independently re-reduced | GPU-free socket client, capable retained worker; known-in-advance bundling allowed. **Not the Djinn public path** |
| `artifacts/resubmission/20260907_r9_capture_audit_v1/audit.json` | Both repeats and both wire captures verified; six mutations of real evidence rejected | Wrong/empty resume, missing B, full-prefix execution, retained donor after close and no-op parking are discriminated; not completeness |
| `artifacts/resubmission/20260907_r9_tests_v1/` | 36 CPU tests pass | Targeted baseline/reference/reducer checks; not the repository's full suite |

Per-file isolation checks preserved the existing custody test (1 alone, 37 with
the new 36 first) and KV-binding tests (4 alone, 40 combined). Exact collected
node IDs are recorded separately in `20260907_r9_nodes_v1/`. These checks do not
claim the full repository is regression-free. Complete GPU logs/census/status
are in `20260907_r9_gpu_logs/`; every acquisition ended with a clean GPU census.

Packet closure is recorded in
`artifacts/resubmission/20260907_r9_completion_v1/closure.json` and its copied
source manifest. The copy-only backup target is the already approved same-disk
evidence root's new child `r9_20260907_preintegration/`; successful copying must
be verified from that child's `BACKUP_RECEIPT.json`, not inferred from this plan.
This is not independent-storage replication. Originals are retained in place.

**Application standing:** the late-cut intervention has a positive intended
name-logit effect on all 16 controlled cases; the early-cut whole-donor mean
effect is zero. Preserve every cut and case. These are existing IOI calibration
instances, not fresh held-out validation or proof of demand. Full recipient plus
required context is **21,532 bytes**, plus a **1,536-byte donor**. This fixture
does not establish a useful memory-pressure regime. The capable baseline also
retains state and skips the prefix; no Djinn benefit follows from suffix savings.

**Limits:** no new Djinn continuation endpoint, region-aware ring execution,
oversized composition, comparative endpoint latency, useful session-capacity
gain, C3 affordability, or novelty has been established by R9-1. Acquisition
wall times are not model latency. Explicit close is the baseline's finite
lifetime; current Djinn expiry is neither repaired nor qualified by this work.

**Initial recommendation, subsequently approved:** `PROCEED` with the bounded R9-2 resident
integration to test the reusable interface, keeping this equally capable
baseline. Its result must then be judged with E3/E6 rather than a recomputation-
only speedup. On 2026-09-07 the owner answered the checkpoint with approval to
proceed and make routine decisions. R9-2 was subsequently qualified in §14.12.
Do not infer scientific promotion from this authorization or green mechanics.

### 14.12 R9-2 execution record — resident public gate complete

The coding agent owns implementation and measurement; the project owner retains
scientific scope and acceptance. Pre-edit source and tracked patch are preserved
in `artifacts/resubmission/20260907_r9_2_preintegration_v1/`. Existing unrelated
edits remain owned by their authors. No commits, installations, cloud spending,
or optional application expansion are inferred. R9-2 initially rejects streamed
models; enabling that path depends on R9-3's region-aware qualification.

**Implemented:** opt-in `recipient-continuation/1` requests through both ordinary
allowlists and the real model manager/server/executor. Initial full forwards
return normal logits and an owner/model-bound handle. Captured hidden state and
actual per-layer context use the existing persistent store, versioned borrows,
phase placement and explicit close. Each resume uses a fresh admitted working
copy and executes only the named suffix and final tail. Recipient and last-token
donor are separate records; neither travels to the GPU-free client. Named eager
GPT-2/Llama/OPT adapters are inference-only, immutable-model, unpadded batch-one,
cache-disabled, pinned to Transformers 4.44.2. Streamed operation is refused.

**Executed evidence** (all under `artifacts/resubmission/`):

| Capture | Observation | Scope |
|---|---|---|
| `20260907_r9_2_final_cpu_v2` | 72 passed: 36 new runtime tests + 36 preserved R9-1 reference/baseline tests | Three tiny architectures; failure, ownership, context, final tail, allocation and real adapter seams |
| `20260907_r9_2_public_v5`, `..._v6` | 48/48 case/cut rows each; full outputs exact against the sealed independent native oracle and across repeats | Real resident GPT-2, fp16 eager, A40, normal public wire; no comparative timing |
| `20260907_r9_2_audit_v1` | Independent re-reduction passed; 14/14 real-evidence mutations rejected | Specific tested discrimination, not completeness |
| `..._state_store_v1`, `..._epoch_v1`, `..._allocation_v1`, `..._custody_v1`, `..._kv_v1`, `..._store_v1`, `..._generation_v1` (prefix `20260907_r9_2`) | 25, 6, 8, 1, 4, 2 and 44 passing tests respectively; 2 gated real-weight EOS skips | Targeted regressions; no full-repository green claim |
| `20260907_r9_2_pollution_v1` | 35 then-current new tests followed by custody + KV victims: 40 passed, victims unchanged from per-file runs | Targeted new-first order check, not arbitrary suite-order certification |

The worker observed exact recipient hidden values, actual saved context members,
full-layer initial/B calls and suffix-only resumes. Each case retained **21,532 B
recipient + 1,536 B donor**, then zero device backing and **23,068 B host backing**
after IO_WAIT. CUDA live allocation fell **23,552 B** (allocator rounding, not a
second state-size estimate). Each modified resume matched its independent full
forward while original backing stayed bit-exact. Foreign, missing-backing and
closed-handle wire controls failed before any block executed. Closing A twice
left B's separate checkpoint and shared model usable; both closed cleanly.

**Corrections preserved:** `..._cpu_v1` has one harness return-unpacking failure;
`..._public_v1` failed because the harness used synchronous initialization inside
an async client. `..._public_v2` matched all 48 outputs and observed parking but
failed its over-strong session-absence check. SessionManager deliberately retains
`CLEANED` epoch tombstones. Later captures observe no live lease/references,
no arena, no record and no backing, rather than deleting a fence to pass a test.
`..._public_v3/v4` passed their then-current checks; v5/v6 additionally bind actual
worker revision and saved recipient/donor values. Earlier captures are not edited.
Six guarded launches ended with no GPU contexts; failed attempts remain evidence.

**Preservation:** `20260907_r9_2_completion_v1/closure.json` verifies all other
tracked patches are unchanged from pre-integration. The four changed tracked
paths are this plan, serializer, executor and server; two new runtime modules
and the packet files are also copied into source manifests. A verified copy-only
backup of **23 captures**, including failed runs, is at
`/home/anna_yoon/djinn_evidence_backup_20260905T220838Z/r9_2_20260907_resident/`
with `BACKUP_RECEIPT.json`. Originals remain untouched. This is same-disk
protection, not independent-storage replication. Nothing is committed or pushed.

**Research standing:** this closes reusable *resident public* mechanics, a new
operation beyond the previous donor-only full-forward patch path. It does not
establish C2 advantage, affordable C3, pressure relief, streaming composition,
automatic lifetime inference, production expiry or novelty. A 23-KiB state fixture
is not a capacity workload. The equally capable baseline remains mandatory.
Automatic idle detection was explicitly disabled and the 3600-second finite lease
exceeded the bounded runs; explicit phase/close calls stayed active.

**Next:** R9-3, not another resident oracle campaign or renewed application search.
Map actual named adapter execution order to ring blocks, retain slot completion
events, include final norm/projection/head and tied aliases, and qualify 1/2/3-slot
forced streaming. Observed copies/visits must discriminate a correct-output
full-prefix fallback. Only then enable streamed continuation and advance to R9-4's
oversized public lifecycle. R9-5 still decides comparative scientific value.

### 14.13 Execution-region integration and dependent A40 campaign — 2026-09-07

**Authority:** the owner explicitly requested proceeding beyond R9-3 through the
dependent A40 work. No fresh permission is needed for routine repairs or bounded
sequential A40 runs. This does not authorize cloud purchases, manuscript
submission or promotion of a scientific claim before its comparison.

**R9-3 implementation:** named GPT-2/Llama/OPT adapters supply actual ordered
regions including normalization, projections and tied head/embedding. Existing
ring hooks and streamer consume those regions; region-relative slot assignment
and bounded lookahead preserve completion dependencies. Ordinary full forwards
retain their existing path. Capture, immutable borrowing, explicit park and close
reuse the existing state store and execution guard. This is a bounded declared/
derived lifecycle contract, not automatic operator classification.

**Evidence so far:** `20260907_r9_3_tiny_gpu_v1` contains 81 exact-output rows
(three architectures, 1/2/3 slots, changing cuts and three updates).
`20260907_r9_3_public_v1` passes all 48 GPT-2 cases through the real public path,
with actual CPU-to-ring `Tensor.copy_` observations, completion events and module
visits checked independently of producer descriptors. The first CPU acquisition
failed because its observer assumed an unused donor had already been restored;
that attempt is preserved. Correctly observing host-or-device backing yielded
46 passing tests. The final `20260907_r9_3_cpu_v3` has 83 passes including
disabled-prefetch demand-load accounting. `20260907_r9_3_public_v2` repeats all
48 rows exactly; `20260907_r9_3_audit_v1` independently re-reduces both and
rejects 18 mutations, including correct-output prefix execution/extra copies.
The guarded `20260907_r9_3_gpu_logs/regressions_v1` has 100 passes across ten
ordinary ring/alias/completion/custody files, including GPU WAR tests. These
close the bounded mechanics gate, not comparative performance or completeness.

**R9-4 predeclared geometry:** `20260907_r9_4_scope_v1` retokenizes all 16 cases
for pinned OPT-30B without filtering, with cuts 15/27/39 and a requested 34-GiB
VMU-sourced two-slot exact ring (actual allocation must be observed). The new
reference uses Accelerate's independent offload placement and full forwards for
every intervention; it also qualifies an equally offloaded retained-state worker.
The earlier generation oracle is not substituted for this operation.
The first new reference acquisition was stopped cleanly and sealed incomplete
after its observed rate showed the 1800-second launcher budget was inadequate.
The full retry uses a predeclared 7200-second bound, unchanged cases and exact
numerical criterion; the partial capture is not used as a passing qualification.

**Reference complete:** `20260907_r9_4_reference_v2` completed all 48 OPT-30B
case/cut rows in 2251 seconds with exact full-output agreement between independent
full forwards and retained suffix execution; no comparative timing is inferred.
`20260907_r9_4_reference_audit_v1` re-reduces the tensors and rejects six mutations.
Late-cut task-score improvements are positive in 16/16 cases for both updates
(mean name-logit difference increases 7.239746 and 3.5078125); early/middle
effects are weak/mixed. These are all-case descriptive effects, not a new ML
method or a selected timing subset. Public oversized acquisition is now complete.
`20260907_r9_5_cpu_command_v1` has 91 passing tests, including the comparator's
independent recomputation, retained execution and 1/2/3-slot composition.
`20260907_r9_3_audit_refresh_v1` also rejects a false phase acknowledgement,
bringing its real-evidence mutation set to 19; earlier sealed audits are unchanged.

**Oversized public qualification:** `20260907_r9_4_public_v1_r1` and `_r2` pass all 48
rows, full-response equality, actual backing/immutability, issued-region and
completed-copy checks, wrong-owner/missing-backing/released-handle controls and
close isolation. `20260907_r9_4_public_audit_v2` independently re-reduces both,
finds all 48 rows repeat exactly, and rejects all 19 tested mutations. Audit v1
is preserved as failed: its full-prefix-copy mutation selected cut 15, whose
skipped prefix is resident, so it changed nothing. The corrected control selects
cut 27 with genuinely different observed copy sequences; no GPU run was re-rolled.
This closes R9-4 within its declared scope. The observed ring is 33.1611328125 GiB. Full passes copy
25.940647125 GiB; suffixes after cuts 15/27/39 copy respectively 25.940647125,
23.643424988 and 9.860092163 GiB. Thus skipping the resident early prefix removes
no streamed bytes, whereas the late prefix removes about 16.08 GiB per resume.
This is observed movement, not a latency prediction or a baseline advantage.
Recipient plus donor backing is 229,826 B; park reduces live CUDA allocation by
229,888 B on the recorded rows. This is physical reclamation, not useful capacity.

**Next at this point (subsequently completed in §14.14):** execute R9-5's capable-baseline service qualification, comparison and
reuse assessment under the frozen protocol. Do not stop
at a green mechanics packet or interpret a recomputation speedup as differentiation.

**R9-5 prospective preparation (results now in §14.14):** `comparison_protocol.json` fixes
three fresh-process blocks, five source-order cases per cut, one warmup episode
per cut, rotated cut order and reversed/rotated arm order. All sixteen cases
still qualify before timing. Arms are Djinn, specialized retained stepwise,
specialized retained bundled, and explanatory recomputation bundled. The
specialized worker is explicitly allowed Djinn's optimized low-level ring as
shared code, while retaining independently implemented state/context/suffix
logic; it is not represented as an unmodified SOTA product. Under the common
40-GiB allocation ceiling it may use a 37-GiB weight window, larger than Djinn's
VMU-selected window. Thus the oversized cost ratio includes placement-policy
effects and is not pure RPC tax. Resident comparisons and actual byte counts
help separate those questions without subtracting unrelated timings.
`C3_REUSE_ASSESSMENT.md` maps real shared and specialized responsibilities.
E5 useful sharing capacity is not selected: this small-state fixture fits without
parking. No fabricated pressure or idle distribution will be added to manufacture
a win. Publication-level promotion and any selected confirmation contrast remain
separate from this descriptive pilot.

**R9-5 service gate completed:** `20260907_r9_5_service_campaign_v2` resumed
after the corrected oversized mechanics audit, without repeating valid mechanics
captures. Its fresh CPU run passes 91 tests. Eight real service arms (resident
GPT-2 and oversized OPT, four arms each) pass all 48 cases; independent
`20260907_r9_5_qualification_audit_v2` rechecks all 384 saved cases and rejects
eight mutation types in each arm. No runtime repair was made during these runs.
`20260907_r9_5_pilot_campaign_v2` is the subsequent frozen descriptive campaign;
it is now complete, with its independently reduced result in §14.14.

### 14.14 Completed comparison, reuse assessment and next scientific decision

The full record is
[`RESULTS_R9_20260907.md`](OSDI_Evaluation/resubmission_continuation/RESULTS_R9_20260907.md).
The source-level reuse map, proposed manuscript argument and non-spending cloud
handoff are beside it as `C3_REUSE_ASSESSMENT.md`, `RESUBMISSION_STORY.md` and
`CLOUD_HANDOFF.md`. They do not modify the submitted manuscript.

**Executed:** eight service arms qualify all 384 cases. The frozen pilot runs
24 fresh-process arms (two models, four arms, three blocks), with 360 measured
episodes and 72 warmups. Independent `20260907_r9_5_pilot_audit_v2` passes all
432 and rejects 192 mutations. The existing public KV workflow passes 13/13
on the combined build. `20260907_r9_5_final_regressions_v1` runs 191 tests in
14 separate processes with no failures or skips, preserving actual untracked
test source and full node-level logs. This is not a full-repository suite claim.

**Cost:** geometric means of paired complete-episode ratios over three blocks:

| Model / zero-based cut | Djinn / retained stepwise | Djinn / retained bundled | Recompute / retained bundled |
|---|---:|---:|---:|
| GPT-2 / 3 | 2.741 | 2.641 | 0.951 |
| GPT-2 / 6 | 2.725 | 2.537 | 1.062 |
| GPT-2 / 9 | 2.992 | 2.857 | 1.156 |
| OPT-30B / 15 | 1.192 | 1.191 | 0.994 |
| OPT-30B / 27 | 1.150 | 1.149 | 1.008 |
| OPT-30B / 39 | 1.177 | 1.176 | 1.410 |

The resident block spread is material; the full record gives ranges and raw
block values. Three blocks are descriptive, not publication confirmation.
The late OPT mechanism is useful, but the capable worker receives that benefit.
No point shows a Djinn latency advantage. The shared-code comparator is not
branded SOTA; bundled RPCs still execute interventions separately, so legitimate
intervention batching remains an unmeasured stronger alternative.

**Memory/policy:** resident GPT-2 reaches 21.256 GiB of live CUDA allocation in
Djinn versus 0.259 GiB in the specialized worker. `UnifiedVMU` eagerly allocates
its ratio-sized Text slab; this is not just allocator reservation. The oversized
arms reach 33.981 GiB (Djinn) and 37.011 GiB (worker); the worker uses a larger
permitted weight window and transfers less. The cost ratio therefore includes
placement policy, not pure RPC tax. The full record distinguishes setup HWM,
live allocation, reservation and NVML observations. No memory-efficiency or
useful-density benefit is claimed from this small-state fixture.

**C3:** registration, transport, guard/admission, model placement and phase/close
routing are actually reused. KV and immutable continuation retain specialized
stores and adapters. The combined-build KV pass confirms affected behavior;
it does not establish a new KV application win, universal operator support or
one atomic unified state manager.

**Recommendation: NARROW, pending owner scientific acceptance.** Keep the
qualified oversized analysis/region/lifetime composition and independently
scoped C1/capacity evidence. Do not restore the original abstract unchanged or
claim superiority from recomputation alone. The next action is an author-level
decision on the bounded architectural/reuse argument, including relevant
incumbent composition and batching if superiority is retained. R9-6 is not
automatically selected. R9-7 is prepared, but do not rent hardware merely to
amplify this mechanism result. Any principal contrast selected for promotion
needs fresh confirmation/precision review. Eager Text-slab sizing is a concrete
future efficiency repair, not permission for an unbounded allocator rewrite or
post-hoc replacement of these measurements.

Earlier failed/interrupted attempts remain preserved. The final evidence copy
and unrelated-patch preservation check are recorded by the R9-3/4/5 closure
capture; same-disk backup remains distinct from independent-storage replication.

Closure identity: `artifacts/resubmission/20260907_r9_345_closure_v1/closure.json`.
The copy-only receipt is
`/home/anna_yoon/djinn_evidence_backup_20260905T220838Z/r9_345_20260907/BACKUP_RECEIPT.json`;
use that receipt, not the presence of a prose path, to verify backup completion.
`20260907_r9_5_continuity_v1` independently checks that all 20 critical execution/
comparison files match across 34 source-pinned captures and that completed GPU
guards have no contamination failures or surviving contexts.

### 14.15 R9-E — bounded efficiency and attribution follow-up

**Authorization:** the owner approved the reviewed recommendations with "go ahead
work recommended works". Scope: campaign-completeness repair; a fixed preconstruction
Text-budget cap; same-envelope and matched-placement diagnostics; requalification
and a frozen three-block descriptive comparison on the idle A40. No cloud,
commits, new application family, universal allocator, SLO or novelty acceptance.
Pre-edit source is sealed at `artifacts/resubmission/20260907_r9e_preintegration_v1`.

**Why:** the 432-episode R9-5 capture is complete and rechecks successfully, but
its aggregate reducer accepts a missing arm. GPT-2's ratio-sized eager slab and
OPT's differing weight windows mean these measurements do not settle optimality
or intrinsic framework overhead. Giving the control Djinn's optimized backend
tests surrounding framework value; it is not a prior-art finding about shared code.

1. Make the aggregate audit require exactly the declared models, configurations,
   blocks, cases and common protocol/input identities. Missing, extra, duplicate,
   mixed-mode and mixed-protocol inputs must fail; preserve old passing captures.
2. Add a positive optional Text-capacity cap before construction, bounded by the
   existing driver-derived budget. Default behavior stays unchanged. Do not resize,
   move or reuse backing held by live models. Small/oversized configured fixtures
   get explicit budgets; this is operator policy, not automatic optimal sizing.
3. Retain a legacy-policy control. Add a small-model right-sized Text arm and an
   OPT Djinn arm with the same 37-GiB ring as the capable worker. Verify actual
   resident block identities and per-operation weight bytes, not just the knob.
   Report complete step/episode timings, placement and state-movement policy;
   do not label remaining latency pure RPC tax or add overlapping device spans.
4. Freeze configurations, inputs, all cuts, three paired process-block orders and
   five source-order measured cases before timing. Qualify all 16 cases/cut for
   every selected configuration first. No runtime repair during timing; a failure
   stops the dependent queue and is preserved. Requalify changed source.
5. Decide from the bounded new evidence. A promoted principal result requires a
   separate prospective precision review and at least five fresh confirmation
   blocks. No unbounded tuning to obtain a win; E5 pressure remains unselected.

Working protocol and subsequent outcomes belong beside the R9 package; this
section remains the authority. State: **COMPLETE**. The v1 qualification
passed all 432 cases across nine configurations, including verified equal OPT
placement. GPT-2's configured Text cap reduced peak live allocation from 21.256
to 0.529 GiB on that fixture; this is not an automatic allocator result.

The v1 timing campaign stopped at command 6: all 18 client episodes completed,
but the worker did not exit within 60 seconds. Preserve the failed acquisition;
it is not a completed comparative result. Ten bounded fresh teardown probes did
not reproduce the hang; its cause remains unknown. The reducer now also requires
clean client/worker exit records and absence of an acquisition failure record.
Only post-endpoint teardown diagnostics were added to the execution harness;
no runtime optimization or timing endpoint was changed in response to the hang.
Re-run CPU checks and all-configuration qualification, then allow **one** fresh
instrumented v2 timing campaign under the same frozen matrix. Do not pool v1
or diagnostic timings; a further acquisition failure stops this bounded attempt.

**Completed v2 outcome:** fresh qualification passes 432/432 cases across nine
configurations, with 72/72 row mutations rejected. The single permitted fresh
timing campaign completes all 27 acquisitions: 405 measured episodes plus 81
warmups, 486/486 independently checked, 216/216 row mutations rejected. The full
matrix, clean process exits and identical matched OPT block layouts pass. Guards
detect no foreign GPU process or surviving context. All 164 CPU tests, the 191
focused per-file regressions and the existing 13-obligation KV workflow pass;
these are scoped/partly overlapping gates, not a full-repository suite claim.
The earlier teardown timeout remains unexplained, preserved and excluded. A clean
replacement does not establish universal shutdown reliability.

**Cost and interpretation:** three-block geomeans of complete-episode ratios:

| Zero-based OPT cut | Legacy Djinn / retained stepwise | Matched Djinn / retained stepwise | Matched Djinn / retained bundled |
|---|---:|---:|---:|
| 15 | 1.21877 | 1.00543 | 1.00605 |
| 27 | 1.17588 | 1.02016 | 1.01960 |
| 39 | 1.19843 | 1.02747 | 1.02377 |

This materially weakens the earlier broad framework-cost objection: most of the
gap came from placement policy. It does not show pure RPC overhead, a latency
win, an unmodified-SOTA comparison, or automatically acceptable service cost.
The matched configuration uses 37 GiB for Text/ring and 0.90/0.075/0.025 segment
ratios, versus legacy 0.80/0.15/0.05: more weight residency leaves less headroom
for other state. This trade-off is qualified only on the declared small-state
operation. No cross-pressure benefit follows.

GPT-2 peak live allocation falls from 21.255571 to 0.528989 GiB with the fixed
cap; the control uses 0.258787 GiB. Its sized complete-cost ratios remain
2.569–2.817 versus stepwise and 2.733–2.860 versus bundled, with substantial block
variation. Keep the footprint result; do not promote a small-model speedup or a
memory advantage over the control. The late OPT recompute/retained ratio remains
1.40745, alongside directly observed traffic reduction available to both systems.

**Next, from the plan:** freeze this qualified implementation and stop ring tuning.
Recommend retaining the bounded reusable-continuation/region/lifetime architecture
at the observed oversized cost, not restoring the old abstract. Owners now select
whether that architectural/C3 argument is the resubmission core and which principal
contrast merits promotion. If selected, predeclare acceptance/precision and at
least five fresh confirmation blocks; address applicable incumbent composition
and legitimate intervention batching for any superiority claim. E5, R9-6, cloud
purchase and manuscript promotion are not automatically opened by this packet.

Full numbers, block ranges, policy trade-offs and failed-attempt history:
`OSDI_Evaluation/resubmission_continuation/RESULTS_R9E_20260907.md`.
Numerical authority: `artifacts/resubmission/20260907_r9e_pilot_audit_v2/summary.json`.

### 14.16 R9-D — comparison and differentiation, authorized 2026-09-07

Owner instruction: "let's work on paper at the end. work on next work comparison
and differentiation". Manuscript work is deferred. Execute the closest-composition
and legitimate batching prerequisite, not another ring optimization or application
search. Pre-edit source is preserved in `20260907_r9d_preintegration_v1`.
Runtime and existing frozen R9/R9-E captures remain unchanged.

1. Qualify three independent intervention copies executed as **one actual batch**,
   using the same GPT-2/OPT fixtures and every selected cut. Observe block execution,
   batch geometry, immutability, outputs and actual weight transfers. Compare with
   an independently implemented full-forward batched intervention, not a copied
   suffix loop. Separately characterize batch-one versus batch-three numerics;
   do not relax the old exact oracle or silently claim an equivalent trace.
2. Qualify actual NNsight skip/intervention plus offload in an existing isolated
   environment, first small/resident then oversized. Record actual executed blocks
   and materialized weights: a skip API does not prove avoided transfers. Keep
   within-engine correctness separate from cross-version numerical differences.
   A local composition is not NDIF's remote service; a wrapper must be named as
   added code, not passed off as an unmodified third-party lifecycle facility.
3. Only after qualification, freeze a bounded complete-operation comparison against
   the strongest qualified known-in-advance alternative. Preserve all required
   donor/capture/B/three-intervention outputs and cleanup; batching may consolidate
   the independent interventions and their intermediate phase calls. This compares
   analysis outcomes, not identical online response opportunities. Independent later
   choices cannot be invented to deny batching. No historical Djinn/FlexGen ratio
   may be reused as a paired observation.

Routine subordinate implementation/tests and sequential exclusively guarded idle-A40
checks are within this packet. Use existing environments; no installs into the
pinned environment, commits, cloud spending, external messages or production
batching change. Scope/qualification protocol is subordinate to this plan. Numerical
acceptance must precede comparative timing; if a new backend differs, characterize
and freeze independently justified criteria first. No automatic superiority,
acceptable-tax threshold, useful sharing claim or scientific acceptance follows.
The checkpoint is a differentiation assessment grounded in executed alternatives,
including negative/unsupported results and precisely what remains unmeasured.
Closure and copy-only backup are verified from their emitted manifests/receipt,
not from the presence of a prose path; independent-storage replication remains
separate from this same-disk preservation step.

**Bounded execution outcome — COMPLETE:** real NNsight 0.7.0 + Accelerate in an
existing isolated environment qualifies all 48 GPT-2 and 48 OPT case/cut rows,
including full-output exactness against the original independent reference,
actual suffix computation and offloaded weight-copy observation. A named custom
CPU-state/socket wrapper qualifies the real wire path and permits independent
cross-request continuation. This is not hosted NDIF and must not be described as
an unmodified third-party lifecycle service. The operation is not exclusive to
Djinn. Skipping resident prefix compute does not necessarily avoid weight copies;
the late OPT cut actually avoids offloaded prefix copies.

Actual three-copy batching also passes 48/48 same-checkpoint full-replay cases per
model, but none is bitwise identical to original batch-one execution. The precise
distinction matters: a full batch-three replay of the same independently captured
checkpoint agrees exactly, while a cold batch-three prefix is a different
floating-point computation. Three of 32 weak early OPT donor effects reverse sign;
late effects do not on these fixtures. Do not call the differences harmless or
exclude batching as incapable. No batched latency or numerical tolerance has been
selected. Derived traffic savings from batching are not measured speedups.

**Fixed-endpoint pilot:** 18 acquisitions, three fresh paired blocks, 270 measured
episodes plus 54 warmups. All 324 complete operations pass independent full-output,
trace, resource, process-exit and exact-matrix checks; 960/960 row mutations reject
across eight tested classes. All process guards finish uncontaminated and clean.
This measures donor/capture/B/three independent suffixes/close. B deliberately
repeats the donor's prompt as a second physical job. It is lifecycle-protocol cost,
not minimum-cost offline analysis; memoizing or omitting synthetic B and batching
the known interventions are legitimate for the latter endpoint.

| OPT cut | Djinn / NNsight + Accelerate wrapper | Djinn / capable shared-ring worker |
|---|---:|---:|
| 15 | 0.301124 | 1.001077 |
| 27 | 0.302538 | 1.015240 |
| 39 | 0.306335 | 1.020505 |

Three-block descriptive paired geomeans, not precision/acceptance claims. Actual
Djinn/control OPT layouts match. NNsight uses native auto placement, different
Python/Transformers versions and CPU-first state policy under the same declared
40-GiB live-GPU/112-GiB host-peak envelope; this is not matched placement across all
arms or pure abstraction overhead. Its peak worker+client VmHWM sum is 36.568 GiB,
versus Djinn's 96.350 GiB. That sum includes loading and is not simultaneous unique
RAM or warm-only residency. GPT-2 Djinn/NNsight ratios are 2.297–2.475 and
Djinn/shared-ring 2.840–3.339, with substantial block variation. No resident win,
best-incumbent superiority or memory advantage follows.

**What to do next:** keep the qualified runtime frozen. Resolve whether the useful
comparison endpoint is lifecycle conformance or minimum-cost known-in-advance
analysis. For an application-superiority claim, permit batching, donor reuse and
removal/memoization of synthetic B. Before timing, retain exact same-checkpoint
mechanism tests and establish a numerical/task-resolution contract using a
higher-precision reference for weak effects; report unresolved effects rather than
forcing a sign. Do not fit epsilon to the faster arm. This is the next scientific
dependency, not a mandate to choose acceptance criteria on the owner's behalf.
Any promoted principal contrast still needs fresh predeclared confirmation and
precision. No new application family, production batching, E5 demand campaign,
R9-6, cloud purchase or manuscript promotion is opened by this result.

Full record, limits and preserved failed attempts:
`OSDI_Evaluation/resubmission_continuation/RESULTS_R9D_20260907.md`.
Numerical authorities: `20260907_r9d_pilot_audit_v1/summary.json` and
`20260907_r9d_synthesis_v1/summary.json` under `artifacts/resubmission/`.
Closure: `20260907_r9d_closure_v1/closure.json`; verify its emitted copy-only
receipt in the approved backup child `r9d_20260907`, not merely this prose path.

### 14.17 Commit and execution-stage ledger — inspected 2026-09-08

The owner requested commit-to-stage tracking before further work. Git history,
source-capture status and scientific acceptance are separate columns: a completed
experiment is not necessarily committed code. Current worktree HEAD is
`3d4e6b7fb740779758253cd46df1bd323e3ab11d`; no descendant commit exists on this
branch at this inspection. No commit, push, staging, history rewrite or cleanup is
authorized merely by recording this ledger. Preserve the dirty/untracked tree.

| Actual commit(s), chronological | Historical stage / change | Present interpretation |
|---|---|---|
| `b0ddd89`, `6d370b4`, `680bfc1` | Device budgets; VMU-backed ring/wire integration; streamed-ordinal slots | Initial mechanism work, subsequently corrected; not current correctness evidence by themselves |
| `2dd6e91`, `31f4165`, `136bc01` | Density/co-tenancy records, withdrawal and unsafe-prefetch correction, controlled remeasurement/tests | Preserve superseded findings; do not resurrect the invalid aggregate-link claim |
| `66639aa`, `675bd26`, `c83f5c6`, `d1b52a5` | G1 measurement specification, honest ring backing/fallback behavior, session-arena close, slot/alignment refusal | Pre-S0 plan/mandatory-repair foundation |
| `7abe001`, `29064c1` | Restore-specific event wait; distinguish global-VMU attachment from no VMU | S0's frozen source baseline is `29064c1`, not today's readiness state |
| `e43c9c0` | S0 source/evidence inventory | Historical S0 report; its HEAD/coverage defects were corrected next |
| `f0c38d4` | S0 identity/coverage repair and withdrawn overclaims | Frozen identity versus current readiness separated |
| `f25ea88` | Owner G0 recommendations recorded | Recommendations were not invented scientific requirements |
| `3d4e6b7` (current HEAD) | Public mechanics qualification closure and stale G0 reconciliation | Committed foundation; not a commit containing subsequent N-CAP/R9 results |

| Later execution stage | Git status at this inspection | Reconstruction / stage-specific evidence |
|---|---|---|
| Capacity repairs, N-CAP/N-MEM and R6–R8 investigations | UNCOMMITTED relative to `3d4e6b7`; mixed tracked edits/new files | Respective capacity/replay/pilot records and their copied-source captures; do not attribute the whole dirty patch to R9 |
| R9-0/1 operation/reference/baseline | COMPLETE, UNCOMMITTED | `20260907_r9_scope_v1`, reference/qualification captures; §14.11 |
| R9-2 public continuation | COMPLETE, UNCOMMITTED | §14.12; new contract/executor plus bounded serializer/server/executor plumbing; captured source, not a new commit |
| R9-3/4/5 region streaming, oversized lifecycle and comparison | COMPLETE, UNCOMMITTED | `20260907_r9_345_closure_v1`: packet delta in master plan, `weight_hooks.py`, `weight_streamer.py`; tests/harnesses are also copied |
| R9-E efficiency/placement | COMPLETE, UNCOMMITTED | `20260907_r9e_closure_v1`: packet delta in plan, config, VMU, resilient handler; v1 teardown failure preserved; v2 evidence authoritative for its matrix |
| R9-D composition/batching comparison | COMPLETE, UNCOMMITTED | `20260907_r9d_closure_v1`: no runtime change; 18 pilot captures share 67 execution/protocol files; verified 66-capture backup |
| R9-F tracking and recommended follow-ups | COMPLETE, UNCOMMITTED | Pre-edit `20260907_r9f_preintegration_v1`; substages and exact audits in §14.18; `20260907_r9f_closure_v1` checks source continuity, patch preservation and copy-only custody. No runtime change |
| R9-G improved incumbent lifecycle | COMPLETE, UNCOMMITTED | §14.19; pre-edit `20260907_r9g_preintegration_v1`; qualification audit v2, pilot audit v1, synthesis v1; `20260907_r9g_closure_v1` for current source/custody checks. Evaluation-only changes, no runtime changes |
| R9-H static reuse-aware residency | COMPLETE, UNCOMMITTED | §14.20; `20260908_r9h_preintegration_v1`; qualification/pilot audits v1, synthesis v1, closure v1 and verified 46-capture copy-only receipt. Only packet runtime delta: `ring_buffer.py`; existing hook/region machinery reused. No new commit or automatic scientific acceptance |
| R9-I symmetric headroom / slot trade-off | COMPLETE WITH STATED LIMITS, UNCOMMITTED | §14.21; `RESULTS_R9I_20260908.md`; `r9i_closure_v1` verifies 62 copied captures. Repaired-source v2 qualification and full pilot pass; 10–20% improvement versus fresh Djinn control, ~8% slower than informed NN. Application acceptance remains open; complete startup GPU peak remains unestablished |
| R9-J review repairs / task-qualified head analysis | COMPLETE WITH STATED LIMITS; UNCOMMITTED | §14.22; `RESULTS_R9J_20260908.md`, `R9J_C3_REUSE_ASSESSMENT.md`, `20260908_r9j_synthesis_v1`, `20260908_r9j_closure_v1` and verified 115-capture backup. New named producer reuses the existing continuation store; final-build 194 focused CPU tests, 96 old public cases and 13 KV obligations pass. Five complete-analysis pairs are task-qualified but establish no reliable latency or C2/E5 advantage; NARROW. Not a new commit |
| R9-K adaptive screen / growing-batch prototype | COMPLETE WITH STATED LIMITS; UNCOMMITTED | §14.23; native adaptive audit v2 and wavefront audit v1. Adaptive three-head target not met; no capacity distinction. Separate native map prototype 26.47% lower latency, not a service contrast. 19 main CPU tests and one actual-NNsight CPU test pass. Closure verifies 16 copied captures and all 283 runtime Python files unchanged from R9-J |
| R9-L symmetric growing-batch service integration | COMPLETE; NARROW; 45 captures copy-verified | §14.24. Both systems qualify; twenty complete analyses pass. Descriptive within-Djinn ratio 0.92953; growing Djinn/NN 1.22996. No differentiated win |
| R9-M fused counterfactual / attribution | EXECUTED; NARROW; UNCOMMITTED | §14.25; `RESULTS_R9M_20260908.md`. 24 development maps qualify without saved deep prefixes, 960 block rows each, max error 0.0001526 nat. 71 CPU tests + 96 subtests; fresh independent raw-result review. No runtime delta or performance claim |
| R9-N highest-obstacle decision / conditional diagnostic | COMPLETE; FOUR-ARM QUALIFICATION + NINE-JOB COST AUDIT PASS; NARROW | §14.26; `RESULTS_R9N_20260908.md`: 6.25% fewer bytes and 5.18% lower observed latency versus old Djinn; candidate/NN GM 1.0044 with reversals. Retain opt-in profile, close placement round; C2/C3 value remains open |
| R9-O comparative C3 responsibility/value assessment | COMPLETE; INTERNAL REUSE ESTABLISHED, COMPARATIVE VALUE UNESTABLISHED; NARROW | §14.27; `R9O_C3_ASSESSMENT_20260908.md`; five source captures verified, existing CPU checks 23 + 2 pass, no runtime/GPU changes. Close this argument as a sufficient strong-core route; no automatic new campaign or commit |
| R9-P bounded validity and value screen | EXECUTED; P0 scoped repair complete; P1/P2 CLOSED; P3/P4 NOT SELECTED | §14.28 and R9P_WORK_RECORD.md; two runtime fixes, 144 focused CPU passes / 2 real-weight skips, actual CUDA failed-read control and repair (two each). Both candidate cards supply no consequential new comparison. Source-captured and uncommitted; NARROW, no performance/core promotion |
| R9-Q comparative composition gate | EXECUTED; CANDIDATE CLOSED; NARROW | §14.29; no consequential conflict established for per-pair residual interpolation; no new application/GPU pilot selected |
| R9-R / R9-S original-scenario fleet | QUALIFICATION COMPLETE UNDER R9-S POLICY; PRESSURE COMPARISON INCOMPLETE | §§14.30–14.31; original exact-token R9-R gate failed, preserved. R9-S qualifies 80 parked sessions and capable offload/recompute alternatives. Both pressure attempts stop on census timeouts; no ratios. R9-S copy-only closure verifies 162 captures |
| R9-T fast monitoring/workspace diagnostics | BOUNDED PILOTS EXECUTED; NARROW; NO RUNTIME DELTA | §14.32; 80-image teardown reproduces timeout without a model; one-image control passes. Two selected projection pairs reduce transient peak 79.56% and first-visit loop wall about 6%, with exact delivered outputs. 112 focused CPU tests pass; raw-data re-audit passes. Not service/capacity/novelty evidence |
| R9-U named projection service integration | ONE PUBLIC CORRECTNESS SMOKE QUALIFIED; NARROW | §14.33; 201 CPU tests passed, two gated skips; ten real calls, native-exact long outputs, G1/EOS/full-forward bypasses and physical KV lifecycle verified. Two helpers and three runtime seams; opt-in only, stricter known-floor admission. No service speedup or capacity/comparative claim |
| R9-V teardown / pressure-memory diagnostics | FOUR DIAGNOSTICS PASS; public gates remain open | §14.34; observed 40/70 GiB host reservation/drain, actual 1,879,277,568 B KV release and same-demand restore crossing; separate 469,819,392 B address reuse. 198 CPU tests + 13 subtests; no runtime edits, timeout-repair or comparative claim |
| R9-W public shutdown / generation pressure | BOUNDED EXECUTION / INDEPENDENT QUALIFICATION COMPLETE | §14.35; CPU418+17subtests, four gated skips. Actual80 host images/81 responses and terminal zero-host-reservation qualify; one public refusal→actual release→same-owner generation/continuation qualifies after CPU-only audit-schema correction. Original failures retained; custody in separate closure receipt. No comparative value claim |
| R9-6 original axes | LOCAL SWITCHING/OVERHEAD PILOTS QUALIFIED; ORIGINAL CHECKPOINT/CLOUD CELLS PENDING | §§14.41–14.46; real turnover and tiny common endpoints qualify; R9-AB/AC/AD below strengthen comparisons. Next13B adapter/input preparation; uncommitted |
| R9-AB short capable-LRU comparison / observer and mode controls | COMPLETE WITH UNFAVORABLE COST; UNCOMMITTED | §14.43;31 grouped saved-data checks,42 mutation controls,382 finalCPU tests+26 subtests; independent native outputs. Resident-hit gap remains; no runtime optimization |
| R9-AC same-worker attribution / full-forward overhead / original-model readiness | COMPLETE; UNCOMMITTED | §14.44;102 attribution and17 forward acceptance checks;115CPU+24 subtests. Both decode bodies inherit slow worker context; full-output public cost remains high. Original13B/70B inputs absent in scoped audit |
| R9-AD single200 switching pilot | COMPLETE, UNFAVORABLE COMPARISON; UNCOMMITTED | §14.45;409 saved-data checks,29CPU+40 subtests, eight additional unsealed reviewer corruption probes. Public/baseline response124.610/63.300s, hits116/150; no runtime delta. CombinedR9AC/R9AD copy-only custody receipt |
| R9-7 cloud/manuscript execution | NOT EXECUTED | Claim-specific local readiness and resource approval remain; a new C2/C3 edge is not a prerequisite |

All artifact names in this table are under `artifacts/resubmission/`. A closure
lists its packet's changed tracked patches, not the entire development history.
The source manifest includes new files excluded from `git diff`. Do not reconstruct
a stage from HEAD plus today's diff when an executed-source copy exists.

If commits are subsequently requested, partition by dependency and inspected
hunks: pre-R9 safety/identity foundation → R9 continuation contract/integration →
region scheduling → Text-cap policy → comparative tooling/tests → evidence/plan.
Several stages overlap the same files; whole-file staging can absorb unrelated
work. These are proposed commit boundaries, **not** existing commits or permission
to manufacture stage commits from mixed current files. A committed identity should
be linked to the exact qualifying capture; later corrections need new evidence.

### 14.18 R9-F — attribution, analysis alternatives and reusable architecture

**Authorization:** owner: "go ahead. first update the plan doc of what commits
are at what stage so we can track how we followed it and work on as recommended".
Execute the three reviewed bounded follow-ups after the ledger. Existing idle-A40
and CPU authority applies sequentially with guards; no subagents, installs,
production-runtime change, commits, cloud spending, new application search,
external messages or manuscript edits. Engineering decisions inside this packet
may proceed; no owner acceptance threshold or positive scientific verdict is
invented. Pre-edit source: `20260907_r9f_preintegration_v1`.

**Interpretation correction:** the R9-D NNsight composition is an independently
available-tool alternative plus disclosed glue. The shared-ring control instead
borrows Djinn's optimized engine/region API. Its near-parity measures surrounding
service cost and does not establish prior-art equivalence or absence of an engine
contribution. Neither extracting our engine nor outperforming a default offloader
proves novelty. Distinguish capability, execution cost, mechanism attribution and
cross-workflow reuse. Recorded worker RSS after episodes (~39.2/29.5 GiB for
Djinn/NNsight) also differs from loading-inclusive VmHWM sums (96.35/36.57 GiB).

#### F0 — tracking (first)

Bind actual commits and uncommitted stages as in §14.17; preserve pre-edit source.
No retroactive commit IDs. State: COMPLETE at authorization recording.

#### F1 — why does the offloaded composition differ?

1. Freeze a diagnostic factorial: native HF versus actual NNsight tracing;
   Accelerate default cache clearing versus clearing suppressed only within its
   parameter materialization; pageable/default host backing versus explicitly
   pinned backing. This is four offload policies × two frontends, not eight
   independent implementations. Use process-local, restored instrumentation;
   never modify installed package files or add an unbounded custom offloader.
2. Keep the existing pinned GPT-2/OPT checkpoints, fp16/eager/cache-off inputs,
   native auto placement with 37-GiB weight limit, and 40/112-GiB live-GPU/host
   ceilings. Native and NNsight use separate fresh processes so wrapping cannot
   contaminate the native control. Measure a complete ordinary forward returning
   full logits to host. This is a local execution diagnostic, not wire latency.
3. Before timing, verify all 16 clean inputs against the existing independent
   full-output reference, actual executed blocks, parameter-copy bytes, pin state,
   and cache-clearing behavior. Test alias preservation and instrumentation
   restoration. Correctness/resource failure stops that dependent configuration;
   preserve it, do not raise budgets or loosen the exact oracle.
4. A qualified descriptive pilot uses three fresh process blocks, one warmup and
   five source-order inputs per configuration, with predeclared order rotation.
   Copy/counter instrumentation is qualification-only. Report all factorial
   cells, interactions, raw block ranges, loading/warm resources and native/NN
   contrast. Do not explain a 3.3× difference with overlap arithmetic alone.
5. A favorable simple offload policy is a measured policy improvement, not
   unmodified stock performance. No prior R9-D ratio is pooled with local timing;
   an end-to-end claim needs a separately qualified matching endpoint.

#### F2 — numerical resolution and a cheaper analysis endpoint

1. Keep all existing 16 cases, all three cuts and donor rules; do not select only
   strong or favorable effects. Characterize native/retained batch-one versus
   actual independent-copy batches. Keep exact same-checkpoint mechanism oracles
   separate from mathematical/task equivalence across batch sizes.
2. Add a higher-precision suffix reference starting from the **same frozen fp16
   recipient/donor state**. Record actual weight/activation/output dtypes, disable
   reduced-precision matmul where appropriate, and qualify it against a native
   full-forward replay on tiny models first. This isolates suffix rounding, not
   full-model high-precision truth. Layer-at-a-time execution is allowed to stay
   within resources; it is not a performance baseline.
3. Report effects, sign reversals/zero crossings and discrepancies without fitting
   epsilon. An empirical precision envelope is a sensitivity description, not a
   certified error bound or owner-selected scientific tolerance. Weak effects may
   remain unresolved. Do not make batch-one fp16 the definition of causal truth.
4. Define the known-in-advance analysis endpoint before timing: donor creation,
   recipient capture, two donor interventions, required output differences and
   close. Permit reusing the captured identity output, and removing/memoizing
   synthetic B. Count all capture/donor work; no fictitious external wait.
   Compare serial and actual batched execution. Independently qualify each
   algorithm against its declared native replay/reference before timing; preserve
   cross-algorithm numerical differences instead of silently requiring equality.
5. If cross-algorithm task equivalence is unresolved, report separate qualified
   cost/numerical operating points, **not an equal-quality speedup**. A bounded
   three-block descriptive comparison may characterize those points; scientific
   promotion still needs owner acceptance and fresh precision/confirmation. No
   production batch API or broadly optimal analysis scheduler is implied.

#### F3 — test what the shared architecture actually reuses

Audit the incremental dependency/contract delta for the already selected KV and
continuation state uses. Reconstruct stage-specific changes from copied source,
not today's total diff. Name shared registration/identity, execution guard,
admission, phase/close and backing consumers, and separate stores/adapters.
Contrast the work needed by the named incumbent wrapper; count added responsibilities,
not just client lines or two interventions as two applications. Use existing
tests/controlled CPU calls to discriminate a bypassed common contract where
feasible. No new generic layer merely to improve this assessment. Keep existing
physical-reclamation evidence distinct from useful memory pressure; E5 is not
opened without a selected real state-demand question.

**Closure:** record F0/F1/F2/F3 separately, including partial/negative outcomes;
do not mark the packet complete on test totals alone. Preserve all attempts,
source and commands, independently audit reductions, verify unrelated patches,
copy to a fresh child of the approved same-disk backup. Update the commit ledger
with actual Git changes only; remaining uncommitted work stays labeled so.

#### R9-F execution tracker (current, not a new commit)

| Substage | Execution status | Exact evidence / next dependency |
|---|---|---|
| F0 commit/stage ledger | COMPLETE | §14.17; pre-edit `20260907_r9f_preintegration_v1`; HEAD still `3d4e6b7` |
| F1 factorial correctness | COMPLETE | `20260907_r9f1_qualification_campaign_v1`, independently reduced in `20260907_r9f1_qual_audit_v1`: 16 configurations, 256 exact full-output rows, 1,536 rejected row mutations; common placement/copy volumes and guarded execution |
| F1 descriptive timing | COMPLETE | `20260907_r9f1_pilot_campaign_v1`, `r9f1_pilot_audit_v1`, `r9f1_synthesis_v1`: 48 fresh-process arms, 240 measured + 48 warmup forwards, 1,152 rejected row mutations. OPT NNsight default 3.510 s → pinned-host-map/no-clear 1.127 s; native 3.495 s → 1.108 s. Same outputs/placement/copy volume. Local ordinary forward, not an improved lifecycle ratio. Resident placebo-policy variations make small GPT-2 contrasts inconclusive |
| F2 numerical reference | COMPLETE, conditional suffix characterization | `20260907_r9f2_precision_campaign_v1`, `r9f2_precision_audit_v1`: 96 case/cut rows, FP16 serial and batch-three reproduce prior outputs; FP32 serial/two-copy signs agree on all 192 effects, but FP16 serial itself changes some weak signs versus FP32. No full-model high-precision truth/error bound or fitted epsilon. Final CPU `r9f_cpu_v4`: 62 tests + 80 subtests; initial native OPT float64 mask-factory failure is preserved in v1 and fixed through a scoped default dtype in the tiny full-replay control |
| F2 cheaper analysis qualification | COMPLETE | `20260907_r9f2_analysis_qual_campaign_v1`, `r9f2_analysis_qual_audit_v1`: 192 full-output rows, independent two-copy native replay, executed traces, layout-derived bytes, close and source/guard checks; 1,536 rejected row mutations. Local shared-engine alternatives, donor/capture charged, identity reused, B removed. Not a public-service or NNsight comparison |
| F2 cheaper analysis cost | COMPLETE, descriptive cost/numerical points | `20260907_r9f2_analysis_pilot_campaign_v1`, `r9f2_analysis_pilot_audit_v1`, `r9f2_analysis_synthesis_v1`: 12 fresh-process arms, 180 measured + 36 warmup episodes, 1,728 rejected row mutations. OPT two-copy/serial block-ratio geomeans 0.739/0.753/0.873; one fewer suffix weight pass. First-block drift retained, especially resident GPT-2. Not an equal-quality, public-service or Djinn-versus-NNsight speedup |
| F3 incremental reuse | COMPLETE, bounded source/contract assessment | `20260907_r9f3_reuse_v2` reconstructs tracked source from saved HEAD+patch and cross-checks executed copies; missing untracked history remains unknown. Common working-copy admission bypass is rejected in `r9f3_mutation_v1`; normal tests pass in final `r9f_cpu_v4`. See `C3_REUSE_ASSESSMENT.md`. Supersedes v1's misleading empty-file substitutes. No developer-effort, unique-capability or useful-sharing claim |

All captures are under `artifacts/resubmission/`. This table tracks execution,
not author scientific acceptance. Runtime, dependency environments and Git commits
are unchanged by this follow-up packet. `20260907_r9f_closure_v1/closure.json` is
the machine-checked authority for execution-source continuity and preservation
against the pre-edit capture. Verify the emitted `BACKUP_RECEIPT.json` in the
approved same-disk backup child `r9f_20260907` before citing custody; this is not
independent-storage replication. Full findings, all six cost cells and limitations:
`OSDI_Evaluation/resubmission_continuation/RESULTS_R9F_20260907.md`.

#### Next decision after the bounded R9-F packet

The next comparative question is **the qualified improved incumbent at the same
complete operation**, not another comparison against its known-expensive default.
R9-F1's local policy result cannot be divided into R9-D's lifecycle measurements
to manufacture a new ratio. A follow-up should first carry the qualified pinned
host-map/no-clear policy into the existing named NNsight socket/state wrapper,
requalify its full independent-request lifecycle and resources, then freeze fresh
paired timings against the current Djinn endpoint. Charge both setup and warm
resources in their separate declared windows. Keep this as a new prospective
packet; R9-F does not contain that experiment or authorize a new performance claim.

Do not conflate that lifecycle question with cheapest known-in-advance analysis.
R9-F2 qualifies the latter's serial/two-copy algorithms separately and measures
their costs, but weak numerical effects still need an application-driven
resolution/acceptance rule before an equal-quality comparison. Any such rule
must precede a fresh confirmation set, not be fitted to the stable cuts in this
matrix. Retain all existing cases and negative numerical observations.

The architectural case can now name concrete shared components and specialized
adapters. It cannot yet claim lower integration effort, unique functionality or
useful multi-tenant memory pressure. E5 remains gated on a selected real demand
question; physical reclamation alone does not select it. Keep manuscript/cloud
execution deferred. The purpose of the next decision is to identify a supported
comparative claim, not to restore the old headline by excluding competent
composition or batching from the baseline.

### 14.19 R9-G — improved incumbent, same complete lifecycle (executed)

Owner authorizes the next priority, with workloads favoring Djinn's intended
strengths without violating scientific integrity. Interpret this as **select the
use case, not a deliberately weakened baseline**. Preserve the oversized retained-
state lifecycle, resident counterexample, all 16 cases and all three cuts. No new
workload selection based on measured ratios. Pre-edit capture:
`20260907_r9g_preintegration_v1`; HEAD remains `3d4e6b7`, no commit authorized.

**Question:** does Djinn retain a cost/capability edge over the R9-F1-qualified
pinned-host-map/no-clear NNsight/Accelerate composition at the same complete
lifecycle? This is not minimum-cost offline analysis or a useful-pressure result.

1. Add only evaluation glue selecting the existing qualified process-local
   policy in the actual NNsight socket/state backend. Do not change production
   runtime, installed packages, dtype, checkpoints, placement targets or oracles.
   Preserve the old default wrapper and R9-D/R9-F captures. CPU tests must verify
   full outputs, independent suffix traces, ownership/close, policy selection and
   restoration after errors; mutation checks must discriminate the new gates.
2. Compare three configurations on each model: current Djinn, improved NNsight
   request-by-request, and improved NNsight bundled. Bundling gets legitimate
   advance knowledge and is an additional lower-RPC-count lifecycle control;
   it is not independent-client interaction or a reason to force equal RPC count.
   Both retain the fixed six-output physical execution sequence. Donor/B reuse
   and intervention batching are legitimate for the separate R9-F2 analysis
   endpoint, whose numerical/task-acceptance limits remain visible.
3. Preserve GPT-2 0.5-GiB Djinn Text cap, OPT 37-GiB Djinn ring/Text cap, and
   Accelerate auto placement with a 37-GiB weight target. All arms obey 40-GiB
   live CUDA and 112-GiB summed worker/client VmHWM ceilings. This fixed-target
   policy comparison is **not** an exhaustive best placement search or perfectly
   identical allocation. No global best-incumbent/SOTA claim follows. Pinning's
   loading cost and setup/warm host counters must be reported, not omitted.
4. Requalify all 48 case/cut episodes for each configuration/model over the wire.
   Independent reduction checks all six full tensors, real inner execution,
   cleanup, resource ceilings, source/environment/placement and option binding.
   For NNsight, qualification-only observers must see pinned copies, no clearing,
   no skipped-prefix weight movement, and the previously qualified copy volume.
   Observation is absent in timed calls; do not substitute null bytes with zero.
5. Only after all six qualifications pass, freeze three process blocks, first
   five source-order cases per cut, one warmup per cut, rotating arm/cut order.
   Sequential guarded A40 execution with ongoing PID census; retain every attempt.
   Report all raw block ratios and resource windows. No favorable-run selection,
   arithmetic combination with old timing, new epsilon or automatic significance.
   A failed gate stops dependent timing until a diagnosed correction is qualified.
6. Independently recompute arithmetic, mutation-check reductions, compare executed
   source across qualifications/pilots, preserve other patches, and copy all R9-G
   evidence to a fresh child of the approved same-disk backup. Update §14.17 with
   actual execution/custody status; new files do not become fictitious Git commits.

**Boundary:** bounded CPU/evaluation integration and idle guarded A40 runs are
authorized. No production changes, installations, cloud, manuscript, staging,
commits, subagents, external messages or broader application/pressure campaign.
NARROW persists until evidence and author scientific acceptance justify a change.

| Substage | Current status | Evidence / dependency |
|---|---|---|
| G0 scope and preservation | COMPLETE | This authorization and `20260907_r9g_preintegration_v1` |
| G1 policy integration / CPU tests | COMPLETE | `20260907_r9g_cpu_nn_v1`: real NNsight outputs/policy/error restoration (two unittest methods, 12 model/cut/observer subtests); final `r9g_cpu_main_v2`: 90 focused tests, including existing continuation/region/campaign controls and readiness-schema regression. No full-repository claim |
| G2 full wire qualification | COMPLETE | `20260907_r9g_qualification_campaign_v1`, independent `r9g_qualification_audit_v2`: all six configurations, 288 complete episodes; exact full outputs, improved policy/source/placement/copy checks and clean guards. Reducer v1's readiness-schema error is preserved, not a GPU failure |
| G3 frozen paired pilot | COMPLETE | `20260907_r9g_pilot_campaign_v1`, `r9g_pilot_audit_v1`: 18 fresh-process arms, 270 measured + 54 warmup episodes, all full-output/source/guard checks pass; 2,226 rejected mutation instances. No older timings pooled |
| G4 synthesis / custody | EXECUTION COMPLETE; custody authority is the emitted receipt | `20260907_r9g_synthesis_v1` independently recomputes raw arithmetic/traffic/resources. `r9g_closure_v1/closure.json` and the approved `r9g_20260907/BACKUP_RECEIPT.json` establish verified source/patch preservation and copy-only custody; verify existence/hashes, not prose. Same disk, not independent replication |

#### R9-G result and next decision

The complete OPT lifecycle means at cuts 15/27/39 are Djinn 6.360/6.348/4.587 s,
improved NNsight stepwise 6.517/6.433/4.717 s, and bundled 6.529/6.443/4.722 s.
Djinn/stepwise paired block-ratio geomeans are 0.97594/0.98678/0.97238; versus
bundled 0.97419/0.98525/0.97139. Every paired OPT block favors Djinn, but this is
a **1.3–2.9% descriptive latency edge**, not the old approximately 3.3× default-
policy contrast, a confidence bound or a publication-significance gate.

The resident counterexample remains: Djinn/stepwise geomeans 2.768/2.800/2.849;
versus bundled 2.117/2.162/2.148, with broad block ranges. Fewer RPCs did not make
the bundled implementation faster here. The cause was not isolated; do not invent
a serialization/buffering diagnosis or discard the stronger stepwise arm.

Common budgets are not identical actual memory use: OPT peak live GPU is 37.020
GiB for Djinn versus 35.551 GiB for either incumbent, and loading-inclusive summed
worker/client host HWM is 96.356 versus about 56.74 GiB. Warm worker RSS is about
39.19 versus 28.2 GiB. These counters are not unique simultaneous RAM. Djinn also
moves **more**, not fewer, weight bytes on this layout. No Pareto/memory-capacity
advantage or causal isolation of the residual latency gap follows.

**Disposition:** improved-incumbent bring-up and the fixed-target comparison are
closed. Keep the competitive-cost result with its scope and memory tradeoffs;
do not fund unrestricted microtuning to turn a small residual into the core.
If a latency-superiority headline is retained, its minimum next control is allowing
the incumbent legitimate remaining GPU headroom / an actual matched-resource
contrast. That frontier was not searched here. Otherwise the next scientific
decision is the selected application's outcome/resolution and real state-demand
question, before any new pressure campaign. R9-F2's cheaper analysis alternatives
remain; this six-output lifecycle is not minimum-cost analysis. C3 reuse alone
does not establish useful sharing or novelty. Recommendation stays NARROW, with
manuscript/cloud execution deferred.

Full numerical record and preserved failed reducer:
`OSDI_Evaluation/resubmission_continuation/RESULTS_R9G_20260907.md`.

### 14.20 R9-H — static reuse-aware residency and informed incumbent (authorized)

The owner approved the source-grounded investigation's next bounded experiment.
The submitted draft is provenance, not a requirement to retain inferior design.
Pre-edit capture: `20260908_r9h_preintegration_v1`; HEAD remains `3d4e6b7`.

**Hypothesis:** suffix information currently selects execution/prefetch but not
permanent weight residency. Index-first allocation retains OPT layers 0–28;
cuts 15/27 skip only resident weights and avoid no H2D weight bytes. A static
tail preference may improve complete lifecycle cost by retaining frequently used
suffix weights. This is a declared PoC policy, not inferred demand, an online
scheduler, an optimal policy, useful capacity, or novel caching by itself.

**Prospective byte check, not measured performance:** exchange the first 29
resident equal-size OPT layers for the last 29, leaving non-layer residency,
payload and two slots unchanged. Episode weight bytes predict 130.94→75.81,
130.94→65.47 and 93.04→65.47 GiB at cuts 15/27/39. The incumbent gets the same
opportunity: its 30 resident layers predict 68.92/62.02/62.02 GiB under tail
placement. Do not treat self-improvement as a Djinn-versus-informed-baseline win.

1. **H0 preservation/scope:** retain the old protocol/captures. Add an opt-in
   bounded ring residency policy preserving the default. Tail exchange requires
   one homogeneous numbered layer family, equal aligned footprints and payload,
   preserves every non-layer decision and resident-layer count, and refuses
   unsupported fractional layouts before copying/binding. Do not reorder actual
   execution or registration indices, resize slots, remove completion guards,
   or alter immutable checkpoint semantics. Runtime write owner is this agent;
   scope is `djinn/backend/runtime/ring_buffer.py` plus targeted tests and packet.
2. **H1 CPU qualification:** run actual registration/hooks/region continuations
   with 1/2/3 slots, consecutive cuts and intervening full forwards. Preserve
   aliases, output oracle, ledger/non-overlap and actual byte accounting. Unknown
   policies and incompatible geometry refuse. Add negative/mutation controls
   for wrong residency, lost prefix skipping, incorrect traffic and source gates.
   Qualify the independent incumbent's explicit device map in its pinned env;
   no package install or modification. Keep all original numerical criteria.
3. **H2 actual wire qualification:** same checkpoints, 16 cases, 3 cuts, six
   complete outputs and independent references. OPT arms: Djinn registration-
   first29 and tail29 at the existing 37-GiB ring; improved NNsight stepwise
   prefix30 and tail30 (same residency cardinality), plus tail33 to exercise
   legitimate remaining headroom under the 40-GiB live-CUDA ceiling. Thirty-three
   is a prospective count: R9-G peak 35.551 GiB + three 1.148611-GiB layers is
   about 38.997 GiB; a fourth would exceed 40. This arithmetic does not guarantee
   admission. If that arm fails qualification, preserve/refuse it; do not silently
   tune down and call the original matrix complete. Explicit maps preserve
   embeddings/head/positions/final norm on GPU and record every actual mapping.
   Host HWM-sum ceiling stays 112 GiB, including load. Resident GPT-2 Djinn and
   improved stepwise incumbent remain controls. No equal-actual-memory claim:
   distinguish within-engine equal-residency attribution from common-ceiling
   cross-engine competition. No deliberately unused incumbent headroom claim.
4. **H3 bounded paired timing, only after H2 passes:** three fresh-process blocks,
   first five source-order cases per cut, one warmup/cut, prospectively rotating
   arms and cuts. Improved stepwise is selected from R9-G's already observed
   stronger implementation; the slower bundled implementation is not substituted
   to favor Djinn. R9-F2's different cheaper analysis endpoint remains disclosed.
   Static layout is installed at startup. Charge startup separately; no live
   migration is implemented or hidden. Observe copies only during qualification,
   not timing; no old/new ratios pooled. Preserve all attempts and ongoing GPU
   census under the host-performance/exclusive GPU guard. No parallel GPU jobs.
5. **H4 independent reduction/custody:** validate expected identities, exact
   resident sets and unchanged payload/slots, original outputs, actual suffix
   visits and copy-byte multisets, resource ceilings, sources and complete matrix.
   Recompute all block ratios; mutation-check positive and zero-copy cases.
   Preserve original dirty patches except scoped edits, all failed attempts,
   executed source and raw outputs in a fresh approved same-disk backup child.
   Update §14.17 and this tracker with execution status, not fictional commits.

**Decision:** if both informed systems gain similarly, report a useful shared
placement opportunity and narrow differentiation. If Djinn loses to informed
headroom use, retain the loss. Only a substantive unexplained outcome or a
specific application demand motivates further policy research. Dynamic adaptation,
new pressure workloads, a host-canonical checkpoint rewrite, precision changes,
H100/cloud, manuscript, installs, commits and subagents are outside this packet.

| Substage | Status | Evidence |
|---|---|---|
| H0 preservation / scope | COMPLETE | `20260908_r9h_preintegration_v1`, this authorization |
| H1 bounded implementation / CPU | COMPLETE | Main v2: 99 passed, 6 GPU deselected; NN v2: four tests passed; ring-regression v1: 79 passed, 7 skipped, 22 GPU deselected. Overlapping suites, not a full-repo verdict. Failed new CPU fixture v1 preserved |
| H2 wire qualification | COMPLETE | Qualification audit v1: all seven arms / 336 episodes qualified, including tail33 at 38.996 GiB. Original numerical criteria unchanged |
| H3 paired pilot | COMPLETE | Pilot audit v1: all 21 runs / 315 measured + 63 warmups qualified; all 28 qualification/pilot GPU guards clean. No retries or omitted cells |
| H4 synthesis / custody | COMPLETE | Synthesis v1; closure v1 verified current execution/dependency sources across all 28 runs, unrelated tracked patches, and 46 copied captures. Receipt exists at `r9h_20260908/BACKUP_RECEIPT.json` in the approved parent. Same disk only; no independent-storage claim |

#### R9-H findings and disposition — 2026-09-08

The declared resident exchange is real: whole-episode weight-copy GiB decrease
130.942→75.808 / 130.942→65.471 / 93.037→65.471 for Djinn at cuts 15/27/39,
with unchanged resident payload and two-slot storage. Tail29 has zero suffix
weight copies at cuts 27/39. The informed incumbent obtains the same mechanism;
tail33 has zero suffix copies at all three cuts. Full passes still transfer
their nonresident weights. These are observed copy calls/counters, not hardware
PCIe counters or an online-migration experiment.

| OPT cut | Djinn prefix29, seconds | Djinn tail29 | NN tail30 | NN tail33 |
|---|---:|---:|---:|---:|
| 15 | 6.450 | 4.329 | 3.894 | 3.071 |
| 27 | 6.346 | 3.589 | 3.482 | 2.990 |
| 39 | 4.576 | 3.995 | 3.400 | 2.906 |

These are averages of three block means for the unchanged six-output episode,
not token rates or setup-inclusive latency. Paired tail/prefix geomeans for
Djinn are 0.6701/0.5655/0.8603, **not a uniform repeatable improvement**: cut39
block means are 3.496/3.491/4.997 s, and block three is 1.0955× its prefix arm.
That block has a broad unexplained wall-time slowdown in planning, phase calls
and execution despite unchanged sources, bytes, outputs and valid guards.
No observation is dropped. Cooperative host locking and foreign-GPU census do
not certify absence of CPU interference or frequency variation; these causes
were not measured. No contamination diagnosis or fixed-cost floor is inferred.

The informed incumbent is faster in every paired OPT block/cut. Tail30 uses
35.551-GiB peak live GPU versus Djinn's 37.019; tail33 uses 38.996 under the common
40-GiB limit. Host-HWM sums including loading are at most 96.357 GiB for Djinn
tail, 55.897 for NN tail30 and 42.204 for tail33; these are per-process peak sums,
not simultaneous unique RAM. Resident GPT-2 still loses (2.394–2.658× geomeans,
with substantial block variation). Full resources, setup, raw ranges, limits and
counterexamples: `OSDI_Evaluation/resubmission_continuation/RESULTS_R9H_20260908.md`.

**Keep** the opt-in policy, original default and qualified integration. It closes
a missing use of execution information in placement without another runtime
subsystem. **Do not claim** unique caching, an intrinsic architecture win, memory
capacity, useful pressure, new C3 generality, or an optimal resource frontier.
The policy is static and declared; it does not infer a workload. Djinn's ring
remains 37 GiB; neither system's entire possible placement frontier was searched.

**Next:** stop this bounded placement campaign. The scientific decision remains
the selected application's required outcome/resolution and whether retained
interactive state is necessary against R9-F2's cheaper/batched alternatives.
This packet changes no task-quality acceptance or useful-demand selection.
If a stable latency headline is retained, predeclare a confirmation protocol
with CPU/frequency/pressure observations; do not reroll the current matrix until
its third block looks favorable. Recommendation stays NARROW; further policy
research, a new pressure workload, manuscript or cloud execution needs its own
scientific justification/authorization.

### 14.21 R9-I — symmetric headroom and staging trade-off (authorized 2026-09-08)

The owner said "go ahead improve and work on next items" after the three-lens
read-only review recommended one bounded existing-code headroom/slot experiment,
then application-value assessment. This authorizes plan/packet/test changes and
sequential idle-A40 qualification/pilot under the existing locks. Coding agent
owns routine settings and measurements; scientific acceptance remains with the
owner. No runtime rewrite, install, commit, cloud spend, new pressure workload,
or new application/precision acceptance is implied. Pre-edit capture is
`artifacts/resubmission/20260908_r9i_preintegration_v1`; HEAD remains `3d4e6b7`.

**Reason, not a reversal of R9-H:** tail placement is available to both engines.
For equal-size layers and any sequence of full and suffix forwards, visitation
frequency is nondecreasing with depth; static tail residency does not require
future-cut knowledge. Keep the informed incumbent. The current difference is
partly useful residency per allocated byte, not proof that generality must lose.
At the stable R9-H middle cut, full donor/capture/B calls consume 93.3% of episode
latency and phase/close calls about 0.9%. These are disjoint client intervals,
not a decomposition into pure DMA/kernel/RPC time. R9-H has timed trace hooks
although timed copy observers are disabled. No new resident/RPC headline here.

**I0 — prospective scope and predictions (before GPU):** four OPT-only arms:
Djinn tail29 / 37 GiB / two slots (fresh control); tail31 / 39.5 GiB / two slots;
tail32 / 39.5 GiB / one slot; informed NNsight/Accelerate tail33. All use the
same pinned inputs, all six full outputs, fp16/eager, 40-GiB peak live CUDA and
112-GiB loading-inclusive host-HWM-sum ceilings. No quantization or work removal.
No GPT-2 timing rerun: the initial configuration-only packet asks only about
oversized residency/staging. The subsequent cancellation repair is disclosed
below and requires fresh CPU and OPT wire qualification. CPU coverage does not
establish resident-GPU performance or full-repository absence of regressions.

| OPT configuration | Prospective episode copy GiB at cuts 15 / 27 / 39 |
|---|---|
| tail29, two slots, 37-GiB ring | 75.808 / 65.471 / 65.471 |
| tail31, two slots, 39.5-GiB ring | 62.025 / 58.579 / 58.579 |
| tail32, one slot, 39.5-GiB ring | 55.133 / 55.133 / 55.133 |
| NN tail33, existing informed placement | 51.687 / 51.687 / 51.687 |

These are predictions from sealed homogeneous layer geometry, not timings.
Two-slot tail31 requires at least 39.27396965 GiB of ring storage. One slot
saves staging memory but forfeits lookahead/overlap: faster execution is not
assumed. Merely raising the cap/ring knobs is insufficient: the handler clamps
against `(device - OS reserve - safety) * text_ratio`. The new Djinn arms use
Text/Data/Stack ratios 0.96/0.03/0.01, explicit 39.5-GiB Text/ring caps and
exact slot sizing. Record actual segment budgets. Reduced Data/Stack headroom
is a cost, not a shared-session capacity improvement. Current control retains
0.9/0.075/0.025 and 37 GiB. Qualify actual residency, not requested settings.

**I1 — CPU and measurement qualification:** reuse actual ring/region/alias tests
for 1/2/3 slots, including prefetch hazards and wrong-slot mutation controls.
Generalize the layout reducer to explicit expected ring/slot settings while
preserving R9-H defaults and tests. Independently derive whole-block traffic
from the old sealed geometry; check actual slot reserve, resident bytes, padding,
copy completions, exact outputs, close and matrix/source gates. Add tests for
wrong capacity, one-slot mutation, missing arms and telemetry clock coverage.
Keep the installed independent incumbent/environment unchanged.

Add optional same-policy acquisition telemetry: monotonic timestamps, CPU load,
pressure/counters/frequency, owned worker/process scheduling counters and sampled
GPU clocks/utilization. Record unsupported observations/errors explicitly; no
claim of complete host isolation or an automatic contamination diagnosis. These
observations run in all new arms, not in only the slower engine, and never
justify filtering a run. Timed copy observers remain disabled; trace hooks
remain disclosed. A hook-on/off attribution experiment is deferred because no
millisecond-level runtime/RPC claim is sought here.

**I2 — independent wire qualification before pilot:** four fresh workers, each
all 16 cases × cuts 15/27/39. All six outputs compared to the existing independent
reference, unchanged exact criterion. Verify full→suffix→full transitions,
unchanged original checkpoints, actual resident layers and copy multisets,
both closes, budgets, source identity and no competing GPU process. A failed
arm is retained and stops the dependent pilot; no silent cap/count fallback or
tolerance change. Fixing an acquisition/reducer defect is a separately captured
attempt, not replacement evidence.

**I3 — descriptive paired pilot:** only after I2 independently passes, run three
fresh-process blocks of all four arms, same five source-order cases per cut,
one warmup per cut, prospectively rotated arm/cut order. Freeze command list
and exact source/dependency identities. Retain every slow block and refusal;
report block means/ratios and raw ranges, not significance or stable tail claims.
No historical R9-H timings pooled with this new telemetry/configuration packet.
This is 12 timed arms, 180 measured + 36 warmup episodes, after 192 qualification
episodes. Stop after this matrix; an unfavorable result does not authorize
finer staging, automatic ratio tuning, new slots or another round of cases.

**I4 — reduction, custody and decision:** reconstruct all qualified traffic and
latency/resource rows; state whether extra residency reduced movement and whether
that outweighed lost overlap. Preserve prior evidence and all failed attempts;
copy/verify fresh artifacts under the existing approved same-disk backup parent.
Update this tracker and §14.17 with actual execution, not invented commits.
If source changes are needed during qualification, re-establish a common executed
source before timing. Do not claim either system's universal optimal frontier.

**I5 — application-value handoff after the bounded experiment:** revisit R9-F2's
existing cheaper analysis and precision records. A known-in-advance task may
remove duplicate B/identity work and batch; a later human decision can preclude
advance batching but does not preclude the incumbent's retained CPU checkpoint.
Identify the required scientific output/resolution and existing falsifiers.
Routine code/read-only assessment may proceed; selecting a new scientific
acceptance rule or artificial state-pressure distribution needs an explicit
owner decision. No performance improvement from I3 supplies that acceptance.

| Substage | Status | Evidence |
|---|---|---|
| I0 preservation / prospective scope | COMPLETE | Pre-edit capture; `headroom_protocol.json`: four OPT arms, fixed original inputs and gates; command freeze before execution |
| I1 CPU / measurement gates | COMPLETE after repair | `20260908_r9i_cpu_main_v3`: 98 passed, 4 GPU-gated skips, 3 deselected; `cpu_nn_v2`: four tests in pinned incumbent env. Actual slot-overwrite, geometry/capacity/matrix/telemetry and cancellation mutations discriminate. Prior test-import failure and two pre-fix cancellation failures preserved |
| I2 full wire qualification | COMPLETE on repaired source | `20260908_r9i_qualification_audit_v2`: all four arms / 192 episodes pass independent original-output, actual-residency/copy, budget, telemetry-coverage, source and guard gates. Both 39.5-GiB settings actually admit 31/32 layers; all workers exit cleanly. Pre-repair v1 remains separate historical evidence |
| I3 paired pilot | COMPLETE on v2 | `20260908_r9i_pilot_audit_v2`: all 12 arms; 180 measured + 36 warmups; original cases/order and exact outputs. v1 remains stopped and unpooled |
| I4 reduction / custody | COMPLETE WITH COVERAGE LIMIT | `synthesis_v3` corrects v2's GPU-peak labeling; `observations_v2` checks all six saved operation peaks plus samples, all under 40 GiB. Complete startup GPU peak remains unestablished. `r9i_closure_v1` verifies 62 copy-only captures under the approved same-disk backup child; no independent-storage replication |
| I5 application-value assessment | ASSESSMENT COMPLETE; OWNER SCIENTIFIC SELECTION OPEN | `application_value_v1`: same top signed-effect cut in 32/32 decisions per model, but all choose the deepest cut. Eight assessment/reduction tests pass. No new quality threshold, task acceptance or confirmation cohort selected |

#### R9-I interrupted attempt and necessary cancellation repair

The initial configuration-only assumption did not survive execution. Pilot v1
stopped at command 5 (zero-based) after all 18 client episodes passed, because
the worker failed to exit in 60 s. The GPU guard recorded no foreign process and
left no GPU context. The producer's local `qualified` flag does not qualify this
acquisition; preserve the failed capture and incomplete campaign, and pool none
of their timings into a replacement. The agent's interim "six completed" update
was premature: five acquisitions completed cleanly, not six.

The saved asyncio stack identifies `server.stop()` waiting for the lease-cleanup
task, which is already cancelling but continues sleeping in its loop. Inspection
found the pinned Python 3.11.0 `wait_for` returning a completed acquisition even
after caller cancellation (CPython issue 86296). `r9i_cancel_before_v1` reproduces
this deterministically on the real GPU guard and actual lease-cleanup loop:
two regression tests fail while five prior/other checks pass. This reproduces a
mechanism matching the captured hang, not a recording of the original sub-tick
schedule. The historical R9-E shutdown failure remains historical evidence; its
exact cause is not retroactively proved by this reproduction.

As a necessary bounded correctness repair within the owner's implementation
request, scope now additionally includes **only the acquisition helper in
`djinn/server/gpu_serialization.py`**, its CPU tests, and dependent requalification.
Use `asyncio.wait` plus explicit cancellation/join of an abandoned acquisition;
release only if that acquisition actually obtained the lock. Preserve the typed
queue deadline, do not time-limit an admitted execution body, do not release
another holder's lock, retain all GPU completion guards and do not upgrade Python.
This is a disclosed runtime change, not a hidden configuration-only claim or a
general cancellation/teardown guarantee. A reverting mutation must reproduce the
failure. Increasing the shutdown timeout or disabling the cleanup worker is not
the repair.

After fresh CPU gates, freeze **one v2 replacement**: all four wire qualifications
and the complete original 12-arm pilot, same settings/cases/oracle/order/ceilings,
new capture names and common repaired execution source. Do not reuse v1 timings
or silently resume its missing cells. A further acquisition failure stops this
replacement. Record v1 and v2 independently; custody includes failed attempts.
No speedup is attributed to the cancellation repair without its own experiment.

#### R9-I outcome, limits and next action

The complete replacement ran successfully: four independently audited qualification
arms and twelve timing arms, with no further acquisition failure. Focused CPU
gates: 98 passed (four GPU-gated skips, three deselections), four tests in the
incumbent environment, and eight assessment/reduction tests. This is not a
full-repository or arbitrary-concurrency qualification.

| Configuration | Episode seconds, cuts 15 / 27 / 39 | Qualified copy GiB, same cuts |
|---|---|---|
| Djinn tail29 / two slots / 37 GiB | 4.145 / 3.585 / 3.496 | 75.808 / 65.471 / 65.471 |
| Djinn tail31 / two slots / 39.5 GiB | 3.526 / 3.281 / 3.194 | 62.025 / 58.579 / 58.579 |
| Djinn tail32 / one slot / 39.5 GiB | 3.315 / 3.236 / 3.144 | 55.133 / 55.133 / 55.133 |
| Informed NNsight/Accelerate tail33 | 3.069 / 2.989 / 2.905 | 51.687 / 51.687 / 51.687 |

Each timing is the arithmetic mean of three block means. Paired geomeans for
Djinn32-one / fresh Djinn29 are 0.7998 / 0.9026 / 0.8994; versus NN33 they are
1.0801 / 1.0828 / 1.0822. All nine block/cut orderings agree. These are descriptive
bounded comparisons, not significance, universal optimality or application goodput.
NN33 still has one more resident layer. Djinn moves 6.67% more weight bytes
than NN, using NN's 51.687-GiB total as the denominator.

**Memory correction, not a hidden gate relaxation:** the original reducer read
only the row-end CUDA peak. Djinn resets that counter per request; earlier
requests' peaks must be recovered from all six saved events. `observations_v2`
does this for both qualification and pilot, includes available lifecycle allocation
samples, and rejects an over-budget earlier request even if the last request is
small. Observed maxima become 37.0203 / 39.5211 / 39.5201 GiB for the three Djinn
profiles and 38.9964 for NN. All remain below the declared 40-GiB ceiling.
Brief Djinn registration/between-request transients are not exhaustively observed.
No complete loading-time GPU-peak or exhaustive common-budget-frontier claim is
authorized by this packet. Original v2 synthesis is retained; v3 corrects its
resource labeling without altering acquisitions or latency arithmetic.

The larger ring's actual Text/Data/Stack budgets are 39.5 / 1.274 / 0.425 GiB,
versus 37 / 3.184 / 1.061 GiB in the control. Loading-inclusive host-HWM sums are
at most 96.356 / 92.351 / 90.355 GiB for Djinn29/31/32-one and 42.202 for NN;
they are not simultaneous unique host RAM. More useful residency is a trade-off,
not a private-state capacity win. The one-slot setting is best among these tested
profiles, not a global default or a reason to remove prefetch everywhere.

**I5 result:** old R9-F2 sign instability does not automatically disqualify a
coarse ranking task. Across all six precision/algorithm variants, the largest
signed donor-name effect selects the same cut in 32/32 case-update decisions per
model. Full ranking agrees in only 28/32 GPT-2 and 27/32 OPT decisions. Every top
choice is the deepest tested cut (9 / 39); this remains development-fixture
evidence, not useful localization or fresh confirmation. Pairwise fixture-name
preference is 16/16 in both clean/corrupt inputs for each model, but OPT full-
vocabulary top-1 matches that name in 11/16 clean and 5/16 corrupted inputs.
Investigating wrong model behavior can itself be legitimate; no perfect-accuracy
requirement is invented. Scientific acceptance remains null.

**Do next:** retain the qualified opt-in profiles and cancellation repair; stop
this staging matrix. Resolve the analyst's required conclusion, resolution and
whether later choices are genuinely unknown. Before an application comparison,
account for R9-F2's identity reuse/B removal/batching and the newly identified,
unmeasured possibilities of prefix-only donor work and shared multi-cut capture.
Do not sum redundant per-cut episodes and call that the minimum application cost.
These alternatives apply to both capable services; no baseline is weakened.
Fresh confirmation cases follow the scientific selection, not the present wins.
If a strict startup-memory frontier is needed, add pre-reset peak coverage at
that next claim-driven run; this is a measurement obligation, not a new contribution.
No further runtime subsystem, manuscript or cloud campaign is authorized by this
result alone. Recommendation stays NARROW.

Full measurements, failed attempts and source/capture references:
`OSDI_Evaluation/resubmission_continuation/RESULTS_R9I_20260908.md`.
Application reasoning and legal alternatives:
`OSDI_Evaluation/resubmission_continuation/APPLICATION_VALUE_ASSESSMENT_20260908.md`.

**Custody:** `artifacts/resubmission/20260908_r9i_closure_v1` verifies only the
master plan and `djinn/server/gpu_serialization.py` changed among tracked patches
relative to preintegration; all other tracked patches are preserved. Sixty-two
captures, including both GPU-log sets and the failed/partial v1 campaign, were
copied and verified at
`/home/anna_yoon/djinn_evidence_backup_20260905T220838Z/r9i_20260908/BACKUP_RECEIPT.json`.
Originals remain in place. `finalize_residency.py` preserves the final factual
tracker update separately and records `FINAL_RECORD_RECEIPT.json`; it permits no
new runtime change. Same-disk protection is not independent-storage replication.

### 14.22 R9-J — review repairs and application-value decision (2026-09-08)

**Authority:** the owner said "go ahead work on them" and explicitly delegated
decisions needed to build a strong resubmission implementation. This authorizes
bounded runtime/evaluation changes, CPU tests and sequential guarded idle-A40
experiments below. The agent selects and records scientific criteria prospectively
on the owner's behalf. It does not authorize fabricated wins, weakening baselines,
cloud purchases, external messages, commits, unrelated cleanup or manuscript
submission. A negative screen is a decision, not permission to keep changing cases
until one succeeds. Pre-edit source: `20260908_r9j_preintegration_v1`; HEAD is
`3d4e6b7` plus preserved tracked/untracked work.

**J0 — repair the two independently reproduced review defects.**

- GPU-queue deadline followed by caller cancellation during acquisition cleanup
  must terminate as cancellation, not `GpuQueueRejected`. Join the acquisition
  without losing later cancellation; release only a lock acquired by that task.
  Cover the actual lease-cleanup loop, timeout-only, repeated cancellation and
  holder ownership. Preserve the queue-only deadline and issued-CUDA completion.
- Apply all-operation GPU-peak checks in acquisition and independent qualification,
  not only final supplemental analysis. A donor peak over the ceiling with a small
  last-request peak must reject before a dependent pilot. Missing/invalid samples
  must not become zero. Historical captures remain unchanged; current recorded
  peaks still fit. Complete startup peak requires observation before resets in
  any new claim-bearing acquisition; do not invent it for old captures.
- Re-run focused CPU tests and relevant public qualification, not a new staging
  matrix. Preserve original failures and source identity before and after repair.

**J1 — selected scientific question, reference first.**

Use a bounded **attention-head patching study of entity binding** on resident
GPT-2 before expanding the public interface or loading OPT. This is a controlled
IOI-shaped application, not a claim to reproduce the entire published IOI circuit
or discover a new ML method. The operation patches selected head outputs at the
prediction position, before the attention output projection, then completes the
model. It is richer than replacing the entire final residual vector and allows
component-specific controls. At authorization the public contract did not support
it; the subsequent named extension is recorded in the execution table below.

Freeze disjoint development and confirmation name/template cohorts before model
execution. Measure all heads on development, select a fixed small set from that
cohort only, then test its donor-directed effect against identity, fixed random
and deepest-layer controls on every confirmation case. Keep native task failures;
do not select only successful names or change the cohorts after seeing results.
The subordinate `head_patching_protocol.json` will specify exact cases, selector,
effect scale and numerical/unresolved handling before the first run. A useful
effect alone does not prove necessity, completeness or a causal circuit.

The application endpoint is the complete development map plus confirmation of
the selected set, including initial donor/recipient work and cleanup. All known
interventions may share captures and batch; both implementations may return only
required scores. Any required clean logits must still be computed (early-stop
donor work is not legal when that output is needed). No synthetic B, fake wait or
gratuitous checkpoint cohort is charged as useful work.

**J2 — conditional minimum integration and capable comparison.**

If J1 establishes a nontrivial, numerically resolved conclusion, add only the
needed named GPT-2 operation through Djinn's existing owner/version/store/guard/
region path. Keep immutable originals and charge working copies. Qualify against
an independently implemented full-forward intervention, including batched modes
at their own numerical contract. Give the actual NNsight/Accelerate composition
the same shared captures, output reductions, batching and state-retention choices.
Run the complete resident analysis first; qualify OPT only if its application
screen and the bounded adapter both pass. A failed model screen is retained, not
repaired by changing the interpretation of success.

If useful state remains small, report it. Do not manufacture an E5 capacity win.
Avoid whole-session restoration where the operation needs one immutable checkpoint
and selective borrowing is semantically sufficient. Such an optimization needs
ownership/version/copy-completion/close tests, not a new general allocator.

**J3 — comparison, reuse and disposition.**

Freeze a descriptive three-fresh-process paired pilot only after independent
qualification. Report full analysis results, cold/warm cost, actual work, storage,
startup and execution peaks, failed/unresolved cases and best legal algorithms.
At least five fresh confirmation blocks remain required before promoting a
principal performance contrast; no optional stopping or pooled older timings.
Requalify existing KV behavior on the combined build and update the concrete C3
shared/specialized responsibility map. A mixed generation/analysis workload is
conditional on an actual useful state-demand question, not required to inflate
feature count. Keep NNsight informed; a framework result may be valuable without
winning every latency point, but must purchase demonstrated reuse/capability.

Stop at a documented `PROCEED`, `NARROW`, or `NO_DIFFERENTIATED_RESULT` decision,
with preserved raw captures and verified copy-only backup. Do not equate an agent's
delegated scientific choice with evidence that the paper will be accepted.

| Substage | Status | Evidence / next condition |
|---|---|---|
| J0 review repairs | COMPLETE, QUALIFIED ON FINAL BUILD | Pre-fix `review_regressions_before_v1`: 10 fail / 7 pass; repaired focused set: 66 pass. Final `regressions_audit_v2`: original GPT-2 and OPT-30B 48-case qualifications each pass, exact outputs and mutations; `regressions_kv_v2`: 13/13. `final_cpu_v1`: 194 pass, two optional real-weight tests skipped. Explicit registration precision preserves the default fp16 behavior on this matrix; not a full-repository no-regression claim |
| J1 independent application screen | COMPLETE, PASS WITH BOUNDED SCOPE | `head_screen_audit_v1`: independently reconstructed 24 development + 24 confirmation cases; seven evidence mutations reject. Selected zero-based heads (8,10), (8,6), (7,9). Held-out mean effect 6.8471 nat versus 0.1410 deepest and −0.0038 random; 24/24 exceed 0.5 nat. Native clean task 48/48, corrupt 47/48; no failed case removed. Not a new/full causal circuit |
| J2 bounded public integration | COMPLETE, FINAL PROFILE QUALIFIED | Existing store/owner/version/guard/region/close machinery, new named head capture/resume producer and shared suffix batching. `head_qualification_audit_v1` qualifies fp16; v2 qualifies fp32; v3 qualifies final fp32/0.5-GiB Text with device-retaining NN. Two cases × two schedules × two actual services, exact within-engine score references, observed Djinn parking/selective restoration/close; 20 evidence mutations reject in each audit. Still resident GPT-2, not an OPT head-analysis result |
| J3 complete comparison / reuse | COMPLETE: NARROW | Failed fp16 schedule screen retained. `schedule_audit_v2` selects all-head batching for both arms; `pilot_audit_v1` validates three pairs; unpooled `confirmation_audit_v1` validates five final-profile pairs and rejects 60 evidence mutations. Concrete C3 map and `synthesis_v1` complete. `closure_v1` verifies 115 copied captures and unrelated tracked-patch preservation. No reliable Djinn latency or C2/E5 advantage |

**Execution corrections and delegated choices, before full application timing.**

- The first real-service launcher stopped on a TIME_WAIT/preflight mismatch. The
  preflight now uses the same socket-reuse behavior as the services; the failed
  capture remains intact. The independent NN CPU test caught mixed-layer trace
  requests issued out of model order; sorted provider order fixes it.
- `head_service_protocol.json` defines layer-wise 12-way and all-head 144-way
  schedules, a two-development-case/three-block selection screen, and a common
  4-GiB live PyTorch / 16-GiB summed process-HWM ceiling. These are prospective
  experiment limits, not customer requirements. Known captures and independent
  patches may be reused/batched; NN gets a one-request per-case wrapper.
- Qualification deliberately retains extra prefixes to test selective restore.
  Timed analysis captures only prefixes actually needed by its known batches.
  No artificial B/wait/COMPUTE work is charged, and timed block-visit hooks are off.
- Both fp16 schedules exceeded the frozen 0.05-nat effect resolution on the first
  two development cases: maximum errors 0.0741043 (layer) and 0.0698090 (all).
  Correct within-engine execution therefore did **not** qualify scientific
  precision. No tolerance was widened and no confirmation service case was used
  to tune this decision. The controlled resident study moves to fp32, with the
  same 4-GiB common ceiling and an explicit fixed worker-registration precision.
  Default registration behavior remains unchanged; the ghost client's dtype is
  still not treated as an honored request. The initial fp32 Text arena was a
  conservative 1 GiB, not a demonstrated minimum. A subsequent source check
  corrects the initial rationale: `ModelCacheV23.register_model` chooses streaming
  against available device memory, not this Text cap. Do not claim that 1 GiB was
  necessary to avoid streaming. Original OPT/fp16 claims stay separate.
- Inherited CPU-only NN retention was inappropriate when this immediate-use
  resident task has free GPU space. The revised baseline may retain its needed
  activations on device, still under the same ceiling. Preserve the CPU variant;
  it is not the strongest comparison and its measured times are not "contaminated."

**J3 pilot disposition and one bounded resource correction.** The fp32/device-
retention schedule audit (`schedule_audit_v2`) passes; both arms choose one
144-way development batch. `pilot_audit_v1` independently validates all six
complete 48-case analyses and all 36 evidence mutations. Both arms select the
same heads and reach the same held-out task conclusion. Djinn/NN paired latency
ratios are 1.0683 / 1.0525 / 1.2707 (geomean 1.1263); no principal speedup claim.
Retained state is only 58,424–79,928 bytes per case. All-head batching needs only
the initial recipient prefix, so this is not an E5/deep-checkpoint reuse win.

Before closing the resource comparison, qualify **one** geometry-derived resident
profile: Text cap 0.5 GiB instead of the conservative 1 GiB. The observed unique
model payload is 497,759,232 bytes, below 536,870,912; a guard must verify successful
fully resident registration, identical outputs and the actual arena/allocator
peaks. No threshold change, slot sweep, precision relaxation or case change. This
removes unused arena space, not scientific novelty. If it qualifies, perform five
fresh paired complete-analysis blocks against unchanged device-retaining NN,
reporting the cost/quality result whether favorable or not. These are unpooled
confirmation measurements, not optional stopping for a win. Final default-fp16
regressions, the explicit C3 responsibility map and backup follow. The scientific
disposition remains NARROW unless a differentiated result is actually established.

**Final result and delegated disposition.** The smaller profile qualified in
`20260908_r9j_head_qualification_audit_v3`, including actual arena size and resident
execution. All ten final complete analyses (480 measured case executions) pass
task and precision gates. Maximum effect error is 0.0001221 nat at the unchanged
0.05-nat resolution; every arm/block selects the same three heads. Paired Djinn/NN
latency ratios are **1.5411 / 0.9702 / 1.5357 / 1.4097 / 1.2727**, geomean
**1.3273**. Keep the wide variation; do not pool with the initial pilot, discard
the unfavorable blocks, attribute the change to arena sizing, or claim a reliable
Djinn win. Final live PyTorch peaks are 700,345,856–702,219,264 bytes for Djinn
versus 654,803,968 for NN, under the common 4-GiB ceiling. This is not a device
memory advantage; the counter does not cover driver/non-PyTorch allocations.

`R9J_C3_REUSE_ASSESSMENT.md` traces the actual shared contract/store/version/
selective-borrow/admission/guard/close responsibilities and the specialized head
encoder/patcher. A CPU regression exercises old and new continuation producers
in one store without cross-owner damage. KV retains a separate backing path;
shared server coordination is not one physical store for all state. This is
concrete reuse evidence, not proof of automatic classification, lower developer
effort, public mixed-application concurrency, or an exclusive intervention API.

**NARROW:** retain the tested implementation and meaningful application as
supporting evidence; stop this complete-map workload as a capacity/deep-reuse
advantage candidate. Useful private state is small and its then-fastest tested strategy
does not need deep retained checkpoints. Do not expand cloud execution or restore
withdrawn abstract claims from this result. Before funding another core experiment,
justify a useful retained-state demand (rather than gratuitous pauses or states),
qualify its task/precision conclusion, and compare equally capable retention and
batching policies. No particular larger/adaptive workload is declared successful
or authorized as a win by this condition. Further slot tuning does not answer it.

Final default-precision regressions pass on the combined runtime: 48 GPT-2 cases,
48 region-streamed OPT-30B cases and 13 real-wire KV obligations. The focused CPU
suite is 194 pass / 2 optional skips; actual-NNsight isolated CPU tests also pass.
`20260908_r9j_synthesis_v1` independently assembles the disposition from the audits.
Full result: `OSDI_Evaluation/resubmission_continuation/RESULTS_R9J_20260908.md`.
`20260908_r9j_closure_v1` verifies 115 copied captures, including failed/superseded
attempts and the complete current local Python runtime. It checks unrelated
tracked-patch preservation, selected confirmation execution-source continuity and
continued checkpoint identity. Receipt exists at
`/home/anna_yoon/djinn_evidence_backup_20260905T220838Z/r9j_20260908/BACKUP_RECEIPT.json`.
This is same-disk, copy-only protection, not independent-storage replication.
Final factual tracker changes are preserved separately by the final-record helper;
no commits or pushes are implied.

### 14.23 R9-K — adaptive state-demand feasibility (authorized 2026-09-08)

**Authority and position:** the owner asked "where are we from the plan? work
next items", continuing the delegated scientific decisions. R9-0 through R9-J
have executed within their recorded scopes; C1 is supported on named operations,
but comparative C2/E5 and system-level C3 value remain open. R9-6 is optional,
not selected; R9-7 cloud/manuscript remains downstream. The next item is the
§14.22 useful-state-demand premise, not another slot/placement sweep.

**Scope:** read-only runtime inspection, new evaluation-only helpers/tests and
this tracker, one bounded native FP32 A40 feasibility run plus independent CPU
reduction. Preserve pre-edit source in `20260908_r9k_preintegration_v1`. No runtime
edits, installations, cloud spending, commits, external communication or new
application family. Existing R9-J development cases are reused explicitly as
previously observed feasibility data, not fresh held-out confirmation.

**Question:** does an adaptive intervention-selection controller create a useful
multi-wave state lifetime and a remaining resource/execution difference, once a
capable incumbent can run the same controller, retain the same tensors and batch
each wave? Adaptivity alone does not imply user/network interaction or require
one RPC per candidate. Automated circuit investigation is established prior art
([Conmy et al.](https://arxiv.org/abs/2304.14997)); this is a bounded forward-greedy
head experiment, not ACDC reproduction or a novel circuit-search method.

**K0 freeze:** `adaptive_protocol.json` records all 24 existing development cases,
all remaining heads as candidates at every step, lexicographic tie breaking,
at most three selected heads, and immediate stopping when mean clean/corrupt-gap
recovery reaches 90% with at least 0.5-nat effect on 75% of cases. Also stop on
mean increment at most 0.05 nat; do not force extra waves for state pressure.
Keep FP32 and the 0.05-nat effect resolution. Record top-two gaps at/below twice
that resolution as unresolved. These are delegated prospective feasibility
criteria, not new customer requirements or independent application validation.

**K1 native execution:** independently recompute the full candidate batch, using
R9-J's cold full-forward reference. Run the actual selected/runner-up joint sets
through serial cold forwards to check batching precision. Preserve every round's
actual score tensors, earlier choices, candidate list, stops, raw checkpoint/
donor tensors, resources and source. Cap live PyTorch allocation at 2 GiB, host
HWM at 16 GiB and run time at 1200 seconds; use the exclusive-host/GPU guard.
No service timing or measured skipped-prefix claim follows from this oracle.

**K2 independent decision:** reconstruct choices and stops from tensor values,
and derive the retained payload and dependency graph across the global selection
barrier. Compare shared-batch versus earliest-layer grouping as structural work
counterfactuals, not measured latency. No fabricated waiting/session multiplicity.
Both Djinn and NN may place/reuse/batch identically and keep the controller on
the worker. A small sufficient state payload is not a necessary-memory lower
bound; automatic all-prefix retention is not an application requirement.

Close with a concrete remaining premise and its smallest next comparison, or
`NO_SELECTED_DIFFERENCE_FOR_THIS_INSTANCE`. Multiple useful waves alone do not
authorize a new runtime adapter, pressure sweep or cloud campaign. Preserve a
negative/one-wave/unresolved outcome; do not revise the target or restrict early
candidates to manufacture deep reuse. Update the C1/C2/C3 readiness map and
verified copy-only custody. Initial authorization had no result; executed status
and the subsequent specific efficiency premise follow below.

**K3 bounded efficiency premise, selected after K1 (before its own timings):**
K1 completed three waves, stopping at its three-head cap with 77.416% recovery,
not the 90% target. Independent audit v2 reconstructs choices, checks the first
wave against the separate R9-J serial capture, and rejects ten mutations.
Keep that outcome unchanged. Its dependency graph exposes a separate possible
optimization for the already-qualified R9-J complete map: introduce each batch
row at its first intervention layer, using an original checkpoint at that layer,
then carry the growing batch through one model pass. For 144 single-head patches,
this has 936 rather than 1728 block-row evaluations, without 12 separate suffix
forwards. Counts are structural, not a predicted speedup.

Authorize one evaluation-only native prototype, tiny CPU exact-reference/visit
checks, an actual-NNsight CPU feasibility test, then one guarded five-block
paired native experiment if those pass. Reuse all 24 existing development cases
and R9-J's independent individual-patch references; keep 0.05-nat precision,
2-GiB/16-GiB reference limits, and no fresh-held-out claim. Both arms use stored
device checkpoints/donors, final-position scores and one forward; compare fixed
batch against growing batch. Include checkpoint captures in each complete map
endpoint and separately expose replay cost; do not count 12 captured prefixes
as free. Capture all visits outside timed runs. Five fixed alternating pairs;
no tuning, cloud or production integration. The new NNsight implementation gets
the same algorithm where expressible. This may be a common optimization, not
a Djinn-exclusive capability or a demonstrated service-speedup result.

**Executed K status:** K0/K1/K2/K3 experiments and copy-only custody COMPLETE. Full
record: `OSDI_Evaluation/resubmission_continuation/RESULTS_R9K_20260908.md`.

| Gate | Observed result | Interpretation |
|---|---|---|
| Adaptive task/precision | Three waves choose (8,10), (8,6), (7,9); recovery 32.06%, 55.72%, 77.42%; stop at head cap, not 90% target. Top-two gaps resolved; serial max error 0.00006104 nat | Do not change the cap/target. Previously observed development cohort, not fresh task validation; no improvement over the static selected set shown |
| Adaptive state demand | 1,880,064 bytes for all donors + initial prefixes across 24 cases; 12,828,672 for donors + every layer prefix | Actual captured payload; not a required-memory lower bound or measured GPU capacity. No selected pressure advantage |
| Growing-batch mechanics | Observed 12/24/.../144 rows through the 12 blocks versus 144 at every block: 936 versus 1728 block-row evaluations, one replay pass in both | This avoids redundant prefix rows without 12 separate suffix forwards. Captures and concatenations still cost work |
| Native map timing | Five fixed-order pairs: growing/fixed 0.73535 / 0.73615 / 0.73441 / 0.73489 / 0.73579; geomean 0.73532 | 26.47% lower latency for 24 development maps including captures. One warmed native process, not full held-out analysis, independent-process confirmation, or Djinn/NN comparison |
| Native output qualification | 48 qualification + 240 timed cases; unchanged development selection, max score-margin error 0.00010681 nat versus separate R9-J serial capture | Under unchanged 0.05-nat resolution; not bit-exact across different GEMM shapes. Seven wavefront audit mutations reject; ten adaptive audit mutations reject |
| Incumbent expressibility | Actual NNsight CPU growing-batch test matches independent cold reference and observes correct 2/3/4-row visits on a tiny mixed-patch case | It can express the same algorithm. No GPU/service qualification or exclusion of the improved baseline |
| Regression scope | 19 main CPU tests plus one actual-NNsight CPU test pass; existing runtime unchanged | Evaluation prototype, not a newly qualified production path |

**Interpretation correction:** R9-J's initial-prefix-only result was specific to
its two tested schedules. K3 demonstrates useful deep-checkpoint reuse in another
schedule for the same development map. Do not generalize the former finding to
all legal algorithms or claim that this application inherently cannot benefit
from checkpoints. The new result still supplies no useful device-pressure claim
and no superiority over equally improved NNsight. Native work/latency benefit,
public integration, comparative C2 and affordable C3 remain distinct gates.

**Decision:** close the three-head adaptive instance as
`NO_SELECTED_DIFFERENCE_FOR_THIS_INSTANCE`; retain overall paper **NARROW**;
select the concrete, symmetric R9-L integration below. Do not restart a broad
application search while this measured scheduling opportunity remains testable.

`20260908_r9k_closure_v1` verifies 16 copied captures, unchanged runtime source
(all 283 Python files against the complete R9-J source snapshot), and preservation
of unrelated tracked patches. Receipt:
`/home/anna_yoon/djinn_evidence_backup_20260905T220838Z/r9k_20260908/BACKUP_RECEIPT.json`.
Same-disk copy-only protection, not independent storage; final factual tracker
updates are preserved separately after this verified receipt. No commits or pushes.

### 14.24 R9-L — symmetric growing-batch service integration (executed)

The owner delegated scientific/engineering decisions and requested next work.
R9-K's qualified native opportunity selects this bounded next packet, not cloud
spending, manuscript acceptance or a promise of comparative superiority.

1. **L0 freeze and source ownership.** Preserve a fresh pre-edit snapshot and
   bind R9-K's native audit and actual-NNsight CPU feasibility gate. Keep GPT-2,
   fp32/eager/TF32-off, pinned revision/cohort, score endpoint, 0.05-nat scientific
   resolution, 0.5-GiB Text, common 4-GiB live PyTorch/16-GiB host ceiling, and
   device-retaining incumbent. Do not reuse R9-K native times as service evidence.
2. **L1 minimum named integration.** Add an opt-in schedule to the existing head
   continuation request, defaulting to the current fixed batch. Initially apply
   it only to the complete 144-single-head development map. Give other calls
   (joint/empty/late-start confirmation sets) the explicitly selected unchanged
   fixed policy; do not silently claim universal growing-batch support. Borrow
   each required original prefix/donor with existing owner/version checks; charge
   working copies and growing-batch concatenations, preserve originals and
   release all borrows on failure. Keep one existing execution region/GPU guard/
   completion boundary and the existing store. No new allocator, transport,
   generic graph compiler, model adapter or automatic-classification claim.
3. **L2 symmetric qualification.** Implement the same schedule in the actual NN
   comparator, including equivalent captures, device retention and legal per-case
   request bundling. Both methods may retain only the prefixes they need. Qualify
   real public execution, independently observed per-layer row counts, resource
   peaks, outputs/task selection, originals, ownership/version refusal and cleanup.
   Preserve default fixed-mode exact-reference checks; growing batches instead
   need the explicitly separate, frozen numerical comparison with the independent
   cold oracle. Never change an old exact gate to make a new batch shape pass.
   CPU tests cover malformed schedules, row order, missing prefixes, alias/original
   protection, allocation refusal, failure cleanup and old-mode compatibility.
   Requalify existing OPT/KV behavior if shared executor/guard/loader paths change.
4. **L3 full application comparison.** After qualification, prospectively freeze
   five fresh-process paired blocks covering Djinn fixed/growing and NN
   fixed/growing, with counterbalanced order. Every arm runs the entire R9-J
   development-selection-confirmation workflow and closes all owners. Report both
   within-system schedule changes and the cross-system comparison. Freeze any
   best-schedule selection using development-only data before confirmation timing;
   do not choose the favorable baseline after seeing the final contrasts. Charge
   all extra captures/state/request work; preserve NN's existing legal bundling.
   If its winning schedule differs, use that capable arm in the primary contrast.
5. **L4 decision and custody.** Reconstruct complete endpoints/quality/selection,
   keep unfavorable or unresolved cells, mutation-check reducers, record shared
   versus specialized implementation, and preserve raw/source evidence copy-only.
   Stop with PROCEED/NARROW/NO_DIFFERENTIATED_RESULT. A common 26% native optimization
   does not by itself close C2/C3 or justify H100/L4 rental. If NN remains cheaper,
   report the remaining cost without assuming it is pure RPC or weakening NN.

Current L0–L4 status: **COMPLETE**, including independent reduction and verified
copy-only custody. `20260908_r9l_closure_v1` verifies the two runtime changes,
unchanged other runtime files (283-file inventory), unrelated tracked patches,
and live source equality with qualification. **45 captures** are copy-verified at
`/home/anna_yoon/djinn_evidence_backup_20260905T220838Z/r9l_20260908/`.
The final factual tracker update is preserved separately via
`20260908_r9l_final_record_v1` and `FINAL_RECORD_RECEIPT.json`. This remains a
same-disk backup, not independent-storage replication. No commits or pushes.
Pre-edit source: `artifacts/resubmission/20260908_r9l_preintegration_v1`.
First integration: 41 CPU tests plus 2 actual-NNsight CPU tests; independent
runtime probe checked permuted rows, later allocation failure and retry. Final
focused CPU gate: 207 passed and 72 subtests passed. No full-repository claim.
Growing is limited to complete singleton maps with score endpoints; omitted
schedule and explicit fixed retain the existing path. Known working copies,
row concatenations, projection clones and score reorder use existing preflight;
kernel workspace remains measured, not analytically bounded.

Prospective L3 clarification: report all four predeclared fixed/growing within-
and cross-system contrasts over five complete blocks. **No post-hoc best-arm
selection** and no new schedule-selection campaign. All four cells must qualify.
The application reviewer identified an unimplemented alternative: carry clean
and unmodified recipient rows alongside the growing batch and fork at each
layer. Equal-geometry total block-row work can equal capture-plus-growing work;
thus useful deep checkpoints do not establish their necessity or global optimality.
This does not erase the measured native opportunity or authorize another branch
before L closes. No commit or paper-level superiority claim is made here.

Executed evidence: `OSDI_Evaluation/resubmission_continuation/RESULTS_R9L_20260908.md`.
Public qualification: `20260908_r9l_qualification_v1`, independently reduced by
`20260908_r9l_qualification_audit_v2`: four configurations, two task cases each,
28 rejecting mutations. Actual attention rows distinguish fixed 144×12 from
growing 12/24/.../144; captured values, exact restored member sets, originals,
failure frames and cleanup pass. Growing uses a separate 0.05-nat numerical gate;
fixed/confirmation retain exact complete-score qualification. Only the head
contract and head runtime changed; shared executor/guard/loader/ring/KV did not.

`20260908_r9l_application_v1` and `20260908_r9l_application_audit_v1` contain all
five four-arm blocks: 960 cases, 160 rejecting mutations, twenty distinct worker
processes, identical selected heads, preserved held-out effect/control criterion,
maximum effect error 0.0001220703 nat. Copies of actual execution sources and
input contents bind the entire campaign to qualification. An independent
stdlib reduction reproduced all endpoint ratios from raw JSON.

| Predeclared complete-analysis ratio | Geomean | Block range |
|---|---:|---:|
| Djinn growing / fixed | 0.929532 | 0.827892–1.026350 |
| NN growing / fixed | 0.907820 | 0.788508–1.068397 |
| Djinn / NN fixed | 1.201229 | 1.110116–1.389617 |
| Djinn / NN growing | 1.229959 | 0.978948–1.494971 |

These are descriptive fresh-process paired results, **not reliable small-effect
speedup claims**. Even the unchanged fixed confirmation portion varies materially.
Do not turn the 7.05% within-Djinn geomean into a causal decomposition, multiply
the native 26.47% into a service headline, or attribute the remaining gap to pure
RPC. The useful result is qualified checkpoint-fed work reduction; the incumbent
can use it too. C1/application evidence strengthens narrowly; C3 adds a consumer,
not a state family; C2 advantage remains unestablished. **NARROW**, not a restored
abstract, dishonest-history verdict, or cloud/manuscript permission.

R9-K live-report correction: its approximately 10-ms extra capture cost is across
the complete 24-case sweep, not per case. Archived original records and all raw
timings remain untouched; its 26.47% ratio is unchanged.

### 14.25 R9-M — fused counterfactual feasibility and attribution (executed)

The highest-value next question is whether the current known-ahead application
needs persistent deep prefixes at all. Do not answer by increasing model size,
adding artificial waits or withholding a legal incumbent optimization.

1. Preserve L's completed source/evidence and leave production/runtime unchanged.
   Build an evaluation-only CPU prototype carrying clean and untouched recipient
   base rows alongside intervention rows. At each layer fork recipient rows and
   patch from the clean row's current head values. Maintain logical row identity;
   return clean/corrupt scores and the same ordered singleton head map.
2. Use named tiny GPT-2, identical unpadded clean/corrupt sequence geometry, full
   unique maps and a permuted row order. Independent serial full forwards supply
   outputs; observe actual attention rows. Expected rows are
   `2 + heads*(layer+1)`, not copied metadata. The 12×12 case has 960 total
   block-row evaluations, equal to separate two captures plus 936-row replay;
   this does not predict equal latency or numerical behavior.
3. Reject malformed geometry/maps; test missing/incorrect base-row preservation
   and patch-to-result mapping. No model upgrade, new application fixture,
   changed 0.05-nat scientific resolution or runtime/service integration yet.
   A CPU pass establishes expressibility only. If it passes, predeclare one
   development-only GPU correctness/work-count check against the saved R9-J
   scientific reference before deciding whether any timing/integration is useful.
4. If the counterfactual reproduces the task without saved deep prefixes, narrow
   the necessity claim explicitly; do not call that proof of a faster service or
   a reason to delete correctly working continuation support. If it fails, trace
   a semantic/precision obstacle rather than treating one failed prototype as
   impossibility. Close after this bounded feasibility result and reassess the
   thesis; no automatic broad optimization or comparison campaign follows.
5. Any later small-effect service comparison must prospectively diagnose/control
   L's observed variation, including the unchanged confirmation component. Do
   not silently substitute longer warmups, prune slow cells, change GPU clocks,
   or extend the sample until a desirable result appears.

**2026-09-08 execution update:** the owner requested agents to address the
critical review and then a separate set to review the completed changes and
research direction. R9-M is **EXECUTED**, with the results and limits below. The
prework capture `20260908_r9m_prework_v1` preserves the prior plan, source,
tracked patch and complete runtime inventory. Three disjoint first-stage tasks
cover the evaluation-only fused prototype, source-grounded runtime attribution,
and strict reduction of the existing R9-L timing evidence. The main agent owns
integration, serialized CPU tests, any dependent bounded A40 qualification,
plan updates and custody. Fresh reviewers assess the resulting artifact after
implementation; their agreement is not a scientific acceptance gate by itself.

The last review found a descriptive endpoint gap, not an identified intrinsic
cost of generality. Executor timings are host-wall spans, not GPU kernel time;
the recorded queue field measures GPU-lock acquisition, not every queue.
Djinn and NN use different Python/Transformers implementations. Per-case RPC
counts, adapter validation, snapshot copies and allocation observation are
candidate costs, not yet measured causes. The unchanged confirmation portion
also varies substantially between processes. Preserve all L cells and its
NARROW verdict; do not pool new diagnostics into its preregistered comparison.

This packet fixes evidence/attribution gaps before speculative optimization.
Production/runtime stays unchanged. A cache, compound request or read-only
borrow optimization requires a scoped design preserving invalidation,
ownership, versions, immutability and completion, plus evidence that its cost
matters. No removal of safeguards, dependency upgrade, timing campaign,
manuscript or cloud run is authorized by this update. R9-M's purpose remains a
decision about application structure and evidence for persistence, not another
promised paper contribution.

#### R9-M result and independent review

Report: `OSDI_Evaluation/resubmission_continuation/RESULTS_R9M_20260908.md`.
An evaluation-only fused prototype now carries clean/untouched recipient rows
and introduces singleton intervention rows at their first layer. A separate CPU
serial full-forward oracle checks full tiny-model outputs, intermediate bases,
permuted mappings, actual work, immutable inputs/parameters and hook cleanup.
Named unpruned eager GPT-2 only; no saved-prefix store, new runtime API or service
integration. Intermediate copies and growing live activations still consume memory.

After CPU qualification, one source-frozen development-only A40 acquisition
completed all 24 existing cases. Every case actually executed rows
14/26/.../146, totaling 960 block-row evaluations. Independently reduced maximum
margin/effect error is 0.000152587890625 nat against the unchanged 0.05-nat gate.
All 144 saved-tensor/work-count mutations reject. This is **not full-logit
equality**, a timing comparison, lower-memory result or a fused execution of the
complete selection/held-out joint-control application. Observed peaks were
652,537,856 live GPU bytes, 1,008,730,112 reserved bytes and 1,160,278,016 host
HWM bytes, within the declared limits; no resource-pressure claim follows.

Three first-stage agents and three different second-stage reviewers worked on
disjoint implementation, attribution and review tasks. Fresh review caught and
the main agent fixed missing pruned-model refusal, missing CPU prerequisite
revalidation and incomplete guard-to-acquisition binding. Eleven invalid guard
controls reject; a twelfth valid control passes. Final focused CPU gate is
71 tests plus 96 subtests. Two reviewers independently reloaded all 24 result
tensors without importing the reducer, reproduced the error values, and verified
source/reference/guard bindings. Their agreement supports this bounded evidence,
not submission acceptance.

The attribution reducer reproduces all twenty L runs and preserves all cells.
The old/new provider CPU census has identical parameter bytes but different
operator graphs: 189/196 calls at batch 1 and 198/205 at batch 12. Counts are
neither GPU kernel time nor a faster-provider result. Exact old/new source copies
are preserved; no dependency upgrade occurred. The cause of the observed
42/60-ms and 28/43-ms confirmation modes remains unresolved. The arithmetic
executor-only ratio 1.06092 is **noncausal**, not an irreducible floor.

One newly identified fixed-resume projection clone lacks allocation-site
preflight. Outer observed/default workspace reservation and all-operation peak
checks remain. No resource violation or wrong output was reproduced. Record
this as an open narrow refusal/accounting repair before an affected future
runtime qualification, not as a completed fix or a general corruption verdict.

Primary captures: `20260908_r9m_fused_cpu_v2`, `..._frozen_v1`, `..._gpu_v1`,
`..._gpu_audit_v1`, `..._attribution_reduction_v1` and
`..._runtime_provider_sources_v1`, all under `artifacts/resubmission/`.
The failed unavailable-pytest launch in the NN environment is retained; its
four CPU tests subsequently passed with installed unittest. No install followed.
`20260908_r9m_closure_v1` verifies all 283 runtime Python files unchanged from
prework, preservation of unrelated tracked patches, and 21 copied captures at
`/home/anna_yoon/djinn_evidence_backup_20260905T220838Z/r9m_20260908/`.
`BACKUP_RECEIPT.json` records verified copies; a separate
`20260908_r9m_final_record_v1` and `FINAL_RECORD_RECEIPT.json` preserve this final
tracker update. This is same-disk copy-only protection, not independent storage.
HEAD remains `3d4e6b7`; nothing was committed and the GPU is idle.

#### Decision and next work — comparative premise before another campaign

**Close the static singleton map as a primary persistence-necessity candidate.**
It is now directly expressible at the declared task resolution without retained
deep prefixes. The larger application's barrier appears to carry only scores
and selected indices; absence of a long-lived tensor dependency there is a
code-flow inference, not a completed fused 48-case experiment. Do not generalize
this result to all external decisions, all uses of continuations, or old OSDI/UT
results. C1 remains supported; C2's useful comparative benefit and C3's relative
affordable integration value remain open. Overall disposition remains **NARROW**.

The next bounded work is a **comparative-claim decision packet**, initially
inspection/CPU-only and reusing existing later-decision/oversized operations:

1. State exactly one remaining proposed benefit and which task dependency or
   shared implemented responsibility makes it possible. No invented waits,
   duplicate state or restricted incumbent.
2. Trace that operation through Djinn and an equally informed NN worker. Both
   may retain, batch, fuse, share model weights and use legal placement.
3. Identify a testable difference in executed work, movement, live state,
   implementation overhead or incremental implementation responsibilities.
   Mathematical necessity or an algorithm unavailable to the incumbent is not
   required: an implementation-cost hypothesis may justify a bounded diagnostic.
   Distinguish API convenience from reduced work; count named adapters and
   separate KV backing honestly.
4. Specify one discriminating comparison and its losing outcome. If both systems
   have the same dependency/work/placement and only API breadth remains, stop
   that performance/capacity claim instead of launching a pressure sweep.
5. A concrete, decision-relevant hypothesis selects a bounded diagnostic; it
   need not already be proved by that diagnostic. A subsequent controlled PoC
   comparison follows the gates in §14.26. If
   the proposition is affordable reusable architecture, evaluate equivalent
   implementation responsibilities explicitly; do not relabel a latency loss.

No automatic fused production integration, expanded application search, model
upgrade, ring tuning, GPU sweep, cloud or manuscript follows. The attribution
diagnostic remains conditional: profile development-derived inputs and unchanged
qualified stacks before choosing at most one measured semantics-preserving
optimization. Better attribution can improve engineering but cannot create the
missing comparative premise. This is a research decision checkpoint, not an
invitation to keep producing successful implementation packets indefinitely.

### 14.26 R9-N — tackle the largest decision obstacle first (COMPLETE; NARROW)

**2026-09-08 prioritization revision.** The owner asked whether the plan itself
should change to prioritize the biggest obstacle. This subsection governs the
next-work ordering after M. It retains C1/C2/C3, all qualification/fairness gates
and the NARROW verdict. This edit is planning, not a completed claim decision,
runtime authorization, new experiment, or a declaration that a win is likely.
The document delta is preserved in `20260908_r9n_priority_preedit_v1` and
`20260908_r9n_priority_update_v1` under `artifacts/resubmission/`; their validation
record distinguishes this plan edit from N0/N1/N2 execution.

**Execution authorization, later 2026-09-08:** the owner requested execution of
the next items with parallel agents where useful. `20260908_r9n_prework_v1`
preserves the starting source/runtime inventory. The main agent's
`R9N_CLAIM_CARD_20260908.md` records N0 as `SELECT_BOUNDED_DIAGNOSTIC` for the
existing oversized operation's placement cost. Three disjoint agents audit the
byte layout, equivalent baseline/value, and measurement readiness. Source/raw
inspection is active; N2 and a new GPU result are not yet established. This
packet does not select the resident static-map branch or unrelated hardening.

**Prospective N2 candidate, before GPU execution:** exact resident-alias sharing
for the existing fractional ring, opt-in with unchanged historical default.
One byte-derived cap (42,682,716,160 B) is selected under the unchanged 40-GiB
whole-GPU / 112-GiB host ceilings and unchanged Data/Stack settings. CPU and
four-arm, case-0/cut-27 qualification must precede timing: original 39.5-GiB
Djinn control, derived-cap unrepaired Djinn, derived-cap exact-sharing candidate,
and unchanged informed NNsight tail33. The original interpretation of same-cap
legacy tail32 versus candidate tail33 was corrected before execution: real
registration order selects 33 legacy layers but then streams the late `lm_head`.
Keeping the original better-sized control prevents that allocator cliff from
manufacturing a favorable comparison. This is one candidate, not a cap sweep;
no GPU result or performance benefit is established yet. Exact mode refuses
unsupported full-model lifecycle operations rather than expanding this packet
into an allocator redesign; private-state park/restore remains unchanged.

**N1 closed:** `R9N_LAYOUT_AUDIT_20260908.md` and
`20260908_r9n_layout_audit_v2` reconcile 576 historical operation records and
execute the frozen partition/selector on shape-only stand-ins. Corrected CPU
gate `..._layout_cpu_v3` has four tests plus 12 rejecting mutation subtests.
The original profile's extra traffic is exactly three decoder-layer copies
(3,699,935,232 B/episode); the new-cap legacy cliff instead adds six head copies
relative to the candidate (4,324,196,352 B). Neither predicts latency. The first
schema-assumption failure and incorrect legacy-placement interpretation remain
preserved in earlier captures; they are not passing evidence. Independent
runtime review also found logical negation/conjugation view bits absent from
the candidate alias key; exact mode must refuse those views before writes.
This is being repaired and tested before any candidate GPU acquisition.

**Qualification launch and conditional cost decision:** the combined CPU gate
`20260908_r9n_combined_cpu_v1` passes 182 tests and 12 mutation subtests, with
12 CUDA-dependent skips. Frozen four-arm campaign
`20260908_r9n_qualification_v1` is running sequentially; it is not yet a PASS.
If its independent audit confirms exact outputs, the predicted transfer reduction
versus the original better-sized control, and the unchanged whole-resource gates,
select one descriptive warm-cost pilot: original Djinn, exact-alias Djinn and
unchanged NN, original case 0/cut 27, three order-balanced independent blocks,
one warmup plus one measured complete episode per fresh process. The unfavorable
new-cap legacy control diagnoses the allocator cliff but must not be the primary
performance comparator. Freeze sources, scope, endpoint and order before timing;
otherwise stop without a pilot. No p-value, application-quality or paper-acceptance
threshold is inferred from this development-cell diagnostic.

**Four-arm audit complete:** `20260908_r9n_qualification_audit_v1` passes all
four acquisitions, the exact six-output oracle, actual copy/view checks, complete
CPU/freeze/acquisition source chain and common private-state budgets. Candidate
traffic is 55,499,028,480 B/episode versus original Djinn 59,198,963,712 B
(6.25% lower), equal to NN. Candidate live-PyTorch peak is 39.7714 GiB versus
old Djinn 39.5197 and NN 38.9964; loading-inclusive host HWM sum is 88.3242 GiB
versus NN 42.0968. See `RESULTS_R9N_20260908.md` for exact scope and caveats.
The conditional cost pilot is now selected; it is not yet executed. No correctness
or byte-count result is promoted into a latency or application-value claim.

**Baseline interpretation limit, recorded before timing interpretation:** NN's
whole-layer tail33 placement is a qualified profile, not its optimized frontier.
Installed Accelerate supports finer module-level maps; one offloaded layer's
`fc1`/`fc2` payload (822,155,264 B) is below the observed remaining NN allowance
(1,077,638,144 B), assuming other peaks unchanged. This is an untested
counterfactual, not a guaranteed fit/speedup. Keep the frozen pilot unchanged and
do not call a profile-level result intrinsic or SOTA-wide superiority.

**N2 complete:** nine jobs in `20260908_r9n_pilot_campaign_v1` and independent
`20260908_r9n_timing_audit_v1` pass, with fresh CPU gate `..._final_cpu_v1`
(191 passes, 12 CUDA skips, 12 mutation subtests). Candidate/old paired latency
ratios are 0.950827 / 0.934511 / 0.959314 (GM 0.9481614645, 5.18% reduction).
Candidate/NN ratios are 0.961789 / 1.016343 / 1.036566 (GM 1.0043978248).
Retain NN's slower first block; no significance, equivalence, NN superiority or
fixed-floor fit follows. This is alias sharing **plus a larger derived ring**,
not an isolated alias-only timing effect. Maximum candidate live-PyTorch peak
is 39.7716 GiB and loading-inclusive host HWM sum 88.331–88.335 GiB versus
NN's 42.105–42.108 GiB. All raw blocks and resource costs remain visible.

**Bounded C3 responsibility/value assessment — now executed in R9-O (§14.27).**
The steps below record its scope, not an outstanding implementation queue:

1. Pin the existing pre-extension and post-extension residual/head interfaces
   from copied source snapshots; use `R9J_C3_REUSE_ASSESSMENT.md` and
   `R9N_VALUE_REVIEW_20260908.md` as starting maps, not conclusions.
2. Map the second supported consumer's implemented changes on both sides to
   the same required behavior: specialized analysis/model code separately from
   transport, identity/ownership, immutable backing, selected restore, admission,
   issue completion and cleanup. Link exercised behavior, not merely function
   names. KV has separate physical backing and must not be called the same store.
3. Admit cheap legal incumbent factoring and simpler equivalent mechanisms;
   do not demand Djinn's event/CAS internals where immutable serialized state
   suffices. Count exact-alias mode's unsupported whole-model lifecycle as a
   limitation. Do not infer developer effort from LOC or elapsed agent work.
4. Decide whether a substantial comparative reuse responsibility is established
   and useful at the measured, workload-specific cost. If not, record C3 as
   unestablished and retain the engineering improvement without promoting the
   paper. This assessment does not authorize another application search, layout
   sweep, cloud campaign or manuscript. Any new experiment needs its own bounded
   decision card and cannot inherit a win from this development timing cell.

#### What is blocking progress, in order

1. **Submission:** no demonstrated worthwhile comparative application/resource
   benefit (C2), or sufficiently substantiated affordable integration/reuse
   result (C3). More correctness passes alone cannot close this gap. Conversely,
   a theoretically exclusive algorithm is not required: better implementation
   performance or valuable reuse at measured acceptable cost can support a claim.
2. **Choosing a performance repair:** the target matters. The short resident
   head-analysis gap has unseparated host/provider costs and timing modes. The
   oversized episode already has a concrete placement/traffic difference. Do
   not treat their ratios as one bottleneck or pool their observations.
3. **Bounded validity debt:** the fixed head-resume projection clone lacks its
   allocation-site preflight. Repair before a new qualification that exercises
   that path or claims complete explicit-allocation admission. Existing outer
   reservation/peak observations remain; no demonstrated corruption requires a
   wholesale halt. This small repair must not grow into general hardening.

The experiment should address the largest **decision-relevant uncertainty**,
not simply the largest-looking timer, easiest optimization, or newest feature.
Scientific value and raw execution speed are related but separate objectives.

#### N0 — one bounded comparative-value decision, first

Use existing R9 evidence and code. Produce one claim card (approximately one
page, with links for details) in the next working session, not a new literature
review, application catalogue or infrastructure packet. Reuse the completed
responsibility maps, provider audit and counterexamples; do not repeat them.

The card must contain:

- **One operation and primary claim:** choose useful C2 resource/execution value
  or affordable C3 integration. Start with the existing later-decision/oversized
  continuation composition. If selecting an already qualified resident operation
  instead, explain which outcome makes it higher value; do not reopen the static
  map's persistence-necessity argument.
- **Actual evidence boundary:** supported inputs, useful result, source/build,
  precision, and lifecycle. OPT's correct six-output mechanism is not automatically
  an application-quality result; GPT-2's held-out task evidence does not transfer
  to OPT. If task adequacy is the decisive missing fact, a bounded qualification
  may outrank performance work. No model/application change is implicit.
- **Capable alternative:** trace the same operation through the existing informed
  NN/Accelerate worker. Give it the same retention, fusion/batching, phase
  information, model sharing and legal placement. A baseline optimization need
  not be native to its API to be scientifically legitimate; count integration
  responsibilities consistently when that is the claim.
- **Proposed benefit and uncertainty:** name a measured/code-visible mechanism,
  not just "more general." Equal model work does not establish equal implementation
  cost; equal capability does not establish equal integration burden. An unmeasured
  cost can be a hypothesis, but no speedup magnitude may be invented.
- **Decision and losing outcome:** say what one observation would justify a
  repair/comparison, what would close the candidate, and what remains out of scope.
  An outcome threshold, if used, is frozen before measurement; otherwise report
  descriptive results without a fabricated preaccepted publication threshold.

Exit is one of: `SELECT_BOUNDED_DIAGNOSTIC`, `SELECT_BOUNDED_QUALIFICATION`,
`C3_ASSESSMENT_ONLY`, or `CLOSE_CANDIDATE`. Lack of a provable algorithmic
separation is not an automatic stop; lack of a concrete, consequential question
is. No decision may claim that the paper is strong merely because this card exists.

#### N1 — targeted attribution, only if selected by N0

**First performance candidate for the existing oversized operation:** explain the
full-forward placement/traffic difference. At R9-I cut 27, donor/capture/B calls
occupy 3.001 of 3.236 seconds (92.7% of the complete Djinn episode); phase and
close calls total 30.5 ms (0.94%). Djinn tail32 moves 55.133 GiB per episode
versus NN tail33's 51.687 GiB (6.67% more), with a paired latency ratio of 1.0828.
These historical client/byte observations select an investigation, **not** a
causal decomposition or a prediction that eliminating extra bytes eliminates
the gap. Different staging/overlap and higher Djinn host memory remain relevant.

First reconcile useful resident tensors, staging, tied storage, padding/unusable
space and actual transferred bytes on the two captured layouts. Determine whether
the difference is necessary for this supported operation or avoidable in Djinn's
implementation under the same whole-device/host limits. Fixed budgets are acceptable
PoC choices, but unused reservations are not proof of intrinsically necessary cost.
Do not simply increase the ring, reduce needed private-state headroom, or promise
that matching the baseline's resident-layer count is feasible. No layout sweep.

If source/raw evidence leaves a decision-relevant cost unresolved, select one
development input and existing cut, with a prospectively fixed diagnostic matrix
and termination rule. Observe actual copies/regions, allocation ownership and
complete host/device spans. Keep loading/setup separate and use current all-operation
peak observation; R9-I's incomplete startup peak is not an exhaustive current
resource guarantee. Profiles explain costs; their timings are not headline results.

**Conditional resident/common-path branch:** if N0 instead selects its integration
or short-operation cost, use the existing R9-M attribution design. Distinguish
adapter validation, borrow/copy/preflight, materialization and request boundaries
from model/provider work; diagnose the known timing modes prospectively. Keep
qualified providers and held-out cases unchanged. Fewer requests, dispatch calls
or copies do not by themselves quantify a latency win. No new fused public API
solely to improve the retired static-map argument.

Choose one branch, not both campaigns. Scope is one diagnostic round, with any
instrumentation defect documented and repaired; no extra repetitions to select
a favorable regime. If attribution remains unresolved, record that outcome and
do not choose a production optimization by guesswork.

#### N2 — at most one consequential repair, then an explicit decision

Select a repair only when N1 identifies a concrete cost or N0 identifies bounded
validity debt on the selected path. Preserve identity, owner/version checks,
immutable originals, completion/borrow lifetimes and actual resource limits.
Use existing components; no third store, general batching engine or runtime rewrite.
If a change cannot plausibly affect the chosen endpoint or integration proposition,
defer it even if it would improve a microbenchmark. Repair tests may be tiny;
the affected public operation still needs its appropriate qualification.

Before comparative timing, freeze the endpoint, source, equal information/resources,
precision and case order, include all relevant phases and qualify both arms.
Run only the selected comparison with the plan's repetition/uncertainty rules.
No mixing historic and current latency cells, unpaired baseline ratio, or claim
that a disappeared profiler bucket equals end-to-end benefit.

If the result is not decision-relevant, close this optimization branch. If it
improves cost but C2/C3 still has no substantive claim, retain the improvement as
engineering evidence without advancing to cloud/manuscript. A C3-only route
compares implemented responsibilities and their qualified costs; LOC alone or
renaming a slowdown is insufficient. A new competing-session experiment is selected
only for a stated useful-capacity hypothesis and must meet R9-5/E5; pressure is
not itself a mechanism and need not yield a Djinn advantage.

**Not next:** more static-map feasibility, automatic fused service integration,
broad CUDA hardening, general batching/allocator work, another ring-size sweep,
new application search, historical feature-count restoration, or H100/L4 rental.
Administrative venue eligibility remains an owner-side prerequisite to submission,
not an excuse to postpone bounded code/evidence decisions or an authorization
for external contact. No new experiments are executed by this plan update.

### 14.27 R9-O — comparative reuse assessment (COMPLETE; NARROW)

**Authorization:** the owner requested the next C3 assessment with parallel
agents where efficient. Scope was existing source/history, focused CPU checks,
thought experiments and a decision. Three disjoint read-only agents inspected
Djinn integration, incumbent integration, and application/evidence value; the
main agent verified their load-bearing claims and owns the disposition. No new
application, runtime change, GPU work, dependency installation, commit, cloud
spending, manuscript or external communication followed.

Full assessment: `OSDI_Evaluation/resubmission_continuation/R9O_C3_ASSESSMENT_20260908.md`.
Starting source: `20260908_r9o_prework_v1`. `r9o_c3_source_audit.py` verifies five
complete captures and compares 20 selected source files/AST definitions across
pre-head, executed head, growing-head, placement, and assessment stages. Missing
earlier copies remain NOT_CAPTURED, never invented empty baselines. Its output
is `20260908_r9o_source_audit_v1`. The source-only inventory establishes structure,
not semantic equivalence, lower engineering effort or publication acceptance.

**Established:** the head producer reuses the same actual Record/owner lookup,
immutable PersistentStateStore, selected versioned borrow, allocation preflight,
execution-region support and close orchestration as the residual producer. The
persistent store is byte-identical through all inspected stages. A real CPU
test places both producers in the same store, closes one owner and successfully
reuses the other's originals. The head operation still adds scientific hooks,
context encoding, selected-member geometry, working-copy sizes and rollback.
KV has separate backing; two related continuation producers are not two fully
independent state families or automatic classification coverage.

**Correction to blanket reuse language:** R9-J also repaired shared GPU guard
acquisition cancellation and memory-acceptance reduction. Reuse of existing guard
interfaces is true; unchanged guard internals throughout that packet is false.
The fixed-head projection clone still lacks its allocation-site preflight. Do
not call all explicit allocations admitted or treat this source assessment as
a repair of that recorded gap. Exact-alias mode's whole-model lifecycle refusals
also remain visible; its good timing cannot stand for a broader model lifecycle.

**Comparative result:** NN currently duplicates some residual/head table and
socket plumbing, but both already implement immutable captures, independent
patches, owner lookup, selected copies, suffix skipping and completed-response
cleanup. A common immutable table/dispatcher can plausibly factor the duplication
for the same serialized fixed-model history; this has not been implemented,
timed or turned into a developer-effort estimate. Requiring Djinn-style CAS,
events or replacement semantics absent a task requirement would inflate the
incumbent burden. Conversely, the wrapper is not qualified for all Djinn fault
histories. Internal reuse is established; **substantial comparative C3 value is
UNESTABLISHED**, not experimentally proven equal or impossible.

**Application/cost boundary:** the useful head task is resident GPT-2, with
immediate reuse and no useful memory pressure. Its physical parking is deliberately
exercised in qualification, not required by the measured task. R9-M supplies a
development-map counterexample to the need for deep persistence. R9-N's separate
OPT six-output episode qualifies oversized mechanics/cost, not useful head analysis.
Combining these cells does not prove useful oversized sharing. L's head costs
and N's OPT costs remain workload/provider-specific, with observed reversals;
neither is a transferable causal abstraction tax or optimized-baseline frontier.

**Verification:** `20260908_r9o_djinn_cpu_v1` reruns the existing head producer
file (23 passed); `20260908_r9o_nn_cpu_v1` reruns actual NN CPU tests (2 passed,
including six score/patch subcases). Full logs/source copies are preserved. No
new GPU, tensor-oracle rerun, equal fault-coverage or whole-repository claim.
All 283 runtime files are unchanged from prework. L remains historical execution
evidence, not a current-N-build GPU rerun; N freshly qualifies its named OPT cell.

**Decision / next work:** close this bounded C3 assessment and the present attempt
to use it as a sufficient strong resubmission core. Retain the architecture,
qualified mechanisms, useful task, and engineering improvements; remain NARROW.
Do not automatically fund another C3 audit, layer/ring sweep, extra producer,
oversized-head bridging demonstration, pressure campaign, H100 rental or manuscript.
Further strong-core work requires a concrete new proposition: name a task-required
responsibility, a consequential comparative benefit, the capable simpler alternative,
and one discriminating observation with a losing outcome. Merely composing working
features does not meet this condition. If no such proposition is selected, choose
an explicitly narrower descriptive architecture/cost objective or stop this route;
do not promise acceptance at a different venue. This is a strategic research
decision, not unfinished routine implementation masquerading as the next packet.

Source/evidence custody is established separately by the emitted R9-O closure
receipt. Same-disk copy-only preservation is not independent-storage replication.

### 14.28 R9-P — bounded architecture/value execution and decision

**Execution outcome, 2026-09-08:** P0's scoped repairs are complete; P1/P2 close
both candidate cards as **NO_CONSEQUENTIAL_CANDIDATE / CLOSE_CANDIDATE**. No P3
prototype or P4 application pilot is selected; P5 is deferred. Remain **NARROW**.
The [work record](OSDI_Evaluation/resubmission_continuation/R9P_WORK_RECORD.md)
contains event traces, minimal-state alternatives, exact evidence and limitations.
The original specification below remains the reasoning/stop contract, not an
instruction to repeat completed screens.

- Fixed-head clone now uses the existing correctly sized allocation preflight;
  actual-hook CPU refusal/cleanup/reuse tests fail before the repair and pass
  after it. Cost is unmeasured; no general workspace bound follows.
- Ordinary forward/generation errors now finish issued execution-stream work
  before guard release. Seven CPU ordering cases fail before and pass after;
  one pre-execution no-drain control passes. A frozen tiny A40 ring qualification
  reproduces a failed request's queued read seeing the next slot occupant with
  the pre-fix-method transplant; both repaired observations preserve its bytes.
  Independent tensor reduction and five mutations discriminate the witness.
  This is not replay of an entire old build, wrong successful application
  output, public-worker qualification or generic CUDA error recovery.
- Eight focused files pass **144 tests**, with **2 real-weight EOS tests skipped**.
  The new fence file plus likely victims passes 81; victims also pass alone.
  No whole-repository no-regression claim. Failed harness attempts are preserved.
- White-box: static selection needs scores rather than persistent deep state;
  adaptive sufficient state is only 1.793–12.234 MiB and its frozen quality target
  was not met. Capable retained/batched/selected-state alternatives remain legal.
- Compiler adaptation: derived and all-buffer private sets are equal at
  634,216 B; shared R is 499,350,784 B. Existing development records and source
  identify no useful comparative capacity opportunity; generic parking does not
  migrate graph-owned D. The extra live-R check is not removed.

The P0-only [qualification protocol](OSDI_Evaluation/resubmission_continuation/r9p_protocol.json)
is not a P2/P4 application selection. The repair retains its research value as
validity work but supplies no new C2/C3 result. Stop expansion of these two bets;
do not schedule cloud/manuscript or another placement sweep from this outcome.

**Original planning decision, 2026-09-08:** keep the qualified implementation and improvements;
remain **NARROW**. The largest obstacle is an unestablished useful comparative
benefit, not lack of another ring optimization or a larger GPU. The next research
work is a bounded test of whether a task requires a consequential resource
conflict that the simpler capable alternatives handle poorly. A small known
correctness repair proceeds alongside that screen, not ahead of all scientific
work. No candidate has yet passed this new screen.

**Authority and routing:** the original update was planning-only; the owner's
subsequent execution instruction authorized this bounded packet and parallel
agents. P0/P1/P2 followed the dependency order. This section supersedes next-item
instructions in completed §§14.10–14.27, not their evidence or outcomes. Within
that authorized execution, the
delegated scope/acceptance role (§14.22) permits routine choices and prospective
gate decisions without repeatedly asking about trivial implementation details.
P3/P4 advance only after their selection/protocol gates and applicable resource
authorization are satisfied. A new application family, broader trust contract,
cloud spending, commits or external coordination is not implicit. Unknown
customer requirements must not be invented; controlled PoC objectives are valid
when explicitly selected and labeled as such.

#### Planning inputs and architecture disposition

The systems/GPU/PyTorch review is an input, not a new experimental campaign or
a panel vote establishing correctness. Preserve these distinctions:

- **Measured, existing evidence:** R9-L's useful head task has no useful memory
  pressure; R9-M's static development map has a no-deep-persistence alternative.
  R9-N's qualified exact-tail33 episode retains 229,826 B of donor/recipient
  state; its three suffix calls report zero streamed blocks. Full calls really
  stream. Thus this latest cost cell does not exercise a conflict between large
  useful private state and streamed suffixes. See
  [the captured episode](artifacts/resubmission/20260908_r9n_qualify_opt_djinn_exact_tail33_one_b0_v1/result.json).
  This does not invalidate earlier, separately qualified streamed suffixes.
- **Source and bounded CPU inspection:** the compiler-selective Tensor Process
  and native R9 continuation are different implementations. Compiler Data is
  active/inactive graph-owned state; generic persistent-store parking does not
  thereby migrate it. Native R9 does not automatically inherit the compiler's
  effect-derived partition, nor does compiler execution inherit R9 parking.
  Read [the compiler](djinn/server/compiler_selective_capsule.py),
  [runtime](djinn/server/tensor_process_runtime.py) and
  [storage graph](djinn/server/storage_graph_m0.py) before asserting composition.
- **An intentional cost, not a free optimization:** the compiler path clones
  shared R storage per execution for its live immutability check. Snapshot cost
  is not included in an `R + 2ND` ownership formula. Tensor version counters
  cannot replace this byte check: the review's BatchNorm probe changed buffer
  bytes without a version change. Preserve the
  [immutability protocol](experiments/asplos_tensor_process_a1_live_r_immutability_protocol_v1.md).
  A different functional-execution trust contract is a separate design decision,
  not deletion of an expensive assertion. Functionalization already exists in
  the compiler path; "implement functionalization" is not a fresh diagnosis.
- **History is a source of parts, not an explanation by default:** selected local
  and `ut` branch inspection did not uncover a complete hidden fast implementation
  of this composition. That is not an exhaustive claim about lost cloud disks or
  unreachable branches. Keep the current qualified slot, alias, identity, lifetime
  and oracle repairs; do not merge an old branch wholesale to restore a headline.
  The old heuristic SRG and the newer compiler effect analysis are not equivalent.
- **Correctness findings have different standing:** the fixed head-patch hook's
  clone lacks the explicit allocation preflight present in the growing hook.
  This is source-confirmed. Ordinary non-continuation exception fencing is a
  source-derived risk requiring a targeted reproduction, not established GPU
  corruption. Review/CPU observations above are not a new sealed GPU result.

| Scenario / architecture | Disposition before new implementation |
|---|---|
| Native inference with named capture/intervention/suffix adapters | Keep as the primary qualified path. Its best potential fit is useful state reused across separately required operations under actual resource contention; the current task has not established that benefit |
| Compiler-selective mutable-state adaptation | Keep as a separate, bounded alternative. First compare effect-derived Data with a competent all-mutable-buffer adapter and count R snapshots, both Data copies and workspaces. The existing all-buffers/census results constrain the opportunity; parking is not already composed |
| Static, known singleton maps or fixed suffix-only demand | Prefer the legal fused/growing-batch and informed tail-resident alternatives. Do not insist that an application retain checkpoints it does not need |
| Generic KV parking, arbitrary multi-model oversubscription, universal SRG allocation | Not the next bet. They bring prior-art or lifetime obligations without a selected new useful outcome. Keep unsupported configurations fail-closed |

**Small analytic defeater:** for equal-size physical blocks, fixed staging and
resident budgets, uniform transfer cost and suffix-to-end calls, block frequency
is `f[j] = N_full + sum(N_cut[c] for c < j)`, nondecreasing toward the output.
Keeping the deepest K blocks minimizes bytes among fixed K-block resident subsets.
More sessions, variable suffix cuts or online arrival alone do not defeat this
fixed-placement result. It is not a lower bound on every dynamic policy: changing
budgets, non-nested regions, unequal blocks, aliasing and batching change the
problem. P1 must name the relevant changed assumption, not just say "adaptive."

#### Priority and dependency order

| Priority / packet | Owner and work | Dependency | Exit / stop condition |
|---|---|---|---|
| P0 — bounded validity repair | Coding: fixed-hook allocation guard; triage the ordinary-exception fence risk | Execution request; source/ownership capture | Relevant regression tests discriminate the defect; no performance/novelty credit claimed |
| P1 — task/resource-conflict screen | Research: at most two explicit candidate cards and logic-flow traces | Existing R9-L/M/N/O evidence; can run alongside P0 without GPU | One concrete, consequential proposition selected, or close the screen |
| P2 — baseline-first attainable benefit and novelty | Research + coding: minimal-state alternatives, cost bounds and discriminating test | P1 survivor | Select one bounded prototype or qualification; otherwise NARROW/stop |
| P3 — smallest architecture change | Coding: at most one selected policy/representation prototype | P2 gate; P0 if affected path is used | Correct named mechanism, or stop; no universal runtime rewrite |
| P4 — A40 decision pilot | Coding executes; research accepts against frozen criteria | P2 protocol, relevant P0/P3 qualification, exclusive authorized GPU | Positive, negative or inconclusive comparative result; no reroll-to-win |
| P5 — confirmation, reuse and later hardware | Research + coding | P4 establishes a consequential result worth testing further | Held-out confirmation and claim-specific reuse; only then select hardware/manuscript work |

P1/P2 have higher **research priority** than broad hardening. P0 is bounded
validity work, not a prerequisite for a read-only or CPU value screen. Do not
spend a week fixing unrelated historical suite failures while the core proposition
remains empty. Parallel execution, if separately authorized, uses disjoint files;
GPU jobs remain serialized with continuous contamination checks.

#### P0 — repair the known gap; reproduce the inferred one

Read [head continuation](djinn/server/head_continuation.py),
[its tests](OSDI_Evaluation/resubmission_continuation/test_head_continuation.py),
`gpu_reservation.py`, `gpu_serialization.py` and the actual executor error path.

1. Apply the existing allocation-preflight idiom to the fixed schedule's
   `c_proj` pre-hook clone, as the growing schedule already does with phase
   `continuation_head_patch`. Compute bytes from the actual input. Preserve
   immutable retained tensors, hook removal, borrowing and issued-work completion.
   Do not relabel initial-copy bytes as total temporary/workspace peak.
2. Exercise the actual hook: permit initial copies, refuse this allocation, and
   verify that this clone is not attempted. Earlier model work may already have
   run; do not claim the entire request did no computation. Check cleanup and a
   subsequent valid resume. Cover fixed/growing success and targeted refusal;
   removing only the new guard must make a test fail. Do not test a copied loop
   or search for a string in code as a substitute for executing the branch.
3. Trace ordinary forward/generation failure after issued CUDA work but before
   slot-completion publication. Determine whether existing fences already prevent
   reuse before completion. If CPU ordering tests cannot resolve it, record one
   bounded fault-injection GPU qualification for the next authorized slot. Keep
   this **UNRESOLVED** until reproduced or discharged. If confirmed, repair the
   narrow lifetime boundary (or explicitly refuse unsafe reuse); do not disable
   the GPU guard or infer a speedup from removing synchronization.

Deliver a small patch/test record with before/after source identity and relevant
per-file results. A new runtime build needs affected public-path requalification
before new claim-bearing measurements; it does not require replaying every old
campaign. P0 may close independently of the decision to stop research on P1/P2.

#### P1 — establish a task-required conflict, not an attractive mechanism

First candidate: the existing white-box analysis family, **only if a concrete
change from the closed R9-J–O instances is identified**. A second card may inspect
the existing compiler-selective adaptation family if it supplies a genuinely
different mutable-state conflict. These are questions, not selected successful
applications. Limit this screen to two cards, not successive model/tool hunts.
A controlled PoC is sufficient; a production trace or customer SLO is not required.

Start from `head_service.py`, `head_patching_reference.py`, `adaptive_probe.py`
and the R9-L/M/N/O records under `OSDI_Evaluation/resubmission_continuation/`;
follow the production dispatch into `head_continuation.py` and the persistent
store. For the optional compiler card, use the three compiler/runtime/storage
files above. Inspect existing results first; do not rerun the closed screens.

For each card record before new timing:

1. The useful answer/update, supported model/precision and correctness or task
   quality rule. Identify why later input or a decision requires the next step;
   a decision computable inside a bundled baseline is not forced interaction.
2. An event-by-event trace of both Djinn and the capable alternative: live shared
   weights, indispensable private tensors, disposable intermediates, execution
   region, known-at-that-time information, transfers and release. Derive tensor
   bytes from source/shapes or an existing capture; label estimates as estimates.
3. The **minimal sufficient** retained state. Test fused evaluation, pruning,
   selected capture, host-resident originals, selective restoration, legal batching
   and recomputation. Withholding state must damage the task outcome or require
   charged extra work; a changed answer or cache length alone is insufficient.
4. The competing useful work and actual HBM/host constraint. Count staging,
   duplicate copies, alias groups and workspace. An idle interval shorter than
   a transfer is not alone a capacity disproof; queueing and off-device lifetime
   also matter. Conversely, admitting unused states or enlarging context solely
   to manufacture pressure is not application value.
5. One predicted comparative outcome and one result that closes the candidate.
   State exactly which assumption of the static-tail/fused/minimal-state defeaters
   no longer holds. Uncertainty is allowed; no speculative speedup is a result.

Output: a short candidate ledger plus one selected question, or
`NO_CONSEQUENTIAL_CANDIDATE`. The latter closes this bounded search and returns
to an explicitly narrower descriptive objective or a strategic stop. It does
not authorize another producer, a slower tool, a longer prompt or a cloud run.

#### P2 — make the alternative strong before making Djinn more complicated

Follow the surviving trace through the current informed NN/Accelerate worker
and a minimal explicit retained-state worker. These are composed baselines,
not a claim about stock NDIF service behavior. Start with
[the head backend](OSDI_Evaluation/resubmission_continuation/head_nnsight_backend.py),
[growing schedule](OSDI_Evaluation/resubmission_continuation/wavefront_nnsight.py)
and [residency backend](OSDI_Evaluation/resubmission_continuation/residency_nnsight_backend.py),
including their inherited implementations and matching tests. For a compiler candidate, also
read the [all-buffers result](experiments/asplos_tensor_process_ei_all_buffers_results_v1.md)
and [effect opportunity census](experiments/asplos_tensor_process_effect_opportunity_census_results_v1.md).
Retain failed and matching cases; choose neither API handicaps nor a comparator's
unnecessary allocation as the research gap.

- Give both sides the same permissible information, precision, supported
  operations, batching, CPU shadows, sharing and resource accounting. Future
  knowledge is an explicitly labeled oracle bound, not the causal baseline.
- Account separately for model compute, weight H2D, private-state H2D/D2H,
  snapshot/copy cost, serialization and RPC. `max(compute, transfer)` is an ideal
  overlap bound; a two-point fit is not proof of a fixed floor or achievable gain.
  Estimate an attainable benefit envelope before building another scheduler.
- Test the best legal fixed-tail/selected-capture/fused alternatives first. If
  their residual cost is immaterial to the selected outcome, close the candidate.
  If a small explicit worker implements the claimed outcome equally well, do not
  call interface breadth alone a C2 win.
- Separate **system differentiation** from **a portable policy contribution**.
  A genuinely new policy working equally well in NN is a portability ablation,
  not proof that the policy has no novelty. It does weaken a Djinn-only performance
  claim. Conversely, a known policy packaged behind a new endpoint is not new
  merely because its baseline lacked that endpoint.
- Check primary literature against the actual remaining proposition. Existing
  constraints include [NNsight's batching/caching/skipping example](https://nnsight.net/blog/2026/04/30/how-to-make-your-ndif-experiment-130x-faster/),
  [TokenCake](https://arxiv.org/abs/2510.18586),
  [MORI](https://arxiv.org/abs/2606.00866) and
  [Ray Direct Transport](https://docs.ray.io/en/latest/ray-core/direct-transport.html).
  These are not interchangeable systems or a verdict of universal equivalence.
  Record each relevant supported operation and the remaining distinction.

The selection record must name: primary claim (C2 outcome, C3 responsibility
reuse, or a newly selected portable-policy claim), one fixture, endpoint,
baseline arms, resource budget, quality/precision rule, decision criterion,
negative control, source inputs and work cap. Freeze them before the pilot.
A descriptive pilot may use no numerical acceptance threshold, but then cannot
report a preaccepted publication bar as passed. If task quality is unresolved,
select a bounded quality qualification first, not a performance campaign.

Exit: `SELECT_ONE_PROTOTYPE`, `SELECT_QUALIFICATION_ONLY` if existing code suffices,
or `CLOSE_CANDIDATE`. A new claim family needs an explicit selection/scope record;
it must not be silently smuggled into C3. No proof that an incumbent could never
implement the idea is required. A consequential, testable question is required.

#### P3 — implement only the mechanism the selected conflict needs

Keep a thin common lifecycle contract with specialized execution backends. Reuse
the public worker, owner/version checks, execution borrows, completion fences
and source/measurement machinery. Do not force native inference through the
compiler snapshot path or call compiler Data parked through an unrelated store.

Possible actions are conditional, not a shopping list:

- If immutable private-state copying is the demonstrated cost, retain one
  authoritative host shadow and restore only required members. Qualify version,
  alias, borrow and close behavior; give the alternative the same optimization.
  Do not build this to optimize the current 224-KiB fixture without a material
  predicted outcome.
- If weight/private-state competition is the selected gap, implement the smallest
  explicit budget/placement choice that tests it. Fixed named profiles or
  quiescent profile changes are acceptable PoCs if transition costs are charged.
  The current restricted ring has live bound views and refuses unsupported
  retirement/defragmentation: reclaiming/repartitioning it requires a real alias
  and completion protocol, not flipping a guard or editing a budget integer.
- If compiler mutation analysis is selected, first show useful state reduction
  against the all-buffers alternative. Any change from byte-checked raw execution
  to a trusted functional executable needs separate numerical/alias/mutation
  qualification and symmetric baseline premises. Do not remove the R check on
  the assumption that `_version` or a dispatch barrier proves immutability.

One prototype maximum in this round. Preserve earlier implementation and failed
controls as evidence. End with qualifying code or a recorded failure; do not
expand into universal allocation, arbitrary training, continuous batching,
multi-model ring ownership, or graph capture over rebinding slots.

#### P4 — one decision pilot, with complete endpoints

Use the existing A40 before selecting cloud hardware. First freeze the P2 record
and copied source, including untracked harnesses. Use an independent native/task
oracle; qualify actual capture, required regions, reuse, physical placement and
cleanup. Model outputs alone cannot prove that the intended path executed.
Fault/mutation controls must fail for the specific obligation they test.

Charge the complete useful operation: required capture/prefill, decisions,
transfers, resumes, output delivery and cleanup; report cold setup separately.
Observe actual bytes and startup/operation peaks in both arms, not only model
totals, self-reported counters or a sum of non-simultaneous process high-water
marks. Report useful completed work under pressure, not parked-state counts.
Include same-backend mechanism on/off attribution; if the policy is the claim,
include its implementation on the capable alternative as a portability control.

Declare repetitions, balanced/randomized block order and stopping rule before
running; use the same discipline for both arms. Startup preflight is insufficient:
monitor competing GPU activity throughout. Preserve excluded/failing attempts and
their reason. With few blocks, report every ratio and uncertainty; effect divided
by replicate spread is not a significance test. Do not widen numerical tolerance,
change the task, retry for a favorable sign or pool incompatible builds.

**Exit:** task/implementation qualification, observed comparative result and
claim decision are separate. A positive mechanism test with no consequential
comparative outcome closes as **NARROW**, not "nearly a strong paper." An
inconclusive result permits only the protocol's predeclared continuation; any
new question must be selected explicitly. No automatic placement sweep follows.

#### P5 — confirm only what earned confirmation

If P4 establishes a worthwhile result, test held-out task/demand cases and the
predicted losing regime. Demonstrate common implementation across a second
meaningful state use only if C3 is load-bearing; count specialized adapters and
the baseline's reusable code honestly. Two wrappers or repeated correctness
audits are not C3 value. For a policy paper, backend portability can be a strength.

Then select the claim-specific historical replay and H100/L4 matrix using R9-7
preparation. New hardware tests scaling/portability; it cannot repair an empty
application or novelty argument. Preserve old OSDI evidence and identify new
results as new; do not promise restoration of its abstract. Venue eligibility
and independent-storage replication remain explicit owner/external actions,
not reasons to invent execution status. Manuscript work remains last.

#### Handoff and completed-packet status

Read this execution outcome and `R9P_WORK_RECORD.md` first. The two cards and P2
decision are complete, not awaiting a benchmark. `r9p_protocol.json` freezes only
the selected P0 validity qualification. Raw captures use prefix
`artifacts/resubmission/20260908_r9p_`; copied sources include dirty/untracked
harnesses. `close_r9p.py` verifies selected source/patch preservation and performs
copy-only custody in the existing approved backup root. A source hash alone is
not the backup receipt; independent-storage replication remains outstanding.

No next implementation/pilot is preselected. A new scientific proposition or a
narrower descriptive objective requires an explicit selection, not a renamed
version of these closed cases. Before future claim-bearing execution, requalify
the affected public path on this repaired build. Its tiny in-process GPU test
does not establish full public-service or arbitrary failure-path safety.

| Item | Status at this update |
|---|---|
| Priority plan / routing / ledger | UPDATED with execution evidence and stop decision |
| P0 repair and exception-risk qualification | Scoped repairs COMPLETE; CPU and tiny actual-CUDA evidence; explicit public-path/other-failure exclusions |
| P1 candidate ledger | COMPLETE; two cards, NO_CONSEQUENTIAL_CANDIDATE |
| P2 comparator/benefit/novelty selection | CLOSE_CANDIDATE for both; no new claim/prototype selected |
| P3 prototype | NOT SELECTED |
| P4 A40 application pilot | NOT SELECTED; P0 validity qualification is separate |
| P5 confirmation, new hardware, manuscript | DEFERRED |

The success condition is not completion of all rows. It is a correct mechanism
with a consequential, independently checked contribution against capable
alternatives—or a timely, evidence-backed narrowing/stop. This plan is intended
to prevent another long engineering sequence from substituting for that decision.

### 14.29 Transparency deferred; R9-Q comparative composition gate executed

**Owner-approved scope decision, 2026-09-08:** §1.6 is the transparency claim to
carry into resubmission. The initial scope update recorded that choice and a
read-only source/evidence assessment. The subsequently authorized R9-Q execution
is recorded below. No production change, application/GPU pilot, commit, cloud
use or manuscript work was performed in R9-Q. R9-P remains complete; its closed
candidates are not reopened by changing the transparency wording. Overall status remains
**NARROW / strong comparative core unestablished**.

#### What must be established next

The missing result is **useful comparative value given explicit declarations**:
either a materially valuable supported capability/responsibility reduction at
acceptable measured cost (C2/C3), or a useful resource/execution advantage (C2).
Correct handles, a second adapter, a larger model, and another successful
park/restore are not individually this result. Genuine integration value does
not require large private state; a capacity claim does require task-relevant
pressure and useful completed work, not just retained byte counts.

The recommended research gate was one **prospective comparative composition
or extension card**, naming a task-required responsibility that survives the
simple capable alternative. This is not permission to repeat R9-O's source audit
or R9-P's two completed screens. A changed frontend claim alone is not a new
scientific proposition. R9-Q has now closed that gate for one candidate without
selecting a prototype. The original select-before-building rule remains; the
card itself is an informed source-level assessment, not a claim of blinded
discovery or preregistered application evaluation.

#### Executed R9-Q decision and remaining boundaries

The [candidate card](OSDI_Evaluation/resubmission_composition/CANDIDATE_R9Q_20260908.md)
defines **per-pair residual dose–response analysis**: retain donor c and recipient
r, form `z = r + alpha * (c - r)`, patch the recipient and report answer-logit
margins. This adds derived mutable state to the composition, but no established
new task-required cross-request/cross-case lifetime. Prior head-patching quality
does not qualify this different scientific endpoint.

**Decision: REJECT_FOR_COMPARATIVE_PROTOTYPE.** A source-derived, factored
NN/PyTorch shared worker would implement the selected serial history with its
owner table, independent snapshots, a pure transform, scoped patch and cleanup.
The exact new assembly is unimplemented; its construction must be charged once.
This justifies declining this candidate, not claiming measured equal effort or
baseline dominance. A full-forward comparator is adequate for this reasoning,
not a performance restriction on legal qualified prefix skipping.

At GPT-2 FP32 width 768, the straightforward c/r/z construction retains 9,216 B,
excluding workspace/copies. No task-relevant A40 capacity opportunity is identified.
Generic patching performs a **full forward**, not the distinct R9 suffix resume.
State-program output hashing incurs D2H and publication stages another device
copy; small-state fixed costs and large-state copy costs provide no source-grounded
large performance advantage. These are mechanism/cost predictions, not new timing.

The [CPU diagnostic](OSDI_Evaluation/resubmission_composition/probe_composition_seams.py)
reproduced three known findings in two preserved captures, with controls:

| Narrow observation | Standing and limit |
|---|---|
| Two forwards in one capture write version 1; `_settle` supplies the adoption default 0; actual version-checked borrow refuses. | Hook/store/frontend-call seam reproduced. Adoption transport/lease is stubbed; a one-forward capture remains valid. |
| A forward failing after capture leaves one stored entry and zero hooks; explicit owner close removes it. | Failed-capture residue, not a permanent leak or an all-request rollback result. |
| Cancelling the actual AST-loaded state-program handler releases the real guard while its blocked compute thread remains unfinished; another guard enters. | Host-side serialization gap with compute/authority stubs. No socket/CUDA corruption claim; normal completion control holds the guard. |

These gaps are **not repaired or paper contributions**. They constrain future
claims: qualify/fix cancellation before relying on multi-request overlap safety;
carry actual versions before multi-forward capture→state-program use; specify
and test failed-capture cleanup before promising transactional capture. A
restricted one-owner/one-capture/no-cancellation PoC can exclude those behaviors
explicitly, but exclusion does not create comparative value. Store-level owner
checks alone also do not qualify the frontend directive/request-owner binding.
Do not expand this packet into general hardening or a safe-arbitrary-DAG system.

**Queue state:** candidate selection and the source-level responsibility map
(steps 1–2) are complete for R9-Q; no implementation-effort study is claimed.
Steps 3–5 are **NOT SELECTED**, not awaiting a faster GPU or transparency implementation. No new
application or performance campaign is queued. Reopening needs a changed,
task-required responsibility/resource premise that defeats the concrete cheap
alternative, or an explicitly narrower descriptive objective. Do not reopen
the same scalar sweep, closed head map, or synthetic pressure case by renaming it.
The [result record](OSDI_Evaluation/resubmission_composition/RESULTS_R9Q_20260908.md)
lists reproduction scope, source custody and remaining uncertainty.

#### Code- and hardware-grounded expectations, not new measurements

| Candidate / evidence | Followed path and capable alternative | Expected result / selection implication |
|---|---|---|
| Existing resident head analysis | `head_service.py` captures, batches, scores and closes; NN retains/batches too. R9-P's checked live peak is 702,419,968 B under 4 GiB; later selection needs scores, not the closed cases' checkpoints. R9-L growing Djinn/NN GM is 1.229959, with reversals. | Useful task correctness remains. No private-memory advantage is predicted on this fixture; no new latency win follows from deferring transparency. Do not reopen it as a pressure application. |
| Existing oversized OPT continuation | The A40's qualified exact-alias Djinn and NN profiles each move 55,499,028,480 weight B per episode. Private state is 229,826 B; the three suffixes in this cell stream no blocks. R9-N candidate/NN GM is 1.004398, with reversals and higher Djinn resource costs. | Expect similar transfer-dominated cost, not a large architectural speedup. Equal bytes do not prove equal latency; the baseline is not an optimized frontier. H100 changes hardware costs for both, not the missing comparative abstraction evidence. |
| Existing compiler AdaBN/head adaptation | Derived and all-buffer policies privatize the same 634,216 B and share the same R. Compiler execution also snapshots 499,350,784 B of R for byte-integrity checking; graph-owned D is not generic-store backing. | Zero private-set saving on this construction; no tenant-count crossover from that partition. This remains architecture/correctness coverage, not the next performance bet. Do not remove the R check or wire compiler parking merely to obtain a new demo. |
| Explicit capture → tensor transform/update → later patch | `capture_activation` adopts a `PersistentTensor`; `execute_state_program` accepts such handles and publishes replacement versions; `patch_activation` consumes persistent backing. The same store is reachable through the ordinary server paths. A factored NN/PyTorch worker can keep tensors in an owner table and execute the same ordinary tensor functions. | A narrower composition is plausible without unifying compiler Data. This is a source-derived mechanism candidate, **not** a qualified combined workflow or selected application. Expect reuse, but no established substantial advantage over the small shared worker. State programs currently serialize an explicit operation DAG, synchronize compute, hash replacement tensors on CPU and stage device copies for publication. No client tensor round trip does not mean zero PCIe traffic or lower application burden. |

Sources and standing: [R9-P work record](OSDI_Evaluation/resubmission_continuation/R9P_WORK_RECORD.md),
[R9-L attribution](OSDI_Evaluation/resubmission_continuation/R9M_RUNTIME_ATTRIBUTION_20260908.md),
[R9-N result](OSDI_Evaluation/resubmission_continuation/RESULTS_R9N_20260908.md),
[capture frontend](djinn/frontend/core/activation_patch.py),
[activation hooks](djinn/server/activation_hooks.py),
[state-program handler](djinn/server/server.py),
[state execution](djinn/server/state_program_executor.py),
[CPU publication digest](djinn/core/state_transition.py), and
[persistent backing](djinn/server/persistent_state_store.py).
Historical ratios belong to their executed builds, not a fresh timing of R9-P's
repaired build. The composition assessment assumes selected out-of-place tensor
operations, compatible shapes/dtypes and one explicit owner/epoch. It does not
certify arbitrary ATen mutation, alias preservation, authentication, concurrent
patch/version semantics, or composition with R9's distinct continuation handles.

#### How to turn a surviving proposition into evidence

1. **Select or reject before building.** Write one complete scientific endpoint,
   the smallest sufficient retained state, why the state affects useful output,
   the required lifecycle history, metadata availability, and the simplest
   adequate alternative. An application change needs a prospective task-quality
   rule; it cannot inherit an unrelated head-analysis PASS. If cheap legal
   factoring removes the alleged difference, record that and stop this candidate.
2. **Separate domain work from systems work.** Freeze each side's starting common
   library and declarations. Account separately for scientific kernels/sites,
   state extraction, ownership, admission, placement, completion, rollback and
   cleanup. Give both sides reusable helpers and legal bundling/CPU shadows.
   An informed performance baseline is appropriate; its application-specific
   construction is not free in an abstraction comparison. No LOC-only verdict
   or agent-time productivity claim. Existing actors already defeat a
   model-copy-per-user straw baseline.
3. **Qualify the selected composition cheaply first.** Use the actual CPU code
   path and an independent native reference; exercise meaningful state changes,
   owner separation, originals where immutability is required, failure/refusal
   and cleanup under the same task-required guarantees. Mutation checks must
   discriminate those obligations. Reusing a store by name is insufficient.
   If substantive new machinery is required, expose it as prototype cost, not
   a trivial bridge. Do not start a general runtime rewrite.
4. **Only a surviving useful proposition earns an A40 pilot.** Prospectively
   freeze the quality/cost objective, equal resources/information, exact builds,
   paired order, repetitions and stopping rule. Requalify affected public paths.
   Measure complete useful work, not just kernels: captures, RPCs, CPU hashing,
   D2H/H2D/D2D traffic, publication/working copies, park/restore if relevant, and
   cleanup. Observe simultaneous host/device peaks and GPU competitors; account
   for cold setup separately. Synthetic delay may test mechanics, not establish
   a residency opportunity. Tiny CPU checks cannot qualify CUDA lifetime safety.
5. **Promote only the demonstrated difference.** A correct composition with
   comparable bespoke code and extra cost is a mechanism result, not C2/C3.
   A materially reusable boundary at acceptable declared cost can be an
   abstraction contribution even without a kernel speedup. Resource claims need
   the corresponding application outcome and same-backend causal control. Only
   a worthwhile result advances to held-out cases, H100/L4 and the relevant
   historical replay; manuscript remains last. Otherwise choose a narrower
   descriptive objective or stop this route, without predicting venue acceptance.

**Current expectation:** the existing platform should support further bounded
PoC mechanics, but the inspected applications do not predict a strong comparative
win. The next scarce evidence is a task-required responsibility or resource
decision with material value after capable baseline factoring—not broad
transparency coverage. Deferring transparency saves development effort; it does
not itself create that value or authorize another open-ended application hunt.

### 14.30 R9-R — original-scenario real-KV fleet qualification (authorized)

**Owner decision, 2026-09-08:** execute the bounded qualification/comparison
recommended after locating the September N=80 image-admission capture. That
capture has 4 resident/76 parked images, 64 restores and no model execution;
it is not an 80-agent output qualification. The August 20×34 real-KV campaign
and September image-density evidence remain separate historical results.

This selects an **explicitly narrower descriptive objective**, permitted by
§14.29. It does not reopen its rejected residual/head/compiler candidates or
assert new application demand. The original notebook/agent scenario is adequate
motivation for a controlled lifetime/pressure experiment; a new natural-language
application, proprietary trace and customer SLO are not prerequisites for that
bounded systems claim. Independent output correctness and capable comparisons
remain prerequisites for the corresponding result.

The binding packet is [PROTOCOL_R9R.md](OSDI_Evaluation/resubmission_fleet/PROTOCOL_R9R.md).
Stages: R0 CPU acquisition/reducer qualification → R1 real current-build public
continuation → R2 actual capable incumbent qualification → conditional R3 finite
population/geometry pilot. Use the cached pinned Qwen2.5-7B checkpoint, explicit
FP16 and 512/8,192-token geometries. N=80 alone is not a capacity argument: the
two geometries imply respectively 2.1875/35 GiB of initial KV. Actual overhead,
admission, occupancy, outputs and cleanup must be measured. vLLM/LMCache may
cache, batch, evict and recompute; no historical vLLM-at-48 assumption is reused.

At authorization, R0 implementation is present with 5 CPU tests + 18 mutation
subtests passing; R1–R3 have **not run**. Runtime files are unchanged by R9-R;
no commits/cloud/manuscript. Existing changes remain owned and uncommitted.
Main plan plus the new fleet packet are the only intended edit scope; bounded
runtime repair requires a reproduced relevant defect and requalification.
Overall **NARROW / comparative core unestablished** remains until a result,
not this authorization, changes it.

**Execution update (same date; after authorization):** R1 passes all 19 checks
at both N=2 geometries, with four full-vocabulary returned vectors per geometry
bit-exact to the independent cached-native reference. Observed KV lengths are
513/8,193; each parked image is respectively 29,417,472/469,819,392 B, and the
isolated live-device allocation decreases by exactly that amount. Wire boundary
controls, missing-backing refusal without execution, and final absence pass.
R2's actual vLLM/LMCache passes all 11 qualification checks at both geometries;
external-prefix hit deltas are 1,024/16,384 tokens after qualification-only GPU
cache resets. Both clients are GPU-free. Each run leaves no GPU contexts.

Captures are under `artifacts/resubmission/20260908_r9r/`: `public512_v1`,
`public8192_v1`, `incumbent512_v1`, `incumbent8192_v1`, and their sealed native
references. `qualification_audit_v1` re-reduces both public captures, checks
saved vectors for finiteness, and rejects 20 in-memory saved-artifact mutations.
No sealed original was rewritten. `cpu_v2` preserves 11 fleet tests + 51
subtests, the 30-test boundary baseline, and their combined 41-test import-order
check; this is not a full-repository or GPU-race test claim.

R3 acquisition was prepared as a prospective 36-cell, three-block matrix: N={8,80}, contexts
{512,8192}, three capable-policy/control arms. All 80 sessions first require
independent references. At that checkpoint the 512-token reference had passed
and the 8,192-token reference was running. Its disjoint warmup,
batch-adapter endpoint, immediate per-session final close, observable barrier
costs and host safety fuse are specified in the packet. No comparative ratio,
80-agent SLO, or revival of the historical 80-versus-48 assertion follows from R1/R2.

**Closure:** all 160 visit-level native comparisons pass at 512 tokens, but
159/160 pass at 8,192. Session `r9r-s078`'s second visit ends with native
full-prefix token 17 versus native cached token 16. A separate two-repeat
diagnostic observes the same logical 8,203-token history and cache boundary:
full-prefix top-two gap 0.0078125, cached top-two tie, maximum vocabulary-logit
delta 0.0400390625. Both paths are finite and individually repeat-exact.
This is consistent with native FP16 execution-path numerical sensitivity;
it is not evidence of a Djinn restore/ownership defect or capacity failure.
`r3_gate_v1` actually refuses the reference and launches zero GPU workers.
No session, threshold or original sealed verdict was changed to make it pass.

Final CPU gate `cpu_v5`: 11 fleet tests + 52 subtests; separate boundary 30,
combined 41 + 52 subtests. Final saved-capture audit `qualification_audit_v3`
rechecks both public qualifications and both incumbent captures, including
positive retained-prefix reuse (12 incumbent checks), and rejects 30 selected
artifact mutations. The earlier `qualification_audit_v2` failed an overstrict
new audit assertion requiring maximal retained-prefix reuse; the binding
protocol requires actual reuse, not maximality. Its failure is preserved and
the result record explains the correction. The original exact-token/native
gate remains unchanged and failed.

The [result and next-priority record](OSDI_Evaluation/resubmission_fleet/RESULTS_R9R_20260908.md)
separates same-backend transfer equivalence from cross-path numerical agreement.
Define and qualify any revised rule prospectively, using independent calibration
and corruption controls; do not fit an epsilon to this failure or merely change
precision without recalculating capacity. That revision is a new scientific
packet, not automatically selected by this closure. No further application hunt,
runtime rewrite, timing sweep, cloud or manuscript is authorized by R9-R's
result. R3 driver bodies and its new host fuse remain GPU-unexecuted; do not
mistake their CPU tests for a served-fleet qualification. Runtime remains
unchanged; copy-only custody is recorded in the packet's closure JSON.

### 14.31 R9-S — prospective numerical policy and conditional fleet comparison

**Owner selection after R9-R:** proceed and actively use parallel agents.
This authorizes the new [R9-S packet](OSDI_Evaluation/resubmission_fleet/PROTOCOL_R9S.md),
not rewriting the old exact-token gate or manufacturing an 80-agent result.
Main agent owns scientific acceptance, integration and exclusive GPU scheduling;
independent bounded agents review/implement the numerical oracle, capable
incumbent adapter and acquisition/cleanup guards. Their judgments are checked
against code/data, not counted as a consensus vote.

Maintain exact finite public outputs/vectors versus a separately implemented HF
cached reference with its own recorded history. Cross-path numerical conformance
instead requires every chosen token's independent FP32 greedy regret <=0.05 nat
(chosen probability >=exp(-0.05) of the reference winner). This author-selected
synthetic likelihood contract is not an application success rule. It is selected
with knowledge of R9-R's numerical failure; new calibration IDs80–83 and
confirmation IDs84–87 at both geometries must qualify without changing it.
Original IDs0–79 remain regression/workload cases, not held-out evidence.
FP32 promotes the served FP16 weights offline; serving precision/capacity do not
change. The binding reference uses full projection, actual histories and TF32
off. Optional reference optimizations cannot introduce a new cross-GEMM identity
gate for the full reference. Required real corruption/identity controls remain
separate, since plausible chosen tokens alone cannot certify KV integrity.

Before runs, repair reproduced harness defects: a parking failure could mask a
wrong delivered output, resident placement was not checked, interrupted workers
could lose delivered rows, and an incomplete seal could relabel an attempted
cell as unexecuted. CPU tests are not a substitute for running the repaired
driver. Baseline retained-cache counts combine local/external hits; do not call
that phase pure GPU residency. Use the actual baseline's normal compilation/
graph/batching capabilities and retain a disclosed connector-free control.

Sequence: S0 preparation → S1 calibration → S2 disjoint confirmation and full
workload qualification → conditional S3 original36-cell pressure matrix.
At selection none of R9-S's GPU gates has run. No SLO/delta/tau is invented;
the protocol specifies a bounded descriptive endpoint and operational safety
limits. A failed numerical, integrity or acquisition gate stops promotion; it
does not authorize searching for a looser threshold. Overall NARROW/C2-C3 unestablished remains
until consequential comparative evidence changes it; paper/cloud remains last.

**R9-S calibration executed:** `artifacts/resubmission/20260908_r9s/stage_gate_calibration_v1`
recomputes the complete two-context gate: passed, zero missing/error entries.
Independent cached native, public Djinn with physical KV integrity controls,
and normal compiled vLLM with/without LMCache were acquired; all actual positive
histories satisfy the frozen FP32 rule. In these calibration cases every chosen
token is also the FP32 winner (zero regret); this does not exercise the nonzero
allowance or establish a population error rate. Full fleet CPU verification is
101 tests plus 307 subtests; separate boundary30 and combined131 plus307 pass.
The protocol records the initial public qualification warmup deviation, the
supplemental MP metrics gap, and the promoted-RoPE precision caveat. Required
cache-counter, exact transfer and numerical rules were not relaxed.

Confirmation IDs84–87 are now selected for execution under frozen experiment
Python sources. S2's original80-case qualification and S3's pressure comparison
remain conditional, not reported outcomes. No runtime code was changed by R9-S.

**Confirmation v1 acquisition stop and selected repair:** short-context native,
public and connector-free acquisitions completed; LMCache then failed a TCP
bind preflight before worker startup. The failed port was not recorded. The
sealed `port_preflight_probe_v1` demonstrates that TIME_WAIT can cause this
false-busy failure class and that SO_REUSEADDR still refuses a live listener;
it does not prove which port caused the historical failure. The preflight now
uses that option and names the port on failure. Preserve all v1 captures and
the failed attempt. Explicitly rerun the entire confirmation as v2 with the
same IDs84–87, geometries, acceptance rules and frozen repaired Python sources.
This is mechanical-repair requalification, not a new independent sample or an
automatic retry. Only a passing sealed v2 gate can admit the original80 workload.

**V2 superseded before workload:** code tracing plus a failing actual-client
CPU ordering test found the qualifier closed all sessions only after the entire
second round, unlike the declared final-response lifetime. V2 was interrupted
during public startup after its short native acquisition/scorer passed. Preserve
that partial attempt. Close and observe worker absence after each final response
before restoring the next session; require this policy for confirmation/workload.
Select fresh whole-stage **v3** with the same IDs and numerical/control rules.
Only its passing gate admits the original80 workload. This avoids an unintended
memory-pressure experiment; it is not a measured capacity failure or new sample.

**Confirmation v3 passed:** the sealed `stage_gate_confirmation_v3` re-reduces
all four paths at both geometries with zero missing/error entries (manifest
`92116bd6ad8480f7c01a69374ca9772968958281e8f8002a9febe7d6fabd49bf`).
All16 GPU acquisition/scoring calls completed with clean final observations.
Pre-v3 CPU checks:105 fleet tests +309 subtests; boundary30 and combined135
+309 pass. `lifetime_order_probe_v1` separately preserves the old/new actual
client-loop ordering discrimination. The original80-case workload qualification
is now executing under the matching Python source freeze; it is not yet a
passing fleet result. S3 is still conditional. Its separate, unexecuted pressure
audit helper is being prepared without changing the S1/S2 execution sources.

**Workload progress, not closure:** all four short-context80-case acquisitions
and numerical checks passed. Long-context native cached execution and all320
FP32 checks passed; known case78's final token regret is0.00496673583984375 nat,
not an exact-argmax claim. Public long-context lifecycle acquisition also passed:
the first-round worker barrier contains80 host images totaling37,585,551,360 B
and zero session device-KV bytes; final continuations, byte-integrity controls,
native vector comparisons and cleanup completed. Its320 independent FP32 token
checks subsequently passed as well. Long-context incumbent work remains pending
at this update; S2 is not closed.

The separate [S3 implementation binding](OSDI_Evaluation/resubmission_fleet/pressure/PROTOCOL_S3.md)
keeps all36 cells and the capable baseline. Before pressure results, select
reference-score reuse only at identical actual causal prefixes and chosen IDs,
after revalidating the source evidence; uncovered baseline histories require
fresh full-FP32 scoring. Reuse is not a new independent reference run. The
pressure executable actually refused a confirmation-only gate and launched zero
workers (`pressure_wrong_stage_gate_v1`). No pressure cell has run.

**Gate risk found before the long no-offload result:** `recompute_gate_probe_v1`
is a CPU counterexample, not a vLLM measurement: the current qualification
adapter marks an otherwise complete, no-offload recomputing run unqualified
solely for zero retained hits. A cyclic80-case working set in a50-entry LRU
illustrates a legal zero-hit regime. Preserve frozen actual flags; if this occurs
on hardware, classify the overstrict reuse criterion separately from numerical
or acquisition correctness and select an explicit repair before proceeding.
It must not become a false "baseline cannot serve80" finding. No threshold or
frozen execution source has been changed for this risk.

**The anticipated gate defect occurred; workload v1 stopped:** long no-offload
vLLM returned160 responses for80 sessions, no row errors, clean shutdown, but
zero retained hits. Its original failed control/nonzero status remain sealed.
There is no independent numerical qualification of those baseline outputs yet;
long LMCache and all S3 cells remain unrun. Do not call this inability to serve80.

Repair only the control's scope: connector-free workload may recompute without
positive hits; calibration/confirmation and all LMCache qualification still
require positive reuse. Preserve actual zero-hit observations and all numerical,
identity, batching, counter and cleanup obligations. Select fresh whole
**confirmation v4 → workload v2 → conditional S3**, with unchanged cases and
thresholds and strict matching Python freezes. This disclosed repair-dependent
rerun is not a new blind sample. The283 runtime files remain unchanged.

**Confirmation v4 passed; workload v2 launched:** all16 GPU acquisition/scoring
calls completed, and the raw stage gate passed with zero missing/errors (manifest
`b98072075b1814ad6cf3dfd3e2c51161d7a1737c6878c0954c8b43e9e52d3431`).
Positive baseline reuse remains required and observed on these small fixtures.
Pre-v4 CPU tests:119 +353 subtests; boundary30; combined149 +353 passed. Separate
prepared S3 accounting tests:16 +43 subtests passed. No pressure cell has run.
The S3 summary reports only block-matched ratios for fully completed profiles,
with no pooled headline or ratio from a fast unfinished cohort. No serving
runtime or numerical-rule changes accompany this advancement.

**September9 workload progress:** native and public long-context320-token
numerical checks passed. Public placement again observes80 host images totaling
37,585,551,360 B, with zero session device-KV bytes. Connector-free vLLM now also
passes all320 numerical checks after returning160 responses with zero reuse in
both rounds. Thus this generation contract permits correct80-session completion
by recomputation; do not claim that this baseline cannot serve80 or infer a
unique functional capacity edge from Djinn's physical retention. No timing
comparison follows from qualification. Long LMCache and the final workload gate
are still pending; S3 has not run.

**Workload v2 passed; S3 launched:** all four paths at both geometries pass the
raw gate with zero missing/errors (manifest
`293842b41940c01461919b54124651ae055e3605a175c204a5e3e02e1f1e44b0`).
Long LMCache passes640 scored positions, including repeated first-visit history;
both continuation phases observe655,360 external prefix-hit tokens and zero
local hits. All16 workload GPU acquisitions/scorers have clean final observations.
The prepared pressure helpers pass18 CPU tests +43 subtests. `pressure_v1` now
executes the already selected36-cell matrix with strict workload-source binding;
no comparative verdict is yet available. Keep NARROW / C2-C3 unestablished.

**S3 v1 monitoring stop; one whole v2 selected:**10 cells revalidate; the11th
(parked N80/8192) has a failed launcher after a5-second `nvidia-smi` timeout.
Worker/client exited0, and a sealed CPU re-audit independently passes all160
vectors,80 histories/lifecycles and a changed-output mutation. It does not upgrade
timing: the partial matrix emits zero comparisons. Preserve the sealed parent
and its interrupted child without rewriting original statuses.

Before further acquisition select exactly one fresh whole `pressure_v2`, same
36-cell matrix, Python sources, monitor timeout, safety fuses and numerical rule.
No selected-cell replacement, suppression of failures or automatic third matrix.

The v1 resident N80/8192 control has39 first-visit responses but only23 completed
sessions, due to typed admission refusal—not a recorded CUDA OOM. Workspace
8,002,798,080 B plus2,684,354,560 B safety exceeded the reported free bytes.
Final live allocated bytes return to baseline. These are policy-dependent
counts, not the physical HBM ceiling. Follow-up priority after this fixed-build
comparison: isolate the phase-wide workspace high-water and pinned Qwen's
unneeded full-prefix vocabulary projection in generation. Do not lower safety
reserves blindly, claim an unmeasured speedup, or change runtime during S3.

**S3 v2 stopped; acquisition queue closed, not scientifically completed:** the
22nd attempted cell (`b1_c8192_n80_djinn_park`) again hit the frozen5-second
`nvidia-smi` query timeout. There are21 validated cells and14 unattempted cells;
no third matrix is selected. The guard terminated the owned driver and records
empty final GPU/owned-process observations. Unlike v1, this interrupted child
has no `exit.json`; worker/client exit codes remain unknown. Do not infer those
codes or the exact timeout phase from cleanup or the existence of saved outputs.

The saved second interrupted run passes all80 histories/lifecycles and160
independent cached-native vector comparisons, with320 token-to-FP32-score
bindings and a changed-output negative control. This is recovered delivery
evidence, **not repaired monitoring or admissible timing**. The v2 first block
also contains valid N80/8192 cells with resident Djinn23/80 completed, parked
Djinn80/80 and LMCache80/80. Preserve these descriptive counts without turning
them into a capacity ratio, a maximum density, or an incomplete-matrix speedup.
The raw partial-matrix audit and all original failures remain in the packet.
Final focused CPU checks pass155 tests +366 subtests (fleet125 + boundary30);
this is not a full-repository correctness or optimality certification.

**Next work, in order (no automatic third campaign):**

1. Qualify the measurement lifecycle before another timing campaign. Record a
   shared monotonic anchor, census query start/end/failure, cohort boundaries,
   worker shutdown and owned-process exit independently. Distinguish a stuck
   diagnostic from a serving failure; retain timeout/host/foreign-process fuses.
   CPU fault injection must show that a slow/hung query cannot disable safety,
   produce a false clean observation, or turn missing data into PASS. Then select
   a bounded GPU teardown qualification explicitly. Merely increasing5 seconds
   or rerunning until green is not an established repair. The two timeouts do
   not yet establish their driver/NVML/runtime root cause.
2. Only after measurement qualification, isolate the generation head workspace
   and phase-wide admission high-water on the existing pinned workload. Include
   G=1 and G>1, uncached8K and cached short suffixes, EOS, returned-logit shape,
   every delivered token/vector, physical reuse after close and an honest unsafe
   admission counterexample. Preserve ordinary full-logit forward semantics.
   A narrower projection changes GEMM shape and can change rounding; do not
   assume bit-exactness, modify the numerical rule to fit it, or call this an
   application advantage. Scope any adapter explicitly; avoid a model upgrade
   or an unqualified blanket hook. Do not lower safety margins to force80.
3. Freeze any qualified successor separately and prospectively select a whole
   matched comparison. Retain capable batching/recomputation/offload; do not
   substitute old baseline times or count partial resident refusals as speedups.
   Only then decide whether more application evidence or manuscript work pays.

**Big picture:** real80-session retained-state mechanics are established on the
synthetic fixture, not80 independent clients or useful agents. Capable LMCache
also completes80 and connector-free vLLM qualifies by recomputation. Neither the
old80-versus48 headline nor a strong C2/C3 core follows. Keep **NARROW**, cloud
and manuscript deferred; do not erase the qualified mechanism because the
measurement campaign stopped, or promote that mechanism into a paper victory.

### 14.32 R9-T — fast diagnostic selection, no full campaign

The owner requests fast execution with parallel agents and explicitly waives a
full/multiple-trial campaign at this stage. Select the bounded
[R9-T protocol](OSDI_Evaluation/resubmission_fleet/quick_pilot/PROTOCOL_R9T.md):
CPU safety/contract tests, one pinned-storage GPU teardown diagnostic, then a
conditional single-pass projection/workspace pilot on original8K cases0 and78.
No pressure_v3, fresh baseline ratio, blind-validation claim or runtime change.
The known near-tie case is deliberately diagnostic. Preserve G=1/EOS/full-logit
contracts; an optimization must not change the endpoint silently. Shared clocks,
failed census and unknown exit records remain explicit. Main alone ownsGPU;
parallel reviewers own disjoint CPU helpers and scientific interpretation.
Use this packet to decide the next narrow implementation step; NARROW remains.

T1's80-image pinned-storage diagnostic reproduced the census timeout without
loading a model, after body completion/reference release. The child eventually
exited0; failed monitoring remains failed. Select one explicit one-image
footprint control, not a retry. A clean result gates only the small-pool model
projection diagnostic; it cannot qualify the large-pool fleet monitor. All
deadlines/fuses remain unchanged; the R9-T protocol records this selection.

**R9-T execution:** the repaired monitor passes17 CPU tests including a real
zombie-leader/live-thread RSS safety counterexample; combined CPU gate at GPU
acquisition passes71, and the final selected gate passes112 after41 additional
observation-contract mutation cases.
One-image pinned teardown passes after the live-thread observation repair;
the80-image failure remains failed. This narrows investigation to process/
pinned-pool teardown without requiring a model, not an identified driver root
cause or large-pool monitoring qualification.

The single-pass cases0/78 projection pilot passes all delivered native-output,
boundary, finite-value and FP32 token checks. First-visit transient peak falls
8,002,732,544→1,635,844,608B (79.56%); first-visit loop wall falls5.87%/6.02%.
These are selected-case diagnostic observations, not total-memory savings,
service latency, replication or a baseline win. Internal first-step vectors do
change; generated IDs and delivered final vectors remain exact on the fixtures.
G=1/EOS bypasses keep their full-prefix payloads and do not receive this saving.

One subsequent1GiB allocation succeeds, but reserved/driver use increases by
1GiB; it does not prove reuse of the previously released KV blocks or resolve
the pressure-specific delayed-availability issue. No runtime/admission change
was made. Full details: [R9-T result](OSDI_Evaluation/resubmission_fleet/quick_pilot/RESULTS_R9T_20260909.md).

CPU-only `summary_v2` re-reads the sealed observations and actual tensors using
the strengthened pending-token, exact-count, shape, argmax and final-payload
checks. All eight response contracts pass. This closes omissions in the pilot
helper's enforcement, not new GPU work; the failed large-pool monitor remains
failed. No serving sources or historical captures were altered. Copy-only
handoff requires the [R9-T custody receipt](OSDI_Evaluation/resubmission_fleet/quick_pilot/CLOSURE_R9T_20260909.json);
same-disk preservation is not independent-storage replication.

**Next narrow implementation candidate:** explicit opt-in fixed-token Qwen
projection in the real service, preserving G=1/EOS/full-logit behavior, followed
by one public smoke qualification—not another matrix. Admission must distinguish
known shapes/output requirements; never lower a phase-wide scalar or safety
margin to force a result. EOS optimization would need an explicit last-logit
response contract and independent numerical qualification. Large-pool monitoring
and pressure-specific reclamation remain separate open gates. Keep NARROW;
this implementation opportunity is not yet consequential comparative C2/C3 value.

### 14.33 R9-U — opt-in service integration and one correctness smoke

Owner authorization: proceed with the next narrow step and actively parallelize
agents. Select [R9-U protocol](OSDI_Evaluation/resubmission_fleet/service_projection/PROTOCOL_R9U.md).
Pre-edit snapshot `20260909_r9u/preintegration_v1` is sealed. Integrate the exact
pinned Qwen adapter behind `generation_projection=qwen2_last_position_v1`;
absent/full remains unchanged. Preserve G1/EOS/full-forward semantics, reject
unsupported enabled combinations, retain execution serialization and scoped
hook cleanup. CPU gate precedes one ten-call public correctness acquisition on
the known case0 and short bypass controls; no repeated timing/full matrix.

Request-shaped known logits bytes are a floor, not a workspace upper bound.
Admission takes max(existing phase high-water, known floor), with the same
safety margin. This intentionally does not solve coarse-phase rejection or
promise capacity. Default/full Qwen requests can refuse earlier under low
headroom; their output semantics do not change. Actual responses and worker state must establish option
plumbing, projection, pending/cache correctness, physical park/restore and
cleanup. Compare long delivered outputs to sealed independent native evidence
and unchanged FP32 witnesses. Preserve failures and source identity. No commits,
installs, cloud or manuscript; unrelated dirty work remains untouched. NARROW.

**R9-U executed, one acquisition:** the matching CPU freeze passes 201 tests
with two existing real-weight EOS tests gated off. `smoke_v1` completes all ten
public calls with a GPU-free client, actual FP16/SDPA Qwen at the pinned revision,
and clean client/worker exit codes. Independent `audit_v1` reopens full decoded
responses and tensors and qualifies output, lifecycle, process and monitoring
separately. A second reviewer also reconstructs all ten wire hashes from the
saved decoded tuples. No retry, full suite, installation or commit was made.

The ordinary and opt-in long visits deliver `[5244,389]` then `[576,6094]`,
with entire final vectors and actual causal prefixes exact against the sealed
R9-S native record. All eight selected token bindings have zero FP32 regret
under the unchanged 0.05-nat rule; these reuse previously acquired FP32 witnesses.
Actual opt-in counters project two vocabulary positions for the first G2 visit
instead of 8,193, without truncating the decoder/cache. G1 and forced first-token
EOS preserve full `[1,32,152064]` outputs; ordinary forwards after opt-in remain
full-shaped and exact. This does not establish general numerical equivalence.

Both long sessions physically park 469,819,392 B at cache length 8,193, with
zero session device-KV bytes and an equal aggregate live-allocator fall. Restore
and continuation reach the independently expected cache length 8,203; all eight
sessions close and session/host maps become empty. Final process/GPU observations
are clean. This is not driver-level reuse under pressure: while the worker is
alive, final allocation remains 478,296,064 B above its initial observation.
Neither that initialization-associated residual nor its steady-state behavior
is diagnosed here. The ordinary first call includes registration, so do not
quote smoke timing differences as a service speedup.

Source scope is two new modules and exactly three existing runtime seams, with
280 pre-existing runtime Python files unchanged against `preintegration_v1`.
The [R9-U result](OSDI_Evaluation/resubmission_fleet/service_projection/RESULTS_R9U_20260909.md)
records commands, evidence and review-driven fixes. Completion custody requires
the [R9-U receipt](OSDI_Evaluation/resubmission_fleet/service_projection/CLOSURE_R9U_20260909.json),
verified copies outside worktrees, and an empty GPU. Same-disk copies are not
independent-storage replication; old failed captures remain failed.

**Next decision, bounded and in priority order:** retain this disabled-by-default
adapter; do not optimize it further or extrapolate the earlier 79.56% transient
diagnostic into fleet capacity. First isolate the large pinned-pool teardown
timeout with the no-model reproducer and process/driver observations. A clean
small-pool smoke does not qualify that failed lifecycle. Then establish which
released memory is actually available to a subsequent admitted request under
pressure, preserving known workspace floors, the existing high-water and safety
margin. Any proposed change needs a discriminating refusal/reuse control, not
a lower reserve chosen to force completion. Only after those gates should we
select a small matched comparison with the qualified recompute/offload baseline;
there is no automatic pressure_v3 or repeated matrix.

This removes an avoidable implementation cost on a narrow generation contract.
It does not supply a new application witness or overturn capable alternatives'
80-session completion. The research question remains comparative completed-work
value attributable to the abstraction, not another successful mechanism demo.

### 14.34 R9-V — bounded teardown and usable-memory investigation

Owner authorizes the next priorities with parallel agents, local first and
`na1` only for overflow. Local A40/CPU/RAM are available; no remote execution is
selected. [R9-V protocol](OSDI_Evaluation/resubmission_fleet/resource_lifecycle/PROTOCOL_R9V.md)
binds source/CPU gates before sequential GPU work. Pre-edit `20260909_r9v/prework_v1`
is sealed; initially no runtime edits. Three agents own disjoint new host-release,
pressure and audit helpers; main owns integration/GPU/plan/custody.

First distinguish cached pinned memory from released tensor references using
actual Torch host allocator stats. An instrumented flat80 baseline is followed
by one conditional explicit host-cache drain; only a clean changed arm selects
the actual 80-by-56-leaf allocation geometry. Same logical bytes do not mean
same physical pinned reservation: the pinned allocator rounds flat images to
40 GiB total, but per-layer Qwen leaves to 70 GiB. These began as source-derived
predictions and are now observed in the selected diagnostics below. The private host-drain binding is pinned and
diagnostic; device empty_cache is not host empty_cache. Do not silently change
the worker runtime or call the method on every request.

Separately test actual HostSwapPool copies and the existing reservation reclaim
path with a small real-KV-shaped fixture, controlled ballast and unchanged
margin. Require refusal before release and actual exact-demand allocation after
release; distinguish pointer-range reuse from returning cached blocks to the
driver. A synthetic exact-copy requirement does not certify model workspace.
Old high-water remains monotone. Preserve all failures and five-second census,
96-GiB host-RSS and 8-GiB available-host fuses. No model/cloud/full campaign is
needed for these diagnostics, and no automatic retry/matrix follows.

The next decision must state what remains between a component-level pass and
public pressure qualification. NARROW persists: reliable observation and safe
usable memory enable a comparison; they do not establish an application benefit,
C3 differentiation or a strong resubmission by themselves.

**Executed once per selected arm:** 198 focused CPU tests and 13 subtests pass;
`flat_cached_exit_v1`, `flat_explicit_release_v1`, `leaf_explicit_release_v1`
and `pressure_v1` each pass independent source/raw-data reduction, actual
exit-zero and empty final process/GPU observations. No retries, new runtime
changes, remote work or full suite. The [R9-V record](OSDI_Evaluation/resubmission_fleet/resource_lifecycle/RESULTS_R9V_20260909.md)
and mandatory custody receipt preserve scope, commands and caveats.

The cached flat baseline retains 40 GiB after all tensor references are released.
Its longest census is 4.150740 s, within the unchanged 5 s bound: the new baseline
does **not** reproduce a timeout. Explicit flat and leaf drains leave zero
reserved host segments/bytes, recording 80 and 4,480 host frees respectively.
The observed drain brackets are 4.646893 s and 8.916413 s, while their individual
censuses remain responsive (maxima 0.152450 s and 0.151740 s). The 70 GiB is allocator
reservation for 37,585,551,360 B of logical payload at this exact 8,193-token leaf
geometry, not general KV size or a constant multiplier. No internal driver
root cause, reliable fleet shutdown or service speedup follows from these arms.

The pressure fixture physically parks four images, reducing live device bytes
by 1,879,277,568 B while driver free remains below the selected threshold. The
unchanged reservation controller reclaims cached device segments and completes
the same 3,758,555,136 B restore it refused before release, with full-content
checks and actual copy counts. Separately, one 469,819,392 B allocation reuses all
its bytes inside released address ranges without driver allocation/free calls.
All phase high-waters stay 805,306,368 B and the margin stays 2.5 GiB. Final device
live/reserved bytes are zero. This proves usable component memory; synthetic
batch-eight KV copy demand is not batched model serving or model-workspace proof.

**Next priority, still bounded:**

1. Qualify real transfer-backed public-worker shutdown before another fleet
   timing run. A stop ACK is not quiescence. Only after authoritative closes,
   ended producers/tasks/futures, no control aliases and a final CUDA fence may
   a pinned optional host-drain epilogue run. Prefer the scoped harness seam
   after `asyncio.run`, not a blind change to `server.stop()` or per-request
   draining. Preserve unsupported/failed/live-owner cases. V1 has no DMA;
   V2 leaves 10.5 GiB in the host allocator at body end and makes no pre-exit
   host-drain claim. Event-backed allocator counters alone cannot identify
   live aliases. The old failed monitor captures remain failed.
2. Demonstrate one actual opt-in projected public request under pressure with
   unchanged known floor/high-water/margin and the established numerical
   contract. Include a refusal or removal-of-release control that can fail.
   Do not infer this from the exact-copy component witness or lower reserves
   to force a pass.
3. If those gates pass, select a small fresh matched complete-work comparison
   with capable recompute/offload arms, actual host reservation/RSS accounting
   and identical delivered-work/numerical requirements. No automatic pressure_v3,
   repeat matrix, old timing import or 80-versus-48 revival. The criterion remains
   consequential comparative value, not success of another mechanism.

Host packing or additional projection/allocator optimization is not the next
priority merely because the diagnostic exposes overhead. R9-V removes two
uncertainties needed to make the application comparison interpretable; the
resubmission obstacle is still whether that comparison supplies a useful edge.

### 14.35 R9-W — public shutdown and generation-pressure gates

Owner authorizes proceeding with actively parallelized agents. Select
[R9-W protocol](OSDI_Evaluation/resubmission_fleet/public_resource_gate/PROTOCOL_R9W.md),
local resources only. Pre-edit source is sealed in `20260909_r9w/prework_v1`.
Main owns public integration, GPU, plan and custody; three agents own disjoint
shutdown, pressure and independent-audit helpers. No full campaign, repeated
trials, cloud, installs or commits. The fixed sequence requires a matching CPU
freeze and independent qualification of the preceding stage.

1. Small: two real default/full Qwen calls, with actual DMA-backed park/restore,
   pending/tool continuation and authoritative close. The optional evaluation
   epilogue must establish ended producers/tasks/futures/executors, expired KV
   storage aliases and a final CUDA fence before the exact-build private host
   drain. Require actual worker/client exit and unchanged external monitoring.
2. Fleet: independently generate and park the80 distinct sealed R9-S first
   visits. At one barrier observe all80 host owners and their actual per-leaf
   allocations. Close79; restore/continue/close case0 and qualify the real worker
   shutdown. Exactly81 responses, not160 or80 completed two-turn histories.
   Default/full execution avoids expanding the projection qualification.
3. Pressure: fresh opt-in case0 warm first/continuation, four independently
   generated identical-case blockers, and one fixed held-ballast plan derived
   from actual measured phase high-water/known floor. Preserve the2.5-GiB margin.
   Require a decoded admission refusal with no executor/model forward, park the
   four blockers, then retry identical input/options/session and continue it.
   Eight successful responses and one refusal; all numerical/placement/cleanup
   gates remain required. This is a controlled resource witness, not a workload
   comparison or maximum/sustainable capacity result.

Pressure's prospective live/peak limit is41GiB on this44.451-GiB device, not the
model-free R9-V fixture's40GiB. Matching prior warm workspace implies about
3.90GiB target driver-free memory, so total used can exceed40GiB before context
and allocator slack are subtracted. Actual warm measurements must justify the
entire plan before ballast; impossible arithmetic refuses without retuning,
raising the cap or lowering high-water/margin. Five-second census,96-GiB owned
RSS and8-GiB available-host bounds remain unchanged.

**Narrow pre-GPU runtime defect:** the actual manager increments `step_count` on
lookup, before any forward. A second fresh lookup can therefore produce false
`SESSION_STATE_LOST` after an unsuccessful first attempt. `retry_before_v1`
captures a CPU manager/binder reproduction with zero forwards, not a wire test.
Select monotone `had_authoritative_kv` history at actual creation/update/restore;
do not infer prior published state from lookup count. Preserve missing established
or parked KV refusal and conservative compatibility for legacy objects. CPU
controls and the actual same-owner pressure retry must validate different parts
of this repair. Do not evade the issue by closing/recreating the target owner.

Before the first GPU run, sources/CPU controls must freeze. Any concrete harness
failure stays in a sealed capture; a repair requires an explicit reason and new
CPU freeze, not a reroll. Do not infer quiescence from ACKs, no-op cleanup, or
event-lagged host active-byte counters. The private host drain is a harness-only
epilogue, not a general `server.stop()` or per-request policy change.

If all three gates pass, the next packet may select one small fresh matched
complete-work comparison with capable recompute/offload alternatives and actual
host reservation/RSS costs. No automatic third matrix, import of old timing,
80-versus48 revival or promotion beyond NARROW. These validity gates only make
the comparative C2/C3 question interpretable; they do not answer it.

**First acquisition, failed release gate preserved:** `cpu_v1` passes346 tests
and11 subtests withfour pre-existing weight/GPU-gated skips. `small_v1` and its
independent `small_audit_v1` pass the two delivered responses, native/FP32
contracts, actual KV placement/DMA completion, all224 observed KV-storage
expiries, real process exit and unchanged monitor. The host drain frees72 of73
segments, leaving one33,554,432-B allocation. The pre-request physical baseline
is the same1/1/32-MiB active/segment/reserved footprint. VMU source allocates
exactly that permanent staging buffer. This is strong localization, not a
pointer-identity proof or a session-KV leak. Neither next-stage flag is granted.

Select a narrow changed-source harness repair: observe the actual pre-serving
VMU staging identity/geometry, retain it through serving, and release only that
same named reference after real producer quiescence and the final CUDA fence.
Require storage expiry after GC and retain the unchanged zero-reserved-host
drain gate. Replacement, live aliases or unknown owners refuse. No model unload,
VMU reset, baseline subtraction or repeated drain. Freeze and rerun the focused
CPU gate before `small_v2`; preserve both v1 captures as failed. Fleet/pressure
remain blocked pending independent qualification of the changed epilogue.

`cpu_v2` also remains a failed capture:362 tests+17subtests pass, four gated skips,
one real-progress-thread positive exceeds the fixture's artificial30-ms join
deadline. The actual worker limit is5s, unchanged. Select test-only alignment of
positive real-thread controls to that contract while keeping explicit short
timeouts for deliberately unfinished-producer negatives. Require fresh `cpu_v3`
before the changed `small_v2`; no second GPU acquisition has occurred yet.

**Subsequent execution:** the preceding failure paragraphs record their original
decision points. `cpu_v3` passes363 tests and17 subtests withfour existing gated
skips. Changed-source `small_v2` and its independent audit pass, then the selected
`fleet_v1` passes:80 distinct generated host images,37,585,551,360 logical bytes,
70GiB of leaf reservation, zero resident session device KV, and81 exact-native
responses. All162 FP32 bindings meet the unchanged0.05-nat policy. The real
terminal epilogue drains77,956,409,372B of total pinned-host reservation to zero;
worker/client exits are zero and all233 census queries meet the unchanged bound.
This is one complete two-visit history plus79 first visits, not an80-history
service result.

The selected `pressure_v1` is sealed with clean process/monitor outcomes.
`pressure_audit_v1` remains FAILED: it wrongly required `prefill` in the actual
`llm_prefill` reservation/error sample and compared that four-field sample with
the entire wire metrics dictionary, which includes error code/reason and queue
latency. Select a narrow auditor-only correction plus production-path CPU
regressions, then a new CPU freeze and fresh reduction of the SAME acquisition.
No new GPU run, numerical tolerance, memory bound or timeout adjustment. The
[R9-W record](OSDI_Evaluation/resubmission_fleet/public_resource_gate/RESULTS_R9W_20260909.md)
separates these failures, raw observations and the final qualification/custody
decision. Overall NARROW remains.

**Final R9-W qualification:** `cpu_v4` passes418 tests and17 subtests in51.16s,
withfour existing gated skips. These include actual-controller → actual server
binary-reply handler → serializer controls, wrong phase/code/reason/numeric-field
mutations, and custody-source drift controls. `pressure_audit_v2` qualifies the
unchanged `pressure_v1`: eight exact-native responses,16 zero-regret FP32
bindings (onlyfour unique pairs), one actual pre-execution refusal and complete
cleanup. Original execution remains bound to `cpu_v3`; revised auditor has a
separate validated `cpu_v4` binding. No GPU rerun or limit relaxation.

Actual pressure threshold is4,328,784,384B; refusal free is4,196,270,080B.
Parking four separately generated caches drops live device allocation by
1,879,277,568B, but does not immediately increase driver-free memory. Existing
controller reclaim then observes6,830,292,992B free and admits the identical
request under the same owner, followed by its dependent continuation. Fixed
23,687,331,840-B ballast stays held through serving/all closes. Workspace
high-water1,644,429,824B and2.5-GiB margin are unchanged. This is one controlled
G2 contract, not arbitrary-workspace safety, contention, SLO or capacity value.

**Next priority:** one fresh three-arm complete-work block, requiring the
complete original80-case opt-in public history on the final build (160
responses, including case78): Djinn park/restore, normal compiled
vLLM+LMCache, and normal compiled connector-free vLLM permitting recomputation.
Keep incumbent batching/chunking/graphs/prefix caching and native last-position
projection. Preserve exact same-backend Djinn transfer checks; cross-backend
tokens use R9-S's unchanged actual-history0.05-nat contract, not forced identical
trajectories. Reuse numerical witnesses only under exact bindings, never old
timing. Charge cohort work through required closes, separate setup/terminal
teardown, report real host reservation/RSS and no partial-completion ratio.
No ballast/artificial waiting, new matrix, host-packing project or promotion
beyond NARROW follows automatically. This next test addresses the still-missing
comparative value; R9-W closes validity gates, not the paper's core claim.

For speed, the next prospectively frozen protocol may use the first complete
Djinn arm for both qualification and one timed observation, avoiding a duplicate
160-response acquisition. Freeze sources, arm order, warmup, timing/observation
and acceptance before launch; independently qualify all numerical/lifecycle/
source/process/monitor gates before acquiring/comparing baselines. Acceptance
cannot depend on timing, and failure stops without a reroll/subset. Offline
scoring and qualification-only fault injections remain outside cohort timing.
This is a new bounded single-block design, not retrospective completion of
R9-S's qualification-before-matrix sequence, replication or independent validation.

Final copy-only handoff is established by the separate
[R9-W custody receipt](OSDI_Evaluation/resubmission_fleet/public_resource_gate/CLOSURE_R9W_20260909.json),
not by a test count or this prose. The closer verifies all preserved captures,
including failures;285 runtime-source identities with exactlytwo changed;
558 pre-existing captured sources within the four allowed paths; and current
closure-source hashes before/after copying and before receipt publication.
Originals remain in place. The approved backup is outside every worktree but
on the same disk; independent-storage replication remains outstanding.

### 14.36 R9-X — selected complete-work block, not another mechanism packet

Owner asks to proceed efficiently with agents and assess the finished na1
preparation. Select [R9-X protocol](OSDI_Evaluation/resubmission_fleet/small_matched/PROTOCOL_R9X.md):
one fresh full80/8K, two-G2-visit arm each, in the prospective order projected
public Djinn park → capable compiled vLLM+LMCache → compiled connector-free
vLLM permitting recomputation. Use the first complete Djinn acquisition for
qualification and its one timed observation; independently qualify it before
launching the alternatives. All160 responses/320actual-prefix scores per arm,
required closes, host reservation/RSS, actual process exits and unchanged monitor
must qualify. No partial ratios, old timing imports, automatic repeats or new
model/hardware matrix. No runtime change is selected. Main owns local GPU,
integration and custody; three agents implement disjoint CPU helpers/reduction.

The copied na1 handoff is honest CPU preparation: exact85-file bundle verified,
55 tests reported, no GPU and launch intentionally refuses. Preserve it unchanged
in `20260909_r9x/na1_handoff_v1`; adapt its complete-work/negative-control ideas,
not its pre-R9-W arm order, unavailable allocator counters, all-descendant-exit0
rule or whole-new-lock prerequisite circularity. No remote GPU or writes needed.

Current standing is still **NARROW**. R9-W closes three selected validity gates;
it does not establish that retained images serve users better than legal
recomputation/offload. This block is the shortest next empirical decision about
that contribution, not a guarantee of a submission-ready paper. A positive
observation funds bounded replication/attribution; a negative observation narrows
this candidate without a new unrestricted application hunt. Selected original
H100/L4 scale replays come after choosing claims the implementation supports;
unequal endpoints or cache-disadvantaged old baselines cannot restore the draft.
Publication/withdrawal status and destination eligibility remain author-side
requirements, distinct from the safe experiment selected here.

`R9-X cpu_v1` is a preserved **collection failure**, not a GPU observation:
the default pytest import mode collides on the new/old `test_audit.py` and
`test_run.py` basenames. Its prerequisite replay passed and the imported packet's
56 tests passed (including the locally available Torch check), but the combined
gate did not execute. Select the test-runner-only `--import-mode=importlib`
correction and a fresh `cpu_v2`; no source deletion, runtime change, tolerance,
test omission or benchmark-policy adjustment. GPU work remains unstarted.

**First GPU acquisition and audit-only correction:** `cpu_v2` passes626 tests
and34subtests withfour existing gated skips; its separate imported56-test suite
passes. `djinn_v1` completes160 projected public responses, all80 restores/closes,
and clean actual worker/client exit. `djinn_audit_v1` passes all160 exact native
final vectors/IDs, all320 actual-prefix FP32 scores, execution, physical transfer,
terminal shutdown, timing and monitoring. It fails lifecycle because the new
reader expected81 manager-close observations, while there are162.

Actual source and raw records explain the mismatch: each public authoritative
close releases KV, then `kill_session` queues a cleanup callback which later
idempotently closes the already-absent KV owner again. Exactly81 observations
release state and81 release zero;79 of the latter start after the public ACK.
This is not162 public requests, double-free evidence or a reason to rerun GPU.
Require one actual positive release inside each of81 public close brackets;
account for every additional observation as explicit absent-before, zero bytes,
success/absence, correct owner and ordered after that real release and before
terminal quiescence. An unknown owner, missing primary, second positive release,
nonempty repeat or failure must refuse. Do not blindly discard zero-byte rows
or require exactlytwo internal calls, since shutdown may cancel pending no-ops.

Select a separately CPU-qualified **audit-only revision**, preserving both the
original acquisition/CPU freeze and failed audit. Re-reduce that same acquisition
under a fresh audit identity. Only eight named verification/launch-gate files may
differ; actual public/incumbent arms, all runtime, protocol, monitor and installed
sources must remain byte-identical. Even the runner's acquisition/environment/
source-selection AST must match its original captured version: compare the whole
module except the three named verification helpers and their allowlist. Records
must expose original acquisition and current auditor freezes separately, never
call them the same checkout. This gate correction does not change acceptance
based on timing or permit a repeated acquisition. Baselines stay unstarted until
the revised audit passes; the original numerator cannot be replaced.

**Second na1 packet:** exact122-member bundle hash
`7c45acfa7c471b3ff04c1d234a840c1224b7451678d1d2d04b23cb2afac8f140`
is verified and preserved in `na1_bridges_handoff_v1`; all156 CPU tests reproduce
locally. Its source warning is retained: LMCache allocator commit/heap can differ
from successful native registration and whole-process physical pinning. This is
not evidence of an observed registration failure. Keep physical pinning unknown;
measure complete-work latency and separately scoped owned RSS. Its05:56 R9-W
bridge is stale, and its Torch-free converter is redundant locally. Neither
native instrumentation nor conversion is required to run this scoped study;
both would be required if their stronger resource/portability claims were chosen.

**Reader exception qualified, before baseline launch:** `cpu_v3` passes680 tests
and34subtests withfour existing gated skips; imported56 tests also pass. The same
`djinn_v1` acquisition now QUALIFIES as `djinn_audit_v2`, including all160 native
vector/ID comparisons, all320 actual-prefix numerical checks and817 lifecycle
checks. Preserve `djinn_audit_v1` as the failed original reader. This is an
explicit reader-only exception to the protocol's whole-helper unchanged rule,
not a claim of identical whole-checkout identity. Twelve independent protected-
source/AST mutations refuse. No serving code, input, GPU acquisition or outcome
threshold changed. Freeze this corrected reader for the remaining two arms.

**First baseline acquisition failed before completing any cohort:** preserve
`lmcache_v1`. The compiled engine and disjoint warmup ran, but the first allocator
observation passed a Python callable through the pinned vLLM serializer, which
refused it with pickle fallback disabled. Engine exit0 and normal LMCache
shutdown are observed; the client/worker report failure and GPU census is empty.
This is a harness/observation defect, not an incumbent cost or correctness result.

Select the supported, string-named worker-extension observation instead. Keep
pickle fallback disabled; keep engine/sampling/retention/batching policy, warmup,
workload, numerical rule and endpoints unchanged. CPU-test the actual installed
serializer, named dispatch and primitive reply, including the rejected-callable
control. Prospectively capture its two missing Python dependency sources.

This is **not** another audit-only exception: the baseline acquisition adapter
changes. Record exact before/after bytes for the two adapter/test files and exact
two dependency additions, permitting this exception only for the original Djinn
arm, which did not execute the baseline worker/observation. No prior baseline may
qualify across it. Preserve the first Djinn numerator and every previous capture;
re-audit it with separate original/current source identities, CPU-qualify the new
baseline adapter and acquire that arm afresh. Arbitrary source changes still
refuse. The failed warmup/compilation affects startup history: do not call the
replacement episode a cold-start comparison or reuse the failed timing.

`cpu_v4` is preserved as an interrupted CPU-only failure: five protected-source
mutations were correctly refused, but their tests expected the old diagnostic
prefix. Main had launched the combined gate before inspecting the failed quick
subset; it interrupted only its own pytest child, allowed the wrapper to record
and seal the failure, and granted no GPU execution. Retain the established error
prefix without changing any refusal condition. The152-test quick subset then
passes; select a fresh `cpu_v5`. This was avoidable orchestration/test-diagnostic
work, not evidence about Djinn or the incumbent's performance.

**Revised baseline acquired; offline score extension required:** `cpu_v5`
passes717 tests and34subtests, four existing gated skips, plus the imported56.
`djinn_audit_v3` qualifies the original numerator under the exact recorded
observer exception. `lmcache_v2` completes the full160-response workload with
valid resource/monitor/process/endpoints; `lmcache_audit_v1` refuses output
qualification only because one of320 exact-prefix/selected-token score keys is
absent. It is `r9r-s039`, resumed step1, chosen token374. The other319 positions
have qualifying scores. Missing coverage is not a numerical violation or a pass.

Use the unchanged full-projection FP32 scorer for precisely the uncovered actual
history, retaining all existing witnesses and the0.05-nat limit. Do not re-time,
drop the case, widen tolerance, or rescore a known violation until it passes.
The full cohort must qualify after augmentation. The initial history-extractor
CLI invocation passed a report file where an acquisition directory was required;
its sealed failure `lmcache_histories_v1` is retained, and the correct directory
invocation produces `lmcache_histories_v2` without changing source data. This
post-acquisition reference work is separate from the frozen serving/reader code.

**R9-X completed outcome:** `lmcache_score_extension_v1` qualifies the one
uncovered whole actual history under the unchanged full-FP32 scorer. Missing
token regret0.0151386261 nats passes the unchanged0.05 limit; all320 positions
are covered. `lmcache_audit_v2` and `none_audit_v1` qualify their full captures;
`comparison_v1` independently qualifies the entire three-arm block. Each arm
completes160 responses/320 numerical positions with actual owned-process exits.
LMCache reuses8,192 external tokens per continuation; connector-free vLLM reuses
zero and completes by legal recomputation. This closes the selected empirical
comparison, not C2/C3 novelty or application value.

| Arm | Complete cohort (s) | Full process episode (s) | Whole-run peak owned RSS sum (GiB) |
|---|---:|---:|---:|
| Projected public Djinn | 262.973054 | 320.630816 | 76.693 |
| Compiled vLLM + LMCache | 115.457723 | 176.344756 | 55.284 |
| Compiled connector-free vLLM | 197.465100 | 240.044944 | 6.339 |

Djinn/LMCache ratios2.277657 cohort/1.818204 episode; Djinn/recompute1.331744/
1.335712. One fixed-order observation is descriptive, not significance,
equivalence or a general performance verdict. All RSS peaks occurred outside
the cohort; they are simultaneous owned-process sums, not unique physical or
pinned bytes. No latency or host-RSS advantage is established. The subsequent
GPU-resource audit (§14.37) qualifies a smaller selected Djinn GPU footprint,
not an intrinsic minimum-memory advantage. LMCache heap provisioning
is in setup; unknown physical pinning stays unknown. Both CPU handoffs and all
failed acquisitions/readers remain preserved. The score-extension **parent**
holds selection/monitor evidence and is included in custody separately from
the oracle child directly bound by the comparison. See the full
[R9-X record](OSDI_Evaluation/resubmission_fleet/small_matched/RESULTS_R9X_20260909.md)
and the independently published copy-only
[custody receipt](OSDI_Evaluation/resubmission_fleet/small_matched/CLOSURE_R9X_20260909.json).
All285 runtime sources remain unchanged in R9-X. Same-disk preservation is not
independent-storage replication; no commit was created.

### 14.37 R9-Y — selected client-evidence persistence attribution

**Why this next, not another runtime optimization:** the R9-X latency endpoint
closes negative, but source/raw-clock attribution finds37.91s in visibly
evidence/bookkeeping-dominated client intervals. Public evidence contains1,055
journal entries and322 tensor files, about231MiB. The full54.318s outside executor
is not RPC overhead, nor is37.91s a demonstrated recoverable saving. Parking's
53.395s includes on-demand allocation and worker instrumentation, not just DMA.
The two full-fleet observations total0.376s and are not the dominant cost.
This observed asymmetry, not a wish for a positive outcome, justifies a smaller
measurement intervention before claiming intrinsic architectural inefficiency.

**Bounded implementation:** new packet only; no changes to R9-X captures,
original protocol/readers, Djinn runtime, model, projection, batching, cache,
numerical rule or worker lifecycle observers. At each original client observation
point, timestamp and serialize JSON/tensor payloads into immutable **CPU bytes**.
Retain neither mutable containers/tensors nor CUDA/KV owners. Defer file writes/
fsync only.512MiB client spool is an explicit engineering bound; overflow refuses,
never silently drops or auto-flushes. Count this RAM in external resource samples.
Apply equivalent persistence policy to incumbent client record/receipt writes;
leave compiled capable LMCache engine and worker observations unchanged.

**Endpoint contract:** all160 delivered responses, both dependent visits,
actual phase/close receipts, parked/final barriers and immediate evidence
snapshotting precede the new **observed service-complete** endpoint. All buffered
artifacts must then write/flush successfully before **evidence-durable**; actual
worker exit follows and full process episode includes flushing and cleanup.
Do not relabel the old durable-inclusive cohort as this new endpoint or compare
new lean/old heavy timings. Worker copy completion, stream ordering, cache
publication, resource reads, actual child waits and observations cannot move.

**Qualification and execution:** CPU mutations must catch post-snapshot mutation,
wrong order/owner/time, CUDA/reference retention, cap overflow, missing/duplicate/
corrupt writes, flush failure and flush times substituted for observation times.
Require all current numerical, complete-work, lifecycle, source and monitor gates.
Main prospectively freezes sources/protocol before GPU. One fresh complete
Djinn arm qualifies before one fresh capable LMCache arm; no repeats/matrix and
no remote GPU needed. Prior numerical witnesses may be reused only under exact
bindings; old performance never is. Failed captures remain evidence, not retries
to select a faster number. A causal buffering-speedup claim needs a separately
selected fresh durable control; this pair alone only measures its new contract.

**Decision:** record service/evidence-durable/episode costs and bounded spool RAM.
Do not subtract attributed spans from R9-X to manufacture a forecast. If the
new service endpoint still loses, the latency candidate stays negative; further
runtime work requires a measured dominant component and explicit bounded
proposal. A positive observation funds attribution/confirmation, not an automatic
paper core. C3 remains unproved and is not revived by a C2 timing. Do not restart
unrestricted application search, transparency engineering or cloud replay.
H100/L4 scale follows a defensible claim/pressure selection (this geometry can
fit resident on larger HBM); author-side publication eligibility remains separate.

**R9-Y execution completed:** `cpu_v1` passes746 selected CPU tests and34
subtests, no skips. This is not the full repository suite. Both fresh GPU arms
complete without failures; both independent audits qualify all160 responses/
320 actual-prefix numerical positions and every required lifecycle/immutable-
evidence/monitor/process gate. Worst selected regret0.0239944458 nats; unchanged
0.05 limit. LMCache externally reuses8,192 tokens for every continuation. Final
`comparison_v1` recomputes both raw cell audits exactly before forming ratios.
All1,618 selected sources remain unchanged; all285 runtime sources and every
R9-X source are untouched. No GPU repeats or fresh numerical-score extension.

| Endpoint | Djinn | Capable LMCache | Djinn / baseline |
|---|---:|---:|---:|
| Service-complete | 235.400048s | 116.582745s | 2.019167 |
| Evidence-durable | 249.622080s | 117.280831s | 2.128413 |
| Full process episode | 307.895616s | 238.025580s | 1.293540 |
| Sampled simultaneous GPU-process peak | 18.2305GiB | 41.3613GiB | — |
| Whole-run simultaneous owned RSS peak | 76.6361GiB | 55.8090GiB | — |

These are one-pair descriptive observations, not repeatability/equivalence/SLO
claims. GPU peak is the maximum sum within one sampled successful census, not
a continuous maximum. LMCache includes304MiB in its backing process. RSS may
double-count shared pages; Djinn's maximum is during the cohort, LMCache's in
setup. Setup-to-cohort40.191s/95.993s explains why the episode ratio is not a
steady-state ratio. Neither physical pinning nor shared-colleague benefit follows.

Djinn buffers255,186,999B in1,699 records/325 files; LMCache53,852,050B in7records/
two files. Flush spans14.053934s/0.608518s; both fit the512MiB payload cap and
the outer RSS bound. Client post-response work falls23.715→1.299s versus X,
but resumed-worker envelopes grow8.449→30.014s and instrumented park/restore
72.246→81.723s. Removing client waits changes where time appears; do not claim
all-attributed-overhead removal or an actual kernel slowdown from these brackets.
Source/clock inspection can inform later optimization but is not the next
comparative scientific question. The full
[R9-Y record](OSDI_Evaluation/resubmission_fleet/evidence_buffering/RESULTS_R9Y_20260909.md)
records definitions, scope and the subsequent GPU-resource correction to §14.36.
The separate [Y custody receipt](OSDI_Evaluation/resubmission_fleet/evidence_buffering/CLOSURE_R9Y_20260909.json)
establishes verified copy-only preservation when published; the backup remains
same-disk, not independent replication. X's23-capture custody is unchanged.

### 14.38 R9-Z: competent GPU-budget counterfactual (COMPLETE)

**Priority rationale:** Y closes latency-negative under its declared contract
but identifies a real selected-configuration GPU/host/latency tradeoff. The
baseline's41.36GiB GPU use is not an inherent offloading requirement: its actual
GPU KV allocation is28,725×16×57,344B =26,355,302,400B (24.5453GiB), following
`gpu_memory_utilization=0.9`. A lower-budget capable alternative is the missing
counterfactual. This question is more consequential for resubmission than making
another Djinn microbenchmark faster or attributing every worker millisecond.

**Original prospective screen, now executed below:** preserve the pinned model, original
80/8K two-G2 histories, numerical policy, actual client evidence-buffering policy,
batch80/8192, compiled graphs, prefix caching,48GiB host backing and normal
cleanup. Select one explicit2GiB GPU KV cache with the installed supported
`kv_cache_memory_bytes`; separately select/record a compatible startup
`gpu_memory_utilization` fraction. The former is cache capacity, not total GPU
memory, and does not eliminate the latter's startup free-memory check. Record
resolved policies and actual allocator/process peaks, not just configuration.
Use a predeclared roughly20GiB observed process-memory envelope, reflecting a
coarse common budget above Djinn's18.23GiB sampled peak. It is not hardware
partitioning or proof of an exact continuous cap. No unrelated co-tenant is
needed, and do not manufacture a shared-user SLO.

One maximum8,448-token history requires0.45117GiB KV, so2GiB is mechanically
plausible while the scheduler legally queues/offloads other ready requests.
Subtracting the measured24.545GiB KV capacity from current sampled total and
adding2GiB suggests18.816GiB **under unchanged other costs**. This is only a
feasibility estimate; graphs, fragmentation, memory admission, scheduling and
startup can change. Do not assert the cap will fit or that a failed selected
configuration proves all competent configurations impossible.

**Implementation/acceptance order:** CPU-qualify a narrow adapter and independent
reader for the two declared memory knobs, capture their installed code paths,
then acquire one full baseline cohort under existing safety limits. Require all
160 responses/320 numerical positions, actual managed exits, proper reference
binding and complete resource observation. Preserve failure/refusal and actual
overflow, never silently tune until a favorable result appears. No Djinn runtime
change, cloud rental, further broad tracing, matrix or repeat is selected here.
Original Y timing remains evidence of Y only. This feasibility screen cannot
create a fresh matched pair or a causal/statistical performance claim.

**Decision:** if a capable smaller baseline completes inside the declared
observed envelope, the0.9-reservation comparison cannot establish an intrinsic
Djinn footprint advantage. Any publication performance ratio then needs a fresh
prospective matched-budget comparison, not a recycled numerator. If the selected
baseline fails/overflows, diagnose that bounded configuration before claiming a
capability edge or investing broadly. A surviving resource tradeoff still needs
an important application outcome and competent composition to become C2/C3
contribution evidence. Keep NARROW, broad transparency deferred, and H100/L4
scale replay downstream of defensible claim/pressure selection. Author-side
publication/withdrawal eligibility remains separate and unresolved by experiments.

**Execution/decision, 2026-09-09:** R9-Z qualifies its one point. Actual initialized
GPU KV allocation is2,146,959,360B (2,340×16×57,344), with both selected knobs
observed at ready and all four barriers. All160 responses/320 actual-prefix
numerical positions pass; worst regret0.0239944458 nats under the unchanged0.05
bound. All80 continuations reuse8,192 external tokens. No new oracle or GPU retry.

Service118.784133s; durable119.518658s; process episode227.760390s. Sampled
simultaneous GPU-process peak18.830078GiB and allocator peak reserved18.025391GiB
are below20GiB. Whole-run simultaneous owned RSS55.225235GiB peaks in setup;
shared pages may be double-counted and physical pinning is unknown. All199 GPU
query starts/ends bind to the status ledger; all1,807 host sums recompute. Actual
owned processes exit and GPU is empty. CPU372 selected tests/10 subtests, no
skips,1,626 frozen sources. A second raw numerical reduction agrees exactly.

This rejects using the old0.9 reservation as a large intrinsic footprint edge,
not equal minimum footprints or an optimized frontier. No ratio combines this
baseline with old Djinn timing. C2/C3 remain unestablished; no further fleet/cloud
campaign follows without a new useful distinction. See the
[R9-Z record](OSDI_Evaluation/resubmission_fleet/gpu_budget/RESULTS_R9Z_20260909.md)
and its separate custody receipt. All285 runtime files are unchanged during Z;
later C3 repairs must carry a new source identity.

### 14.39 R9-Z and C3 validity — owner-authorized bounded execution

The owner requested work on other plan items to establish C2 and C3. This
authorizes bounded implementation/acceptance choices, not a positive result.
Keep the two hypotheses independent. Do not convert internal reuse, corrected
code, a successful single workload or a baseline's chosen reservation into
comparative contribution evidence.

**C2, original selection (now completed in §14.38):** execute one capable smaller-budget point as
[R9-Z](OSDI_Evaluation/resubmission_fleet/gpu_budget/PROTOCOL_R9Z.md): exactly
2 GiB explicit GPU KV and `gpu_memory_utilization=0.45`, with the original full
80/8K/G2 workload and an independently observed 20-GiB whole-process envelope.
All competent compiled/batched/offload features, 48-GiB host backing, numerical
policy and client buffering remain. The actual initialized block count and
resolved knobs are recorded at ready and every barrier. No new ratio borrows Y
timings. Preserve failures and unknowns. H100/L4 replay is not selected.

Pre-GPU review additionally requires exact binding of raw census endpoints to
the complete monitor query ledger, and recomputation of host RSS from simultaneous
per-process observations. A status flag or reported aggregate cannot substitute
for those checks. These are narrow new-reader validity repairs; no past capture
is rewritten. `cpu_v1` was explicitly interrupted during preparation to add the
host-accounting check; its partial test output and failure remain sealed. A fresh
CPU gate must qualify the final source before any GPU launch.

**C3, result of the new bounded application/code screen:** no selected new
application-required responsibility survives the competent factored worker.
Residual/head internal reuse is real and already tested. KV remains separate
backing. Shared phase/close fan-out is not joint KV/activation atomic custody;
the selected continuation and projected-generation routes explicitly reject
combining their operation families. Current fleet and head results cannot be
joined into a mixed-state application claim. Delayed decisions, different owners
and cancelled responses can be handled by retained originals, an owner-indexed
table and completion-before-cleanup without the unused machinery of a broader
transaction system. This is bounded candidate rejection, not universal inability
or equal implementation effort proved by source inspection.

**Concrete validity finding:** actual CPU store/validator/bounded-executor/ATen
execution accepted `add_.Tensor` followed by a failing view. The authoritative
value changed from `[1,2]` to `[11,12]` at unchanged version 0, without a receipt.
A view-then-write case reproduces it; pure failure preserves the original and
pure success publishes version 1. See the
[counterexample packet](OSDI_Evaluation/resubmission_composition/c3_boundary/README.md).
Its first reader failure is preserved, and the corrected capture has 28 CPU
tests including real child JSON round-trip coverage. Diagnostic success means
the defect was reproduced, not runtime qualification. Pure selected-app results
are not invalidated by accepting unsafe programs outside their histories.

**Bounded repair selected, after Z source closure:** enforce a finite effect-safe
state-program operator subset covering the actual GRU/Kalman/CG programs and
existing pure controls; validate the whole accepted program before execution.
Reject writes, `out=`, effectful or unknown/fallback operations, while preserving
the required read-only transpose/squeeze views. Namespace syntax or schema
`is_mutable` alone is insufficient. Do not introduce general functionalization,
clone all persistent inputs, or claim broad transparent operator coverage.
Keep the separate strict capability gate; exact selected operations must not
fall through unreviewed adapters. This prospectively narrows accepted programs,
not the outputs/acceptance criteria of an executed historical experiment.

For the existing state-program request path, cancellation must join issued
thread work under the execution guard even under repeated cancellation; ordinary
execution failure must finish issued stream work before releasing that guard.
Completion-before-cleanup is the selected policy, not immediate cancellation or
whole-batch rollback (committed batch prefixes retain their documented semantics).
Actual CPU failure/cancellation controls and the three existing mathematical
workloads precede any tiny GPU qualification. Do not edit runtime while a Z
source-bound acquisition/audit is pending. Repeated activation-adoption version
and other generic-subgraph semantics remain separately scoped; do not claim all
composition gaps solved by this serial state-program repair.

**Scientific stop rule:** if the smaller baseline qualifies, the fleet cannot
supply an intrinsic footprint edge merely by comparing against the old 0.9
reservation. Correcting C3's accepted-program boundary establishes only its
narrower mechanism. A strong C3 claim still needs one real task-required
responsibility, competent shared-worker comparison, and a consequential observed
benefit. No such new task is selected here; do not invent one or fund an
unrestricted application/adapter search. Keep NARROW unless new evidence actually
meets the contribution gate.

### 14.40 C2 decision and bounded C3 repair — completed qualification

**C2 closes negative for the selected large-footprint argument.** R9-Z qualifies
one capable baseline point with all160 responses/320 numerical positions and
18.830078GiB sampled simultaneous GPU use below the declared20GiB envelope.
The original0.9-utilization reservation cannot establish an intrinsic Djinn
advantage. This does not prove equal minimum footprints, optimal configurations
or a new timing ratio. All eight Z captures, including failed CPU preparation
and the pre-repair C3 counterexamples, are independently copy-verified in the
[R9-Z custody receipt](OSDI_Evaluation/resubmission_fleet/gpu_budget/CLOSURE_R9Z_20260909.json).
All285 runtime files stayed unchanged until that closure.

**C3 repair is applied and narrowly qualified on a new build.** The finite
`state_program_pure_v1` policy rejects unsafe effects/unknown fallback before
borrowing while preserving the required GRU/Kalman/CG and pure-view programs.
Native overload dispatch retains strict capability admission without changing
wire names/digests. Request cancellation joins the worker under the actual
execution guard even when cancelled repeatedly. The bounded executor drains its
current stream inside the borrow context on success and later-operation failure.
Successful execution already drained once; existing borrow events protected
cleanup. Do not relabel the latter ordering repair as observed use-after-free.

`cpu_v3` passes167 tests with no skips; two exact GPU-dependent receipt tests are
explicitly moved to the GPU stage. `gpu_v1` passes all six selected GPU tests:
three complete smoke workloads against independent native equations, one GRU
read-only/replay test, and those two generic receipt tests. The real A40 failure
control begins with queued work pending in both arms; the copied old function
returns before its marker completes, the applied function after completion.
Both preserve unchanged state/version/no receipt. Two actual GPU mutation cases
are refused before execution. One acquisition, no reroll. `audit_v2` separately
qualifies the same raw observation, exact tests,317 frozen source/input files,
actual process exits and complete monitor records. GPU is left empty.

Preserve `cpu_v1` and `cpu_v2`: main initially misclassified the two GPU tests,
then used absolute deselection names where pytest required relative node IDs.
No test was dropped; both pass in the GPU stage. Preserve `audit_v1`: a relative
capture argument failed literal command reconstruction. The canonical absolute
invocation passes with unchanged source/data, no new acquisition. The record
also distinguishes pre-GPU reader corrections from runtime repairs. Passing
selected mutation controls does not certify the whole checker or repository.

Exactly six runtime paths differ from the C3 prework: four functional paths
(including the new effects module) and two docstring-only contract corrections.
The current runtime has286 Python files. No unrelated edits, installs or commits.
The [C3 repair record](OSDI_Evaluation/resubmission_composition/c3_boundary/RESULTS_C3_REPAIR_20260909.md)
and separate custody receipt bind the actual executed bytes and preserved
failures. Same-disk backup is not independent-storage replication.

**What is still not established:** actual public-socket cancellation, immediate
abort/no-publication-on-cancel, arbitrary side streams or Tensor subclasses,
generic-subgraph effect safety, full operator transparency, mixed KV/derived
atomic custody, or a C3 comparative application benefit. Selected numerical
programs pass; this does not recertify historical whole-system measurements.

**Next scientific gate, not another implementation work order:** one named
useful task must require a responsibility that Djinn discharges through its
actual interface, with a competent factored alternative and a consequential
falsifiable benefit. Existing selected applications do not supply that witness.
No new candidate is selected; do not restart an unrestricted hunt or fund another
allocator/adapter optimization from the positive repair. Keep the selected
C2/C3 branches closed and the overall verdict NARROW until materially different
evidence warrants reopening. H100/L4 replay and manuscript work remain downstream
of a defensible contribution choice; owner-side publication eligibility remains
separate. Working mechanisms have become more trustworthy, not a proven strong
resubmission core.

### 14.41 R9-AA — owner-selected draft-led replay and bounded turnover

**Authority and objective (2026-09-09).** The owner confirms that the accepted
OSDI'26 paper was retracted for administrative reasons and cleared for ASPLOS
resubmission. Reuse accurate original prose, its architectural contribution and
benchmark families; enhance them where supported. No newly discovered C2/C3 edge
is required merely to resume the retained evaluations. This supersedes §14.40's
blanket task-witness prerequisite for cloud replay, not its observations or the
negative conclusions about the selected applications. Acceptance is positive
reviewer evidence, not certification of every old claim or current code path.

The owner now authorizes plan updates, bounded implementation/CPU/GPU
qualification and parallel agents on this machine and `na1`. This is not
authority to interfere with other users, purchase cloud instances, commit,
submit, contact chairs, or select criteria after outcomes. Readiness smokes may
use one acquisition; repetitions and publication-grade statistics come after
the retained experiment is correct and selected. Broad transparency engineering
remains deferred under §1.6. Named adapters, explicit phase/lifetime operations,
serialized execution and disclosed fixed budgets are acceptable research-PoC
choices; wrong outputs, unused metadata and unequal endpoints are not.

**Current thesis to retain:** separate shared-model, private-state and execution
lifetimes from client-process residency, using framework-level information to
manage interactive computation and memory placement. Current qualified paths
realize a bounded version; KV and continuation backing are specialized, not
proof of one unified physical manager. Show actual metadata producers and
runtime consumers with supported/unsupported coverage. Do not claim a future
analyzer currently infers arbitrary PyTorch state. Existing C1/C2/C3 categories
remain useful claim checks, not mandatory replacement contributions.

#### Retained evaluation and claim disposition

| Original family | Reuse / correction | Next readiness gate |
|---|---|---|
| H100 three-model switching, controlled 25-GB ring, 200 sequential Zipf requests | Retain switching/locality scenario. Old reload/recreate arms are controls, not proof of semantic advantage; add equal-budget pinned caching/LRU. Sequential requests are not concurrent agent density | R9-6 known-model quiescent turnover, then public A→B→A and disjoint resident coexistence. No stale ring views or hidden worker restart |
| Llama-2-70B/L4 oversized execution | Retain physical-capacity experiment. OPT-30B/A40 evidence is a different captured build/configuration; no automatic restoration of 3.2× or inference of 70B correctness from 13B | Correct actual selected checkpoint, independent outputs, actual placement/traffic and common TTFT/decode endpoints against capable offload arms; freeze sufficient host/setup resources |
| Llama-2-13B/H100 white-box depth sweep | Retain pause/intervene/resume. All comparative endpoints must reach the same final result; transfer-only is a component lower bound. Map cuts consistently, not mixed 1-based counts/0-based indices | Current continuation adapter, not unqualified legacy breakpoint path; unchanged/modified state and executed-region checks, original-model qualification before timing |
| H100 native/public overhead and plan-cache ablation | Retain model/shape sweep. No universal old 2–3-ms tax or causal subtraction of unrelated RPCs | Same actual inputs/output contract and synchronization boundary; distinguish registration/warm execution; observe real plan-cache hits and consumers for cache attribution |
| Supplemental many-live/few-active sessions | Reuse qualified real 80-session lifecycle evidence and report capable alternative results | No new fleet hunt or sweep. Do not restore 80-versus-48 inability from image counts or selected resident-only baselines |

Preserve the submitted `OSDI_Paper/Texts/` source and old captures. Historical
reproduction, current-build revalidation and strengthened comparisons are three
different records. Update manuscript numbers only from the latter's preserved
data with their actual hardware/source labels; do not retroactively certify an
old cloud run. Retaining the contribution does not require beating every
specialist, but comparisons must support the retained wording, including losses.

#### Selected work, ownership and order

1. **Main: plan and service boundary.** Update authority and claim/replay matrix;
   wire an explicit, default-disabled known-model retirement/reactivation request.
   Establish actual GPU guard ownership and refuse while any relevant request,
   session or persistent state could still use the model. No automatic eviction
   policy or general concurrent model switching is implied.
2. **Runtime agent: R9-6 retirement.** Own ring/hooks/streamer/model-cache changes
   and new focused tests. Keep default unregister/clear refusals. Preflight
   authoritative host state, finish issued compute/copies, detach model/alias
   views, retire hooks and slot state, then release only validated registration
   ranges. Preserve disjoint resident registrations. Stale retired modules must
   refuse until explicit reactivation; retain host models for measured warm reuse.
   Never disable `RING_EXCLUSIVE_STREAMING`, discard live checkpoints, or use
   worker restart as an unreported warm switch.
3. **Public-probe agent:** own new
   `OSDI_Evaluation/resubmission_replay/turnover/` harness/reducer/tests. Use
   known models, constrained aggregate residency, a real GPU-free client and
   the normal worker wire path. Independent native outputs, real registration
   and binding observations, typed live-state/stale-use refusals, actual
   transfer/load observations and same-worker identity precede any timing claim.
4. **Other-axes agent:** own new
   `OSDI_Evaluation/resubmission_replay/original_axes/` CPU/current-adapter
   common-endpoint qualification and portable readiness matrix. Reuse existing
   capacity/public runners. Qualify on an available GPU only after main assigns
   it; preparation is not a GPU or original-checkpoint PASS.
5. **Main: integrate and independently review.** CPU tests and mutation controls
   first; freeze actual dirty/untracked source and inputs; one small public
   acquisition on an exclusively scheduled A40; preserve failures and re-reduce
   complete raw evidence. Review retire→reload→stale-execution and tied-weight
   thought experiments before allowing larger switching runs.
6. **Then R9-7:** select only retained hardware cells with executable commands,
   checkpoint/host/GPU/precision budgets and independent oracle. Rent/run H100
   and L4 only with resource authority. No new application discovery is a
   prerequisite; exact original model correctness cannot be skipped.

Public PoC control is an explicit `REGISTER_MODEL` request with
`model_cache_action=retire|reactivate` and `fingerprint`. It requires
`DJINN_ENABLE_RING_TURNOVER=1` and an explicit known-model allowlist; it is not
automatic model selection. Retirement is synchronous inside the real admission
guard and its cost is charged. The normal profile retains existing refusal
behavior. CPU-only detached model retention costs host memory and must appear
in resource accounting; successful deletion of a cache key is not reclamation.

The opt-in worker requires immutable checkpoint revisions and refuses other
tensor/legacy execution protocols, async model execution and binary model
fallback. These are profile limits, not restrictions in the default service.
The current HybridExecutor plan/semantic-summary path is observability-only,
not its admission authority. An overhead replay may measure estimator/cache
cost, but cannot claim plan-driven no-OOM allocation from that path.

**Resource scheduling:** local A40 was empty at preflight. `na1` had nine active
foreign GPU processes and about 16 GiB allocated; its GPU is NOT acquired or
used while they remain. Zero instantaneous utilization is not availability.
Recheck before any remote assignment; use isolated source captures/workdirs,
separate ports and logs, ongoing process monitoring and no cross-machine timing
ratios. Parallel independent readiness runs are allowed on separate idle GPUs;
arms compared for latency must run on the same declared hardware under the
same interference discipline. No duplicate benchmark/census-only busy loop.

**Initial state (historical; execution result follows in §14.42):** IN PROGRESS,
no AA qualification result. Source before plan
and runtime edits is copied in
`artifacts/resubmission/20260909_r9aa_prework.Gu7iZP/`; the pre-plan SHA256 is
`ad8b4c46575870c07cbb48d93190573e6e37fd3dfcc3230374af727c1aecc5dc`.
HEAD is `3d4e6b7` plus preserved pre-existing changes, not a complete build ID.
Main records exact executed tests, source manifests, failed attempts and accepted
results after integration. The initial copy is not a final executed-source seal
or independent-storage backup. Overall evidence stays bounded/NARROW; replay
readiness and contribution scope must not be confused with a new performance win.

### 14.42 R9-AA execution and shortest retained-evaluation handoff

**Completed:** the default-disabled known-model turnover profile passes one
real public A→B→A qualification on the local A40. Final focused integration is
**250/250 CPU tests**, no failures/skips, with exact collected nodes, complete
logs and JUnit. The public acquisition's original50/50 is preserved; independent
review found reducer blind spots, and the corrected audit passes **53/53 on the
same saved GPU data**, with ten recorded old-PASS/new-FAIL mutations. There was
no GPU rerun or numerical-policy change. See
[R9-AA results](OSDI_Evaluation/resubmission_replay/RESULTS_R9AA_20260909.md)
for full evidence identities, corrections, limitations and commands via handoff.

**What this restores.** Explicit retirement now finishes issued work, reconstructs
authoritative pinned host state, detaches module/ring aliases and hooks, fences
stale execution and releases validated registration ranges. Explicit reactivation
uses the retained model object without checkpoint reload. Actual GPU-guard task
ownership, queued request tracking, complete session/state quiescence and pinned
model identity protect the opt-in service boundary. Default unregister/clear
refusals and fractional-registration exclusivity are not bypassed. Partial
turnover failure is unservable, not an implicit reload or silent fallback.

Review caught and repaired nonpersistent buffer placement before the public
acquisition: reactivation must restore GPT-2's attention masks before publishing
the same model object remembered by the executor's placement cache. All24 A
buffers are actually CUDA-resident before A2's forward. A/B/A2 full FP16 logits
`[1,23,50257]` equal the independent native results exactly. A and B differ, so
wrong model selection is observable. Live-state retirement and stale wire use
return the required typed refusals. Both final retained model inventories are
detached to CPU; the same worker/ring was reused and final GPU process census
is empty after shutdown.

**Do not enlarge that result:** each individual model is fully resident in a
343,597,383-B ring; only their aggregate exceeds it. This is not physical GPU
oversubscription, public fractional-streamed turnover, disjoint simultaneous
resident GPU qualification, 50-token autoregressive switching, or a latency
comparison. All sessions must close before a switch; parked cross-model state
is outside this PoC. The VMU slab stays allocated while the worker lives, and
retired CPU modules are intentionally retained. Ring reuse is not slab return
to another process or zero host footprint. The copy tracer covers ring-associated
operations, not every CUDA transfer.

**Other retained axes:** the actual continuation executor/store, an independent
full forward and a retained-worker control reach the same complete output for
three-layer GPT-2/Llama/OPT at every cut and two seeds. Unchanged/modified state,
immutable reuse and final norm/projection/head visits are checked; an omitted
Llama final norm is detected. Component captures pass18/18CPU and separately
18/18A40 on their copied source. They precede the final turnover build and are
not actual13B/H100 or70B/L4 qualification. The
[readiness matrix](OSDI_Evaluation/resubmission_replay/original_axes/READINESS.md)
records commands and the original cut-index, input-shape and plan-consumer
discrepancies. An inspected script does not identify an unrecovered cloud run.

**Next, in order; no fresh scientific permission is needed within this scope:**

1. The short three-model policy trace under
   `OSDI_Evaluation/resubmission_replay/switching_policy/` is prepared and
   independently reviewed:38 stdlib CPU tests pass. Its12-request synthetic
   fixture, independent LRU history auditor, packed-versus-contiguous placement,
   unknown-resource handling and response/close/full-cycle timing contract are
   sealed in `20260909_r9aa_switching_policy_cpu_v1`. Legal post-response cleanup
   is charged without biasing response latency; GPU launch refuses. These are
   preparation checks, not a GPU or baseline result. Resolve pinned model identities
   and measured footprints before launch; synthetic sizes remain labeled.
2. Qualify actual disjoint coexistence, resident hits, alternative LRU victims,
   and the same50-token generation endpoint. Use the new guarded lifecycle
   methods and existing `ModelLRUPolicy` selection logic where useful; do **not**
   revive legacy `ModelSwitchCoordinator` eviction/defrag. Capture independent
   per-model outputs before any ratio. A small trace first, not200 requests.
3. Pair Djinn with an equal-byte-budget **pinned-host retained-worker LRU**.
   Original pinned no-cache/pageable/recreate arms are explanatory controls,
   not the capable comparator. Report observed hits/evictions, actual copies,
   completed-work latency and host/device storage. A baseline retaining immutable
   authoritative CPU weights legally avoids eviction D2H. Djinn's present
   host reconstruction, tied-weight duplicate ring allocations and fragmentation
   must be charged, not imposed on the baseline. A new host-retention policy
   requires explicit memory accounting and requalification before timing.
4. If qualified, one bounded200-request declared Zipf pilot. An unfavorable
   capable-baseline result revises the switching efficiency claim; it does not
   retrospectively invalidate a correct mechanism or force a new-application
   hunt. Publication repetitions/order/statistics are chosen prospectively.
5. In parallel, prepare the matched128-token forward-overhead acquisition and
   actual13B/70B checkpoint/resource/oracle gates. Rent H100/L4 only after the
   selected cell is executable and resource spending is authorized. No A40
   stand-in or smaller-model oracle certifies an untested original checkpoint.

**Resources and custody:** three agents worked on disjoint runtime, qualification
and other-axis tasks, then cross-reviewed. Main integrated and scheduled the two
small local GPU acquisitions; both ended empty. Repeated read-only `na1` checks
found nine foreign GPU processes (about16GiB). No remote GPU was used and nobody
else's process was interrupted. Parallel independent jobs may use `na1` once it
is actually available; comparative arms stay on the same hardware.

Public capture `20260909_r9aa_turnover_public_v1` contains511 sealed files and488
source-boundary entries. Corrected auditv3 and final CPUv2 are separate immutable
captures; all287 captured runtime Python files still match at closure. The full
repository suite was not run. Two review-bytecode incidents added only generated
extras; all original recorded files verified unchanged. The exact extras were
moved to recoverable incident directories, failed auditv2 preserved, and the
audit runner fixed/tested to avoid writing into frozen source. Copy-only custody
uses the approved same-disk destination
`/home/anna_yoon/djinn_evidence_backup_20260905T220838Z/r9aa_20260909_OsJDwdSB/`;
the root manifest covers original/failed/corrected captures, sidecars, incident
files and final records. This is not independent-storage replication. No commits,
cloud spending or manuscript edits occurred. HEAD remains`3d4e6b7` plus the
captured dirty/untracked source.

**Big picture:** replaying the original contribution is selected and a concrete
switching implementation blocker is removed. Comparative C2/C3 value remains
unestablished on the closed applications, but it is not a blanket veto over
these original axes. The next scientific uncertainty is the retained switching
claim against a caching alternative, not whether to keep inventing applications.
The complete original evaluation set and a strong submission are not yet proved.

### 14.43 R9-AB — three-model G50 comparison and independent runtime review

**Owner authorization:** proceed with the next selected work in parallel, with
separate implementation/correctness/efficiency review. Main owns protocol,
reduction, integration, resource scheduling and scientific acceptance. Agents
own the public driver, capable pinned-host baseline and independent runtime
review respectively. No commits, dependency installs, cloud spending, old
capture edits or interference with other GPU users are authorized by this packet.

**Prospective bounded scope:** use the existing12-request non-Zipf diagnostic,
23 fixed input IDs, batch1, eagerFP16, greedy50 actual generated tokens with
EOS observed but stopping disabled. Local cached stand-ins are
`gpt2@607a30d783dfa663caf39e06633721c8d4cfcd7e`,
`gpt2-medium@6dcaa7a952f72f9298047fd5137cd6e4f05f41da`, and
`distilgpt2@2290a62682d06624634c1f46a6ad5be0f47f38aa`.
These are not the original7B/H100 checkpoints or original200-request sample.
The protocol and independent CPU meta-geometry/checkpoint-blob hashes are
frozen before acquisition; each executed arm receives its own source seal.

**Fairness and cost definition:** both arms have a1GiB logical weight-cache
ceiling. This does not assert equal total HBM or allocator reservation. Djinn
uses the existing prospective `GENIE_VMU_TEXT_CAP_GB=1.0` together with a1GiB
ring; all selected models use the ring, with no other declared Text requirement.
This avoids reserving the old tiny-ring configuration's unused Text slab before
it is allocated. It is a selected configuration to qualify, not a new runtime
optimization or reinterpretation of R9-AA's memory observation. Report actual
Text backing, CUDA live/reserved peaks and auxiliary buffers separately.

The baseline keeps immutable pinned CPU storage, shares tied weights and may
discard GPU copies without D2H. Use its actual unique storage sizes and packed
byte-capacity constraint, not Djinn's duplicate allocations or contiguous model
ranges. Predict each arm's LRU transitions independently. Host memory has an
8GiB **observed whole-process VmHWM acceptance gate**, not an OS-enforced
allocation limit; count all retained host images and setup/warm peaks. Never
turn unknown counters into zero or require matching victim vectors across arms.

Both arms prepare all three host models before timing and begin with no device
resident model. Djinn does cold register→retire once per model; subsequent
requests must not reload checkpoints or restart the worker. Output correctness
is all50 generated IDs plus raw final-step full-vocabulary logits, against a
separately loaded ordinary HF `generate` reference with exact repeats. Lossless
FP16-value→FP32 CPU storage normalization is not a numerical tolerance increase.
No fitted epsilon or exact-token relaxation is selected. Final outputs, actual
resident ranges, complete tensor inventories, native input/revision identity,
close cleanup, actual copies and repeated host-image reuse precede any ratio.

**Order:** CPU tests/review → frozen independent native reference → capable
baseline and real public12-request qualification → independent saved-data
reduction and mutation controls. One acquisition per unchanged arm suffices for
this readiness phase. Correctness failures are preserved and diagnosed, not
rerolled. The GPU-free client, real wire and guarded known-model lifecycle stay
in scope; no legacy coordinator or generic concurrency expansion is selected.
Timing distinguishes response delivery, close ACK and full service-cycle end.
Baseline native-worker and Djinn wire endpoints must be labeled; instrumentation
and observer work cannot be silently treated as uninstrumented serving time.

**Efficiency review priority:** inspect alias/storage lifetime, disjoint-neighbor
preservation, buffer reactivation, GPU guard ownership and G50 cleanup. Current
blocking per-tensor D2H/H2D, duplicate tied residency and fragmentation are
potential costs, not proof of optimality. First acquire the fair comparison;
optional host-backing retention or fully-resident alias packing needs explicit
cost accounting and requalification, not a mid-run change to rescue a number.

**Historical pre-acquisition status:** IN PROGRESS. CPU/meta checks have verified the third cached
checkpoint is materialized and constructible; this is not GPU qualification.
The local A40 is idle. A fresh `na1` check still sees nine foreign GPU processes;
it remains unused until genuinely available. Parallel agents can prepare/review
while one local GPU acquisition runs; comparative arms remain sequential on
the same device. The200-request pilot and remaining original hardware cells
follow a qualified short comparison, not green helper tests alone.

#### R9-AB acquisition update and selected next control

The native, baseline and public acquisitions under
`artifacts/resubmission/20260909_r9ab_{native,baseline,public}_v1/` completed
on the local A40 without sampled foreign GPU processes; all final GPU censuses
are empty. Independent review of their unchanged raw captures verifies both
native repeats and all24 actualG50 outputs/full final logits, independently
reconstructed LRU histories and actual own-registration ranges, buffer placement
and cleanup. The separately written
[R9-AB review](OSDI_Evaluation/resubmission_replay/switching_compare/REVIEW_R9AB_20260909.md)
records the measured limits. The31-group independent reducer qualifies the
saved inputs; the sealed `20260909_r9ab_mutations_v1` audit detects all42
enumerated corruptions and verifies unchanged input captures. This establishes
discrimination for those cases, not completeness of all runtime checks.

Both arms observe six hits, six misses and four evictions. The baseline packs
unique tied storage; Djinn transfers2,759,333,888 weight bytes H2D versus
2,244,702,208 and incurs1,371,230,720 victim-weight bytes D2H versus zero.
These are API-copy observations, not hardware bandwidth counters. The more
important finding is that resident hits with zero model/buffer copies remain
roughly twice as slow: A538–549ms versus271ms, B1,053ms versus527ms,
C288–290ms versus141ms. Most of the gap is inside worker execution. It is
not established as RPC overhead, a ring-transfer limit or an inevitable cost
of the abstraction. The whole12-request timings also include first kernel use;
host-prepared does not mean all forwards are warmed. No paper ratio follows.

**Selected control before acquisition (now completed below):** one same-worker resident-A
diagnostic with identical23-token input, actualG50 output, close contract and
independent native oracle. Warm once, then toggle only the Python model-copy
observer in a short reversed-order ON/OFF/OFF/ON control. Source/invocation,
actual observer-mode boundaries, enclosing worker/wire timing, placement and
complete output must be captured. Disabled observation makes transfer evidence
UNEVALUATED in this diagnostic, not measured zero. This is a distinct capture,
not a re-reduction or replacement of the fully observed qualification.

If observer removal does not explain the hit gap, isolate production
`no_grad` versus baseline `inference_mode`, then import/dispatch/stream
differences one factor at a time. Do not blanket-enable inference tensors in
the service: later state mutation and restore semantics require their own gate.
Do not remove guard ownership, correctness checks or lifecycle work to improve
a timer. An instrumentation fix is measurement repair, not production speedup.
The fully resident profile installs no streaming block hooks; optimizing them
cannot explain these hit costs. Host-backing retention and tied packing remain
later candidates only after this discriminator. This changes work order from
the pre-result transfer hypothesis; it does not change acceptance criteria or
reopen the closed C2/C3 application search.

**Observer discriminator executed:**
`20260909_r9ab_observer_v1` passes53/53 listed checks with actual original/wrapped
method identities observed inside the worker. All fiveG50 outputs, including
warmup, match the independent native IDs and final logits. Warm measured worker
spans are515.925/511.183ms ON versus496.063/495.782ms OFF. This small diagnostic
effect does not explain the roughly twofold baseline gap; it is neither a
production speedup nor a statistical estimate. No runtime source changed.
The next control was prospectively specified as: observer OFF,
one residentA, warmup then no-grad/inference/inference/no-grad. The context may
surround only the synchronous generation function, never an `await`; preserve
actual gradient/inference flags and unchanged parameter `requires_grad` flags.
Fresh sessions are explicitly closed; inference-cache restoration or later
mutation remains unqualified even if these outputs pass. Do not promote a
diagnostic mode into the general service without a separate lifetime gate.

**Execution-mode discriminator executed:**
`20260909_r9ab_execution_mode_v1` qualifies48/48 checks and all five independent
G50 ID/full-logit comparisons. The observer is OFF; actual synchronous
no-grad/inference boundaries and all148 unchanged parameter-gradient flags
are observed, not inferred from the request. No-grad worker spans are
458.244/357.480ms; inference spans444.460/444.439ms. The approximately22%
no-grad change defeats a causal mode conclusion. No production mode switch or
speedup is selected. Fresh inference caches close correctly here; later mutation
and restoration remain outside this diagnostic's qualification. Both controls
pass independent re-reduction against their complete saved outputs and sources.

**Next priority, not another flag sweep:** run the independent plain decode
body and the production loop in one warmed worker, on identical resident model
bindings, stream, context and inputs. Compare all outputs/forward counts and
profile Python dispatch/factory calls, CPU launch gaps, CUDA kernels and fences.
The baseline's decorated `ordinary_greedy` always enables inference mode; a
matched no-grad control must use its `.__wrapped__` body. Worker factory wrapping,
stream choice and residual loop/service work remain hypotheses, not causes.
Record available clock/load observations; GPU idleness is not host exclusivity
and CUDA-event elapsed is not pure kernel time. Preserve any negative result.
Only an attributed cost justifies a targeted optimization and requalification.

The200-request pilot follows this bounded diagnosis; a favorable ratio is not
its acceptance condition. If the cost remains unresolved after the named
control, retain that limit and proceed with an honest scoped comparison rather
than creating an indefinite hardening prerequisite. The other original axes
can prepare independently. No new C2/C3 application search is selected.
See the [R9-AB result](OSDI_Evaluation/resubmission_replay/RESULTS_R9AB_20260909.md)
for endpoints, costs, qualification scope and final custody.

**Preserved integration failures:** finalCPUv1/v2 both stop at collection,
first on duplicate test module names, then on a script-directory shadow of an
inherited bare import. The initial `python -m pytest` regression did not exercise
the qualifier's own script launch path. Preserve both sealed failures; neither
establishes a runtime regression or a complete focused PASS. Qualify the actual
child entrypoint and freeze a fresh full focused capture before closure. No
historical test files or GPU observations are rewritten to resolve this.

**R9-AB bounded closure:** `20260909_r9ab_cpu_final_v3` now qualifies382 primary
test nodes and26 separately reported subtests across18 focused files, with no
failures, skips, incomplete nodes or collection errors. It executes the actual
child entrypoint for the import regression; the nested113 nodes/2 subtests are
not added to the main counts. All487 captured executable sources stay unchanged
during qualification; all287 runtime sources still match the public acquisition.
CUDA stays hidden/uninitialized in this gate. No full repository suite, new GPU
trial, runtime patch, dependency install, manuscript edit or commit is claimed.
The capture manifest SHA256 is
`bc3ae34d0e5c01882aa3c07a2044de9ee71fc2d283c5aff87c9ddcbe9a7bfd2a`.

The [R9-AB custody receipt](OSDI_Evaluation/resubmission_replay/R9AB_CUSTODY_20260909.json)
indexes the authoritative copy-only manifest under the existing owner-approved
backup root outside all worktrees. Its file inventory includes all11 captures
(including failedCPUv1/v2), guard sidecars, executed/current packet sources and
the final records. Read the manifest status and hashes to verify custody; the
receipt is not a scientific PASS assertion. Same-disk preservation is not
independent-storage replication. The local GPU is empty after the acquisitions;
`na1` was not used because local capacity sufficed and its preflight was shared.

### 14.44 R9-AC — parallel evaluation work, bounded execution attribution

**Owner authorization and objective:** proceed with the recommended work using
parallel subagents. Preserve the original architectural contribution and selected
evaluation families under §14.41; no replacement C2/C3 discovery gate. This packet
adds executable evaluation readiness and one bounded attribution experiment,
not a general runtime-hardening campaign. Main owns scope, reduction acceptance,
GPU scheduling and final custody. Existing dirty/untracked files remain owned
by their prior workstreams; no commits, dependency installs, cloud purchases,
manuscript rewrites or old-capture edits are selected.

Pre-edit identity is sealed in `20260909_r9ac_prework_v1` (505 files;
manifest SHA256`7a4d7a71bbb9310d16297b4e6c5a5cbbfc58c3ef4d10895f9b25a62b9454736a`).
HEAD remains`3d4e6b7` plus captured source; no unfinished acquisition or foreign
local GPU process was observed at this packet's preflight. Recheck before launch.

#### Parallel lanes and acceptance

1. **Execution-attribution agent — `execution_attribution/`.** Reuse the existing
   R9-AB diagnostic-only worker seam without changing its frozen helper files or
   production runtime. One retained pinned GPT-2 A model, the same23 input IDs,
   eagerFP16/batch1/G50, copy observer OFF, no-grad and unchanged parameter flags.
   Select production `run_generation_loop` versus the independent baseline's
   undecorated `ordinary_greedy.__wrapped__` body in the same worker/model/stream.
   Warm each once; observe P/B/B/P; then acquire one separately profiled request
   per loop. The profiling requests are not uninstrumented timing samples.
   Minimal identical forward observation records actual call count, shape,
   stream and context without per-forward device synchronization. Check all
   generated IDs and full final logits against the sealed independent native
   reference, actual unchanged resident bindings, owner/close state and exit.
   Separate loop-body, contract-adaptation, worker and wire intervals. Preserve
   actual CPU profiles, CUDA operator/kernel records and trace files; missing
   profiler data remains unavailable, never zero GPU work or a complete diagnosis.

2. **Overhead agent — `forward_overhead/`.** Implement a separate configured
   resident-forward evaluation through the real GPU-free client/worker and an
   ordinary retained native worker. Use pinned GPT-2 A, an explicitly frozen
   128-token vector, eagerFP16/batch1, forward-only with no generation hints,
   and checkpoint `use_cache=True` equally in both arms. Full `[1,128,50257]`
   logits must reach CPU at both recorded endpoints and be preserved; no
   last-position-only comparison. Independent native reference repeats twice;
   fixed exact-value comparison, no post-result tolerance choice. Two warmups
   and three observed forwards per arm suffice for this readiness gate.
   The public profile disables turnover, retains the default ring threshold,
   and prospectively caps Text at1GiB; report this as configured, not an
   unconfigured default or equal total-HBM claim. Record actual model call count,
   source/input identity, complete response, setup, CPU launch, synchronized
   device intervals, output materialization and client-complete latency.
   Observe session cleanup and any extra KV copying; a logits-only baseline is
   not required to copy unrequested KV. Different native/public transport
   endpoints remain explicit. This independent lane's placement/input difference
   prevents a causal generation-versus-forward conclusion from cross-packet ratios.

3. **Original-model readiness agent — `model_readiness/`.** Inspect submitted
   evaluation source, cached revisions/config/tokenizer/weight materialization,
   installed-version construction and actual runner paths. Local first; explicitly
   scoped read-only `ut`/`na1` inspection may locate retained artifacts, not launch
   GPU work or select another user's files as input. No weight load, download or
   dependency upgrade in this lane. Produce CPU helpers/tests and sealed evidence
   for the13B white-box,70B capacity and original switching roster gates. Name
   absent inputs and architecture-specific glue honestly. A mirror revision is
   not recovery of an unknown original revision; a tiny adapter test is not
   actual-model qualification. Count/index conventions, exact inputs, common
   output endpoints and resource assumptions precede launch commands. No
   ``change the model name'' claim unless the selected runner actually supports it.

4. **Main — protocol, cross-review and acquisition.** Read the actual execution
   seams, review CPU/mutation controls and source boundaries, then schedule one
   bounded GPU acquisition for each ready lane. Agents prepare in disjoint new
   directories; freeze each lane before its acquisition. Capture source, model
   identity, complete outputs, failed attempts, process/guard state and resource
   observations. Ask independent reviewers to reduce the saved evidence rather
   than repeat producer PASS claims. No requirement to rerun the full repository
   suite or collect publication repetitions for these narrow readiness gates.

#### Decision and resource boundaries

If production alone remains slower under matched conditions, profile its extra
work before selecting a patch. If both loops are slow, investigate the shared
worker/model/environment path. If the gap disappears, preserve the context and
ordering limitation; do not invent a production speedup. A diagnostic cannot
promise recovery of the previous2× gap. Any optimization must be scoped to an
identified cost and separately requalify the public contract.

After this bounded attribution, proceed with the declared switching pilot even
if some cost remains unresolved. A favorable ratio is not an acceptance gate.
Do not pause overhead, white-box or capacity preparation while awaiting this
diagnosis. The newly qualified helper/evaluation paths are improvements to the
original replay; they do not restore withdrawn numerical claims.

Local GPU acquisitions remain sequential and monitored. Independent lanes may
use `na1` only after a fresh check establishes a genuinely available device;
zero utilization with foreign resident processes is not availability. The last
check found nine foreign processes, so no remote GPU is currently selected.
Heavy local CPU tests should pause during short timing acquisitions where
practical; record clock/load observations and do not assert host exclusivity.
Final closure preserves all new raw/source records outside worktrees using the
existing approved copy-only policy. Same-disk backup is not device-failure backup.

#### R9-AC completed outcome

Main acquired the same-worker diagnostic and native/public128-token forwards
sequentially on the local A40, with empty final GPU censuses. Attribution
passes102/102 checks and all eightG50 outputs match the independent native
reference. P worker spans498.500/494.887ms versus B501.749/496.497ms: a large
production-loop-specific explanation is not supported in this matched context.
No rewrite or global inference-mode switch is selected. Shared launch/context
cost remains unresolved versus the standalone baseline.

Both reviewers caught an annotation in the CUDA-tagged event list. Filtered raw
Chrome kernel/DMA unions are59.626/59.635ms, not the annotation-inclusive whole
profile spans844.768/606.733ms. Preserve the original capture and labeling error;
the current collector label and CPU assertion were corrected without changing
event selection. Profile overhead prevents transferring these busy fractions
to the unprofiled requests or claiming a production speedup.

Forward acceptance passes17/17 including reducer source identity: all seven
native and five public complete FP16 tensors match the two independent native
repeats. Each is `[1,128,50257]`,12,865,792B; all24 KV leaves remain on GPU
until cleanup. The three native response intervals are13.195/7.922/7.700ms;
public104.712/90.357/91.490ms, with worker spans15.767/14.563/16.311ms. Remaining
time is not pure network time. Different hardware/output boundaries prevent
a controlled historical refutation, but this point cannot substantiate the
draft's small fixed-tax claim. Do not discard the slow native observation.
Scopev1 remains as pre-review preparation; the GPU arms use strengthenedv2.

The metadata-only original-model audit finds missing13B/70B inputs in its
scoped caches, OPT-specific offloaded-oracle glue, and a1031-token legacy prompt
under the actual UT mirror tokenizer. Declared13B/70B shapes construct on meta;
this does not qualify absent checkpoints. One declared70B fp16 image is128.479
GiB, above local125.488GiB physical RAM before current staging copies. Require
explicit host/setup resources for that route, not an unsupported universal
impossibility claim. No original-model GPU run, download or remote GPU use.

Final focusedCPU qualification passes115 primary tests and24 separate subtest
reports, with no failures/skips/collection errors. All471 executable sources
and captured JSON/TOML inputs stay unchanged during the gate. All287 runtime
files remain unchanged from pre-work. The old382-test/full-repository suites
were not rerun. Main reverified all nine new capture seals. Full evidence,
interpretation and custody are in the
[R9-AC record](OSDI_Evaluation/resubmission_replay/RESULTS_R9AC_20260909.md).

### 14.45 R9-AD — one declared200-request switching pilot

The next authorized step is §14.42 item4, not another unbounded overhead
diagnosis. Keep the R9-AB pinned A/B/C checkpoints, P23/G50, FP16/eager/batch1,
complete output/close contract, empty initial device caches and1-GiB logical
weight ceiling. Compare the actual public service with capable pinned-host
retained-worker byte-LRU; allow its legal tied-storage packing and immutable
host backing. The native A/B/C references remain applicable only because the
numerical model/input/output contract is unchanged. Their old short trace is
not rewritten or represented as200 requests.

Freeze exactly one seed20260909, rankA/B/C, Zipfalpha1 trace of200 selections
before acquiring either arm. Record the exact sequence, generator and digest.
No trace search, unfavorable-prefix removal, baseline weakening or repeated
trials for favorable numbers. Both arms execute the same sequence. Expected
policy counts are predictions until actual histories independently validate.
First kernel use remains in the trace; host preparation is not GPU warmup.
This is an A40 scaled pilot, not the original model roster/H100 publication
campaign and not evidence that hit rates generalize across footprints.

The old short harness repeats its complete copy history in every observation.
A blind200-request expansion risks quadratic evidence memory/serialization.
One new-directory, lossless append-only ledger adapter is allowed; it must
retain every actual copy event, prefix identity/order and separately observed
storage/owner state. The reducer must reject deleted/rewritten/foreign prefixes,
bad counters and missing requests. Preserve actual service/response endpoints;
observer/evidence overhead is outside response time but remains part of the
acquisition episode. Do not change model policy/runtime or omit data to make
this fit. If the bounded adapter cannot qualify, stop that pilot honestly.

Agents prepare/review disjoint new helpers; main owns the prospective freeze,
guarded sequential same-device acquisitions and independent saved-data
acceptance. CPU tests and mutation controls precede launch; no full suite or
publication repetitions are required at this stage. Keep local resource
guards and the existing source/copy-only custody policy. No runtime edit,
dependency install, new C2/C3 hunt, cloud purchase or manuscript edit is
selected. Actual13B common-output adapter/input preparation remains the next
independent original-axis task; missing inputs do not invalidate the reusable
architecture or authorize publishing unqualified original numbers.

#### R9-AD completed outcome

One baseline arm and one public arm executed the complete frozen200-request
trace on the local A40, sequentially and guarded. Final saved-data acceptance
passes409/409, including source/input identity; an independent reviewer reruns
408 underlying checks and rejects eight targeted corruptions of actual saved
evidence (unsealed review probes, separate from the frozen CPU/acquisition gates).
All400 responses'50 IDs and full final logits match the independent
native references. Owner/lifecycle/physical-placement/copy histories qualify.
CPU qualification passes29 primary tests plus40 subtests; no full-suite rerun.
All287 runtime sources remain unchanged. Both guards exit0 with no foreign
GPU process in75/157 samples and empty final GPU censuses. No remote GPU use.

Observed baseline/public hits are150/116, misses50/84, evictions48/83. Response
totals63.299867/124.609870s and service-cycle totals63.311693/125.094512s are
unfavorable to Djinn. The single-trace response ratio1.96856 is not publication
statistics or an original-roster result. The baseline packs unique tied storage;
Djinn's larger per-name ring footprints prevent A+B fitting. Contiguous
fragmentation is a distinct limitation; alias dedup alone need not recover150
hits. Do not extrapolate these GPT2-family footprints to untied original models.

Non-overlapping generation spans total62.353894/114.605928s:52.252034s of the
61.310003s response gap lies there. Public observed worker spans total113.179706s,
so transport outside that boundary cannot explain most of the difference.
This is a timing partition, not a causal overhead fraction. R9-AC already
showed both decode bodies inherit the slower worker context; no loop rewrite
or claim that packing/host retention alone fixes the main gap is justified.
If another performance task is selected, prioritize this shared execution
cost, while continuing the independent original-model preparation below.

The lossless observer stores37,407 actual API-copy records over212 frames;
the repeated-prefix representation would transmit3,741,765 entries. Worker
and receiver histories agree exactly. Cumulative CPU scans remain; no O(N)
CPU claim. Observer/evidence gaps inside the episode are4.906734/23.282576s,
separately disclosed from response timing and post-trace serialization. Logical
weight equality is not equal total HBM, aggregate host cost, or measured DMA
bandwidth. Empty ownership does not free Djinn's retained1-GiB arena; process
exit does. The unfavorable result is retained in the
[R9-AD record](OSDI_Evaluation/resubmission_replay/RESULTS_R9AD_20260909.md), with
combined R9-AC/R9-AD copy-only custody. No new C2/C3 hunt or cloud campaign.

### 14.46 Next — original13B common-output adapter/input preparation

Historical work selection; CPU preparation is completed in §14.48 below.

The next independent original-axis work is the reviewed
[13B work order](OSDI_Evaluation/resubmission_replay/model_readiness/WHITEBOX13B_WORK_ORDER_20260909.md).
Implement a new scoped runner/reducer and fail-closed input/resource packet;
do not pass13B into the existing three-layer/vocab128/1-MiB fixture or silently
extend its GPT2/OPT-only trace assumptions. Reuse the production Llama adapter,
independent full-forward oracle and competent retained-state implementation.
Use disjoint subagent ownership for scope, acquisition and independent reduction.

CPU preparation can proceed with a40-layer tiny-width Llama exercising exact
cut counts1/10/20/30/39 (indices0/9/19/29/38), independent unchanged/modified
outputs, identity after modification, actual tail/norm/head visits and refusal
controls. Separately validate2048-ID/shape metadata. This qualifies structural
adapter behavior, not13B values, placement, performance or public-path behavior.
The actual13B checkpoint/revision and original submitted revision remain absent
or unknown; never substitute the inspected7B mirror or let offline launch fetch
missing weights. No download/install/cloud purchase is selected by preparation.

Preserve the full common output: `[1,2048,32000]` FP32 logits,250MiB per request
despite FP16 parameters. Freeze inputs, positions, precision, numerical policy
and budgets before acquisition; include context/working copies, output conversion,
serialization and source/evidence storage. A nominal24.244-GiB model footprint
is not proof of whole-worker fit. Use measured/configured resource gates before
main schedules a separate local actual-model qualification or cloud replay.

The current capture completes the first full forward and then publishes state:
this is captured-intermediate replay, not an early-stop breakpoint. Charge and
report capture/park and whole-episode work as well as restore-plus-tail. Retain
full recomputation as a common-output control; pure DMA/recompute-to-cut are
component lower bounds. The capable retained baseline may use pinned backing,
legal reuse and only the semantics the task requires. No large win is guaranteed
against a worker executing the same suffix. Favorable outcomes are not gates;
correct current-build replay strengthens evaluation even when losses remain.

### 14.47 Owner update — shared functional testing on na1

The owner explicitly authorizes GPU development and functional tests on `na1`
alongside the existing memory-resident jobs; performance checks remain on the
otherwise idle local machine. This supersedes the earlier blanket refusal to
use `na1` whenever another GPU process exists, for functional work only. It does
not authorize killing, resetting, reconfiguring or modifying other users' jobs.

A fresh read-only snapshot found nine GPU processes on `na1`, zero instantaneous
device utilization and29,344MiB free. The local device had no compute processes
and45,519MiB free. These observations are not reservations or proof that peers
will remain inactive. Keep shared tests short, declare their allocation and
free-headroom budgets before launch, and monitor resource pressure. Stop or
defer only our own work if its budget/headroom requirements cease to hold.
Do not claim zero interference or a hard allocation cap from sampled counters.

Do not weaken `resubmission_pilot/run_guarded.py` or relabel shared captures as
exclusive runs. Use a separately identified shared-functional execution profile
with explicit peer/resource observations; shared-run timings may be diagnostic
only, never performance comparisons or submission latency/throughput evidence.
Keep both timed comparator arms on the same idle local machine with unchanged
strict monitoring. Independent helpers use isolated workdirs/source snapshots;
source integration and requalification precede a changed build's measurements.

Prefer small structural Llama/adapter tests and comparator bring-up on `na1`.
Do not initially place an actual13B run there merely because its nominal24.244
GiB weights fit in28.656GiB currently free: workspaces, state, output buffers and
headroom still need a measured/declared budget. Larger qualification may use the
local A40 between timing acquisitions. Actual13B inputs remain unavailable in
the inspected caches, and this scheduling update does not authorize downloads,
installs, cloud purchase, change numerical criteria or complete any qualification.

### 14.48 R9-AE — parallel CPU preparation closed; actual-model replay next

Three agents owned disjoint scope/input, acquisition/baseline, and independent
reduction files; main owned the integration gate and a bounded execution-cost
diagnostic. Cross-review preceded the freeze. The final
[CPU capture](artifacts/resubmission/20260909_r9ae_cpu_v1/summary.json) passes
116/116 saved-data checks and147 primary tests plus113 subtests, with no
failures/skips. All516 captured source files stayed unchanged during that gate.
All287 runtime Python files remain unchanged from the preceding execution
boundary. No commits, installs, downloads or manuscript edits were made.

The new [five-cut package](OSDI_Evaluation/resubmission_replay/whitebox_13b/README.md)
executes a40-layer random Llama, width32/vocabulary128/seven tokens, FP32 on CPU.
It saves75 complete outputs over cuts1/10/20/30/39: independent full forwards,
production/retained captures, unchanged suffixes, donor intervention and identity
after intervention. Actual block/norm/head calls, immutable backing, ownership
refusals and cleanup are observed. Separate retained authoritative host images
remain observed after restore, not just current-state copies. The public
algorithm releases full outputs after the evidence sink; modeled transport
tests do not qualify a real client/worker. CPU state copies are not physical GPU
parking. Tiny numerical bounds are not promoted to actual13B equality.

The actual profile remains NOT_LAUNCHABLE. Its19 unresolved prerequisite entries
include one checkpoint-identity entry and explicit input/resource fields; they
are not19 new owner decisions. Submitted revision remains unknown. The selected
matrix requires at least19,660,800,000B (18.31GiB) for75 raw FP32 output payloads,
before tensor containers, source, state and additional public captures. The work
order's earlier10-output illustration has been corrected to this selected matrix.
Neither nominal24.244GiB parameters nor declared resource floors qualify GPU fit.

#### Bounded context diagnostic — no speculative optimization selected

One guarded local-A40 acquisition used the same resident GPT2 model/stream,
P23/G50, FP16/eager, with no-grad/inference controls before and after importing
Djinn, then a reversible wrapped/original-factory crossover. All18 complete
visit outputs and two HF-generation references agree exactly. Original reduction
passes25/25. Independent review found that its clock checks could not reject an
overlapping serialized history; the unchanged acquisition re-reduces26/26 with
that extra check, strict integer token IDs and uniform factory inventory. Both
the original executed reducer/verdict and the strengthened checker are preserved.

Warmed no-grad/inference means are313.403/278.703ms before import and
331.539/295.077ms afterward. Reversible wrapped/original-factory means are
330.213/312.038ms, an18.175ms contrast (5.50% of wrapped time) in this component.
Two observations per condition are diagnostic, not publication statistics.
Import order is irreversible, so the before/after contrast is not isolated
causal attribution. Neither effect explains the approximately500ms same-worker
execution in R9-AC, or predicts the improvement from a service implementation
change. Do not globally enable inference mode or bypass factories on this basis.
The strict guard exits0, reports no sampled foreign GPU process and leaves the
local GPU empty. No `na1` GPU job was necessary for this CPU-heavy packet.

#### Shortest next dependency order

1. **Actual inputs:** obtain an authorized materialized immutable13B snapshot,
   tokenizer and complete weight identity; freeze one2048-ID recipient/donor
   pair, mask, positions and construction without outcome search. Local-only
   preparation continues to refuse missing fields. This is current-build
   revalidation if the submitted revision cannot be recovered. Download/install
   or cloud acquisition is a separate scope change, not implied by a tiny PASS.
2. **Actual roles, in parallel:** one lane implements native/retained resident
   GPU launch and full-output/state/resource observations; a second implements
   the real public worker/client launch and worker observations using the tested
   transport seam; a third independently reduces actual observations and reviews
   baseline/endpoints. Use new actual-role wrappers. Do not simply remove the
   tiny-only guards or change its CPU/FP32/head-dimension8 reducer assumptions.
3. **Main qualification/merge:** verify source/input identity and declare
   model, state, workspace, output, client and evidence budgets. One cut first,
   then the five-cut matrix with the prospective actual numerical policy.
   Observe real dtype, eager/no-KV mode, model placement and complete CPU outputs;
   physical reclamation and cleanup require worker observations. Preserve a
   failed gate; do not relax precision or seek another prompt after results.
4. **Timing, then remaining original cells:** only after correctness/resource
   qualification, compare complete public-service endpoints with a capable
   retained-state service and keep native worker-only time separate. Charge
   initial full capture, park, restore, suffix and whole episode. Use one bounded
   pilot before publication repetitions; then finish remaining original-model
   readiness and schedule adequately resourced cloud replay separately.

**Resident-placement trap to resolve before the first actual launch:** the
scope's `ring_capacity_bytes=0` is an intended observation, not a runtime disable
switch. `GENIE_VMU_RING_BUFFER_GB=0` means derive a ring window. V23 registration
compares weights with `GENIE_VMU_RING_THRESHOLD` times driver-free memory **after
the eagerly allocated Text slab**. The default50% Text budget cannot hold the
declared24.244GiB on this A40; `GENIE_VMU_TEXT_CAP_GB` only shrinks a ratio-derived
budget. Prospectively set and validate the existing Text/Data/Stack ratios, cap
and routing threshold; observe actual Text-backed, non-ring registration.
Check both sufficient Text space and remaining execution/output/state headroom.
Neither zero ring size nor a large threshold proves fit. No runtime redesign is
established as necessary by this inspection. See `djinn/config.py`,
`UnifiedVMU.__init__` and `ModelCacheV23.register_model` for the exact flow.

The launcher's independent checks must implement the actual inequalities:
`S=max(0,min(total-OS_reserve,initial_free-safety_margin))`, ratio-normalized
Text capacity capped downward, sufficient unused Text for actual unique weights,
and `W <= threshold * registration_free` for the non-ring branch. The primary
branch also ignores `GENIE_VMU_RING_BUFFER=false`. Since this13B exceeds half
the local A40's capacity, a fitting Text slab leaves less than W free; a finite
threshold above1 is necessary under this particular rule. Set the declared
knobs before singleton construction, then observe Text-backed views, no ring
manager/tail reservation, and execution headroom. This is a bounded explicit
configuration, not a general solution to placement or proof of actual-model fit.

Actual acquisition may use native plus retained plus real public outputs
directly; it need not repeat a full in-process production arm unless debugging
needs it. Freeze its resulting tensor count and storage budget prospectively,
rather than silently calling a different matrix the75-output CPU acquisition.

Shared `na1` is suitable for bounded functional development only after checking
its actual environment, model availability and peer headroom. No existing job
is stopped; timings there are not performance evidence. Both timed arms remain
on the idle local A40. The shared-worker cost remains a bounded secondary
investigation, not a reason to delay executable original-axis qualifications
or start a new C2/C3 hunt. General transparency stays deferred. The preparation
closes an engineering dependency of the retained paper; it is not restored
historical numbers, a new comparative win or a publication-ready verdict.

Full evidence, test counts, limitations and copy-only custody:
[R9-AE record](OSDI_Evaluation/resubmission_replay/RESULTS_R9AE_20260909.md).

### 14.49 R9-AF completed — actual13B functional matrix; common-endpoint timing next

The owner requests proceeding with parallel actual-model work and assigning
subagents to `na1`. Native/retained, real public acquisition and independent
reduction use disjoint new files under `whitebox_13b_actual`; main owns protocol,
resources, source integration and acceptance. The
[R9-AF work order](OSDI_Evaluation/resubmission_replay/whitebox_13b_actual/WORK_ORDER.md)
defines the frozen output/role split. Use native5, retained5 and public5 complete
outputs per cut; one cut10 first, then the five-cut matrix. Do not import Djinn's
global Torch wrappers into the standalone competent baseline. Both roles must
observe actual configuration, placement, pinning, contents, reclamation and
cleanup before accepting the comparison.

The owner additionally authorizes downloading one selected13B checkpoint using
the project HuggingFace credential. Main has resolved
`meta-llama/Llama-2-13b-hf` at immutable revision
`5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1` and verified authorized gated config
access. Only the safetensors route and required tokenizer/config files are
selected, not a duplicate PyTorch-bin route. Full materialization and independent
payload checks are separate gates and both now pass. Materialization completed in
236.076s: ten files,26,034,162,834B, recorded at
`artifacts/resubmission/20260909_r9af_download_13b_v1/result.json`.
Independent full-payload/config/tokenizer/input validation passes in
`20260909_r9af_actual_scope_v1`; actual numerical and lifecycle qualification
then passes separately below. Downloaded bytes alone establish neither
original-submission identity nor execution correctness.
Never expose/copy the credential or send
it to subagents/na1. This supersedes the earlier no-download restriction for
this one model; no package download, dependency upgrade or cloud purchase follows.
Current-build revalidation does not recover the submitted revision or input.

`na1` had no usable pinned ML stack in the inspected paths. An isolated copy of
our existing packages now imports Torch2.8.0+cu128/Transformers4.44.2 there, with
Python3.11.13 rather than local3.11.0. Exact package-byte transfer verification
and this interpreter difference are recorded; peers' environments are unchanged.
Use a separately scoped local-generated small40-layer FP16 Llama for functional
native/public qualification on na1. Its own declared GPU limit and driver
headroom are4GiB each; peers are observed, never terminated. Scope paths and
checkpoint bytes must match between its two arms. Shared timings are not
comparison evidence. Actual13B qualification remains on the idle local machine
under the unchanged exclusive guard and separately declared38-GiB own limit,
4-GiB driver headroom,26-GiB Text and bounded Data/Stack/host/output budgets.
Those declared limits are gates, not reserved allocations or actual peak values.

No transparency redesign, new application search, weaker comparator or runtime
optimization is selected. Complete executable, trustworthy retained evaluation
cells first; a favorable ratio is not their acceptance condition.

#### Completed gates and interpretation

The final focused CPU capture passes79 primary tests plus96 separately counted
subtests, with no failures/skips. The first small public acquisition had saved
correct outputs but failed an overstrict cleanup predicate. The runtime retains
`CLEANED`, zero-reference lease metadata to preserve the epoch fence across
identifier reuse. The corrected observer records that metadata and rejects any
live owned backing, arena, continuation record, reference or active lease; a
real-SessionManager CPU control qualifies it. Preserve the failed capture.
Separately, the independent reader now checks native files against their seal
instead of demanding public-only metadata. Neither repair changes runtime,
inputs, numerical tolerance or physical-reclamation requirements.

The small shared na1 pair passes32/32 at cut10 and136/136 across all five cuts.
Its complete75-output matrix and six saved-data mutations are preserved locally;
peer censuses and owned-process cleanup pass. No peer job was signalled or
reconfigured, and no na1 timing is comparative evidence.

Actual13B one-cut qualification passes32/32. The subsequent actual five-cut
scope changes only selected cuts and output count; it has fingerprint
`31c17842fc0eafb90660c245c5b2548673ef562a9c6353c15360d66cdf1bfcde`.
Under the unchanged strict local guard, native/retained saves50 full outputs and
the public arm saves25. Independent full-tensor reduction in
`artifacts/resubmission/20260909_r9af_actual_allcuts_audit_v1` passes136/136:
all75 outputs match their prospective exact oracles, with0 native-repeat
difference and18.09765625 maximum intervention difference at every cut. Inputs
are one2048-token synthetic same-prefix/final-token intervention fixture, not
five independent tasks or recovered cloud inputs. Last cut39 still executes
block39, final norm and head to the common complete output.

Both arms physically park30,451,712B of private state per cut. Djinn's device
state backing is zero while parked; restore/intervention preserves contents,
and21 observed public tensor references per cut are dead after close. Its
persistent store and live-session set end empty; ten known inert cleaned lease
records remain. The independent baseline retains its authoritative host image
after restore, whereas Djinn releases that host tier. This is a policy
observation, not a demonstrated memory advantage. Do not report reset-sensitive
final CUDA peak counters as campaign-wide maxima. Both actual process groups
exit cleanly and the GPU is empty. All287 runtime Python files equal R9-AE and
the captured actual build; HEAD alone still does not identify the dirty source.

This closes **actual13B functional revalidation of the original white-box family**,
not its timing comparison or historical H100 result. The qualification roles
have unequal reference/instrumentation work and repeated full-checkpoint scans
(eight native, ten public); their wall times are not a Djinn/baseline ratio.
The scope remains resident FP16/eager/no-KV, explicit named continuation, and
full-forward-then-publish capture rather than early-stop execution. No new C2/C3
advantage is required to proceed, and none is inferred from this PASS.

#### Shortest remaining work, in dependency order

1. **Common-endpoint timing bridge:** reuse
   `whitebox_13b_actual/native.py::RetainedLlama` and the pinned independent
   loader for a thin persistent retained-state service; reuse `make_ghost` and
   `whitebox_13b/adapters.py::DjinnTransport` for the real Djinn client. Add a
   timing-only wrapper without qualification-only per-request parameter/state
   inventories, hook installation or synchronous diagnostic-file writes. Use
   a separate prospective timing protocol/reducer, not the acquisition wall
   or a relaxed qualification checker. Existing `wire.py`/`comparison_run.py`
   provide service patterns, not drop-in Llama/FP32 drivers. The current NNsight
   adapter is not qualified for Llama; resident13B needs no Accelerate tax.
2. **Qualify delivery and resource bounds, then one bounded pilot:** both
   services deliver the same complete250-MiB FP32 output to a CPU-only client.
   Declare the transport scope; network-delivered bytes and same-host shared
   memory are different contracts. Keep setup, capture, park, restore-inclusive
   first resume, later resident reuse, close, complete episode and durable
   evidence separate. Reuse the sealed numerical references; time plain
   `model.forward` for stateless recomputation, not `full_reference` with its
   diagnostic hidden/logit clones. Permit legal baseline context reconstruction,
   alias reuse and known-program bundling; a different representation needs its
   own output/lifetime qualification, not Djinn-shaped bookkeeping. A stepwise
   pilot is a stepwise result unless a whole-program claim survives bundling.
   Retaining only one episode's five outputs until after close would use1.22GiB
   before serialization overhead; first qualify it against the unchanged4-GiB
   client cap. Otherwise report actual instrumented wall and request sums,
   not a subtraction called an observed clean episode. No architectural latency
   win over a capable retained worker is guaranteed; later cuts should reduce
   suffix work toward the common output-delivery floor.
3. **Remaining original cells and cloud:** original switching-model checkpoints,
   actual70B materialization/host-setup/streaming correctness and original-hardware
   resource profiles remain separate dependencies. Do not promote OPT66B to the
   paper's70B or assume nominal weight fit is measured fit. Recompute H100/L4
   VMU/headroom limits on those devices; the A40 scope is not a portable capacity
   reservation. Model downloads beyond the selected13B, package upgrades and
   cloud purchase are not authorized by this packet. Finish executable cells
   before publication repetitions and manuscript reconstruction.

The shared-worker500ms question stays bounded and secondary: repeated
qualification hashing explains setup work here, not that earlier application
cost. No speculative runtime optimization or unlimited application search is
selected. Original contribution reuse remains the owner-selected paper path.

Full evidence and limits: [R9-AF record](OSDI_Evaluation/resubmission_replay/RESULTS_R9AF_20260909.md).
Copy-only preservation is indexed by [R9-AF custody](OSDI_Evaluation/resubmission_replay/R9AF_CUSTODY_20260909.json);
its authoritative manifest determines availability. It protects against worktree
cleanup, not independent-device failure. Credentials are excluded.

### 14.50 R9-AG — bounded common-endpoint execution-policy comparison

Owner authorizes continued implementation with parallel agents and available
hardware. Main owns integration/protocol/client/scheduling; independent lanes
own the retained/recompute service, normal Djinn bridge and independent reader.
Work order: `OSDI_Evaluation/resubmission_replay/whitebox_13b_timing/WORK_ORDER.md`.
Actual13B and comparative timing stay on the idle local A40. Shared na1 is
small-model functional qualification only, with its existing4-GiB own bound and
4-GiB driver headroom; peers are never interrupted. Runtime and frozen R9-AF
code, manuscript, dependencies and cloud resources are not modified/acquired.

Use the same completed-layer1/10/20/30/39 cuts, full-forward-then-publish
capture,2048-token actual13B fixture and full250-MiB FP32 CPU-client socket
response. Measure capture, phase changes, restore-inclusive first response,
resident resumes, close and whole episode. Both clients retain one episode's
five independent outputs and persist them only after close; observed HWM must
remain within the unchanged4-GiB actual client cap. Qualification observers
are separate; the pilot must restore the exact unwrapped production method.
Nested processes validate an acquisition-bound full-hash receipt and immutable
file identities; full checkpoint hashing occurs before/after each acquisition,
not repeatedly inside every helper. Setup is not inference latency.

The stronger recompute control is selected prospectively: this fixture changes
only the final input token and replaces all final-token channels, so an ordinary
donor-input forward can produce the required intervention output. Qualify that
equivalence against the sealed independent oracle and refuse a changed-prefix
fixture. It keeps CPU recipes but no activation or output cache. The retained
baseline borrows immutable context instead of mimicking Djinn copies.

This is explicitly an **uncached execution-policy microbenchmark**. Repeated
outputs also admit memoization and known-program bundling; neither policy is
disproved by this comparison. No application necessity, best whole-program
latency, new C2/C3 differentiation or restored historical speedup follows.
One bounded pilot is selected: recompute -> retained -> Djinn, one full cut10
warmup per arm, then the five cuts. No statistical significance from one block.

Sequence: focused CPU/mutation qualification, shared small socket qualification,
actual local bridge qualification, then one source/config-bound pilot if all
gates pass. Preserve failed outputs/attempts, reject changed or missing evidence,
and use independent full-tensor reduction at the common endpoint. Publication
repetitions/cloud replay and remaining original-model readiness stay next;
favorable ratios are not acceptance conditions. Status at selection: no R9-AG
GPU result, performance result or scientific conclusion yet.

**Completed outcome:** localactual13B qualifiers and all three pilot arms pass
74/74 independent checks; the three-arm common-endpoint reduction accepts.
FinalCPU103 primary tests plus74 subtests, zero failures/skips. Smallna1 arms
also qualify74/74; their timings are not comparative evidence. All owned GPU
processes exit; peer jobs are untouched. The fullsource/guard/output captures,
startup refusal and older reader are preserved. A final reader-only closure-
counter check and positive-first mutations tighten consistency without another
GPU acquisition; the same actual Djinn qualification passes again. No runtime
source changed among287 files since R9-AF.

| Cut | Recompute episode,s | Retained episode,s | Djinn episode,s | Djinn/retained |
|---:|---:|---:|---:|---:|
| 1 | 6.363 | 6.366 | 18.221 | 2.862 |
| 10 | 6.387 | 5.720 | 16.048 | 2.806 |
| 20 | 6.368 | 5.147 | 15.867 | 3.083 |
| 30 | 6.398 | 4.203 | 14.240 | 3.388 |
| 39 | 6.465 | 3.824 | 14.406 | 3.768 |

One block, prospective recompute->retained->Djinn order, one fullcut10 warmup
per arm; no significance/equivalence/whole-application claim. This fixture
admits output memoization. Prefix reuse benefits the capable retained policy,
but current Djinn loses even against uncached recomputation. The lower suffix
work has not become an end-to-end benefit in this implementation/endpoint.
Qualification observers did not execute during pilot calls, and full outputs
were persisted only after close. Complete measured response endpoints, not
internal timer subtraction, determine these episode ratios.

Atcut39, Djinn identity delivery takes2,041.03ms versus55.66ms reported executor
time; identity-after takes3,945.11ms versus57.54ms. This is a large residual
outside the reported executor, not measured serialization/network attribution.
Its park+restore+close sum is16.6–32.1ms across cuts; client gaps are below0.42ms.
The older small-model500ms worker observation is not explained by this residual.
See `OSDI_Evaluation/resubmission_replay/RESULTS_R9AG_20260909.md`, authoritative
`artifacts/resubmission/20260909_r9ag_actual_comparison_v1/comparison.json`, and
the copy-only `OSDI_Evaluation/resubmission_replay/R9AG_CUSTODY_20260909.json`
pointer. Backup status belongs to its linked manifest, not a prose PASS.

### 14.51 Next — isolate full-output delivery cost; prepare original-model cells

R9-AG completes its bounded question, with a negative result. Do not spend the
next packet repeating the same qualification, sweeping flags or hunting another
application. The owner-selected original-evaluation replay remains the paper
path; a new C2/C3 advantage is not imposed as a prerequisite.

**Priority A: one causal delivery-path investigation.** Source inspection shows
full-payload copies in `dtype_registry.tensor_to_bytes`, response bytearray/
bytes assembly in `ModelExecutionSerializer`, another combined server frame,
and client payload hashing/slicing/owning-copy reconstruction. The baseline
instead uses a memoryview and a fresh receive buffer. The normal client's hash
is evaluated even when the optional traffic-receipt writer is disabled. These
are concrete operations, not attribution of the entire seconds-long residual.

Use a fresh, named diagnostic scope; do not edit R9-AG captures or reinterpret
their timers. Record aligned monotonic boundaries for completed CPU output,
serialization completion, write/drain, full client receive, payload hash and
decode completion. CPU-ready is after the executor's completion event, not
the return of a nonblocking `.to('cpu')` call. Preserve full250-MiB FP32 output,
the real normal API and independent ownership; no last-token projection,
replacement socket path or fabricated clean episode. Observers must record
scalars in memory, with evidence writing outside the interval.

Start with CPU wrapper qualification and one preserved-full-output component
probe on the idle local host, using original serialization/hash/decoding
callables and separately measured stages. This is not a GPU-free substitute
for a normal worker or an end-to-end model latency. If necessary, one matched
actualcut39 diagnostic links those stages
to the model path; use CUDA events on the actual compute stream only when a
GPU-region comparison is needed. No fullmatrix repetition is required for
localization. Select at most one bounded intervention from observed attribution,
then qualify complete-output equivalence, ownership and common-endpoint cost
before claiming improvement. A removed copy/hash is not automatically the
whole residual. If the diagnostic does not isolate a meaningful cause, record
that result and continue replay; do not make it an indefinite campaign gate.

**Parallel priority B: original-roster preparation.** Reuse the qualified normal
worker, capable pinned-LRU comparator and lossless ledger through new named
Llama-2-7B/Phi-2/Mistral scopes/adapters. `switching_compare/contract.py` remains
GPT2-specific (model names, parameter/buffer inventory, vocabulary and budgets).
`forward_overhead/protocol.py` also fixes GPT2/P128/output/cache semantics.
CLI-only checkpoint substitution is not qualified. Pin model identities,
construct actual inputs and complete-output oracles, enumerate cache/buffer
requirements, and derive per-device budgets before actual-roster acquisition.
The first two models also supply the missing original overhead-sweep cells.

na1 may run CPU/meta/header preparation and bounded tiny Llama/Mistral/Phi
functional service tests in isolated source/environment copies, under its
existing own-memory/headroom guard without disturbing peers. Actual-roster
correctness/resources and comparative timings belong on the idle local A40
or the declared cloud host. Further checkpoint downloads have not occurred
under R9-AG; materialization/identity remain explicit dependencies, not defaults.

**Then finish the retained campaign cells.** Actual70B streaming correctness
requires a separate Llama scope and adequately provisioned host/setup path:
its approximately128.48-GiB FP16 image exceeds this local125.49-GiB physical
RAM before setup duplication. Qualified OPT-30B/A40 capacity and resident13B
white-box execution do not establish Llama-2-70B/L4. A tiny real-Llama streaming
smoke is preparation, not the missing70B result. H100/L4 resource profiles and
launch commands must be qualified on their actual hardware; do not transplant
A40 budgets or use cross-machine ratios. Cloud acquisition and publication
repetitions remain outside the completed R9-AG packet. Manuscript work stays
last; preserve the truthful original contribution/prose and replace unsupported
numbers with the completed claim-specific evidence.

### 14.52 R9-AH — delivery cost localized; one copy reduction; parallel roster qualification

This completes the bounded two-lane work selected in §14.51. Record:
`OSDI_Evaluation/resubmission_replay/RESULTS_R9AH_20260909.md`.
The coding/trace/independent-reader/remote roles ran in parallel with disjoint
file ownership; local timing stayed exclusive and na1 performed only guarded
small functional work. No full-repository test suite, dependency change,
additional checkpoint download, cloud purchase or commit occurred.

**Local causal investigation and implementation.** A preserved-full-output
CPU component probe qualifies14/14 checks and locates material serialization,
hash and owning-decoder cost. It is not itself a model/socket measurement.
Subsequent actual13B normal-service traces preserve all five complete250-MiB
FP32 outputs per episode and correlate original-call boundaries by owner/order
and socket endpoints. Legacy identity takes2146.429ms at the client; completed
executor return takes57.655ms and serialization498.990ms. Write/receive spans
overlap; nested codecs and untraced gaps are not added into a causal budget.

Retain exactly one runtime intervention: single-Tensor response assembly in
`djinn/core/model_execution_serializer.py` uses one bytes join, avoiding
intermediate full-payload copies. The protocol, tensor codec, response hash,
owning decoder, socket policy, output precision/shape and non-Tensor branches
are unchanged. Exact-frame/ownership/dtype controls pass21 primary tests plus31
subtests. The independent service reader passes9 primary tests plus29 mutation
subtests; each actual capture passes29/29 full-output/trace/cleanup/source/guard
checks. All20 full tensors match the independent AF reference. Exactly one
captured source differs between the two actual variants: the serializer.

One ordered, explicitly instrumented cut39 pair, each with its own warmup:

| Observed quantity | Legacy | Single join |
|---|---:|---:|
| Complete episode | 14.190402s | 12.901911s |
| Sum of five serialization spans | 3.057784s | 1.634537s |
| Sum of five completed-executor spans | 2.137817s | 2.133542s |
| Identity request | 2.146429s | 2.385871s |

The9.080% observed episode reduction is **not a statistically established
speedup**. Identity worsens despite faster serialization; other delivery costs
vary. No retained-baseline rerun, uninstrumented five-cut result, resource/
capacity gain or application/C2/C3 advantage follows. Both guards exit0 with
empty final GPU censuses. The older approximately500ms small-model cost inside
the worker remains separate and unexplained.

**Parallel original-roster preparation.** New `original_roster/` scopes,
independent geometry, inputs and adapters cover Llama MHA, Mistral GQA/
sliding-window configuration and Phi partial rotary/bias/buffer differences.
Twenty-nine focused acquisition-source CPU tests pass; tiny P128 full forward
and G50/native-production-loop controls qualify. On na1, three independently
generated, honestly content-addressed small checkpoints execute a12-request
G50 switching history through the retained pinned-host LRU and normal public
service, against repeated independent HF references. The independent reader
qualifies34/34, with9 CPU tests plus69 subtests. All full generated IDs/logits,
actual ring intervals, ownership, KV/auxiliary accounting and cleanup qualify.
Both measured arms derive6 hits,6 misses,4 evictions and914,432B of activation;
these tiny counts are not original-model hit-rate or performance predictions.

The three GPU roles obey sampled4-GiB owned/4-GiB free-headroom guards and end
with empty owned groups, without signals to peers. na1's captured runtime is
explicitly pre-single-join; no new-code three-family rerun is claimed. Source,
guard, full-output and independent-reader custody is copied locally to
`artifacts/resubmission/20260909_r9ah_na1_roster_v1`:1,709 declared files,
33,397,525B, envelope SHA256
`6c620514a53b32a51b065839abf785604fc1ab32fbb291ecd897a2df560b1b22`.

The handoff retains two preparation failures: CPU v1's120s deadline, whose
precise cause remains unestablished; and CPU v2's invalidated original seal
after HF added one cache-version marker. All original331 members still hash,
but whole-capture validity is not restored. Neither marker nor old manifest is
deleted/resealed. The separate GPU/reader seals remain valid; future mutable
HF caches must not be nested inside immutable evidence.

**Standing and source stage.** HEAD remains `3d4e6b7`; this packet is
uncommitted and preserves pre-existing edits. R9-AG stays frozen at its original
source/results. R9-AH is an implementation improvement plus actual architecture
family preparation, not restoration of the submitted numerical claims.
Copy-only closure is indexed by
`OSDI_Evaluation/resubmission_replay/R9AH_CUSTODY_20260909.json`; its linked
manifest is authoritative, and same-disk custody is not independent storage.

### 14.53 Next — actual original-model qualification, then the retained campaign

**Status update after R9-AI:** steps1–2 below are completed for the selected
actual Llama/Mistral/Phi G50/P128 A40 contract (§14.56). Their original
preparation instructions preserve the earlier starting state, not a current
claim that these assets or qualification are missing. Steps3–4 remain; §14.57
selects their next bounded preparation/pilots. H100, actual70B/L4 and the
publication repetition campaign are not qualified by the local result.

Keep the original-evaluation replay selected by the owner as the primary paper
path. Do not reopen closed C2/C3 application hunts, general transparency, or an
unbounded response-optimization campaign. The packet above closes its bounded
question; it must now support the remaining original evaluations.

1. **Materialize original-roster checkpoints and freeze actual inputs.** Exact
   Llama-2-7B, Mistral-v0.1 and Phi-2 snapshots were absent from the standard cache
   roots explicitly inspected locally and on na1. Resolve available immutable
   revisions, preserve complete checkpoint/tokenizer hashes and actual inputs,
   and distinguish newly selected revisions/prompts from recovered historical
   ones. No revision may default to `main`; no synthetic content address may be
   reported as upstream. Do not print/copy credentials. Additional downloads
   remain a next selected action, not something R9-AH already performed.
2. **Build the bounded actual-size adapter/qualification on those assets.**
   Reuse the new family-specific geometry and capable retained-LRU algorithm,
   not the synthetic-only guard or hardcoded GPT2 scope. Read actual configs:
   do not inherit tiny BOS/EOS, vocabulary, rotary buffers or memory budgets.
   Freeze generation/cache/EOS and full-output contracts; derive a feasible
   whole-host/device envelope. Qualify exact complete G50 outputs and public
   P128 forwards, including lifecycle/turnover and independent native controls.
   P128 currently has CPU qualification only in the new family packet.
   Missing assets/resources must refuse launch; a tiny PASS does not close this
   step. Use a short control history before any200-request or1,000-forward run.
3. **Run the retained original families once launchable.** The selected H100
   controlled-ring switching experiment needs a competent cached/pinned
   alternative under the same resource/output contract; no mandatory per-call
   baseline reload. The overhead study needs actual model/output/cache
   semantics, not a transferred fixed-tax number. White-box actual13B has
   functional and comparative A40 evidence, but its new codec diagnostic is not
   a publication comparison. Keep full-output cost and the separate small-G50
   worker gap distinct; only reopen an optimization for a specific causal test.
4. **Complete70B/L4 and H100 hardware qualification before publication trials.**
   The selected70B FP16 image is137,953,296,384B versus the recorded local
   physical RAM134,741,946,368B before loading copies/workspace. Define an
   adequately provisioned host/materialization path and actual70B output oracle;
   no local unsafe load or OPT-30B/tiny-Llama substitution establishes that cell.
   Re-derive resource profiles on the actual cloud devices. A40 observations
   cannot be divided by old H100/L4 numbers to claim reproduction or speedup.

Local A40 is the timing host. na1 may parallelize CPU preparation and small
functional tests under the existing peer-safe guard; actual-model use needs a
new explicit resource profile, not a silent increase of its4-GiB limit.
Once executable cloud profiles and original-model correctness gates close,
run the declared publication repetitions, reconcile claim-specific evidence,
and then revise the manuscript. Reuse accurate original architecture/prose and
benchmark families; improving the implementation does not reinstate unsupported
historical numbers. A new contribution or win over every specialist is not
imposed as a prerequisite.

### 14.54 Repository organization and clone-readiness prerequisite

The owner asks whether the work is committed and can be cloned from GitHub for
H100 experiments. The answer at inspection is **no**: parent HEAD is still
`3d4e6b7`, with 40 modified tracked paths, one tracked deletion and 1,406
untracked status entries (many are directories). Seven new runtime modules and
the new replay packages are untracked. Parent `origin` is a local Git bundle,
not GitHub. Source backup/custody never meant commit/push availability.

Repository organization adds credential/generated-data exclusions, a current
`REPRODUCING.md` entry point, observed direct dependency pins, and a bounded
source-preview copier/checker. No runtime edits, raw-evidence deletion/movement,
Git-index staging, history rewrite, commit, push, model download or GPU run is
authorized by the checker or was performed by this organization packet.
The copied preview passes all 13 selected imports, verifies 147 imported source
modules belong to the copy, and leaves CUDA uninitialized. Its focused tests
pass 46 primary tests plus 31 subtests; 84 imported runtime/evaluation modules
in that test process also resolve inside the preview. No full suite or fresh
dependency installation is claimed. See `docs/REPOSITORY_PUBLICATION_HANDOFF_20260909.md`.

Two publication boundaries require explicit treatment:

- `OSDI_Paper/` is a separate nested repository, not a parent submodule. Do not
  accidentally stage an undocumented gitlink or its untracked reviewer file.
  The 13B runner does not require it; original-roster preparation does require
  the submitted evaluation text as a provenance input.
- HEAD reaches ordinary Git blobs of 113,383,833 and 559,937,473 bytes. Ignore
  rules do not remove history. A clean source-only deployment snapshot is the
  recommended route, preserving research history/evidence separately; rewriting
  shared history or migrating it to LFS is not silently selected.

The GitHub repository/branch and commit/push authorization have been requested
from the owner. Until an exact reviewed source commit is available there and
checked in a fresh clone, do not advertise GitHub clone readiness. The current
source preview is explicitly not a commit or evidence backup. Even after that
gate closes, H100 paths/resources, actual assets and same-hardware qualifications
remain required by §14.53; packaging does not establish performance readiness.

### 14.55 Owner-approved source branch and H100 environment

The owner now authorizes repository organization and source commits, explicitly
excluding the separately managed paper. Use one **`asplos-resubmission`**
integration branch, with short-lived implementation branches as needed and an
exact commit recorded by each acquisition. Do not maintain divergent permanent
machine branches. §14.54's lack of commit permission is historical, superseded
by this instruction; its GitHub destination and hardware-qualification gaps are
not thereby closed.

Create this as a new root/source-only branch to avoid transferring the existing
oversized artifact blobs. Preserve the original research branch, dirty worktree,
raw captures, credentials and manuscript in place. Record the source-import
manifest and original HEAD; a root commit is a current implementation snapshot,
not reconstruction of lost historical implementation. Include current runtime,
tests, evaluation tools, `state_census/`, `Evaluation/`, records and setup pins;
exclude credentials, caches, raw acquisitions and nested Git repositories.
Check a real fresh clone with isolated imports and focused CPU tests, verify
reachable blobs stay below the publication limit, and report the exact commit.
Do not infer a GitHub push while `origin` remains a local bundle.

H100 preparation retains Python3.11, torch2.8.0+cu128 and Transformers4.44.2.
Use CUDA12.8 wheels with a current datacenter driver at least570.124.06 as the
conservative new-host choice; newer compatible drivers are fine. The wheel
contains sm_90, but local architecture inspection is not an H100 run. See
`docs/H100_ENVIRONMENT.md` for official compatibility references and runtime
versus driver limits. No model download, GPU qualification, performance result
or additional scientific claim is produced by this publication step.

**Local source gate closed.** Source-import root commit
`e90d4c6d816783aff4fb353fd629398dfafa7249` contains1,683 tracked files, including
the1,681 byte-matched source files and two provenance files. A fresh Git clone
at `/home/anna_yoon/Djinn_asplos_submission` passes15 entrypoint imports
(167 project-module paths verified) and73 focused CPU tests plus31 subtests
(92 project-module paths verified), with CUDA uninitialized. Its largest
reachable blob is929,770B; no legacy oversized blob is an ancestor. A
documentation-only follow-up records these results; use the branch's actual
HEAD for new captures. `REPRODUCING.md` has the bounded test command, including
the required importlib mode. No full-suite or fresh-install claim follows.
Original runtime/evidence remain in place; no original worktree reset/clean is
selected. The source branch is locally cloneable; GitHub availability remains
unestablished until a destination is supplied and the exact branch is pushed.

**Remote/path follow-up.** The owner supplies `https://github.com/jaewan/Djinn`
as the main repository; publish only `asplos-resubmission`, not a rewrite of
`main` or old research history. Setup/source paths are clone-relative, but this
does not close §14.53's new-host launcher gate. The exclusive legacy wrapper
hardcodes the A40 HF cache and lock locations; the overhead preparer has a
user-specific cache fallback. `REPRODUCING.md` records the exact distinction.
Choose H100-local asset/output/lock paths, adapt the selected exclusive guard,
and regenerate resource scopes and qualification there. Do not bulk-rewrite
sealed historical receipts, or substitute a small shared-functional guard for
the actual-model timing contract. This path audit is documentation-only.

### 14.56 R9-AI — actual original-roster qualification, local lane

The owner authorizes parallel execution of §14.53's next work. Source starts at
published integration commit `655ecab8fe017347d7990b74edc53826d0bff534`; local
implementation uses short-lived `work/actual-roster-a40-20260909` in the clean
submission checkout. The user-operated H100 session owns actual13B qualification.
This lane does not alter its launchers, the manuscript, or the old evidence tree.
Work order: `OSDI_Evaluation/resubmission_replay/actual_roster/WORK_ORDER.md`.

Checkpoint preparation is complete, not GPU qualification: all29 selected
files,33,527,893,321B, have full payload hashes and safetensors header/index
checks. Actual revisions are Llama-2-7B
`01c7f73d771dfac7d292323805ebc428287df4f9`, Mistral-7B-v0.1
`27d67f1b5f57dc0953326b2601d68371d40ea8da`, and Phi-2
`810d367871c1d460086d9f82db8696f2e0a0fcd0`. These are current upstream revisions,
not recovered submitted-cloud identities. Actual tokenizer-derived P23/P128
inputs were frozen before outputs. Mistral disk weights are BF16 but both arms
explicitly request FP16; Phi tokenizer size is not its51200-logit vocabulary.
Serialized Llama rotary extras are not additional unique parameter weights.
The sealed asset receipt and exact distinctions are linked in
`actual_roster/ASSET_HANDOFF.md` under the replay package.

The new profile declares25GiB matched weight/ring budget,26GiB Text,36GiB
sampled whole-GPU allocation cap with4GiB free headroom,96GiB aggregate owned
RSS cap with16GiB host-available headroom. This is an A40 functional profile,
not an unchanged25GB historical cloud budget or a hard reservation. Explicit
ring configuration is honored within Text; each model fits individually,
Llama+Mistral do not coexist within25GiB, and either can coexist with Phi.
The capable pinned-host LRU remains the comparator; no per-request forced
reload is introduced. Aligned ring footprints and unique baseline storage are
accounted separately, although the selected actual parameter sizes are naturally
16-byte aligned.

Acquisition sequence: repeated independent G50 reference for all models;
single-request public control after complete roster setup; the predeclared12-
request G50 trace in competent-LRU/public arms; independent and public P128
full-output qualification. One process group owns the local GPU at a time.
The new reader checks complete model-specific output tensors, actual KV and
placement/lifecycle records, not tiny results or producer success flags. Missing
gates stay missing. The original `/1` P128 acquisition/reduction passes13/13 independent checks for
allthree actual models, and98 focused CPU tests plus102 subtests pass. Full G50
native and capable-baseline roles complete correctly; two full public bodies
also match, but both acquisitions fail the inherited3-second GPU-summary query
during shutdown/finalization and lack final service seals. Both stay invalid.
No further unchanged retry is selected.

The prospectively reviewed `/2` monitor records finite30-second per-query limits,
individual query windows and actual sample gaps; its1800-second active role
deadline also bounds query waits. Any timeout still invalidates acquisition.
This changes observation policy, not execution, numerical criteria or resource
budgets. No continuous1Hz or atomic-snapshot claim follows. One new-policy full
public diagnostic precedes fresh native/baseline/P128 roles under identical
source; no `/1`/`/2` cross-arm mixing or retrospective seal repair is allowed.
Result/failure register: `OSDI_Evaluation/resubmission_replay/RESULTS_R9AI_20260909.md`.
The separate next work order is
`OSDI_Evaluation/resubmission_replay/campaign_readiness/WORK_ORDER_R9AJ_20260910.md`:
actual200 switching and bounded-memory repeated P128 preparation, not yet a
qualified timing campaign. All publication repetitions and H100/L4 gates remain
open; no speedup or replacement historical headline is inferred from this packet.

**Completed `/2` outcome, committed source stage.** Preparation/monitor source is
committed as `f369f188cfd6914aed84bc64c320dd9aef719168`, after141 focused CPU tests
plus175 subtests. No production runtime file changed. All five fresh roles use
that source and scope canonical SHA256
`1f183d099bb68acf17560ea7f35ba326b0d287fa5da18d12f928ba7e94ad2fba`.
The independent complete G50 reduction passes36/36, and P128 passes13/13, with
zero failures/unevaluated checks. Every selected actual model is covered; no
old-scope output supplies either new paired gate. All roles end with owned
processes/compute contexts absent. Exact source, native outputs, placement,
copy events and cache/lifecycle observations are preserved and verified.

No successful `/2` query exceeded3seconds; the maximum was2.896s, and the maximum
completed-sample interval was3.960s. Thus success is not causal evidence that
the30-second limit was necessary in these runs. The original two failures remain
invalid and the underlying driver cause remains unknown. The revised policy
and actual observation windows are explicit; no continuous1Hz claim is made.

Both G50 arms have6hits/6misses/4evictions and67,039,326,208B request-only weight
H2D. Public retirement additionally copies46,996,494,336B of weights D2H while
the capable baseline retains its immutable host image. These are independently
summed Python copy-API bytes, not hardware counters or a measured latency gap.
They identify a concrete cost to examine in the retained pilot, not permission
to weaken the baseline or optimize from a predicted speedup.

R9-AI closes the actual-model functional-readiness packet, not the original
performance table or new comparative C2/C3 value. Copy-only custody is indexed
by `OSDI_Evaluation/resubmission_replay/R9AI_CUSTODY_20260910.json`; the linked
manifest, including both failed captures and all successful captures, is
authoritative. Same-disk protection is not independent storage. Results-only
closure is committed after acquisition, distinct from execution commit `f369f18`.

### 14.57 R9-AJ — retained-evaluation pilots, two parallel preparation lanes

Use `OSDI_Evaluation/resubmission_replay/campaign_readiness/WORK_ORDER_R9AJ_20260910.md`.
Its drafting-time qualification condition is now met for the R9-AI models;
its new drivers, GPT2 cell and timing modes remain to be prepared and qualified.
Do not reclassify preparation as an executed performance campaign.

1. **Actual200 switching:** a new exact named-model Zipf trace, same25GiB
   controlled budget, capable pinned-host LRU, complete outputs and independent
   movement/lifecycle reduction. Qualify a short driver control, then one
   predeclared instrumented pilot. Measure the retirement cost and actual
   execution intervals before proposing a runtime change. No favorable seed,
   mandatory baseline reload or native-versus-wire endpoint relabeling.
2. **P128 overhead/cache lane in parallel:** retain a model across a small
   warmup/measurement block, consume/save/release each complete response, and
   qualify a lean timing mode separately from synchronizing diagnostic hooks.
   Retain original GPT2/Phi2/Llama7B cells; actual Mistral coverage is additional.
   Prepare non-vacuous plan-cache counters and successful estimator-invocation
   controls; do not assume that a configured cache actually helps. Initial
   pilot is two warmups/five measured calls, not100/1000 publication repetitions.
3. **Main integrates and accepts:** disjoint CPU work may overlap; local GPU
   roles remain serial, prospectively scoped and guarded. Keep the separate
   H100 actual13B lane undisturbed. H100 roster profiles and adequately
   provisioned actual70B/L4 qualification remain explicit later hardware gates.

The next gain is executable, trustworthy original-evaluation comparisons—not
another mechanism checklist or a promised speedup. A qualified unfavorable
result still completes its experiment. Publication repetitions and manuscript
claim reconciliation follow the accepted pilots and cloud qualification; an
additional contribution beyond the original paper is not imposed.

**Execution opened2026-09-10:** owner authorizes proceeding with parallel agents.
Clean local source starts at `6f8b232` on
`work/replay-pilots-a40-20260910`. Switching and repeated-forward agents own
disjoint new packages; a third performs independent read-only review. Main owns
shared guard/integration and serial local GPU acquisition. The original-roster
G50/P128 qualification is accepted; no R9-AJ GPU result yet follows from CPU
preparation. The prospective order, endpoint boundaries and completed evidence
are maintained in `OSDI_Evaluation/resubmission_replay/RESULTS_R9AJ_20260910.md`.
The H100-owned13B workstream and old archive remain untouched. Local commits
still require GitHub authentication before they become available to a cloud
clone; source acceptance is not a successful push.

**R9-AJ progress2026-09-10:** the new switching control is accepted42/42 from
three fresh guarded captures under producer`877a889`; an independent raw-body
audit also passes34/34. The exact full200 scope was frozen before outcomes and
is now entering acquisition. The control exhibits an unexplained time-varying
worker-generation slowdown, including resident hits; retirement is not its
dominant excess. Preserve that timing and its UNKNOWN cause. Do not infer a
stable regression, a DMA-caused gap, or an optimization mandate from it.
Both parallel lanes are frozen with79switching and66forward focused CPU tests,
plus74common/unchanged guard tests. All three forward control scopes have
verified local checkpoints; their new retained/lean GPU qualification remains
pending. Exact captures, timing boundaries and subsequent acceptance live in
the R9-AJ result record above. Original cloud and publication gates remain open.

**R9-AJ actual200 accepted2026-09-10:** the independently sealed reduction now
passes418/418 checks for both complete200-request arms. All six switching GPU
roles captured the unchanged producer at`877a889`; the integrated reader and
forward preparation are committed separately at`ef5e83a`. Independent read-only
audit passes410/410 checks and rejects four specified artifact mutations. Both
arms observe116hits/84misses/83evictions. Actual trace weight H2D is
1,005,916,807,168B in each arm; Djinn additionally issues991,433,342,976B trace
weight D2H during retirement. These are copy-API observations, not hardware
counters. This is a controlled25GiB weight budget: the selected model roster
fits the A40's physical HBM in aggregate, so this cell is not an oversized-model
capacity demonstration.

Summed response time is321.103s native versus411.941s public; summed generation
operation time276.742s versus288.282s, and victim-retirement operation time0.190s
versus77.308s. The endpoints remain complete CPU output versus complete public
wire output. Full trace episodes are330.627s versus450.956s; setup-through-final
observation is440.306s versus485.414s. Preserve all endpoints, including capture
and integrity work outside response timers; do not select a favorable endpoint
or call nested operation intervals an additive causal decomposition. The native
post-trace tail includes host-image integrity checking, not just ordinary close.
This single instrumented fixed-trace pilot establishes neither a publication
ratio nor a stable regression. The short control's unexplained slowdown remains
preserved; it does not recur as a broad sustained pattern in this full trace.

The largest observed interval difference now identifies a **bounded next causal
question**, not a selected production optimization: with identical authoritative
host-image allocation in both modes, does reusing the immutable image instead
of reconstructing resident weights D2H reduce retirement cost without changing
outputs, ownership/fences, host/device budgets or auxiliary-buffer preservation?
Any such change needs a separate scope and requalification. First finish the
already selected original GPT2/Phi2/Llama7B retained P128 controls and short lean
pilots; do not displace them with an open-ended optimization effort. The GPT2
acquisition completed, but its first reduction rejected movement accounting;
that capture is preserved and under review, not accepted. Phi2's independent
untimed reference may proceed while this reader/observation issue is resolved.
Original cloud qualification and publication repetition remain later gates.

**R9-AJ closed2026-09-10:** actual200 remains418/418. Original GPT2/Phi2/Llama7B
instrumented controls now qualify8/8 each, lean two-warmup/five-measured pilots
20/20 each, and all three actual cache-zero comparisons qualify. The GPT2
reader's named-allocation versus tied-unique-binding error was corrected with
83 focused forward tests and independent review; its failed reduction is
preserved. Runtime/acquisition source did not change. Across24 serial guarded
GPU roles, ownership/resource/source gates and final cleanup pass; the card is
left without compute contexts. Total focused preparation/correction coverage is
236 passing cases across separate commands, not a full repository suite.

Five-measured-call native/public response medians are13.543/80.297ms (GPT2),
28.517/174.981ms (Phi2), and38.884/119.883ms (Llama7B), for their full P128 CPU
logit outputs and complete public wire endpoint. Keep close/capture/setup and
whole-episode accounting separate. No publication ratio, small fixed tax or
causal RPC attribution follows. All three cache controls avoid six successful
estimates over seven calls (one warmup hit plus five measured hits), preserving
all outputs and consumed plans. This establishes actual cache work avoidance,
not an end-to-end speedup or plan-driven allocation/no-OOM guarantee. All ranges,
cache0 timing, artifacts and source identities are in the R9-AJ results record.
Copy-only custody is indexed by `OSDI_Evaluation/resubmission_replay/R9AJ_CUSTODY_20260910.json`;
its linked manifest remains authoritative and same-disk only.

The next bounded engineering/scientific question is the measured retirement
cost, using `campaign_readiness/RETIREMENT_WORK_ORDER_R9AK_20260910.md` under the
replay directory. Main has read/reviewed that parallel preparation. It preserves
equal authoritative-image allocation, source layouts, ownership/fences,
auxiliary updates, fail-closed handling and a strong unchanged comparator; it
does not infer saved time from bytes or change a production default. R9-AK is
prepared, not executed. Remaining paper-level work is qualified cloud/original
cells and prospective publication repetitions followed by claim/prose
reconciliation. The owner-selected original contribution remains the basis;
additional novelty/application hunting is not substituted for those steps.

### 14.58 R9-AK — disjoint local retirement contrast while H100 delivery is repaired

The owner explicitly says the H100 agent's implementation is local to that
remote node and not yet committed/pushed. Treat the shared review as coordination,
not an available patch or accepted new performance result. Do not duplicate its
coordinator, transport/framing, serializer/decoder, output-materialization,
baseline-materialization or H100 observer work. Integrate only after that owner
hands off completed source, tests and qualification evidence; all combined
execution claims will need combined-source acceptance.

The completed A40 pilots establish substantial public-output overhead, but not
the H100 profile's specific digest/copy costs. Conversely, the local actual200
pilot identifies a separate retirement-interval gap. Main now selects the
previously prepared `campaign_readiness/RETIREMENT_WORK_ORDER_R9AK_20260910.md`,
on `work/retirement-a40-20260910` from `0502763`, with three disjoint agents for
runtime/image ownership, acquisition, and independent reduction. Main owns
scope/guard integration, source acceptance and serial local A40 acquisition.

Both modes retain the same independent pinned host parameter images after the
same normal setup. `copy_back` copies resident immutable parameters into those
preexisting destinations; `reuse_image` omits only that copy. Keep auxiliary
preservation, actual quiescence/fences, alias/layout checks, detachment and
reclamation unchanged. No default path or wire-selectable policy changes.
Failures after retained-authority writes start must poison authority and refuse
further use while retaining backing until quiescent cleanup. Image-owner release
is not physical host-memory reclamation: retired Parameters can still own that
storage until worker cleanup.

After focused CPU and independent reader acceptance, the fixed six-role order is
fresh reference, unchanged capable native baseline, then public A-B-B-A over the
same original-roster12-request G50 trace. Freeze exact inputs, source, modes,
resource bounds, output endpoints and mode-aware copy inventory before launch.
Require complete numerical, image integrity, storage-union, auxiliary-copy,
source, resource and cleanup evidence. Stop on invalidity, not unfavorable valid
timing. No full200 repetition or publication statistics is selected here.

This contrast tests the copy decision under equal retained allocation, not the
allocation benefit versus current production, pure DMA time, general mutable
weight support or a new C2/C3 edge. The strong baseline remains unchanged.
Current implementation/qualification status and eventual results are maintained
in `OSDI_Evaluation/resubmission_replay/RESULTS_R9AK_20260910.md`. At opening,
focused CPU work is underway and no R9-AK GPU evidence exists. The remaining
paper-level gates are still qualified cloud/original cells, prospective
publication repetitions and final claim/prose reconciliation—not a new thesis.

**R9-AK closed 2026-09-10:** all six fresh guarded A40 acquisitions execute
`744fcf1aa7f902f84b02458d43832486b1acd2e6`; the final independent reduction passes
103/103 with no failures/unevaluated checks. All 48 public responses and 12 native
responses match fresh repeated full native outputs. Both public modes retain
the same 33,519,663,104 B parameter-image payload and identical complete image
digests. Reuse removes 46,996,494,336 B trace and 20,042,831,872 B terminal weight
D2H, while setup copies, weight H2D, auxiliary preservation, ownership/fences,
physical detachment and complete cleanup remain observed. Total copy events are
6,854/control versus 4,784/reuse; zero is established by full per-tensor coverage.
391 distinct focused CPU tests passed, including a mutation-discriminating fix
for partially installed guards before the old retired marker. No full suite or
H100-owned edit was performed.

The predeclared A-B / B-A pairs have response sums 23.6950→20.1539 s and
23.8737→20.1062 s: 14.9445% / 15.7810% lower with reuse. Victim retirement falls
3.66037→0.13960 s and 3.70920→0.14252 s (about 96.2%). Generation and activation
also vary slightly, so this is an equal-allocation copy-decision contrast,
including its software observer effects—not a pure-DMA decomposition or a
stable publication ratio. Including setup and terminal image integrity/release,
the paired reduction is only 5.13–5.33%; all endpoints remain explicit. Reuse
still exceeds the capable native baseline's 18.3074 s response sum; that baseline
has a distinct native CPU endpoint and only one episode. No baseline victory
or general memory savings follows.

Public sampled peaks are 26.4473 GiB GPU and 40.8349–40.9012 GiB owned RSS; the
known CPU storage union is identical across modes. Active host images consume
memory even when their model is GPU-resident, so equal retained allocation does
not measure host cost versus the old default. All 1,047 guard samples satisfy the
selected limits; maximum sample gap 4.4737 s is disclosed. All owned processes and
GPU contexts are absent after cleanup. Exact values, sources, both chronological
pairs, per-request endpoints and custody are in the R9-AK results record and
`R9AK_CUSTODY_20260910.json`.

Retain reuse as the bounded immutable-model switching candidate, without a
production-default change or another diagnostic sweep. Further larger/original
switching measurements need a prospective selected-mode scope; old default
timings cannot serve as a matched allocation-policy arm. Wait for the remote
owner's completed response-delivery source/handoff before integration, then
qualify combined sources rather than borrowing either branch's old acceptance.
Original cloud/campaign and publication-repetition gates remain; additional
novelty or a new application search is not substituted for completing them.

### 14.59 Merged-source actual13B qualification on A40 — 2026-09-10

The source merge is no longer deferred. HEAD623df4c was frozen for fresh local
native/public cut10 and five-cut acquisitions. Independent audits accept32/32
and136/136 respectively, including75 full outputs and the selected physical
lifecycle controls. All four guarded roles exited0 and released owned GPU
contexts. See `OSDI_Evaluation/resubmission_replay/RESULTS_MERGED_A40_QUALIFICATION_20260910.md`.

This qualifies the selected resident actual13B functional path, not all merged
subsystems, retirement-image modes,70B capacity or comparative performance.
The CPU-qualified owning retirement capture/reader is opt-in and still needs an
explicit new scope/entrypoint/source binding; the legacy recorder is unchanged.
The next measurement path is fresh competent three-arm timing qualification
using these new references, followed only on acceptance by a bounded comparison.
Historical H100 raw evidence is required to verify historical claims, not as a
prerequisite for fresh local qualification. No default-policy switch, publication
campaign, new application hunt or post-hoc performance threshold is selected.
