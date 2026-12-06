# SAM–Llama placement on one A40

At 16.5 GiB, the GPU reservation controller refused the exact Llama
512→513-token decode while SAM was resident. Retiring SAM’s physical
predictor returned 300,836,352 allocated bytes. The same reservation then
admitted the decode, which matched the isolated full-logit digest. SAM
restored its original logical generation, advanced the original session
through correction and tracking, and replayed the exact terminal reply.
Llama’s 513-token KV stayed live throughout SAM’s restoration and inference.
The release and replay are recorded in the independent qualification.
[Graded handoff receipts](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/handoff/graded-receipts.json)

## Qualification

| Allocator cap | Result |
| --- | --- |
| 16.0 GiB | SAM setup reservation refused before launch |
| 16.25 GiB | Decode refused with SAM resident and remained 16.5 MiB short after release |
| 16.5 GiB | Resident decode refused. Release, exact decode, SAM restore and exact tracking passed |
| 16.75, 17.0 and 19.5 GiB | Resident decode passed |

The interrupted restore issued a CUDA weight copy, retired the partial
predictor after completion, and recovered without advancing the SAM revision
early. The already-issued KV grant prevented SAM restore until the separate
grant test finished. The A→B→A control preserved both SAM logical bindings and
matched the distinct weight references. The original Llama witness credited
zero bytes while a borrower still held the backing.

## Comparison

The mixed campaign uses 16.5 GiB and 19.5 GiB. Each fresh process block runs
four arrival patterns under four arm combinations in counterbalanced order.
Deadlines are 394.1 ms for the SAM edit, 865.0 ms for SAM tracking including
the edit prerequisite, and 76.6 ms for the Llama decode. Each deadline is
1.25 times the slower arm’s isolated p95. A CPU verification thread checks
the common client receipt path. Joint completion requires all three exact
on-time replies. Whole process blocks are the unit of paired resampling.

The separate native resident control used an 11 MiB measured workspace
allowance plus the full replacement KV. It produced the same full-logit
digest at both caps with SAM resident. The tight-cap receipt took 95.0 ms.
This identifies forecast-driven pressure in the original retained-decode
refusal.

The grader verified all 1,920 replies against isolation across 40 matched
blocks. It counted 852 late replies as misses.

| Allocator cap | Djinn local | Djinn joint | Native local | Native joint |
| --- | ---: | ---: | ---: | ---: |
| 16.5 GiB | 0/80 | 0/80 | 0/80 | 0/80 |
| 19.5 GiB | 56/80 | 50/80 | 75/80 | 75/80 |

The paired difference at 16.5 GiB was zero in both comparisons, with 95%
intervals of [0, 0]. At 19.5 GiB, Djinn joint finished 7.5 percentage
points below Djinn local (95% interval −13.75 to 0) and 31.25 points below
equal-information native joint (95% interval −41.25 to −21.25). Both
caps fell short of the required 10-point gain with a paired interval
excluding zero.

At 19.5 GiB, simultaneous arrivals accounted for five of the six fewer
Djinn joint completions. Early return accounted for the sixth. The
useful-notice and no-notice counts were equal across the two Djinn arms.

| Cap | Arm | Edit / track / decode median (ms) | Peak allocated / reserved (GiB) | Placement / staging CPU median (ms) |
| --- | --- | ---: | ---: | ---: |
| 16.5 GiB | Djinn local | 972.3 / 1386.4 / 188.1 | 15.64 / 15.69 | 852.2 / 277.3 |
| 16.5 GiB | Djinn joint | 870.0 / 1402.5 / 260.1 | 15.64 / 15.69 | 884.6 / 266.7 |
| 16.5 GiB | Native local | 809.5 / 1001.8 / 211.9 | 15.64 / 15.69 | 899.6 / 0.3 |
| 16.5 GiB | Native joint | 714.1 / 889.2 / 259.2 | 15.64 / 15.69 | 824.4 / 0.3 |
| 19.5 GiB | Djinn local | 297.3 / 648.6 / 63.3 | 15.64 / 15.67 | 0.0 / 303.7 |
| 19.5 GiB | Djinn joint | 328.5 / 694.1 / 63.2 | 15.64 / 15.69 | 0.0 / 356.3 |
| 19.5 GiB | Native local | 51.6 / 148.7 / 58.6 | 15.64 / 15.69 | 0.0 / 0.3 |
| 19.5 GiB | Native joint | 48.3 / 145.4 / 57.1 | 15.64 / 15.69 | 0.0 / 0.2 |

Peak process RSS was 19.09 GiB. Placement time includes transfers, rebuilds
and fences. The staging measurements count the launch thread’s CPU time.
The score includes per-arm cache flush time and staging bytes.
[Independent campaign score](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/campaign/final/summary.json)

Against exhaustive enumeration of the same cost model, the tight-cap
online Djinn joint rule missed one modeled on-time offer per block for
simultaneous and useful-notice arrivals and two per block for no-notice
and early-return arrivals. At 19.5 GiB it missed one per early-return block.

## Implementation scope

Both Djinn adapters run actions through the same event-loop device owner,
GPU serialization guard, reservation controller, and completion-safe launch.
Each binds the worker incarnation, session, epoch, attempt and content
version before dispatch. SAM uses the existing registered transition and
continuation compare-and-swap with immutable replay. Llama uses the existing
KV lease manager and completed-state publication. The Llama ownership witness
also exercises the production owned-phase transfer and swap-pool paths.

SAM-specific placement retains pinned weights and canonical position grids
under their original logical scope and restores one physical predictor.
The Djinn Llama adapter reuses the eager witness and adds versioned decode
publication. The shared device owner is 110 lines, the SAM predictor
placement module is 195 lines, and the Djinn Llama adapter is 130 lines.
The informed native arm uses direct SAM snapshots with exact
backing copies and eager Llama KV. Both arms enforce a 4 GiB managed host
budget, 2 GiB pinned allowance and 1 GiB KV pool limit. The budget and process
RSS are recorded separately. Results cover these adapters, complete
serialized actions and the frozen one-A40 arrivals.

## Reproduction and evidence

- Approved start `c91ae9ddb2047fcfe69f4926642447ecd6e01562`
- Bounded lifecycle `11a42fe`
- Common dispatch `4b95dba`
- Forced A40 handoff `fb49fab`
- Matched campaign and policy `76488c5` and `29501bf`

The final regression run passed 251 CPU tests with four skips. All six
selected CUDA regressions passed.

Use `d7fe60e` to reproduce the original timing profile. The current runner
freezes the calibrated continuation profile described in the follow-up.
Run from the study worktree into a new directory.

```sh
bash experiments/sam_llama_placement/run_campaign.sh \
  '/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/baseline' \
  '/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/handoff' \
  "$(mktemp -d)/campaign"
```

Baseline inputs, versions and raw receipts are at `/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/baseline`.
Physical handoff receipts are at `/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/handoff`. The frozen timing manifest and
matched process receipts are at `/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/campaign/final`.
The CLI in [grade.py](grade.py) grades both the physical gate and timed
campaign from frozen reference digests.

## Post-campaign red-team review

On the A40, an unrecognized placement action reached restore with zero GPU
and host growth, displaced an issued Llama grant, and caused its decode to
refuse. A CPU reproduction also showed that either Llama adapter accepted a
caller’s mutation of a cached reply and that a queued identical native
request could refuse after the first attempt committed. The follow-up
rejects unrecognized moves before admission and resolves replay under the
device guard without reserving decode workspace. It also checks the
publication phase, incarnation, session, epoch, and base version in the
timed grader. Regrading the original receipts produced byte-for-byte equal
scores. [A40 grant reproduction](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/red-team/grant-16.5.log) · [Adapter and grading reproductions](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/red-team/counterexamples-verified.log)

The A40 follow-up refused the unknown action and honored the original
grant. The exact Llama reply replayed after a caller mutated its first
response. The targeted CPU suite passed 90 tests with one skip.
[A40 grant fix](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/red-team/grant-fix-16.5.log)

At 16.5 GiB, a diagnostic repeated the four frozen arrivals twice per arm
and workspace allowance. With 768 MiB of workspace, Djinn joint delivered
0/8 joint completions and made 18 placement moves. With 11 MiB of workspace
and the same full 64.125 MiB replacement KV reservation, it delivered 6/8
and made zero moves. Native joint went from 0/8 to 8/8, with moves falling
from 20 to zero. All 96 replies were exact. The 11 MiB allowance is qualified
only by this diagnostic for the frozen one-token shape. [A40 workspace diagnostic](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/red-team/audit-summary.log)

With calibrated decode and resident SAM at 19.5 GiB, removing the per-action
cache flush changed median decode latency from 61.2 to 54.8 ms and raised the
maximum reservation by 54 MiB in eight diagnostic trials per condition. Each
condition delivered 6/8 joint completions. The original roomy Djinn joint arm
also spent a median 356.3 ms of thread CPU time staging the continuation,
making its repeated copies and rebuilds a larger remaining opportunity.
The original chooser could evict early after a notice even when it predicted
that decode would already miss its deadline.
[Cache-flush diagnostic](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/red-team/flush-summary.log)

## Optimization follow-up

New manifests use the same measured workspace allowance for both adapters
on the frozen Llama decode shape and reserve the full replacement KV. The
joint chooser requires a predicted on-time decode before starting an idle
eviction. The compact SAM path validates the borrowed CPU payload in place,
rebuilds private inference tensors, and stages the replacement directly for
the existing atomic compare-and-swap. CPU regressions checked canonical byte
equality, replay, concurrent publication, revocation, and host quotas.

In the paired A40 staging diagnostic at 16.5 GiB, both paths used the same
11 MiB workspace, frozen arrivals, and deadlines. Across eight trials per
path, median staging CPU fell from **325.8 to 82.1 ms**, and instrumented
copy traffic fell from **744.7 to 418.2 MiB** per workflow. Median edit
latency fell from **334.7 to 171.7 ms** and track delivery from **667.8 to
395.9 ms**. All 48 replies were exact. Joint on-time completion moved from
5/8 to 6/8 in this short diagnostic. [Paired staging diagnostic](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/performance-followup/staging-summary.json)

One fresh process block per cap exercised the integrated profile. All 96
replies matched isolation with zero placement moves. Separate forced
handoff runs exercised grant protection and interrupted restore with compact
staging enabled. These checks use the original frozen deadlines.
The focused CPU suite passed 262 tests with four skips.
[Integrated smoke results](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/performance-followup/integrated-smoke-summary.json) · [Grant control](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/performance-followup/grant-grade.json) · [Interrupted restore](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/performance-followup/interrupted-grade.json)

## Expanded optimized-profile campaign

The fresh isolation calibration froze deadlines of 181.5 ms for edit, 470.0 ms for track, and 78.0 ms for decode. The earlier profile used 394.1, 865.0 and 76.6 ms, respectively. Each optimized timed decode reserved 11 MiB of workspace and 64.125 MiB for replacement KV.

| Cap | Djinn local | Djinn joint | Native local | Native joint |
| --- | ---: | ---: | ---: | ---: |
| 16.5 GiB | 22/80 | 26/80 | 75/80 | 75/80 |
| 19.5 GiB | 16/80 | 19/80 | 75/80 | 75/80 |

Across 40 fresh process blocks, 1,920 of 1,920 replies were exact. The grader counted 301 late replies. The allocator audit matched all 640 decode admissions and publications and recorded zero placement moves. [Admission audit](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/optimized-campaign/admission-verification.json)

At 16.5 GiB, Djinn joint changed joint completion by +5.00 points (paired 95% interval -7.50 to +17.50) against its local arm and -61.25 points (paired 95% interval -72.50 to -48.75) against native joint.

At 19.5 GiB, Djinn joint changed joint completion by +3.75 points (paired 95% interval -10.00 to +17.50) against its local arm and -70.00 points (paired 95% interval -82.50 to -56.25) against native joint.

Both local comparisons fell short of the 10-point gain criterion. The paired 95% intervals included zero.

| Cap | Arm | Median edit / track / decode (ms) | Maximum reserved (GiB) |
| --- | --- | ---: | ---: |
| 16.5 GiB | Djinn local | 179.2 / 411.4 / 62.0 | 15.69 |
| 16.5 GiB | Djinn joint | 177.2 / 400.0 / 61.8 | 15.69 |
| 16.5 GiB | Native local | 50.7 / 147.4 / 57.3 | 15.71 |
| 16.5 GiB | Native joint | 50.8 / 147.7 / 57.0 | 15.71 |
| 19.5 GiB | Djinn local | 185.1 / 427.2 / 64.8 | 15.67 |
| 19.5 GiB | Djinn joint | 182.6 / 421.2 / 63.8 | 15.67 |
| 19.5 GiB | Native local | 49.5 / 147.6 / 57.6 | 15.67 |
| 19.5 GiB | Native joint | 50.9 / 149.5 / 58.4 | 15.67 |

Isolated Djinn edit median was 245.0 ms in the earlier calibration and 126.9 ms in the optimized calibration.

Isolated Djinn track median was 614.4 ms in the earlier calibration and 335.0 ms in the optimized calibration.

The expanded CPU suite passed 575 tests with 34 skips after the expiry test was updated to inject its fake clock. All 24 hardware CUDA regressions passed. The 128-case continuation differential check matched exact wire bytes, alias topology, and duplicate replay. The A40 distinct-generation control passed with the compact staging path.

The 16.25 GiB boundary probe refused SAM open with the 480 MiB allowance. With a diagnostic 448 MiB allowance, both arms completed all 24 replies exactly with 0 placement moves. Djinn joint completed 1/4 on time and native joint completed 4/4.
[Boundary probe](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/optimized-16.25-diagnostic/workspace-448-rerun.log)

The matched campaign source was `92e6c75`. The calibration, sample blocks, allocator receipts, and verification logs are in `/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/optimized-campaign`. [Independent score](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/optimized-campaign/summary.json)

## Fenced SAM device phases

The mixed runner can validate the committed CPU continuation before acquiring
the GPU guard. The device owner admits and fences CUDA materialization,
inference and the host copy. CPU hashing and atomic continuation and reply
publication follow the terminal fence. Tracking can return the device between
frames, before export, and at an optional cut after populating the pinned
predictor's next-frame feature cache. The private track state stays charged across
cuts, and every resumed device phase rechecks the original request authority.
The independent grader requires a final fenced settlement for a CPU publication.

The reference and phased profiles used the same frozen deadlines, arrivals,
workspace, and reply verifier in eight counterbalanced process pairs per cap.
The phased profile also retained the allocator cache after routine resident
operations in both arms. Explicit placement still flushed and accounted for
driver bytes. Each table entry counts workflows with three exact on-time
replies out of 32 trials.

| Cap | Djinn local, reference → phased | Djinn joint, reference → phased | Native joint, reference → phased | Djinn joint median early-return decode | Djinn joint median longest tracking device interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16.5 GiB | 8 → 23 | 6 → 15 | 30 → 30 | 211.1 → 106.3 ms | 236.3 → 66.2 ms |
| 19.5 GiB | 8 → 18 | 11 → 16 | 30 → 30 | 136.0 → 87.2 ms | 210.9 → 66.7 ms |

The phased Djinn local gains were 46.88 points at 16.5 GiB (paired 95%
interval 21.88 to 65.63) and 31.25 points at 19.5 GiB (15.63 to 46.88).
The phased Djinn joint gains over its own reference were 28.13 points
(0.00 to 59.38) and 15.63 points (−9.38 to 40.63). Within the phased profile,
Djinn joint trailed Djinn local by 25.00 points (−43.75 to −6.25) and
6.25 points (−25.00 to 9.38). The two Djinn policies used the same device
dispatch sequence for each arrival pattern on both caps. The configured
joint gain criterion remained unmet. Djinn joint median track delivery
rose from 429 to 443 ms at 16.5 GiB and from 391 to 427 ms at 19.5 GiB.
[Paired profile comparison](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/phased-sam/matched/comparison.json) · [Independent phased scores](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/phased-sam/matched/phased/summary.json)

The two follow-up diagnostics each ran two fresh blocks per cap. Skipping
tracking cuts once Llama had finished delivered 5/8 and 7/8 Djinn joint
workflows at 16.5 and 19.5 GiB, respectively. Adding the finer frame-feature
cut moved those counts to 4/8 and 8/8. Median early-return decode for Djinn
joint fell from 104.6 to 84.1 ms at 16.5 GiB and from 73.6 to 69.6 ms at
19.5 GiB across those diagnostics. Keep the finer cut opt-in on this evidence.
[Pending-decode diagnostic](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/phased-sam/matched/pending-only/summary.json) · [Frame-feature diagnostic](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/phased-sam/matched/frame-features/summary.json)

All 1,920 replies across the 40 primary and diagnostic process blocks were
exact. All profiles made zero timed placement moves and stayed below
15.75 GiB reserved. Separate 16.5 GiB controls passed the forced handoff,
grant protection, interrupted restore, and A→B→A, including exact replay.
The finer frame-feature path separately passed the forced and interrupted
controls. CPU tests exercised revocation at a cut, exact replay, rejection of
premature publication and skipping a cut after decode completion.
[Admission audit](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/phased-sam/matched/admission-audit.json) · [Forced handoff with the finer cut](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/phased-sam/matched/frame-features/handoff-bracket-grade.json) · [CPU verification](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/phased-sam/matched/cpu-final.log)

The runtime commits are `690ade0`, `580fe7e`, and `a3cac87`. To rerun
one frozen frame-feature block from the study worktree, set `evidence` to the
evidence root above the `phased-sam` directory and use a fresh output path.

```sh
baseline="$evidence/baseline"
manifest="$evidence/phased-sam/matched/frame-features/manifest.json"
export PYTHONPATH="$PWD:$baseline/sam-deps" DJINN_IMPORT_MODE=managed CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
flock /tmp/djinn-resource-locks/host-performance.lock flock /tmp/djinn-resource-locks/gpu0.lock \
  ../.venv-a40-py311/bin/python -B -m experiments.sam_llama_placement.campaign \
    --inputs "$baseline/inputs" --sam-oracle "$baseline/baseline-images/oracle.json" \
    --llama-oracle "$baseline/llama-19.5.json" --cap 19.5 --block 0 \
    --manifest "$manifest" --output "$(mktemp -d)/block-0-19.5.json"
```

## Shared phase contract and follow-up measurements

The shared owner joins each phase's device fence inside its admission guard.
An operation retains its private continuation across yields and authorizes
publication only after a final fenced phase. SAM's replay-only entry requires
a real committed receipt. A miss returns a typed refusal without a fresh
edit or a version advance. Llama continues to use its existing KV
publication and the owner's fence. Phase readiness and verifier enqueue,
start and finish now have separate timestamps.

The ResNet-18 AdaBN qualification used the production Tensor Process
runtime and the same phase owner as phased SAM. Each update remained one
atomic phase. Both CPU and A40 matched isolated native on 60 batch
normalization buffers per session. Stale versions refused. A cancelled
caller joined its admitted operation and recovered the exact committed
reply on retry. A close waited for a live holder before the inventory
dropped 118,160 bytes of mutable backing. The other session kept the same
shared weight storage. This qualifies a third adapter for phase ownership.
Its schedule was separate from the mixed SAM–Llama campaign.
[AdaBN qualification](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/phase-contract/adabn-cancel-a40.json)

At 16.5 GiB, eleven independently backed copies of a valid 512-token Llama
prefix added 704 MiB of live device allocations. With the 11 MiB calibrated
workspace, the resident decode refused in both arms. The recorded shortfalls
were 59.5 MiB in native and 39.5 MiB in Djinn. Fenced SAM retirement admitted
the identical demand. Exact decode and SAM restoration, edit and track
followed. A twelfth prefix refused its allocation during setup. The cohort
provides controlled physical pressure with calibrated foreground demand.
[Pressure qualification](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/phase-contract/calibrated-pressure-11.json)

Giving both adapters 343 ms of notice made an actionable scheduling choice
under that pressure. After-offer release completed the verified decode in
236.2 ms for native and 197.7 ms for Djinn. Advance release delivered in
44.7 ms and 50.5 ms, respectively, inside the 78 ms decode deadline. SAM
resumed exactly in every case. This diagnostic ran one workflow per arm and
release timing and checked the decode deadline. It establishes the value of
the choice for both adapters under this controlled pressure.
[Release timing](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/phase-contract/pressure-release-timing.json)

At 16.5 GiB, the resident factorial independently varied phased execution
and whether routine actions retained the allocator cache. Each setting
had two fresh process blocks with frozen arrivals and deadlines.

| Phased execution | Retain allocator cache | Djinn local | Djinn joint | Native joint |
| --- | --- | ---: | ---: | ---: |
| No | No | 2/8 | 2/8 | 7/8 |
| No | Yes | 4/8 | 3/8 | 7/8 |
| Yes | No | 3/8 | 0/8 | 7/8 |
| Yes | Yes | 6/8 | 5/8 | 7/8 |

With both enabled, phased Djinn joint early-return decode spent a median
19.6 ms waiting for the verification worker and 0.017 ms verifying in this
factorial. A separate two-pair diagnostic ran the bounded decode verifier
inline for both arms. Its Djinn joint median verifier queue delay fell
from 17.77 to 0.010 ms, and early-return decode fell from 97.5 to 79.9 ms.
Djinn joint completed 4/8 workflows with threaded verification and 6/8
inline. The inline option uses the same digest and sequence-length
checks. SAM's mask verification stays on the worker. Counts are
exploratory.
[Factorial run and receipts](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/phase-contract/factorial) · [Verifier comparison](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/phase-contract/verifier/comparison.json)

The measured resident oracle enumerates legal orders of the observed device
phases, retains measured prerequisite delays and client delivery costs,
and may wait for future inputs. With fixed observed costs, it found zero
additional fully on-time workflows in the independent early-return probes
at both caps and in the verifier diagnostic. At 16.5 GiB it could add
individual on-time replies in some trials. This analysis covers the observed
phase graph and is separate from the pressure diagnostic.
[Measured phase oracle](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/phase-contract/oracle/phase-optimum.json)

Across the factorial, verifier and resident oracle campaigns the independent
grader checked all 672 timed replies as exact. The focused CPU regression
passed 276 tests with eight skips. Phased A40 handoff also passed the issued
grant and interrupted restore controls. The evidence directory includes
frozen manifests, source commits, raw receipts and the run scripts.
[Evidence and reproduction](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/phase-contract)

## GPU-resident normalized frames

The opt-in SAM path stores one 24 MiB normalized frame tensor per live
session. The committed continuation names that session's backing and
predictor generation. Every mutation uses a private device copy and
verifies the original frame bits before publication. The continuation
retains the remaining state on host. The frame store shares the request
lease and host budget. It parks to pageable memory and restores the
backing on use under a fresh GPU reservation. [Frame ownership](../sam2_edit_recovery/frame_references.py)

The main A40 comparison freezes arrivals, deadlines, workspace, phase
cuts, verification, allocator cache policy, and native execution. It
changes only whether Djinn's SAM continuation inlines the frames. Each
configuration runs four fresh counterbalanced process blocks per cap.
The resident comparison ran at `f682297`. The follow-up `461eae7` adds
frame-only reclaim and has a separate fresh resident smoke block at each
cap. [Frozen runner](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/resident-frame-references/run.sh)

| Cap | Djinn inline joint | Djinn frame-reference joint | Native joint, each profile | Djinn edit / track median, inline → frame references | Matched native edit / track median |
| --- | ---: | ---: | ---: | --- | --- |
| 16.5 GiB | 10/16 | 15/16 | 15/16 | 172.1 / 427.0 → 99.7 / 266.1 ms | 44.3 / 129.3 ms |
| 19.5 GiB | 10/16 | 15/16 | 15/16 | 172.9 / 419.4 → 99.4 / 268.6 ms | 42.6 / 130.2 ms |

The independent grader verified all 768 timed replies. No timed placements
moved. Both caps gained 31.25 percentage points over inline Djinn. The
exploratory four-block paired bootstrap interval was +12.5 to +50
points at each cap. The paired interval versus native spanned −18.75
to +18.75 points at each cap. Both candidate and native missed one
decode deadline per cap. Native's median SAM latency stayed roughly
half of Djinn's. Instrumented continuation traffic across edit and track
fell from 163.25 to 67.25 MiB per workflow. Peak GPU reservation grew
from 15.72 GiB to 15.74 and 15.76 GiB. [Matched results](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/resident-frame-references/comparison.json)

At 16.5 GiB with 704 MiB of live prefix copies, retiring the predictor
and parking its frame backing freed 326,002,176 allocated bytes. The
same exact decode admitted after the original refusal. The resume and
replay checks used the same SAM version after the test dropped the prefix
cohort. The independent grader passed distinct-generation A→B→A,
interrupted-restore, and issued-grant controls. [Physical pressure](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/resident-frame-references/pressure-frames.json) · [Graded controls](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/resident-frame-references/graded-handoffs.json)

In a separate boundary check, ten live prefixes plus 16 or 32 MiB
admitted the decode with inline frames. The extra resident frame copy
caused a refusal in both loads. The follow-up parks that frame backing
at a fenced idle boundary, rechecks allocator headroom, and retries
the same decode identity. In both cases it reclaimed 24 MiB in 5–6 ms,
left the predictor resident, and published the exact 513-token turn.
SAM later reloaded its frames and matched the exact correction, track,
and replay. The normal chooser also used frame-only parking in one
controlled useful-notice workflow. All three replies were exact and the
decode took 115 ms against a 78 ms deadline. [Boundary control](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/resident-frame-references/near-pressure.json) · [Frame-only recovery](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/resident-frame-references/near-pressure-frame-reclaim.json) · [Chooser trace](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/resident-frame-references/pressure-frame-policy-separated-cleanup.json)

The final source passed 243 CPU tests with two skips. The frame store and
CUDA lifetime qualification passed 13 GPU tests. The final two resident
smoke blocks delivered all 96 exact replies and eight of eight Djinn
joint workflows on time. [CPU results](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/resident-frame-references/final-source-cpu.log) · [CUDA results](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/resident-frame-references/cuda-qualification.log) · [Final smoke](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/resident-frame-references/final-smoke/summary.json)

## Disposable SAM backbone cache

The opt-in `feature_cache_mode=resident` keeps the pinned predictor's one-frame
feature pyramid in a private 16 MiB CUDA cache. The committed version names
its session, predictor scope, frame, and cache token. A hit reconstructs
the expected views and position grids around private GPU copies. A missing
or retired token causes the predictor to re-encode from its validated
normalized frames. The cache token of an aborted candidate cannot be used
as a hit by the prior committed version. The `discard` control always takes
the recomputation path. [Cache and schema guards](../sam2_edit_recovery/backbone_cache.py)

Across one warm profiled workflow per mode, inline and resident each
ran the backbone encoder once. Discard ran it three times. Summed CUDA
kernel activity was 94.8, 94.2, and 159.6 ms, respectively. Resident and
discard removed 64 MiB of continuation traffic across both PCIe directions.
These activity sums characterize the mechanism in these traces. [CUDA activity and encoder calls](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/backbone-cache/profile/summary.json)

Each inline and resident configuration used four fresh matched process
blocks per cap at `91ceb7a`, with the same normalized frame references,
phase settings, deadlines, arrivals, and native implementation.

| Cap | Inline Djinn joint | Resident-backbone Djinn joint | Native joint, each configuration | Djinn median edit / track, inline → resident | Matched native median edit / track |
| --- | ---: | ---: | ---: | --- | --- |
| 16.5 GiB | 13/16 | 15/16 | 15/16 | 98.3 / 264.3 → 59.1 / 183.1 ms | 39.8 / 128.8 ms |
| 19.5 GiB | 15/16 | 15/16 | 15/16 | 92.8 / 255.6 → 67.3 / 191.3 ms | 45.7 / 133.4 ms |

The independent grader verified all 864 replies across the paired
comparison and the one-block-per-cap discard control. Recorded
continuation traffic fell from 67.25 to 3.25 MiB per workflow. The
resident Djinn joint arm hit the feature cache twice per workflow and
made no timed placement moves. Each resident and native joint arm
missed one decode deadline per cap. The exploratory paired bootstrap
interval for the tight-cap gain over inline was 0 to +25 points. The
resident profiles both peaked at 15.76 GiB reserved. [Paired results](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/backbone-cache/comparison.json) · [Frozen runner](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/backbone-cache/run.sh)

Near the 16.5 GiB limit, two controlled loads admitted the identical
decode after dropping only the 16 MiB feature backing. At the third load,
dropping those features left driver headroom unchanged. The bounded
recovery rechecked admission, parked 24 MiB of frames, and then completed
the same decode with the predictor still resident. Subsequent SAM
correction, tracking, and replay matched the references. At the original
704 MiB pressure witness, the feature cache had to be dropped before the
full prefix cohort could fit. Full predictor release then admitted the
exact decode, and the SAM session resumed after the cohort departed.
[Boundary receipts](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/backbone-cache/near-pressure-staged.json) · [704 MiB pressure receipt](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/backbone-cache/full-pressure.json)

The normal joint chooser also used both reclaim stages in one controlled
notice workflow. It kept the predictor resident and all three replies
matched isolation. Decode took 129 ms against the 78 ms deadline in
that workflow. The staged-reclaim source `fb795a4` passed 245 CPU tests
with three skips and two fresh resident smoke blocks with all 96 replies
exact. The selected CUDA suite passed 14 tests. Both feature-cache modes
passed the independently graded distinct-generation handoff.
[Chooser receipt](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/backbone-cache/pressure-policy.json) · [CPU regressions](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/backbone-cache/final-cpu.log) · [CUDA regressions](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/backbone-cache/qualification/cuda.log) · [Generation controls](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/backbone-cache/a40/graded-generations.json) · [Final smoke](/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/sam_llama_placement_20261205_evidence/backbone-cache/final-smoke/summary.json)
