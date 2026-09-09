# Work order: original-axis Llama-2-13B common-output replay preparation

2026-09-09 UTC. **Preparation selected; no 13B trial launched or qualified.**
Authority: [master plan §§14.41 and 14.46](../../../DJINN_RESUBMISSION_MASTER_PLAN.md).
This is the next independent original-evaluation axis following the completed
bounded switching pilot. It does not require a new application, C2/C3 advantage,
transparency implementation, or novelty search. It does not authorize downloads,
installs, remote work, GPU use, cloud purchases, commits, or manuscript changes.
Main schedules any subsequent acquisition separately.

## 1. Objective and present evidence

Prepare a named, executable adapter and independent reducer for the retained
white-box depth sweep: capture an intermediate, preserve it across an explicit
parked interval, and resume unchanged or modified computation to the **same
complete final output** as an independent full forward and a capable retained
worker. Preserve the submitted source and previous artifacts unchanged.

The [submitted Sec6](../../../OSDI_Paper/Texts/Sec6_Evaluation.tex), white-box
subsection at lines 89–117, specifies Llama-2-13B/H100, 2048 tokens and layer labels
1/10/20/30/39. Its recompute-to-cut and transfer-only measurements are not common
endpoints with restore-plus-tail execution. Reuse the evaluation question, not
that unequal comparison or the old crossover number.

The [R9-AC readiness record](READINESS_R9AC_20260909.md) and
[sealed summary](capture_20260909_v1/summary.json) report no materialized actual
13B checkpoint in the inspected cache roots. **The submitted checkpoint revision
has not been recovered; record it as unknown.** The inspected UT 7B mirror is
not an interchangeable original-13B identity. Selecting a new immutable 13B
revision would be a current-build revalidation, not proof of the old cloud build.

The [saved tokenizer probe](capture_20260909_v1/tokenizer_ut.json) records 1031
tokens and 10,557,440 calculated activation bytes for the legacy prompt
expression. This diagnoses that expression with that tokenizer; it does not
recover the original 13B input. `max_length=2048, padding=True` is not evidence of
2048 actual tokens. Do not reuse its length label without checking the IDs.

Reviewed HEAD is `3d4e6b7fb740779758253cd46df1bd323e3ab11d` plus a dirty tree.
HEAD is not a complete source identity. Before executing anything, capture the
actual new helpers, imported existing helpers, runtime, relevant Transformers
source, inputs and environment, then check their boundary hashes after execution.

## 2. Read these executable seams before coding

| Source and symbol | Reuse / limit |
|---|---|
| [common_endpoint.py](../original_axes/common_endpoint.py), `block_and_tail_modules`, `observe` | Reusable independent module observation. `acquire_case` is explicitly a three-layer, vocabulary-128, seven-token, 1-MiB-host fixture; do not pass 13B into it unchanged. |
| [endpoint_reduce.py](../original_axes/endpoint_reduce.py), `reduce_report` | Good mutation-sensitive endpoint pattern, but its case set, FP32 tiny-model policy and shapes are frozen. New 13B scope needs a new reducer. |
| [reference.py](../../resubmission_continuation/reference.py), `full_reference` | Independent complete HF forward with a cut hook; supports Llama and does not call Djinn suffix code. Keep this oracle untimed. |
| [baseline.py](../../resubmission_continuation/baseline.py), `RetainedWorker` | Independent Llama capture/context/tail implementation and owner checks. Current `park` uses ordinary CPU copies, not a qualified pinned-host timing policy. |
| [continuation_executor.py](../../../djinn/server/continuation_executor.py), `SuffixAdapter`, `_capture`, `execute` | Production Llama support already includes named blocks, final norm/head, no-KV context capture and immutable working copies. Pinned Transformers 4.44.2, eager, eval, non-TP adapter limits apply. |
| [public.py](../../resubmission_continuation/public.py), `worker`, `client`, `reduce_public` | Normal ghost-client registration, public continuation/phase/close calls and worker observations. Pass registration FP16 explicitly and observe actual dtype/revision. Its forced-streaming reducer chooses GPT2/OPT prefixes, not Llama; do not silently reuse that branch for Llama. |
| [offloaded_reference.py](../../resubmission_continuation/offloaded_reference.py), `load_model`, `main` | OPT-specific trace, `architecture='opt'`, fixed GPU32/CPU112-GiB defaults and a required CPU-offload observation. Not a ready Llama runner and not a prerequisite for a resident 13B/H100 cell. |
| [nnsight_backend.py](../../resubmission_continuation/nnsight_backend.py) | Existing named NNsight/Accelerate composition is not a ready Llama adapter: its wrapped block selection is GPT2/OPT-specific. Do not claim it ran merely because NNsight supports intervention in general. |

Use package-qualified imports in new files. Several old entrypoints use bare
`baseline`, `reference`, `reduce`, or `evidence` imports; do not create another
import-order-dependent collision. Do not edit frozen helpers to make the new
scope pass.

## 3. Freeze the common contract before numerical outcomes

Create one prospective scope, with an explicit `NOT_LAUNCHABLE` status until the
actual checkpoint/input/resource fields below are populated and validated.
Unknown fields must stay null, not plausible defaults treated as observations.

### Checkpoint and inputs

- Selected repository, immutable revision, local snapshot, complete weight route,
  config/tokenizer files and payload identities are required. Keep submitted
  revision unknown unless genuinely recovered. Missing materialization must
  refuse actual-model launch, not fall back to another model or the network.
- Validate actual Llama geometry against the selected cell: 40 decoder layers,
  hidden width 5120, vocabulary 32000. Observe the actual config; the previous
  meta-only 13B shape is an assumption, not recovered checkpoint metadata.
- Freeze batch 1, FP16 parameters, eager attention, eval/no-grad,
  `pretraining_tp=1`, and `use_cache=False` equally. Any required config override
  must be declared before execution and applied to every arm; never silently
  override an unsupported actual configuration.
- Freeze exactly 2048 integer recipient IDs, all valid for this tokenizer/model,
  an all-ones attention mask, and explicit position IDs `0..2047`. Preserve the
  text, tokenization options and tokenizer identity when IDs are text-derived.
  No padding or decode/re-tokenize continuation is needed in this bounded cell.
- Freeze one donor sequence and its construction before inspecting model
  outcomes. For a minimal mechanism check it may differ at a predeclared token
  position; record both complete ID vectors. This is not an application-quality
  fixture or a search for a favorable intervention.

### Cuts and execution semantics

| Paper label: completed decoder layers | Capture output index | First resumed layer |
|---:|---:|---:|
| 1 | 0 | 1 |
| 10 | 9 | 10 |
| 20 | 19 | 20 |
| 30 | 29 | 30 |
| 39 | 38 | 39 |

For each cut, compare identity and a named donor intervention, at minimum
`donor_all_channels` at the final token, followed by identity again. The original
recipient checkpoint must remain unchanged. Capture/donor selection is through
normal continuation requests, not a diagnostic socket executing the model.

**Current semantics:** both production `_capture` and independent retained
capture finish the initial full forward and then publish the checkpoint. This
is **captured-intermediate replay**, not an early-stop breakpoint before the
original tail runs. Keep initial capture and park costs visible separately and
in the full episode. No early-stop runtime redesign is selected by this order.

Every resumed result must execute layers `first_resumed..39`, then `model.norm`
and `lm_head`. Full references/captures execute the entire model. Independently
observe actual module calls; a producer's execution-region descriptor alone is
not evidence that the prefix was skipped or the tail/head ran.

### Numerical and delivery endpoint

- Retain full raw `[1,2048,32000]` final logits, finite FP32 values, including
  the Llama HF FP32 return conversion. That is **262,144,000 bytes = 250 MiB per
  output**, not a last-token slice, sampled positions, generated text or checksum
  standing in for delivery. FP16 weights do not imply FP16 returned Llama logits.
- Freeze two independent same-backend native repetitions. The proposed actual
  13B gate is exact equality (`atol=0`, `rtol=0`) for repetitions and every
  identity/intervention result against its matching full-forward oracle. Also
  require a finite, nonzero intervention effect versus the unmodified oracle.
- The tiny CPU structural/numerical fixture has a distinct scope: exact native
  repeats, with the existing tiny FP32 bound `atol=1e-6`, `rtol=1e-5` for suffix
  comparisons. Do not promote that tolerance or a tiny PASS to actual 13B.
- If the actual-model gate fails, preserve it and diagnose precision, context,
  execution order and intervention sensitivity. Do not widen epsilon, substitute
  tokens for logits, choose another cut, or retry until green. A justified new
  numerical protocol must be prospective and separately approved by main.
- For a timed public-service endpoint, materialize the complete output on the
  CPU client. A compared retained service must deliver the same bytes/values to
  its CPU consumer. Native worker-only compute is a separately labeled component,
  not like-for-like wire latency. Separate output-ready, CPU materialized,
  client response, close and evidence-durable boundaries.

## 4. Small, disjoint implementation package

Use a new directory such as `OSDI_Evaluation/resubmission_replay/whitebox_13b/`.
Do not change runtime, old captures, the master plan, this readiness capture, or
the submitted manuscript as part of these implementation assignments.

| Owner | New files / responsibility |
|---|---|
| Scope/input implementer | `protocol.py`, `prepare.py`, uniquely named CPU tests. Validate immutable identities, 2048 IDs, cuts, shapes, declared configuration/resources, expected cases and launch refusal. No downloading. |
| Acquisition implementer | `acquire.py`, new client/worker adapter if necessary, uniquely named flow tests. Reuse qualified public APIs and Llama mechanisms; implement explicit component/native/public roles with full output and source/owner/resource observations. No GPU until main schedules it. |
| Independent reviewer/reducer implementer | `reduce.py`, uniquely named mutation tests. Import neither acquisition nor Djinn execution helpers. Derive expected cut/tail visits and geometry independently; validate saved outputs, immutable backing, ownership, clocks, placement, cleanup and complete case coverage. |
| Main | Resolve scope choices and unavailable inputs, inspect combined sources, schedule CPU/GPU work, freeze/capture, run guarded acquisitions and accept independently reduced data. |

The first implementation milestone is **CPU-ready preparation**, not a timed
13B campaign. Keep the case matrix small: one frozen input pair and the five
cuts, identity/intervention/identity-after-intervention. Native repetitions are
correctness controls, not publication-grade latency repetitions.

## 5. CPU tests that are useful now

1. A 40-layer **tiny-width/vocabulary** random Llama exercises the exact five cut
   indices and suffix lengths. It must not allocate 13B weights or claim their
   numerical behavior. Preserve actual full block/norm/head traces.
2. Test exact 2048-ID/mask/position metadata and real-model output-byte arithmetic
   independently from that short-sequence tiny execution. Meta-only full-size
   construction may validate structure; it cannot validate values or GPU fit.
3. Run capture, identity, intervention and identity-after-intervention against
   an independent full-forward hook. Test final-norm/head omission, off-by-one
   cuts, wrong/missing/duplicated case, altered/empty/nonfinite/truncated logits,
   dtype/revision/input mismatch and an ineffective intervention.
4. Exercise the actual new client control flow with bounded fake transport:
   explicit capture/phase/restore/resume/close ordering, wrong-owner close,
   foreign/stale handle and missing backing must not become a successful result.
   Mocked pinning, transfer or allocator counters are control-flow tests only.
5. Test the reducer's entire five-cut matrix, not one representative row. Mutate
   the final case, restore ACK without backing, missing tail visits and cleanup
   with retained live references. Verify every selected corruption fails while
   an independently constructed positive fixture passes first.
6. Test fresh output directories, explicit scope identity, all required source
   files, and failure preservation. The dry-run must launch no child/GPU, load no
   checkpoint values, and refuse unknown prerequisites.

Use the pinned local Python, `CUDA_VISIBLE_DEVICES=''`,
`PYTHONDONTWRITEBYTECODE=1`, `-B`, package-qualified imports and unique test
basenames. Use focused tests with pytest cache disabled, preserving complete
stdout/JUnit and exact counts. Main schedules CPU work so it does not contend
with active measurements. No full-repository suite is required for this packet.

## 6. Strongest retained baseline and timing contract

The primary retained-state alternative is a long-lived, serialized worker with
the same immutable model and useful state semantics. Permit pinned authoritative
CPU backing, legal context reconstruction, alias-aware storage, buffer reuse and
completed asynchronous copies. Do not require it to clone every internal Djinn
member or emulate unused versioning semantics. Verify its actual outputs and
required history, rather than forcing a weaker implementation for symmetry.

`RetainedWorker` supplies an independent correctness implementation; its current
ordinary CPU `park` is not proof of optimal pinned transfer behavior. Add a
bounded comparator adapter or qualify a competent retained implementation before
making comparative timing claims. If selecting the named NNsight composition,
first add/qualify Llama block selection and the same endpoint; do not count
uninstrumented library support as a measured baseline. Accelerate is applicable
when weights actually require offload, not a mandatory tax for resident 13B.

Also retain full recompute-to-final-output as the stateless control. Pure
activation DMA and recompute-to-cut are component timings only. Capture/setup,
park, restore, suffix execution, CPU output, wire response and close must be
separately observed, and the complete episode must retain all incurred work.
Do not time the diagnostic oracle's extra tensor clones as necessary baseline
application work. Do not subtract intervals with different boundaries to label
the remainder as pure network or scheduler cost.

Conditional expectation, not a promised result: retention beats full recompute
only if avoided prefix work exceeds restore/working-copy/service cost. Against a
competent retained worker, both arms execute the same suffix and must return the
same output; no inherent large latency win follows from Djinn's architecture.
The 250-MiB common result can dominate both delivery paths. A correct measured
cost, including a loss, is a useful replay outcome; a favorable ratio is not a
qualification gate.

## 7. Prerequisites for a separately authorized actual-model trial

- Actual 13B checkpoint/config/tokenizer and input pair are materialized and
  sealed. No implicit network lookup, placeholder revision or alternate model.
- Pinned software and actual worker registration show FP16/eager/eval and the
  frozen revision/config; the independent oracle uses the same declared compute
  contract without Djinn's continuation/ring helpers.
- Freeze resource policy before loading. The declared 13B geometry has about
  24.244 GiB of FP16 weights and a 20-MiB hidden activation at 2048 tokens; neither
  number is a measured process peak. Context, masks, output conversion, working
  copies, VMU Text/Data/Stack backing and any ring slots also count. Do not reuse
  the switching pilot's 1-GiB Text profile or assume nominal HBM means a fit.
- Declare a persistent-host-state limit and whole-worker/client host/setup
  limits. Account unique backing storage and actual pinning. The 1-MiB tiny
  store limit is not a 13B budget. Observe driver free memory and live/reserved
  allocator memory; distinguish reserved slabs from useful state and actual
  reclamation from ACKs or cache-key deletion.
- Declare disk/output budgets from the actual saved tensor count. The selected
  preparation matrix now names 15 full outputs per cut: independent identity
  and intervention repeats, a donor-capture reference, both arms' recipient and
  donor captures, and both arms' three resumed outputs. At five cuts this is
  75 outputs, **19,660,800,000 bytes (18.31 GiB)** for actual13B, before additional
  public responses, tensor-file overhead, context snapshots, logs and source
  evidence. The earlier ten-output example (12.21 GiB) was only an illustrative
  lower bound and is not a sufficient budget for this implemented matrix.
  Save/reduce stages incrementally; do not retain the entire campaign's tensors
  in Python merely for reporting.
- A40 qualification, if feasible, is a current-build A40 result, not H100
  reproduction. Confirm observed resident versus streamed placement; do not
  force an offload requirement on a resident cell. If selecting Llama streaming,
  independently fix the new reducer's `model.layers.*` schedule and qualify
  actual physical traffic; old OPT trace code is insufficient.
- Main grants an idle device and guard before launch; use ongoing foreign-PID
  monitoring, fixed ports, source-boundary seals, failure retention and final
  GPU cleanup. Do not use another user's idle-utilization window as ownership.

## 8. Execution sequence and stop conditions

1. Read the sources above; agree the disjoint file ownership and scope schema.
2. Build the CPU preparation package and fail-closed dry-run. Keep absent actual
   inputs/revisions/resources visibly unresolved. Report exact tests and limits.
3. Main reviews the independent reducer and mutations, then freezes all code,
   configuration, inputs and criteria. Materialization or cloud decisions need
   separate authority; this work order does not supply it.
4. Once prerequisites and scheduling are satisfied, qualify the independent
   actual-model native reference, retained competitor and real public path.
   Require all five cuts, complete outputs, actual executed regions, immutable
   state, physical parking and cleanup. This is the gate before timing claims.
5. Only after acceptance select a bounded timing acquisition, then the original
   H100 publication repetitions if resources are authorized. Update plan/claim
   records through main, without rewriting old evidence.

Stop and preserve the attempt on missing/changed identity, unsupported config,
incorrect length or cut, nonrepeatable/mismatching outputs, missing prefix-skip
or tail work, an ineffective selected intervention, unknown/over-budget resource
measurements, failed restore/close, a live resource after required cleanup,
foreign GPU contention, changed source boundary or incomplete evidence. Diagnose
the narrow failure before proceeding. Do not switch application, weaken the
baseline, omit a failed cut, change precision after outcomes, or promote tiny
mechanics to original-model evidence.

Completion of this preparation order means **an inspected CPU-qualified replay
package with explicit remaining launch prerequisites**. It is not a 13B PASS,
an H100 result, a restored historical speedup, or a publication-ready verdict.
