# R9-O — comparative C3 responsibility and value decision

2026-09-08. **Assessment COMPLETE. Implemented producer reuse ESTABLISHED;
substantial comparative C3 value UNESTABLISHED. Do not use the current C3
argument as a sufficient resubmission core; retain the implementation and NARROW
verdict.**

This is a bounded source/history assessment with existing CPU checks, not a new
application, GPU experiment, production-readiness requirement or impossibility
proof. An architectural contribution need not have an exclusive algorithm, nor
must every PoC implement its full design. It must establish useful value beyond
what a capable, equivalently scoped alternative already provides. The evidence
below does not establish that difference. Lack of a measured integration benefit
is not proof that integration costs are equal.

## 1. Question, source boundary and verification

Question: when adding the existing head-intervention operation to the residual
continuation platform, which necessary responsibilities were reused, what remained
specialized, and does this establish substantial comparative value at the measured
cost? Two operations in one immutable-continuation family are not two independent
state families. KV remains separate backing.

`r9o_c3_source_audit.py` verifies five complete selected captures, then compares
20 named source files and their AST definitions:

| Stage | Preserved capture under `artifacts/resubmission/` |
|---|---|
| Before head integration | `20260908_r9j_preintegration_v1` |
| Executed fixed-head confirmation | `20260908_r9j_confirmation_djinn_all_b0_v1` |
| Growing-head completion | `20260908_r9l_closure_v1` |
| Exact-alias placement completion | `20260908_r9n_completion_v1` |
| This assessment's starting source | `20260908_r9o_prework_v1` |

Inventory: `20260908_r9o_source_audit_v1/source_audit.json`. File members are
verified against both capture and source manifests. Missing earlier files are
`NOT_CAPTURED`, not invented empty files or proof they did not exist. AST equality
is structural evidence, not execution equivalence. This audit computes no LOC,
developer-hour, productivity or publication score.

The old residual NN backend is byte-identical across the inspected stages.
Its executed NN head counterpart was additionally checked against
`20260908_r9j_confirmation_nnsight_all_b0_v1`: later changes add growing-schedule
validation/delegation, not a common residual/head store. All 283 current runtime
Python files equal the R9-O starting inventory; no runtime file changed here.

Fresh existing CPU checks, with exact source, command and full logs preserved:

- `20260908_r9o_djinn_cpu_v1`: `test_head_continuation.py`, **23 passed**.
  Includes real old/new-producer owner isolation, immutable repeated reuse,
  invalid owner/role/version refusals, failed-capture rollback, failed-resume
  hook/borrow cleanup, and working-copy admission refusal.
- `20260908_r9o_nn_cpu_v1`: actual installed NNsight environment,
  `test_head_nnsight_backend.py`, **2 tests passed**, including its six
  score/patch subcases. Checks independent reference output, prefix skipping,
  originals, foreign-owner rejection, repeated reuse and post-close rejection.
  Device-retention mode uses a CPU model here; it is not new GPU evidence.

These are focused correctness checks, not equal-coverage certification, a new
fault campaign or a full-repository regression result. No tensor-oracle or
historical GPU campaign was rerun. Three parallel read-only reviewers traced
Djinn, the incumbent, and evidence/value independently; the main agent checked
their load-bearing source claims. Agreement is not a scientific acceptance test.

## 2. What actually changed when the head operation was added

The favorable result is concrete: `persistent_state_store.py` is byte-identical
before head integration, after it, and today (SHA-256
`6f0b972287ba7f7497c7af4dbefd09ea7556752590a38a5ed1abde468a025b39`).
Serializer, `gpu_reservation.py`, and initial head-extension weight hooks are
also unchanged across that first extension.

| Component | Actual pre-head to executed-head delta | Interpretation |
|---|---|---|
| `continuation_contract.py:22` | Validates named head operations, layers, patches and score IDs | Necessary operation-specific API work |
| `continuation_executor.py:144`, `:210` | Adds final-position projection option and head dispatch | Reuses existing model adapter, Record, owner lookup, backing, region and cleanup; not zero integration |
| `hybrid_executor.py:417`, `:605` | Recognizes head resume in estimator bypass and head capture in existing failure rollback | Existing integration points extended; no second executor |
| `head_continuation.py:32`, `:121` | Specialized capture tree, context encoder, hooks, selected-member computation, working-copy sizes and patching | Scientific/model work remains; recursive encoding and partial-capture release logic duplicate the older adapter |
| `server.py` registration loading | Adds explicit worker precision support | Same-packet task-qualification requirement, not free automatic application support |
| `gpu_serialization.py:_acquire_with_deadline` | Repairs repeated cancellation while joining timed-out acquisition | Common validity repair in the same packet; the guard API/path was reused, but its internals were not wholly unchanged |
| `comparison_run.py:229` | Uses all available operation/qualified cumulative memory observations instead of only a final resettable peak | Evaluation-validity repair, not runtime reuse or a speedup |

The last two changes were independently identified by the source inventory and
checked against exact diffs; a blanket "shared lifecycle was unchanged" would
have been false. Later R9-L growing execution is a separate delta: specialized
row introduction, patching and reordering on both sides. It is not another state
store or state family.

## 3. Equivalent responsibilities, without requiring identical internals

Paths below are repository-relative; line numbers refer to the R9-O starting
source. The incumbent is the **named local NNsight/Accelerate composition plus
custom serialized socket/state wrapper**, not unmodified hosted NDIF.

| Required responsibility | Djinn's implemented reuse | Incumbent's implemented behavior / admissible factoring |
|---|---|---|
| Request transport and model execution | Existing serializer/server/HybridExecutor; head requests use the existing continuation field | Residual `comparison_run.py:59` and head `head_service.py:84` duplicate receive/execute/send orchestration, sharing resource helpers. One dispatcher could serve both; not implemented or timed as a common dispatcher |
| Owner-private compatible handles | Unchanged `ContinuationExecutor._get` (`continuation_executor.py:198`), Record and role validation; checks fingerprint/model/signature too | Residual `(owner, handle)` and `(owner, cut)` tables (`nnsight_backend.py:21`, `:56`); head owner/handle/role table (`head_nnsight_backend.py:48`, `:73`). Fixed model per worker is a legitimate simpler identity premise. Neither owner strings nor opaque handles alone prove adversarial authentication |
| Immutable backing and independent updates | Same `PersistentStateStore.persist`, TensorMember/Record and versioned borrow (`head_continuation.py:43`, `:125`, `:145`) | Independent snapshots and working copies already exist (`nnsight_qualification.py:44`, `:52`; `head_nnsight_backend.py:48`, `:82`). A common immutable record table could factor duplication; it is a design counterfactual, not completed reuse |
| Required member selection and restore | Adapter constructs selected version set; unchanged store restores/borrows it (`head_continuation.py:137`; `persistent_state_store.py:326`) | Head already selects earliest needed prefix and requested donor layers (`head_nnsight_backend.py:76`). Model-dependent selection remains specialized on both sides; it is not "restore everything" |
| Physical parking | Existing persistent-store phase/park path reused; head qualification observes movement | Residual originals already reside on CPU, so park need not copy again. Head backend has initial CPU/device placement but **no implemented head park command**. The timed immediate-use head task does not require one |
| Admission | Existing preflight/controller reused for persistent/working copies and outer reservations | No equivalent wrapper allocation-site preflight. Experimental peak ceilings are not admission. This is extra implemented Djinn behavior, but its useful comparative value is unmeasured in the successful non-pressure task |
| Completion and owner close | Shared borrow-finally/event tracking, guard and owner backing/metadata cleanup (`persistent_state_store.py:419`; `continuation_executor.py:178`) | Commands serialize and requested outputs are materialized on CPU before return (`nnsight_qualification.py:62`; `head_nnsight_backend.py:56`). Owner-table deletion after completed calls suffices for this history; shared deletion could factor repeated code |
| Scientific correctness | Named capture/context/suffix/head adapter, task precision and controls | NNsight supplies actual capture/intervention/skip; the wrapper adds scientific sites, patches and batching. Both still need application-specific qualification |

Current residual/head operations do not publish mutable updates through CAS.
Requiring the incumbent to recreate CAS, export, lease or asynchronous-handle
protocols merely because Djinn's store has them would inflate its obligations.
Conversely, the simple wrapper is not qualified for arbitrary model replacement,
overlapping commands, asynchronous close/cancellation, pressure rollback or crash
durability. Neither universal equivalence nor universal incompatibility follows.

**Admission caveat:** the fixed-head projection clone at
`head_continuation.py:163` still lacks allocation-site preflight. The growing
path has its own preflight at `:238`; it does not repair fixed mode. Outer
reservations and observed peak limits remain, but "all explicit allocations
are admitted" is not an established guarantee. This source-only packet leaves
the already-recorded narrow repair pending before an affected new qualification.

## 4. Thought experiments followed through both implementations

1. **Close one producer while another retains originals.** Djinn's existing CPU
   test creates residual/head owners in one store, parks both, closes residual,
   and successfully resumes heads twice (`test_head_continuation.py:97`). That
   is real shared-store behavior. A factored incumbent table keyed by owner and
   role can support the same serialized history without transactional publication.
   This proposed combined incumbent has not been built/tested: its plausibility
   defeats a necessity claim, not proves identical integration effort.
2. **A genuinely unknown later patch arrives.** Both retain originals and accept
   a later independent update. Unknown input prevents precomputation for both;
   it does not independently provide Djinn a work or traffic advantage.
3. **Capture or patched execution fails.** Djinn reuses backing release and
   borrow-finally, but its adapter still installs/removes hooks and rolls back
   partial captures (`test_head_continuation.py:141`). The incumbent needs its
   own exception-safe adapter and record publication. The fresh NN tests do not
   qualify these injected failures; do not claim symmetric fault coverage or
   count unmeasured repair effort as a Djinn advantage.
4. **Many useful states exceed memory.** This could make reusable admission,
   parking and reclamation valuable, but current head runs keep only one small
   case live. There is no task-derived pressure history to evaluate here. Adding
   delays or duplicate tensors to force a win would not establish application value.
5. **Combine useful head analysis with the largest-model profile.** This would
   be new composition qualification, not automatic differentiation. Both sides'
   qualified head configurations use resident GPT-2; oversized head composition
   remains unqualified, and neither current oversized residual result supplies
   useful OPT head-task evidence. The exact-alias profile
   also refuses whole-model eviction/restore/defrag and fully resident registration;
   it cannot silently stand for a general multi-model placement platform.

## 5. Keep the evidence cells and qualification levels separate

| Evidence | Supported conclusion | Not transferable |
|---|---|---|
| R9-J/L resident fp32 GPT-2 head application | Useful controlled head selection/intervention with held-out controls; limited producer reuse | Useful oversized analysis, pressure/density, need for long-lived deep checkpoints |
| R9-M development fused counterfactual | Static development map meets task resolution without persistent deep prefixes | Complete fused public application, measured speed/memory win, or impossibility for all adaptive tasks |
| R9-N fp16 OPT case0/cut27 | Correct six-output oversized continuation, physical lifecycle, bounded cost | Head-task value, minimum-cost analysis, near-specialist cost for other models/operations |

The measured head task captures/resumes/closes immediately. `head_service.py:201`
parks only during qualification; `head_service_protocol.json` explicitly retains
extra layers in qualification to test selection. Physical parking is a qualified
capability, not a demonstrated requirement of the timed task. R9-L's descriptive
growing Djinn/NN geomean is 1.229959 with block reversals. R9-N's is 1.004398,
also with reversals and higher Djinn GPU/host costs. Neither is an isolated
abstraction tax: provider graphs/versions, placement, endpoint and model differ.
Do not multiply or transplant these ratios into one architecture result.

Qualification is asymmetric: head audits check both arms' output/visits/error
returns/close, but Djinn additionally has worker no-execution refusal events and
physical original/restore/immutability observations (`head_service_audit.py:170`,
`:183`, `:211`). NN CPU checks cover owner rejection and immutable repeated reuse.
The evidence supports neither "baseline incorrect" nor "every guarantee equally
qualified." A comparison of expanded fault requirements would need a new scope.

Currentness: between the selected R9-J head confirmation and R9-L closure, named
head contract/runtime and NN head service gained growing support. Between L and
N only the ring changes among the 283 runtime files checked independently; head
execution and its current harness remain unchanged and the L resident profile
had the ring disabled. L is still a historical executed build, not a fresh N-build
GPU rerun. J's broader OPT/KV regressions are historical; N requalified its one
OPT case/cut. The CPU checks above do not recertify those GPU envelopes.

## 6. Decision and stop condition

**Retain:** the bounded tensor-process architecture, genuine shared backing and
lifecycle implementation, both analysis producers, useful head-task evidence,
qualified oversized continuation, and the measured opt-in placement improvement.

**Do not promote:** "less application engineering," cheaper maintenance, useful
multi-user density, universally shared KV/activation storage, distinctive head
capability, or a strong resubmission core. Internal reuse is observed; substantive
comparative integration benefit is not. No arbitrary numerical integration-cost
threshold was invented, and no LOC or agent-time proxy decides the outcome.

**Close this assessment rather than queueing another C3 audit or optimization.**
The missing fact is not whether the common store exists. It is whether a useful
task requires a substantial responsibility for which Djinn provides demonstrable
value after cheap legal baseline factoring and measured costs are included.
The current cases do not supply it. This is an assessment-based closure of the
present argument, not an experiment proving all alternative integrations equally
cheap or the research direction impossible.

The next decision is strategic, not an automatic runtime packet:

- Continue pursuing a strong core only with a new bounded proposition naming
  the task-required responsibility, concrete benefit, capable simpler alternative,
  and one observation that would reject it. Merely scaling the model, adding
  another producer, or running on H100 does not meet that condition.
- Otherwise choose an explicitly narrower descriptive architecture/cost objective
  or stop this submission route. This report does not predict venue acceptance
  for that narrower paper or authorize manuscript work/cloud spending.

No new application search, baseline-framework rewrite, pressure sweep, GPU run,
commit, push, install or external communication occurred. Source/raw custody is
established separately by the R9-O closure receipt; same-disk copying is not
independent-storage replication.

## Current-source C3 refresh — 2026-09-13

This update follows the active implementation plan's existing-operations reuse
work. The strategic stop/application-search language above belongs to R9-O;
master §14.41 retains the original evaluation families. It is not a current
prerequisite to every replay. The historical captures and their limits remain.

Reviewed source: integration HEAD cb12ee83c924a2027f2f5498ae43dbe3b4d8e734
plus the H0/H1 candidate. The twelve-file SHA256/AST inventory is
`artifacts/h0_h1_repair_20260913/c3_source.json`; the functions below were read
from this checkout. These continuation/NNsight source files were not edited in
this refresh. No LOC, development-time or integration-saving estimate is used.

| Exercised responsibility | Current shared implementation | Specialized work / capable alternative |
|---|---|---|
| Capture producer and backing | Both residual `_capture` and `capture_heads.encode` call `PersistentStateStore.persist`, using `TensorMember` and `Record` | Capturing the right context, donor slices and head sites remains adapter-specific. The NN composition already stores independent CPU/device originals |
| Owner/model/role lookup | Both dispatch through `ContinuationExecutor.execute` and `_get` | The NN wrapper keys records by `(owner, handle)` and validates role; its fixed-model premise is legitimate |
| Versioned borrow and placement | Both resume paths call `borrow_many_for_execution`; `_begin_borrow_locked` restores and `_finish_borrow_locked` retains completion tracking | Required-member selection and suffix execution remain specialized; a capable composition can factor its own immutable table without implementing unexercised CAS/export/leases |
| Immutable working values and admission | Both use the existing `device_allocation_preflight` for working clones | NN also clones working prefixes. Allocation-site admission is extra implemented Djinn behavior, not measured engineering savings |
| Results | Head `_scores` and residual suffix output feed the existing execution/response path | Scientific score selection remains specialized; NN `_scores` already materializes CPU results |
| Owner close | Store `release_session` and executor `release_session_metadata` serve both producers | NN owner-table deletion after completed serialized calls is sufficient for the exercised history; a shared NN close helper remains admissible factoring |

The older fixed-head clone warning is resolved in current source:
`head_continuation.resume_heads.replace` preflights the actual projection clone.
The existing fixed/growing positive and refusal controls at
`test_head_continuation.py::test_actual_projection_clone_is_preflighted_and_failure_is_reusable`
exercise this behavior. This observation does not certify every allocation in
every adapter.

Fresh focused CPU results: Djinn head/continuation tests **27 passed**; the
actual isolated NN head backend **2 tests passed**, including its score/patch
subcases. Logs are `c3_cpu.txt` and `c3_nnsight_cpu.txt` under the artifact root.
The NN run resolves this checkout's backend and records Python interpreter,
NNsight 0.7.0, torch 2.8.0+cu128 and transformers 5.15.0. Its environment differs
from Djinn's transformers 4.44.2; these CPU controls are not a matched performance
comparison or a new GPU qualification. A first combined pytest command failed
collection because this legacy test imports a local `fixtures` module. It is
preserved in `e1_c3_cpu.txt`; separate commands with explicit import paths passed.

The close-one-owner/resume-the-other test confirms actual cross-producer use of
one store. Immutable repeated reuse, refusal before block execution, failed
capture/resume cleanup and admitted working copies remain exercised. KV still
uses `multi_tenant/kv_session_manager.py`; the agent handler invokes that
specialized eviction/restore path separately from persistent-state parking.

Conclusion for C3 remains bounded: implemented factoring is established, and
substantial comparative engineering savings remain unmeasured. A capable
composition may factor common code. These histories do not justify charging it
for transactional, asynchronous or pressure semantics they do not exercise.
B1 useful-work-under-pressure and the retained E1 campaigns remain separate.
