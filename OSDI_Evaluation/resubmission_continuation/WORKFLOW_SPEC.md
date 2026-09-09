# R9-0 / R9-1 execution packet

Authority: master plan §14 and the owner's 2026-09-07 instruction to execute it.
Coding/measurement owner: this coding agent. Scientific acceptance: project owner.
R9-0/1 originally permitted only this packet directory and the master plan.
The owner approved the R9-1 checkpoint on 2026-09-07; R9-2 now permits the named
runtime seams and tests below. Existing unrelated edits and historical evidence
are preserved. No commits, installs, cloud machines, or external messages.
Sequential idle-A40 correctness qualification is in scope, not a timing claim.

## Frozen operation

`protocol.json` is the versioned input; every capture copies it and pins its hash.
R9-0's `freeze.py` records exact token IDs for all 16 existing R7 IOI cases using
the local pinned GPT-2 tokenizer before any output is inspected. The corrupt
prompt is the recipient, the clean prompt supplies a final-token donor vector.
Each cut is a distinct checkpoint, not a mutable cut field on one handle.

Initial capture completes the entire recipient forward. A later request either
leaves its checkpoint unchanged or replaces the final-token hidden vector's
whole/first-half channels from the donor. Each resume uses a new working copy of
the same original. All three results include every token's complete logits.
Identity is a control; the two donor replacements are distinct controlled analysis
queries, not evidence of two applications. Report all task effects without tuning.

The independently hooked full forward is the oracle. It never calls the baseline
suffix or Djinn. The capable baseline caches the model and retains the complete
recipient/context, can move it to CPU, serve B on the same model, and execute only
the needed suffix. This is the comparison capability being qualified, not a claim
that Djinn wins. A known-in-advance client may bundle its analysis.

## Minimum message binding (proposed R9-2, not implemented here)

R9-1's local baseline messages are subordinate fixture operations, not Djinn RPCs.
For later integration, extend ordinary model execution extras with a versioned
`continuation` descriptor, preserve falsy `use_cache=False` at BOTH allowlists,
and return the new handle/metadata in an additive response contract. R9-2 must
verify the actual endpoint before fixing these names as its wire schema.

Capture requires owner/model identity, cut and requested output. Resume requires
the owner-bound handle/version and a declared update, not a replacement model or
cut chosen by the client. A private worker record owns the hidden tensor and all
required layer context. Invalid owner/handle/cut/shape/dtype/context must fail
closed. Close releases every member; timeout means unknown outcome, not retry.

## Source-to-obligation and C3 map

| Obligation | Existing source / independent observation | R9-1 check; later consumer |
|---|---|---|
| Preserve actual context and tail | HF model's actual block kwargs and native final output; R6 `whitebox_probe.py` | Tiny GPT-2/Llama/OPT, early/middle/final cuts; no guessed masks; R9-2 adapter |
| Reusable original, not accumulated update | Full-forward oracle separately patches each request | Exact snapshot comparison before/after every resume; repeated/interleaved use |
| Prefix skipped | Forward hooks on actual blocks, independent of requested descriptor | Expected block indices versus observed visits; full-forward substitution must fail |
| Park/backing | Baseline-owned tensors, allocator samples on GPU | CPU state plus later correct restore; R9-1 does not establish Djinn reclamation |
| Owner/close/error | New baseline lifetime tests; existing store source | Foreign/missing request refuses; failure preserves original; close removes all members |
| Generation/KV state | `server._bind_session_kv`, `KVSessionManager`, `hybrid_executor.run_generation_loop` | Existing generation contract is the second meaningful state use; not rerun as application search |
| Explicit recipient state | `continuation_executor.ContinuationExecutor`, `PersistentStateStore.borrow_many_for_execution/park_session/release_session` | Actual R9-2 tensor/context members use existing custody and placement; no new backing store |
| Shared model / execution | `model_cache_v23`, `gpu_execution_guard`, `gpu_reservation` | Actual R9-2 call sites are in the ordinary `server._execute_model_impl` and `HybridExecutor.execute_with_lazy_outputs`; cost comparison remains open |
| Phase and completed close | `djinn/handlers/agent_handler.py:129/145/236/267`; `server._close_session_resources` | Current phase handler invokes BOTH KV and explicit-state placement; close invokes both cleanup paths. Shared dispatch is observed, not a shared physical representation |

KV and explicit tensors have distinct placement representations. Shared model,
session identity, guarded execution, and phase/close dispatch are candidate shared
responsibilities; KV attachment and suffix/context adaptation remain specialized.
The map does not yet demonstrate affordable C3 or claim all operations share code.

## Evidence and commands

Run in the repository root with `../.venv-a40-py311/bin/python` and
`PYTHONDONTWRITEBYTECODE=1`. CPU commands also set `CUDA_VISIBLE_DEVICES=''`.
Pinned environment is Python 3.11.0, torch 2.8.0+cu128, transformers 4.44.2.
No AGENTS.md was found in ancestors or these packet/test directories at start.
Existing GPU is A40, initially idle; preflight is not a resource reservation.

Commands and observed node IDs are recorded with the fresh capture; proposed
drivers/tests must not be described as executed. GPU acquisition uses the existing
`resubmission_pilot/run_guarded.py` launcher with its host/GPU locks, ongoing PID
census, full log, timeout, and only-own-child cleanup. The baseline socket is local
and trusted, not a production security interface. GPU-free client status is checked.

R9-1 evidence includes inputs, configs, model source, full outputs, immutable state,
actual layer context and visits, failures, source manifests, and independent reducer.
GPU placement, physics and performance remain separate from CPU qualification.
Same-disk backup uses the already approved evidence directory, in a new child;
independent-storage replication remains unresolved and is not silently claimed.

## Scientific checkpoint before R9-2

Status: R9-1 reference/baseline qualified; owner approved R9-2 on 2026-09-07.

Remaining hypothesis: a useful continuation/placement boundary can be reused with
ordinary KV serving, and region-aware streaming may avoid genuinely streamed
prefix weights. The capable baseline is allowed exactly the same skipped work and
CPU retention, so mechanism savings alone cannot distinguish Djinn. R9-1 tests
whether the chosen operation is numerically and analytically meaningful before
the runtime is built. Later E3/E6 must measure integration value and its cost.
No positive application or novelty outcome has been assumed.

## R9-2 resident runtime integration (qualified)

`continuation_contract.py` and `continuation_executor.py` are the runtime seam.
The normal model manager/serializer/server/hybrid executor carry an opt-in
`continuation` instruction and return its JSON descriptor in metrics. An explicit
owner session is used for this path only; ordinary generic execution is unchanged.
`forward`, `capture` (recipient or last-token donor), and immutable `resume` use
the ordinary registered model, GPU guard and admission path. Resume sends no
replacement input tensors and executes only the saved suffix and final norm/head.

Actual per-layer mask/positions/rotary arguments are observed during the initial
completed forward. Tensor members use existing versioned persistent-state
borrows, restore, exact-size allocation checks, phase placement and explicit close.
Metadata holds member references, not another copy of backing tensors. A fresh
working copy on each resume preserves the original; partial capture failure and
later materialization failure remove that attempt's members. Existing explicit
close removes both record metadata and backing under the ordinary GPU guard.

Supported: pinned Transformers 4.44.2 eager GPT2LMHeadModel, LlamaForCausalLM,
OPTForCausalLM; eval, immutable registered weights, unpadded batch one,
`use_cache=False`. A worker config option pins eager registration without changing
the default loader behavior. Streamed models are explicitly refused until R9-3.
This is not arbitrary model, autograd, retry, model mutation or expiry support.

`test_runtime_continuation.py` calls the real store and runtime with all three
tiny adapters and nonzero positions where supported. `public.py` drives the
real GPU-free client over Djinn's wire with all 16 frozen cases and all three
cuts. A separate trusted observer records actual layer visits and tensor backing;
it never executes the model. Its sole fault mutation deletes a disposable control
member. Complete logits are compared exactly with the sealed R9-1 native oracle.
Worker lease timeout is explicitly 3600 seconds (greater than the bounded run);
automatic idle detection is disabled, explicit phases remain enabled. No expiry
correctness follows. Outputs, metadata, observations, failures and copied source
are preserved in fresh captures; no producer pass flag is accepted as the oracle.

Completed: `20260907_r9_2_final_cpu_v2` has 72 passing CPU tests (36 new, 36
preserved reference/baseline). `20260907_r9_2_public_v5/v6` each pass all 48 frozen
case/cut rows over the actual wire. `20260907_r9_2_audit_v1` independently
re-reduces both, checks exact cross-repeat outputs, and rejects 14 evidence
mutations. Complete source/failure/test inventory is master plan §14.12.
These are resident mechanics, not a speedup, pressure or novelty result.

Close observation retains an important distinction: a `CLEANED` epoch tombstone
is allowed, but no live lease, references, arena, continuation metadata or tensor
backing may remain. Closing A twice must leave B's checkpoint usable. The first
wire attempt used the wrong synchronous init API; the second completed the
numeric/lifecycle sequence but incorrectly required tombstone absence. Both
failed captures remain sealed. Later captures add the correct worker observation;
no historical observation was reconstructed or changed to pass the new reducer.

## Executed evidence (2026-09-07)

All paths below are under `artifacts/resubmission/` at the repository root.
Every named capture has a copied-source manifest; acquisitions are sealed and
not rewritten when a later tool improves. The exact command and invocation are
inside the capture/associated launcher status; pytest logs are unabridged.

| Capture | Observed result | Boundary |
|---|---|---|
| `20260907_r9_scope_v1` | All 16 cases tokenized and frozen, no CUDA initialization | R9-0; no weights loaded |
| `20260907_r9_tiny_v1` | 18 architecture/seed/cut rows qualified | GPT-2/Llama/OPT CPU, including actual masks/positions and OPT projection |
| `20260907_r9_gpt2_reference_v1` and `v2` | 48/48 rows each; all saved tensors equal between fresh processes | GPT-2 fp16 eager, A40, full logits and independently observed suffix visits |
| `20260907_r9_wire_stepwise_v1` | 48/48 rows qualified by re-reduction | Real GPU-free socket client, capable baseline worker only |
| `20260907_r9_wire_bundled_v1` | 48/48 rows qualified by re-reduction | Same operation allowed in one known-in-advance job; not a latency comparison |
| `20260907_r9_capture_audit_v1` | Both repeats and wire captures verified; six mutations of real evidence rejected | No producer PASS flags used as the output oracle |
| `20260907_r9_tests_v1` | 36 CPU tests passed | Includes context loss, two uses, failed capture/resume, ownership, cleanup, reducer controls |
| `20260907_r9_custody_baseline_v1` / `20260907_r9_custody_pollution_v1` | Existing custody file: 1 pass alone; 37 with the new 36 tests first | No observed pollution in this candidate victim |
| `20260907_r9_kv_baseline_v1` / `20260907_r9_kv_pollution_v1` | Existing KV-binding file: 4 pass alone; 40 with the new tests first | No observed pollution in this candidate victim; not a full-suite no-regression claim |
| `20260907_r9_nodes_v1` | Exact 36 node IDs collected and preserved | Collection is separate from execution |

GPU launcher logs/status/census are in `20260907_r9_gpu_logs/`. All four GPU
commands ended with no competing-process flag and no remaining GPU context.
Their wall durations are acquisition overhead, NOT model/application latency.

Observed task effects (change in the clean-name minus corrupt-name logit
difference relative to the corrupt recipient; all 16 cases, no selected winner):

| Cut (zero-based) | Whole donor: mean / positive cases | First-half donor: mean / positive cases |
|---|---|---|
| 3 | 0.0000 / 4 of 16 | -0.0117 / 2 of 16 |
| 6 | 0.2305 / 15 of 16 | 0.1055 / 14 of 16 |
| 9 | 6.4492 / 16 of 16 | 3.2383 / 16 of 16 |

These are controlled IOI calibration effects, not held-out application-quality
or novelty claims. All nonidentity controls changed full output values, even
where the selected name-logit difference did not improve. Retained recipient
plus context is 21,532 bytes; donor is another 1,536 bytes. This fixture does
not create a useful memory-pressure regime. It qualifies what the operation
computes and how a competent baseline performs the SAME reuse.

Recommendation for the owner's checkpoint: **PROCEED only with bounded R9-2
resident integration**, retaining the equally capable comparator. This is a
recommendation, not the owner's decision. Region-streaming value, useful
capacity, measured endpoint tax, C3 reuse and novelty remain unmeasured.

No failed acquired numerical row was discarded or tolerance widened. An initial
unsealed smoke check and test run preceded the sealed qualification/test records;
they are not counted as additional evidence. Read-only source searches initially
used two incorrect handler paths, then located the real handler with an
ignore-independent search. The source map above uses the inspected path.

### Reproduction commands

These are templates for the already executed command forms. Choose a NEW output
directory for every invocation; existing captures deliberately refuse overwrite.
`SCOPE` means the existing sealed `artifacts/resubmission/20260907_r9_scope_v1`;
`REFERENCE` means the sealed `20260907_r9_gpt2_reference_v1` beside it. Substitute
those literal paths and a fresh `OUT`; these are placeholders, not shell variables
to inherit silently. The pinned interpreter is abbreviated as `PYTHON` below.

```text
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' PYTHON OSDI_Evaluation/resubmission_continuation/freeze.py --out OUT
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' PYTHON OSDI_Evaluation/resubmission_continuation/qualify.py --mode tiny --scope SCOPE --out OUT
PYTHONDONTWRITEBYTECODE=1 PYTHON OSDI_Evaluation/resubmission_pilot/run_guarded.py --exclusive-host --timeout 1200 --log NEW_LOG -- ABSOLUTE_PYTHON OSDI_Evaluation/resubmission_continuation/qualify.py --mode gpt2 --scope SCOPE --out OUT
PYTHONDONTWRITEBYTECODE=1 PYTHON OSDI_Evaluation/resubmission_pilot/run_guarded.py --exclusive-host --timeout 1200 --log NEW_LOG -- ABSOLUTE_PYTHON OSDI_Evaluation/resubmission_continuation/wire.py run --mode stepwise --scope SCOPE --reference REFERENCE --out OUT
PYTHONDONTWRITEBYTECODE=1 PYTHON OSDI_Evaluation/resubmission_continuation/run_cpu.py --out OUT -- ABSOLUTE_PYTHON -m pytest -p no:cacheprovider OSDI_Evaluation/resubmission_continuation/test_reference_baseline.py -q -rf
```

Bundled acquisition uses the same wire command with `--mode bundled`. Exact
non-placeholder invocations live in the frozen source manifests, CPU
`command.json`, and GPU launcher `*.status.json`. These commands reproduce
R9-0/1; they do not implement or authorize R9-2.
