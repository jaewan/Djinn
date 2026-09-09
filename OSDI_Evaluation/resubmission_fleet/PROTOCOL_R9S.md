# R9-S: numerical qualification, then the finite-cohort comparison

Owner authorization: the next "go ahead; actively leverage subagents" after
R9-R closure. This selects its proposed numerical-policy work and conditional
fleet comparison. No cloud, manuscript, install, commit, broad runtime rewrite
or application hunt. Main plan and fleet helpers/tests may change; sealed R9-R
captures/protocol/verdicts remain historical and unchanged. Runtime repair needs
a reproduced relevant defect and requalification, not an optimization hunch.

## Scientific endpoint and prospective numerical contract

The proposition remains the original **many live / few active** finite-cohort
scenario: can current public Djinn preserve/resume real private KV under A40
pressure, how much does parking help versus shared-model resident Djinn, and
what survives a capable vLLM/LMCache comparison? This is synthetic fixed-work
inference, not natural-language answer quality, a service SLO, maximum density,
80 GPU kernels at once, or restoration of historical 80-versus-48.

R9-R's one native full-prefix/cached argmax disagreement remains a failure of
that frozen gate. R9-S does not set its `native_controls_agree` flag to true.
It separates two obligations previously conflated:

1. **Same-path transfer correctness:** a new independent HF cached-reference
   schema records its own actual generated history. Djinn must match its
   generated IDs and finite full returned vocabulary vectors exactly, with
   intended transcript identity, observed cache coverage, physical parking,
   restore/refusal and cleanup. Independent repeated cached execution must
   agree. No full-prefix trajectory is silently substituted after a divergence.
2. **Cross-path numerical conformance:** every emitted token is scored against
   an independent higher-precision reference at that arm's **actual** history.
   Require `max(reference_logits) - reference_logits[chosen_token] <= 0.05 nat`
   for every token, not a mean. This bounds chosen-token probability at
   least `exp(-0.05)` (~95.12%) of the reference winner's probability. It is an
   author-selected synthetic likelihood contract, **not application quality**.
   Same initial prompts, tool tokens, generated-token counts and lifetimes are
   required across arms; accepted later transcripts may differ numerically.

The 0.05-nat choice is made with knowledge of R9-R's counterexample and is not
represented as blinded or a customer requirement. It is not the observed
0.040039-logit difference rebranded as a tolerance. Its probabilistic meaning is
explicit; disjoint calibration/confirmation decide whether the fixed rule is
viable. They may not enlarge it. The known failed case stays in the original
80-case workload/regression set, not in held-out evidence.

FP16 serving weights/geometry remain unchanged. The offline FP32 reference
promotes those served FP16 weights to FP32, with TF32 disabled and recorded
attention/matmul settings. Initial binding projection is the ordinary full
model head; gather four target rows afterward. One causal full transcript
`prompt + first_output + tool + second_output[:-1]` scores all four tokens at
positions `L-1, L, L+9, L+10`. FP32 efficient SDPA must be available; an OOM or
unsupported kernel is a captured reference failure, not silent fallback.

Selected-row head projection is only an optional untimed implementation
diagnostic. Its cross-GEMM bit identity is not a precondition for the binding
full-projection reference. A failed optional optimization cannot invalidate a
valid full reference. Higher precision is not a proof of all library logic.
The promotion preserves the served model's numerical state: pinned Transformers
4.44.2 can construct RoPE lookup buffers in FP16, and `.float()` promotes those
rounded values without rebuilding them. Therefore this is FP32 arithmetic on
promoted served state, not fresh FP32 construction of every model constant or
an exact-arithmetic gold standard. Do not silently recompute those buffers in
confirmation; that would change the selected reference contract.

## Fixtures, gates and stopping

Use the same cached Qwen2.5-7B-Instruct revision
`a09a35458c702b33eeacc393d103063234e8bc28`, two tokens/visit, two visits,
eight tool tokens, and context sizes 512/8192. The existing deterministic
construction is reused with distinct session numbers:

- Calibration: IDs 80–83 at each context size.
- Confirmation: IDs 84–87 at each context size; validator source frozen before
  acquisition/evaluation. No outcome from these new cases has been inspected
  when this policy is first written.
- Regression/workload: original IDs 0–79, including known case 78. These are
  not held out. N=8 is the fixed first-eight prefix, not selected successes.

Small disjoint sets establish bounded feasibility, not population error rates.
Actual histories must be reconstructed from the offered immutable fixture and
the received output rows; a free-form history JSON is not itself authoritative.
Record full IDs, prefix/history hashes, actual engine-returned prompts, every
chosen/max reference score, finite checks, and all offered/failed work.

1. **S0 preparation:** repair acquisition/reduction defects, source-capture
   fixtures/protocol, CPU mutation checks and ownership-safe integration.
2. **S1 calibration:** independent cached HF references; real public placement
   qualification; actual default-capable vLLM with/without LMCache. Evaluate
   both arms under the same frozen per-token likelihood rule. Bracket local
   and external cache counters around every incumbent phase. Retained-cache
   reuse is not assumed GPU-only; exact reuse count need not be maximal.
3. **S2 confirmation:** unchanged acceptance logic on IDs84–87, then qualify
   the entire original 80-case workload. No replacement cases. Strict public
   same-backend checks and independent numerical conformance both apply.
4. **S3 conditional pressure matrix:** preserve R9-R's declared N={8,80},
   context={512,8192}, resident Djinn / parked Djinn / capable incumbent,
   three fresh-process blocks with rotated arm order. All actual served tokens
   are independently scored outside timing. A discovered silent mismatch stops
   promotion/comparison; resource refusals remain in the offered denominator.

Required physical/semantic controls remain separate from numerical regret:
pending omission/duplication, missing backing refusal without generation,
byte identity across isolated park/restore, wrong-owner same-shaped backing,
finite same-shaped KV corruption, and stale backing. Integrity/identity/boundary
checks must reject the seeded controls even if generated tokens do not change.
A validator detecting injected corruption is **not** a runtime guarantee that
Djinn itself detects arbitrary host-memory corruption.

Clean calibration/confirmation or strict-transfer failure, an undetected
required corruption, unsupported reference, or malformed/unreconstructible
acquisition stops the matrix. No automatic epsilon expansion, easier workload,
baseline degradation, or precision change in measured arms after a failure.
Record numerical, lifecycle, resource and harness failures separately.

## Capable baseline and measurement rules

Use actual installed vLLM/LMCache; compilation/CUDA graphs are enabled by normal
backend configuration, not disabled to obtain exactness. Keep APC, token budget
8192 and max sequences80; it may batch, evict, partially reuse or recompute.
The connector-free control is **no offload**, not necessarily all-resident at80.
Do not force batch1 or batch-invariant kernels. Qualification may request token
logprobs and deliberately reset GPU prefixes; timed runs do neither. Save actual
engine request IDs, returned prompts and completion status, not only echoed inputs.

Same single A40, host KV allowance48GiB, Djinn Text cap15GiB, explicit finite
lifetimes/expiry7200s and fixed disjoint32-token warmup. The offline FP32 reference
is not charged as serving state or confused with its memory geometry. No
competing GPU work; timed runs also require no concurrent heavy CPU work.
Host96GiB simultaneous-RSS safety fuse and8GiB MemAvailable floor are operational
limits, not unique-physical-RAM measurements or customer requirements.

Djinn submits its batch1 public API serially; incumbent receives a ready round
as a batch. Both retain live state until each session's final response, then
close/release logically; incumbent may retain reusable cache until worker exit.
Prove resident/parked placement at the first-round barrier. Separate generation
output validation from later phase/close errors. Preserve a response journal as
replies arrive, including returned tensor files before completion can be lost;
journal fsync/tensor-write/observation costs are charged to cohort wall time.
Never let a later error exempt a wrong delivered output from the oracle.

Worker startup/warmup and offline oracle work are separate from cohort timing.
Record attempted cells before parsing/sealing their results; an interrupted seal
does not turn an attempted arm into an unexecuted one. Owned subprocess cleanup
and partial-output custody are required; foreign processes are never terminated.

`service_objective`, `delta_min`, `tau_max` remain null. A valid result advances
the descriptive original-scenario evidence, not automatically C2/C3 novelty or
top-tier acceptance. Both offloaders serving80 is not a unique density win.
All attempts and actual source versions are sealed and copy-backed-up at the
already approved same-disk destination; independent-storage replication remains
a separate unresolved custody limitation. Manuscript/cloud stays last.

## Recorded calibration acquisition correction

The first two public calibration captures used the inherited qualification
warmup (`fixture[0][:32]`) rather than the declared disjoint 32 tokens. They
are untimed correctness qualifications, not comparative timing points; the
warm session was separately closed, and the subsequent private-session byte,
boundary and independent-output checks passed. Preserve their actual inputs
and source snapshots. The public qualifier now uses the same fixed disjoint
warm IDs as the pilot/incumbent. Confirmation and later captures must use that
corrected source. This is a disclosed acquisition deviation, not evidence of
either a speedup or numerical tolerance change.

The supplemental LMCache MP Prometheus scrape returned connection-refused in
calibration. Required vLLM local/external prefix-counter brackets and raw phase
journals were acquired. The stage reducer records this supplemental gap rather
than adding a new mandatory scrape gate after acquisition. Prefix-hit tokens
are not measurements of physically transferred bytes; no such byte claim follows.

## Confirmation startup repair and explicit requalification

Confirmation v1 stopped before the short-context LMCache worker started:
its TCP bind preflight returned EADDRINUSE. Earlier short-context native,
public and connector-free acquisitions remain preserved; no long-context
confirmation or workload run followed. The failing preflight did not log the
port, so its exact historical cause is unresolved. The sealed CPU capture
`port_preflight_probe_v1` reproduces the relevant failure class: an actively
closed connection in TIME_WAIT rejects plain bind, while SO_REUSEADDR permits
reuse and still rejects an actual live listener. The repaired preflight uses
that option and reports the failing port. It changes no serving configuration.

Before further acquisition, select a fresh **whole-stage confirmation v2**
under the repaired frozen Python sources. Keep the same IDs84–87, both context
geometries, all reference/control requirements and the 0.05-nat rule. Do not mix
v1 and v2 acquisitions or overwrite the failed attempt. This is an explicit
mechanical-repair requalification, not an automatic retry, an independent new
statistical sample, or a new blind selection. Workload qualification may proceed
only from the sealed passing v2 gate, with matching experiment Python sources.

**Superseding v2 before pressure acquisition:** main-agent code tracing found
that the qualification client's inherited second-round loop kept completed
sessions resident until all continuations ended. This violates the declared
close-after-final-response lifetime and can introduce artificial pressure at80.
A CPU execution of the real client loop failed the new ordering test (the first
close followed the next restore). Confirmation v2 was explicitly interrupted;
its completed native short acquisition/scorer and interrupted public startup
remain intact. The public qualifier now closes after each final response,
observes worker-side absence, and refuses failed cleanup before restoring the
next session. Confirmation/workload require the new lifetime policy; historical
four-case calibration retains its disclosed end-of-cohort-close behavior.
Select whole-stage **confirmation v3**, same cases and numerical/control rules,
before new acquisition. This is protocol-alignment repair, not an observed
80-session capacity failure or a new independent statistical sample. Workload
must consume its passing sealed v3 gate; v2 cannot grant advancement.

**Workload v1 stopped on an overstrict no-offload control; v4/v2 requalification:**
The long connector-free acquisition returned all160 responses for80 sessions,
with no row errors and clean shutdown, but zero retained hits. Its original
failed control, nonzero launcher status and stopped schedule remain immutable.
Those outputs have not yet received their independent FP32 qualification.
Correct recomputation under pressure is already allowed by this protocol; a
positive hit requirement must not silently redefine it as an all-resident arm.

Select reuse-control schema `r9s-reuse-controls/2`: only connector `none` with
fixture role `workload` observes retained hits without requiring them. Preserve
the actual false observation. Calibration/confirmation retain positive local or
external reuse requirements; LMCache retains positive reuse and GPU-reset/external
replay requirements at every qualification size. Counter brackets, actual
histories, output validation and numerical thresholds are unchanged.

Before further GPU work, select whole fresh **confirmation v4**, then **workload
v2** under the same repaired Python freeze. No mixing old failed captures into
a passing stage and no source-freeze exception. This is disclosed, repair-dependent
requalification on the same cases, not fresh blind selection. Only a passing
workload v2 gate admits S3. No serving runtime or model configuration changes.
