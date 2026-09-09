# R9-L timing attribution: what the existing capture can and cannot say

Disposition: **descriptive accounting, not causal attribution**. No new GPU
timing or production change is part of this packet. The qualified R9-L result
remains NARROW; neither this reduction nor an engineering fix creates a
differentiated benefit. The CPU-first R9-M counterfactual remains the plan's
scientific next question.

## Verified scope before arithmetic

The source used by the twenty R9-L acquisitions is preserved in each capture.
The following scopes follow `head_service.py`, `server.py` and
`hybrid_executor.py`, not the names of their timing fields:

| Field | What it measures | What it does not measure |
|---|---|---|
| `complete_analysis_ms` | Client monotonic elapsed around all 48 sequential cases and development selection, including owner closes | Registration/warmup, final resource query, saving tensor artifacts |
| Per-case `elapsed_ms` | Client monotonic elapsed around the complete case, including captures, replay and close | Subsequent score reduction and selection |
| `executor_time_ms` | Worker `time.time()` elapsed, including preparation, guarded execution and activity bookkeeping | CUDA kernel time or exactly the same clock scope as the client |
| `duration_ms` | HybridExecutor monotonic elapsed, including planning, placement, execution, materialization, completion and cleanup | All server/client work |
| `timing_breakdown_ms.execution` | Host monotonic elapsed around the continuation call, including Python, validation, store/preflight, hooks and GPU submission | A CUDA-event-isolated compute interval |
| `queue_latency_ms` | The GPU-guard acquisition duration that overwrites the earlier request field | All scheduler/transport/queue delay |

The three Djinn model operations are awaited sequentially. Their reported
durations therefore give useful accounting, but subtracting their sum from a
client duration combines different clocks and incomplete nested scopes. The
difference is **not an RPC measurement**. Close, client work, transport and
other worker work are all outside these spans. Small clock-rate or wall-clock
adjustment effects are not independently observed.

The timed informed NN case is one legal bundled request: capture donor, capture
recipient, replay, close, return. Djinn uses three model requests plus owner
close. Thus the source implies 48 versus 192 timed application requests, not
counting setup/diagnostics. Equalizing request counts by breaking up the
incumbent would not be a fair primary comparison. A future compound Djinn
operation would need to preserve the same ownership, failure and completion
semantics.

## All twenty runs, including unchanged confirmation

Milliseconds. Each development/confirmation column is the median of the 24
per-case client intervals, not a complete endpoint or an isolated kernel cost.
No cells were removed or assigned a post-hoc favorable mode.

| Block | Arm | Schedule | Complete endpoint | Development median | Confirmation median |
|---|---|---|---:|---:|---:|
| 0 | Djinn | fixed | 2751.502 | 72.328 | 42.139 |
| 0 | NN | growing | 1889.002 | 48.590 | 28.081 |
| 0 | Djinn | growing | 2824.004 | 69.266 | 42.451 |
| 0 | NN | fixed | 2294.777 | 66.918 | 28.023 |
| 1 | NN | fixed | 2700.928 | 68.736 | 43.386 |
| 1 | Djinn | growing | 2719.883 | 68.954 | 42.324 |
| 1 | NN | growing | 2778.374 | 71.502 | 43.059 |
| 1 | Djinn | fixed | 3285.312 | 73.596 | 60.628 |
| 2 | Djinn | growing | 2699.289 | 69.954 | 42.454 |
| 2 | Djinn | fixed | 2916.939 | 77.995 | 41.751 |
| 2 | NN | fixed | 2627.598 | 67.359 | 42.050 |
| 2 | NN | growing | 2071.881 | 58.227 | 28.017 |
| 3 | NN | growing | 2696.432 | 68.111 | 42.804 |
| 3 | NN | fixed | 2523.811 | 67.015 | 43.010 |
| 3 | Djinn | fixed | 2805.619 | 72.794 | 41.835 |
| 3 | Djinn | growing | 2665.122 | 68.183 | 41.881 |
| 4 | Djinn | fixed | 3636.004 | 89.468 | 61.244 |
| 4 | NN | fixed | 2616.551 | 66.294 | 42.267 |
| 4 | NN | growing | 2261.614 | 67.178 | 28.213 |
| 4 | Djinn | growing | 3378.062 | 79.906 | 59.122 |

Confirmation uses unchanged fixed execution and the same selected head groups.
Its per-process medians nevertheless fall near 42 or 60 ms in Djinn and 28 or
43 ms in NN. This is evidence of unexplained variation, **not a diagnosis of
GPU clocks, CPU frequency, affinity, power, thermal behavior, allocator state
or a specific Python/transport delay**. The GPU guard records process and
memory census, not those explanatory variables. Its cooperative host lock
does not exclude arbitrary noncooperating CPU activity. The observed variation
precludes claiming that a descriptive ~7% schedule change is reliably causal.

Growing Djinn's sums across all 144 model operations:

| Block | Outer executor sum | Endpoint minus that sum | Executor / endpoint | GPU-guard acquisition sum |
|---|---:|---:|---:|---:|
| 0 | 2441.885 | 382.119 | 86.469% | 4.519 |
| 1 | 2347.046 | 372.837 | 86.292% | 4.297 |
| 2 | 2334.472 | 364.818 | 86.485% | 4.187 |
| 3 | 2318.000 | 347.122 | 86.975% | 4.258 |
| 4 | 2873.831 | 504.231 | 85.073% | 6.011 |

Capture share depends on the timer: donor+recipient outer executor spans are
51.55–52.13% of the endpoint; HybridExecutor `duration_ms` spans are
48.59–49.20%; inner host `execution` spans are 44.54–45.31%. The previous
approximately 49% statement is consistent with the middle scope, not evidence
that half the endpoint is state-copy overhead. These captures run the model.

An intentionally optimistic accounting exercise removes **all** time outside
the reported Djinn outer executor spans while leaving those spans unchanged.
Growing executor-only duration divided by the complete NN endpoint gives block
ratios 1.29269, 0.84476, 1.12674, 0.85965 and 1.27070; geometric mean 1.06092.
This is not a realizable latency bound: bundling can change execution itself,
clock scopes differ, and NN has no equivalent internal timing here. It is
enough to reject the unsupported claim that measured pure transport overhead
has already explained the complete cross-system gap. It does not establish a
6% irreducible floor.

## Stack mismatch is a confounder, not an excuse

The two sealed qualification native-reference `result.json` files directly
record Torch 2.8.0+cu128 in both, but Transformers 4.44.2 for Djinn and 5.15.0
for NN. NN application `ready.json` independently records 5.15.0, NNsight
0.7.0 and Accelerate 1.14.0. Captured invocations identify the py311 driver
environment and py313 NN worker environment; the captures do not directly
record both workers' complete `sys.version` values.

Local model source inspection identifies different GPT-2 eager attention
implementations. The older `_attn` constructs scaling/masking tensors and
applies its causal `torch.where` within each layer; the newer
`eager_attention_forward` receives a prepared mask and uses precomputed
scaling. Equal checkpoint, fp32 and the name "eager" do not imply identical
operator graphs. Djinn's saved execution-region metadata names the older
implementation. The newer NN dependency source is copied with its captures;
the old package source itself was not comprehensively captured, so today's
inspection is not independently sufficient to recreate that historical
dependency installation.

The primary experiment legitimately compares two available complete systems.
It does **not** isolate the cost of Djinn's abstraction, the NN tracer, RPC,
or the version difference. Do not upgrade the production stack solely to
explain away the result, divide an unmatched native ratio out of it, or claim
that a new Transformers release would eliminate a measured amount of the gap.

## Minimal prospective attribution design, before another performance claim

This is a proposed bounded diagnostic, not permission for another comparison
sweep. Complete CPU-first R9-M first or alongside its preparation; its result
may remove the application's need for persistent checkpoints altogether.

1. Use existing development cases 0 and 1 only, with a development-derived
   confirmation-shaped joint/control request. Keep the same precision, score
   endpoint and qualified model inputs. No tuning on confirmation results,
   new application, artificial wait, memory pressure or weaker comparator.
2. Freeze a small factorial diagnostic before collecting: each native stack
   runs identical full captures and fixed/growing suffix tensor operations;
   current Djinn and current bundled NN execute the same case. Retain each
   system's qualified version as a primary endpoint. A native-stack difference
   estimates a package/interpreter/implementation bundle, not a pure version
   effect. If an equal-stack service bridge is not expressible without new
   compatibility work, record that missing cell rather than silently calling
   the existing services equal-stack.
3. In a separate profiling acquisition, collect matched monotonic host spans
   for capture/resume/close, validation/store/working copies/preflight,
   request decoding and response construction; use CUDA events and profiler
   operator counts for device execution. Same observer scope in both arms.
   Inspect complete analysis, not just replay. Instrumented profiles are for
   attribution only; their endpoint times do not replace uninstrumented times.
4. Record GPU clocks, utilization, power/throttle state and temperature plus
   CPU affinity/frequency, thread counts and competing processes. Do not change
   clocks/affinity silently. Run a fixed number of prospectively counterbalanced
   repetitions; all original slow/fast cells remain in the report. If modes
   persist unexplained, close as unresolved rather than extend until stable or
   select a favorable subset. A within-process native sentinel bracketing each
   case can help locate changing execution conditions; its own overhead and
   warm-state perturbation must be isolated from primary timing.
5. Only then select one substantial observed bottleneck. Candidate mechanisms
   include reusable validated model metadata, avoidable borrowed-state copies,
   repeated preflight/telemetry, or request bundling. Do not call any of them
   the cause before attribution. Change one, preserve owner/version/lifetime
   checks, qualify independently, and compare with the same capable incumbent.

R9-M and this attribution question have different outcomes. A faster service
does not establish that this application requires persistence. A successful
fused counterexample does not invalidate retained-state correctness. Neither
justifies cloud rental or manuscript superiority claims by itself.

## Reducer and acceptance limits

`r9l_attribution.py` is stdlib-only. It verifies complete capture manifests,
frozen command order, twenty distinct workers, protocol/input/source equality,
successful guarded exits and saved foreign-process census. It checks all 48
ordered case ids and phases per run, required captures/output groups/closes,
each nested timing field, nonfinite/non-numeric values, timer bounds and
complete matrix coverage. It emits every case's original durations, per-phase
summaries, source/input/raw-file identities and explicitly noncausal accounting.

The new reducer does not rerun tensor correctness or task grading. Those remain
the source-bound R9-L qualification and application audit. A checksum catches
subsequent drift, not dishonesty or a defective original sensor. Mutation tests
establish rejection for their tested classes, not completeness. No saved R9-L
artifact is edited. New reduction/test captures and their exact outcomes are
recorded by the parent packet after execution; this document itself does not
claim that an unrun test passed.

Executed under the exclusive host lock, without CUDA access:

- `20260908_r9m_attribution_tests_v1`: 7 tests passed, 92 subtests passed. The
  subtests cover invalid times, structural/phase changes and matrix mutations.
- `20260908_r9m_attribution_run_v1`: complete command/stdout/stderr and exit 0.
- `20260908_r9m_attribution_reduction_v1`: all twenty sealed acquisitions
  accepted, all raw per-case durations retained, all source/input/guard bindings
  saved. Endpoint Djinn/NN geomeans reproduce 1.2012287490107094 (fixed) and
  1.2299593049999276 (growing). The explicitly noncausal executor-only
  accounting geomeans are 1.0369224630190415 and 1.0609203943164223.

The final factual execution annotation was added after those captures; their
executed-source copies intentionally preserve the pre-execution report. No old
artifact or runtime file was modified. Parent-packet closure preserves this
final live report separately.

Principal input: `artifacts/resubmission/20260908_r9l_application_v1`, the twenty
captures named in its `planned_commands.json`, and their saved `.status.json`
and `.census.jsonl` guard records. Stack metadata comes from
`20260908_r9l_qualify_djinn_reference_all_v1` and
`20260908_r9l_qualify_nnsight_reference_all_v1`.
