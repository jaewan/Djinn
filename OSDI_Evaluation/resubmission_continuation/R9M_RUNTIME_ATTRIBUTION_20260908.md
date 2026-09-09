# R9-M runtime attribution: explain before optimizing

Scope: bounded source audit plus an evaluation-only CPU provider census. No
production change, package upgrade, GPU timing, or newly attributed service
speedup follows from this packet. This addresses the R9-L gap alongside the
independent fused-counterfactual work in master-plan §14.25.

## Current result and limits

R9-L's descriptive growing Djinn/NN geometric-mean endpoint ratio is 1.22996,
with two Djinn wins and three losses. The measurement is not a causal estimate
of the cost of custody, RPC, a transformer provider, or a GPU kernel. Both
services consume the same useful growing-work schedule. The tested immediate-use,
resident workload exercises neither an off-device residency opportunity nor
oversized weights. There is no architectural law requiring Djinn to win here.
Conversely, no observed overhead below is an architectural lower bound.

I compared the audited live adapter, head continuation and allocation controller
to their copies under `20260908_r9l_qualification_audit_v2/executed_source/`:
all three byte hashes match. This audit concerns the executed path, not a proposed
replacement. Other source files were read directly; the root review owns the
complete frozen-source binding.

## Exact hot-path and custody flow

| Stage | Work actually performed | Meaning for attribution |
|---|---|---|
| Client case | Two captures, one map/confirmation resume, close | 192 application requests per complete 48-case Djinn analysis; not 192 model forwards |
| NN client case | One command bundles those same four operations | 48 application requests; legal workload knowledge, not an unfair baseline |
| Server entry | Decode/validation, model resolution, tenant admission, GPU-work guard, allocation reservation | A no-op replacement would remove obligations as well as overhead; it is not an equal-semantics comparator |
| Hybrid executor | Prepare/move inputs, long-lived compute stream ordering, execute, CPU materialization, completion, stack reset, metrics | Warm model placement already has an object-id cache; do not count its one-time parameter scan as repeated |
| Continuation entry | Validate request; construct a fresh `SuffixAdapter`; acquire executor metadata lock | Adapter walks eval state and uniform device/precision, verifies named version/architecture and ring binding, hashes serialized model config |
| Capture | Install temporary hooks; forward; each unique tensor is snapshotted through `store.persist`; publish metadata containing versioned member references | Device snapshot copies are necessary for reusable immutable originals when the producer continues; metadata is not a second backing store |
| Resume admission | Validate owner, live model/fingerprint/signature/role; choose needed members; take ordered entry locks and verify versions; restore if parked; begin borrows | Original backing remains pinned throughout asynchronous CUDA use; these are real lifecycle responsibilities |
| Resume execution | Clone borrowed members into a working tree; create/patch growing rows; run named suffix; select/reorder score columns | Read-only context and donor clones may be avoidable, but their cost has not been measured |
| Resume release | Record completion events for each borrowed CUDA entry, then decrement active borrows | Releasing a Python borrow alone does not permit destroying memory still consumed by queued kernels |
| Owner close | Remove state and metadata with pending-use completion | Close is charged in both complete endpoints; do not silently subtract it from only one service |

The 192/48 request counts exclude registration/warmup and qualification-only
diagnostic traffic. Both development and confirmation issue one batched resume
per case in R9-L. Named score endpoints avoid a full-vocabulary result on the wire.

## Concrete optimization candidates, with the conditions they require

1. **Adapter registration caching.** A cached immutable descriptor could remove
   model/module walks and config JSON/hash generation. It must be invalidated by
   model replacement, precision/device change, eval/training change, topology or
   relevant configuration mutation, and ring detach/repartition/rebinding. Object
   id alone is insufficient (reuse and mutable model state); fingerprint alone
   does not certify current module state. Prefer a registration generation plus
   weak model identity and an explicit immutable lifecycle, with fail-closed
   validation when that generation changes. Existing handles must reject after
   a semantically relevant change. This is not safe as a one-line memoization.

2. **Read-only borrowed originals.** In the named GPT-2 inference path, captured
   masks/context and donor head values are read while writable hidden/projection
   values are cloned. A narrower copy set may be legal. Prove each downstream
   operation does not mutate or let aliases escape, preserve owner/version checks
   and the complete borrow/event lifetime, and retain failure/close/restore tests.
   For growing rows, `cat`/first clone already supplies new writable hidden storage;
   removing a duplicate prefix clone is a separate candidate. No claim applies
   to arbitrary model modules, training, or user hooks.

3. **Allocation-query work.** Each successful CUDA `reservation` queries driver
   free memory on entry and exit and queries allocator peaks on exit. Capture
   performs this for each persisted member; growing adds working-copy, twelve row
   allocations, twelve projection clones and a score reorder in the full model.
   These queries are concrete CPU/API work. Their latency and synchronization
   consequences are unmeasured. Do not assert that every `mem_get_info` is a device
   synchronization. Keep allocation-site refusal; if profiling identifies exit
   telemetry as costly, consider moving only redundant observation to a well-defined
   interval boundary. A single admission check cannot silently replace safe
   per-site checks without a conservative bound on all intervening live allocations.

4. **Compound request.** An optional case-level command could execute the known
   captures/map/close sequence server-side and return the same scores. It must use
   the existing owner/handle/version/store operations, preserve typed refusal and
   cleanup on a middle-operation error, and leave ordinary separate calls intact.
   It could remove RPC/materialization boundaries and change GPU scheduling too.
   Therefore subtracting present transport time does not predict its speedup.
   The fused R9-M counterfactual should decide whether this application even needs
   capture/store operations before a new public compound interface is funded.

5. **Completion/diagnostic granularity.** Per-member CUDA events and repeated full
   region/lifecycle descriptors are additional possible CPU/API costs. One shared
   completion event for one version-consistent borrow might preserve semantics,
   but requires careful lifetime/error handling and evidence before implementation.
   Do not replace completion with an immediately cleared software flag or remove
   owner/version checks to manufacture a win. Log volume was not diagnosed here.

## An accounting defect, distinct from performance attribution

The old fixed `resume_heads` branch clones `c_proj` input inside its replacement
hook without `device_allocation_preflight`, whereas new growing calls preflight
each such clone. Fixed's reported `working_copy_bytes` covers the initial borrowed
copies, not these later projection clones. This is a **known-allocation coverage
gap**, not a reproduced silent-corruption defect, proof of OOM, or cause of the
23% endpoint gap. The server still wraps the entire request in the GPU-work
guard and an outer reservation using the observed/default phase workspace
(default 768 MiB) plus a safety margin. That empirical allowance is not an exact
bound on this clone or all simultaneous temporaries. Overall CUDA high-water
observation still sees those allocations; this is not an unguarded request.
Any statement that all fixed-path explicit allocations are admitted individually
would be too broad. Closing it requires a narrow fixed-hook refusal/cleanup test
and runtime patch, not suppressing the working-copy safety gate. No patch to this
runtime was made in this attribution packet.

A stale comment in `server._run_forward` still describes fresh per-call streams
and says GPU serialization has no real throughput cost. Actual executor code
reuses `self.stream_compute`; serialization can cost overlap. The comment should
not be used as evidence about the measured implementation or its ceiling.

## Timing fields do not form a kernel decomposition

`head_service.case_run` measures the client-visible case including calls and close;
`complete_analysis_ms` additionally charges analysis/selection between cases.
`server.executor_time_ms` uses a wider host-wall span around the executor path.
Hybrid `duration_ms` encloses planning, placement, execution, materialization,
completion wait and cleanup. `timing_breakdown_ms.execution` is host wall around
Python execution and kernel submission; it is **not CUDA kernel elapsed time**.
CPU output materialization may expose queued GPU work in another bucket.

`queue_latency_ms` is assigned at acquisition of the process-wide GPU-work guard;
the assignment overwrites any earlier field with that name. Small values do not
prove there was no upstream admission/scheduler delay. Host spans are nested:
adding them double-counts rather than reconstructing total latency. Executor-only
accounting does not by itself identify RPC overhead.

## Provider mismatch and bounded CPU diagnostic

Both R9-L environments use Torch 2.8.0+cu128, but Djinn uses Python 3.11 /
Transformers 4.44.2 and actual NN Python 3.13 / Transformers 5.15.0. I read both
installed `modeling_gpt2.py` implementations. Old `GPT2Attention._attn` constructs
scalar scaling/mask tensors and applies per-layer causal `where`; new eager
attention multiplies by precomputed scaling and consumes a causal mask constructed
by the transformer outside the block loop. Both are eager GPT-2, but this is not
an identical operator graph. Equal weights, precision and attention label do not
eliminate this difference.

`runtime_attribution.py` is an evaluation-only CPU dispatcher-call census. It
constructs tiny equal geometry, populates parameters deterministically by name,
records complete state/source hashes and actual attention shapes, and checks that
the census changes neither state nor output. Run the same file in each pinned
environment. `runtime_attribution_test.py` checks real call detection, changed-byte
hash discrimination, geometry/layer observation and early geometry rejection.
Results and commands must be preserved under the ordinary CPU wrapper. CPU
operator calls are not GPU kernel counts, traffic, device time, or an estimate of
the measured service gap. No dependency upgrade follows automatically.

Execution status: complete in the root-assigned exclusive CPU window. No GPU
initialized. Four tests pass in each environment. NN's environment lacks pytest;
that failed launcher is preserved, then the identical unittest file passed with
the stdlib runner. No package was installed.

| Observed CPU dispatcher calls | Transformers 4.44.2 | Transformers 5.15.0 |
|---|---:|---:|
| Total, batch 1 / sequence 13 | 189 | 196 |
| Total, batch 12 / sequence 13 | 198 | 205 |
| `aten.full`, either geometry | 6 | 0 |
| `aten.div.Tensor`, either geometry | 3 | 0 |
| `aten.where`, either geometry | 3 | 1 |
| `aten.addmm`, either geometry | 12 | 12 |
| `aten.bmm`, either geometry | 6 | 6 |

All four runs have the identical complete state hash
`f58eb6becb7b9d49a414487d1fa4f9473877fc0f96ac4032d468818f0b2c8346`.
Each run's instrumented and uninstrumented complete logits are bit-exact and
the state digest is unchanged. Cross-provider logits digests differ; these are
different eager implementations, not an exact cross-version arithmetic oracle.
Actual `c_attn` inputs show all three intended blocks and requested batch/sequence
geometry. The newer provider has *more* total dispatcher calls on this tiny case,
including mask construction work: this emphatically does not diagnose it as
slower or faster. The discriminating result is that "same eager Torch model"
does not hold operator work constant across these environments.

All full logs, commands, exit codes and helper/test source are preserved under
`artifacts/resubmission/20260908_r9m_runtime_` with suffixes:
`tests_d_v1`, `tests_nn_v1` (missing pytest), `tests_nn_v2`, `census_d_v1`,
`census_nn_v1`, `census_d_b12_v1`, `census_nn_b12_v1`. No failed capture was erased.
Provider paths and source hashes are in each census. The separate
`20260908_r9m_runtime_provider_sources_v1` closure, produced by
`runtime_attribution_seal.py`, verifies those seven input captures and copies
both installed provider files after checking their live hashes against the
executed census. The copied bytes are checked again before sealing. This is
source custody, not an additional model or performance experiment.

## Smallest useful next attribution packet

First finish R9-M's independent fused CPU feasibility and preserve the provider
census. Then, only if another implementation comparison is justified:

- Predeclare representative development inputs, including a development-derived
  confirmation-shaped joint/control request (not a held-out case), fixed
  schedule/shape/dtype, the two current providers, and an outcome of
  "unattributed" if observed timing regimes remain unexplained.
- Acquire diagnostic traces separately from headline timing, with CPU spans for
  adapter setup, member capture/borrow/copy, allocation query, suffix, result
  materialization and close, plus CUDA work/completion attribution. Record actual
  operator/copy/event counts. Profiling overhead is not a speed result.
- Measure equivalent bare model work in each existing provider and then each
  service's incremental work on its own provider. Treat cross-version comparison
  as an attribution question, not an excuse to discard the valid existing-system
  endpoint. No package install is required for the initial diagnostic.
- Observe GPU clocks/temperature/power and CPU process/affinity/load information
  without changing clocks or pruning cells afterward. This diagnoses the prior
  28/43-ms and 42/60-ms confirmation modes; their cause is currently unknown.
- Select at most one source-confirmed, measured contributor for a semantics-
  preserving implementation experiment. Requalify affected correctness gates and
  compare prospectively. Stop if it is too small to change the research decision.

The point is to locate removable implementation work while preserving semantics,
not to claim that a faster known-map executor creates a memory/capacity benefit
or that a state store is required when the task's dependency graph does not need it.
