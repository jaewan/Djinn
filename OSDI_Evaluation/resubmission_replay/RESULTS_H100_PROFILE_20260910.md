# H100 performance investigation: complete-response handling dominates Djinn's loss

Djinn's current continuation implementation reuses the prefix correctly and runs
essentially the same suffix kernels as the capable retained-state baseline. Its
large CPU response path overwhelms that saved computation. In the light cut 39
identity trace, Djinn takes **1,811.18 ms** versus retained **329.10 ms** and full
recompute **506.57 ms**. Djinn already has its complete CPU output after only
18.34 ms of executor work, then takes **1,791.99 ms** to return it to the client.
Retained spends 158.37 ms inside its completed executor and 170.59 ms afterward.

Thus the observed Djinn-minus-retained request difference, **1,482.08 ms**, is
approximately **−140.02 ms in the executor +1,621.41 ms after the executor
+0.70 ms dispatch**. This is a measured boundary decomposition, not a prediction
of optimized performance. The required endpoint remains all `[1,2048,32000]`
FP32 owning CPU-client logits: 262,144,000 bytes (250 MiB) per response.

![Light response partition and separate CUDA activity](h100_profile/figures/breakdown.png)

## Evidence and experimental scope

This investigation follows the [accepted first H100 replay](RESULTS_H100_FIRST_REPLAY_20260910.md).
That original single ordered pilot remains unchanged: Djinn episode times were
9.79→9.18 s across cuts1/10/20/30/39, retained 2.60→1.99 s, and recompute about
2.56 s. Djinn/retained was 3.77→4.61. Those episode ratios differ from the
single identity-request ratios reported above.

The new prospective [work order](h100_profile/WORK_ORDER.md) specified:

- Three light diagnostic arms, serialized recompute → retained → Djinn. Each
  has one cut 10 warmup and cases 1/39, with the existing eight-operation episode
  and five complete outputs. The full original pilot specification is retained
  as the qualified model/resource contract; the two selected cases are explicitly
  diagnostic and are not represented as another five-cut qualification.
- Two separate CPU+CUDA Kineto captures, retained then Djinn, with the same
  episode layout. Only case 39's first identity response is heavily profiled.
  No shape, stack, allocation-history or module recording. Trace export follows
  worker stop. Heavy profiler wall times are excluded from latency comparisons.
- The existing isolated full-response CPU component probe: one warmup and one
  observed round, with no model, CUDA or socket execution.

All five acquisitions pass **46/46 independent checks each**, including **75
complete output tensors**, identity, donor intervention, identity after intervention,
unchanged qualified runtime/checkpoint, observed mode, physical closure, observer
restoration and exclusive guard custody. The independent readers use sealed repeated
native H100 references; original numerical gates are unchanged. The component
probe passes **14/14**. Final focused new harness tests pass **40/40**. No full
suite, additional publication pilot, production optimization or full campaign ran.

These are one light observation per selected case and one heavy selected request
per retained implementation. Light episode changes versus the earlier pilot range
from approximately −0.7% to +2.9%; this mixes observer effects and run-to-run drift,
not a controlled measurement of instrumentation overhead. The traces establish
where this execution spends time, not statistical significance or a general
H100 throughput result. Recompute did not receive a separate heavy CUDA trace.

## Comparable light measurements

All values below are milliseconds. The episode includes recipient capture, donor
capture, park, restore, identity resume, donor resume, identity-after resume and
close. Capture requests still perform a full forward even at a deep cut.

| Arm | Cut1 episode | Cut39 episode | Cut1 identity | Cut39 identity |
|---|---:|---:|---:|---:|
| Full recomputation | 2555.18 | 2556.61 | 502.15 | 506.57 |
| Capable retained state | 2592.50 | 2049.85 | 507.98 | 329.10 |
| Djinn | 9992.51 | 9434.51 | 1993.02 | 1811.18 |

The following is a nonoverlapping partition of the cut 39 identity request.
For baseline response delivery, the interval begins at complete executor return;
for Djinn it begins at `writer.write` after the separately listed serialization
and pre-write interval. Neither delivery interval is pure network bandwidth.

| Critical-path interval | Recompute | Retained | Djinn |
|---|---:|---:|---:|
| Request start → executor entry | 0.15 | 0.14 | 0.84 |
| Executor → complete CPU output | 342.50 | 158.37 | 18.34 |
| Response serialization | included in delivery | included in delivery | 311.18 |
| Serialization end → write start | included in delivery | included in delivery | 300.51 |
| Delivery through complete client receipt | 163.78 | 170.44 | 759.41 |
| Client response digest | absent | absent | 180.84 |
| Client response decoding | included in final gap | included in final gap | 232.62 |
| Remaining gaps | 0.14 | 0.15 | 7.44 |
| **Complete application response** | **506.57** | **329.10** | **1811.18** |

Djinn's post-executor cost is 1789.55 ms at cut 1 and 1791.99 ms at cut 39.
The fixed-size response cost therefore remains as suffix computation shrinks.
Five full responses account for the roughly 7.4-second diagnostic episode deficit.
The capable baseline benefits from deeper reuse just as Djinn does; full
recompute stays roughly constant. At cut 39, three suffix responses improve by
about 182 ms each relative to cut 1, explaining most of Djinn's 558 ms episode
improvement. The two capture responses remain full forwards.

Lifecycle RPCs are small here. At cut 39, park/restore/close take Djinn
3.76/5.25/2.32 ms, retained 9.50/1.56/8.27 ms. Djinn restore is slower by 3.69 ms,
while its park and close are faster in this observation. These differences cannot
explain a multi-second episode gap. They are single observations, not robust
per-operation rankings.

Client process CPU time during the deep identity request is 752.16 ms for Djinn,
169.88 ms for retained and162.84 ms for recompute. Djinn's enclosing server
response span consumes 1152.39 ms of process CPU; the baseline's disjoint execute
plus send spans consume 211.52 ms for retained and 393.76 ms for recompute.
These process CPU intervals have slightly different server scopes and may include
helper threads. They show substantial host work, not just an idle client waiting
on GPU computation; they are not additional wall-time components.

## Implementation causes and architectural interpretation

The selected call path is `whitebox_13b_timing/client.py` → `djinn_arm.py` →
`Coordinator.execute_model`/normal EXECUTE_MODEL RPC → `DjinnServer` →
`HybridExecutor.execute_with_lazy_outputs` → `ContinuationExecutor` → complete
CPU output → binary serializer → TCP → owning CPU decoder. This evaluation
explicitly requests complete values, so a lazy RemoteRef would not satisfy it.

**Serialization still copies the full payload twice.**
[dtype_registry.py](../../djinn/core/dtype_registry.py) calls NumPy `.tobytes()`;
[model_execution_serializer.py](../../djinn/core/model_execution_serializer.py)
then joins the header, metadata and tensor bytes into one owning response.
The prior serializer improvement is present: the single-tensor branch uses
`b''.join`, not its older repeated bytearray construction. Nevertheless, the
light trace measures 311.18 ms total, with 153.10 ms nested in tensor encoding.
The remaining 158.08 ms includes joining and other serializer work; it is not a
separately instrumented memcpy. Metadata adds only 1626 bytes for this response,
so payload copies dominate the byte volume.

**Outer framing duplicates the large serialized response again.**
[server.py](../../djinn/server/server.py)'s large-response branch extends a
bytearray with the entire response, converts it to `bytes`, and passes that to
`writer.write`. This occurs inside the measured 300.51 ms post-serialization,
pre-write gap. Code inspection makes these two payload copies the leading
explanation for that gap, but the copy functions themselves were not individually
wrapped. No server full-response digest occurred in this capture.

**Buffered asyncio delivery adds work and overlapping waits.**
The deep response's `writer.write` lasts 303.91 ms and leaves 261,719,651 bytes
queued. `drain` lasts 289.47 ms. Client body `readexactly` lasts 758.80 ms; measured
from worker write start to client body completion, the interval is 759.41 ms.
These operations overlap: adding all three would be wrong. StreamReader buffering,
transport enqueue/copy, backpressure and final full-bytes construction all belong
to this path. The current observer does not split every allocation, page fault,
socket operation or scheduler delay inside it. Both services run on the same host;
this is not evidence of a remote network bandwidth limitation.

The baseline [wire.py](whitebox_13b_timing/wire.py) sends a `memoryview` of its
existing CPU tensor and reads into the bytearray that backs the final
`torch.frombuffer` result. It avoids Djinn's application-level payload packing,
receipt digest and separate owning decode copy. It still pays for allocating and
initializing 250 MiB of receive storage: at cut 39, 118.03 ms elapse between metadata
read completion and payload read start, followed by 51.99 ms inside the payload
read (2931 `recv_into` calls). The first interval includes metadata parsing and
allocation; allocation is inferred from the code rather than directly profiled.
This is a capable specialized baseline, not a zero-cost or incompletely materialized
one. Both arms retain all five independent CPU outputs through episode close.

**The client computes a digest that disabled receipt accounting discards.**
[coordinator.py](../../djinn/core/coordinator.py) computes
`frame_payload_sha256(response_data)` as an argument before calling the receipt
sink. [traffic_accounting.py](../../djinn/wire/traffic_accounting.py) returns early
when receipt recording is disabled, but Python has already evaluated the digest.
This costs 180.84 ms in the selected live response. The observed digest is for
traffic accounting; this path does not compare it with a server-provided integrity
hash. Avoiding an unused digest when the sink is disabled is a concrete candidate
for follow-up, while enabled accounting semantics must be preserved.

**Owning decode adds two more payload copies.** The serializer slices the full
tensor byte range into a new bytes object, then the dtype codec calls NumPy
`.copy()` to give the returned tensor independent storage. Decode costs 232.62 ms,
including 75.94 ms in the tensor decoder. The 156.68 ms remainder includes the
large slice and other work. Ownership is required, but the baseline demonstrates
that a final receive buffer can itself supply ownership. A redesign must preserve
lifetime, aliasing, malformed-frame rejection and exact dtype/value behavior.

There are consequently **six source-visible application-level full-payload copies**:
four on the server before transfer and two in the client decoder after receipt,
excluding transport internals and the required GPU→CPU transfer. Their logical
copy volume is 6×250 MiB=1500 MiB per response; counting both reads and writes gives
at least 3000 MiB of host traffic for those operations alone. This is a code-derived
volume estimate, not a hardware memory-controller measurement. It excludes the
250 MiB digest read and asyncio/kernel buffering.

![Inclusive Djinn spans and their overlap](h100_profile/figures/timeline.png)

The isolated full-response CPU probe independently observes 704.23 ms:
serialization 300.21, digest 176.28, decoding 227.63, residual 0.12 ms. Nested tensor
encode/decode are 145.91/74.28 ms. Its warmup is 705.60 ms. The agreement with the
same live operations supports the CPU codec/hash explanation, but this probe
contains no outer framing, sockets, CUDA or model and cannot explain all 1792 ms
on its own.

## CUDA results: the state mechanism is not the dominant penalty

Separate heavy traces of the cut 39 identity request observe exactly the same
**54-kernel name/count multiset**. Kernel durations are 6.0159 ms retained and
6.0222 ms Djinn. These inclusive CUDA category sums were also checked against
interval unions; they are separate heavy observations, not clean timing results.

| Selected heavy CUDA activity | Retained | Djinn |
|---|---:|---:|
| Model/output kernels | 54; 6.0159 ms | 54; 6.0222 ms |
| Device→device copies | 1; 20,971,520 bytes; 0.0153 ms | 6; 30,441,472 bytes; 0.0299 ms |
| Full output D2H | 262,144,000 bytes; 149.2884 ms | 262,144,000 bytes; 9.1722 ms |
| D2H destination reported by CUPTI | Pageable | Pinned |
| All observed CUDA activity union | 155.3243 ms | 15.2295 ms |
| First→last CUDA activity envelope | 155.8163 ms | 15.9264 ms |

Both include the same large GEMM kernel families and softmax: the three
`nvjet_hsh_192x192_64x4_2x1_v_bz_coopB_TNN` instances sum to 1.5611/1.5627 ms;
one softmax kernel takes 1.0923/1.0933 ms; five
`nvjet_hsh_320x128_64x3_1x2_h_bz_coopB_TNT` instances total 0.8987/0.8980 ms.
These names do not by themselves map every GEMM to a model submodule; shapes and
module stacks were deliberately not recorded.

The current [continuation executor](../../djinn/server/continuation_executor.py)
borrows versioned device state, clones working members and directly executes the
suffix. The baseline clones hidden state and borrows immutable context. Djinn's
extra five D2D copies total 9,469,952 bytes and add only 0.0146 ms of measured copy
activity in this selected trace. Owner/version/lifetime checks and working-copy
isolation are real design costs, but they do not explain this loss. Historical
claims about four PCIe continuation round trips or older serialized bundles do
not describe this selected implementation.

[HybridExecutor](../../djinn/server/hybrid_executor.py) uses
`to('cpu', non_blocking=True)` and waits for the recorded completion event before
returning. The retained worker uses `detach().cpu().contiguous()`. CUPTI reports
pinned D2H for Djinn and pageable D2H for retained in this torch 2.8.0 execution.
The measured D2H rates are 28.58 GB/s and 1.756 GB/s, respectively; the pageable
activity includes the behavior of that pageable transfer path and is not a pure
PCIe link benchmark. This explains the direction and scale of the light executor
advantage. It does not establish that `non_blocking=True` universally provides
this advantage on other versions or hosts.

The capable baseline's pageable materialization is itself a performance limitation.
Future fair optimization work should retain its opportunity to use a correct
pinned output path; it must not be frozen in a slower configuration merely to
improve Djinn's relative ratio. No baseline implementation changed here.

The broader VMU architecture separates Text weights, Data persistent state and
Stack scratch budgets, with state ownership and residency controls. In this
resident 13B replay there is no weight ring streaming, and ordinary Hugging Face
activations use the CUDA allocator; the runtime explicitly says VMU Stack offset
zero is not activation-memory usage. Handle-only resume bypasses the meta planning
estimator. This experiment exercises state reuse and complete response handling,
not a contention scheduler or oversubscribed weight-streaming benefit. Historical
architecture documents are useful design context but do not establish hot-path
costs for this build.

## Follow-up priorities supported by these measurements

1. Consolidate the large-response transport and framing path so header construction
   does not duplicate the 250 MiB tensor repeatedly. Preserve complete CPU ownership,
   bounds, timeout, cleanup and output semantics. Serialization 311 ms, pre-write
   gap 301 ms and delivery 759 ms identify a large target, but their sum is not a
   guaranteed removable cost.
2. Skip the accounting digest only when its consumer is disabled. The measured
   digest span is 181 ms/request. Removing that span alone would still leave Djinn
   far behind retained; it cannot recover the whole deficit.
3. Receive into final owning storage and decode via bounded views, with lifetime
   and malformed-frame tests. The baseline already provides an implementation
   comparison. Do not substitute checksums, sampled logits, tokens or lazy handles.
4. Treat connection reuse as lower priority for this workload. The request-start
   dispatch difference is under 1 ms and remaining unassigned response gaps are
   about 7 ms; the current traces provide no evidence of a seconds-scale connection
   setup problem. Finer allocation/transport profiling can resolve the 759 ms
   interval before choosing an implementation.
5. Preserve and compare efficient D2H materialization for both arms in any later
   optimization experiment. State-clone or model-kernel tuning is low priority
   for this measured deep-cut loss.

These are investigation-based priorities, not implemented speedups. This run did
not change production runtime, relax tolerances, retune algorithms, rerun the
publication pilot or launch a campaign. Memory/page-fault and detailed CPU
allocation attribution inside transport remain unresolved; no performance
counter-based DRAM claim is made.


New light diagnostic whole-run resource observations:

| Arm | Guard-sampled GPU peak, MiB | Client RSS HWM, bytes | Worker RSS HWM, bytes |
|---|---:|---:|---:|
| recompute | 27144 | 1855340544 | 10661806080 |
| retained | 27786 | 1855111168 | 10662027264 |
| djinn | 29608 | 2420109312 | 28180533248 |

These include setup and all three episodes, not just the selected response.
`resource-comparison.json` records the separate heavy runs as well. Higher Djinn
HWM cannot be assigned entirely to response buffers because model loading and
residency setup are included; no allocation-history profile was taken.

## Reproducibility, revisions and preserved exceptions

Topic branch `h100-performance-attribution`, based on
`3bf15d0d3cdfe729fa0f9cb6fdcce41d691d97a8`. Collector commit for recompute:
`c31ae180b3519784325f38d303a8d006ec83ad1f`. Corrected reader and all four subsequent
collectors: `94aecef844b1d079e390f30218dcb22ea981f116`. Production `djinn/`, actual
and timing runtime sources remain byte-identical to their previously qualified
versions. No push, merge or manuscript edit occurred. This report is committed
subsequently with figures; it does not rewrite earlier receipts.

The first recompute audit rejected a new-reader schema error: it looked for
`worker_result.json["instrumentation"]`, while baseline workers save `actual`.
The existing original worker-custody gate had already passed; all numerical and
trace checks passed. The correction changes only that reader lookup and adds
four regression cases. The unchanged capture was re-audited into
`recompute_audit_v2`; the failed `recompute_audit` remains intact. There was no
GPU retry or numerical tolerance change. Initial local test collection also found
a missing package `__init__.py`; it was fixed before collector source freeze.

Same H100 80GB HBM3, GPU UUID `GPU-5bc75ea5-1684-b170-75cc-24e62f75f293`, driver
580.178.04, MIG disabled; same 26-CPU Xeon 8481C host, 230 GiB RAM, no swap.
Preflight and final GPU compute census empty. All five guards exit 0, report no
foreign GPU process and end with empty census. No foreign process or driver/MIG
setting was changed. About 233 GiB evidence disk and 225 GiB RAM remained at final
inspection. Model load, bulk verification and audits occur outside profiled
episodes; no download or unrelated compute job overlaps the GPU episodes.

Unchanged runtime environment: `/mnt/djinn-replay/venv`, Python 3.11.16,
torch 2.8.0+cu128, torchvision 0.23.0+cu128, Transformers 4.44.2, FP16/eager/no-KV,
OMP/MKL/OpenBLAS thread count 1. Exact 65-package freeze remains
`/mnt/djinn-replay/artifacts/environment-freeze.txt`. Plotting uses a separate
`/mnt/djinn-replay/analysis-venv` with its own freeze in the new artifact root;
it did not change the runtime environment.

Same pinned `meta-llama/Llama-2-13b-hf` revision
`5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1`, verified cached 10-file snapshot,
26,034,162,834 bytes. Same deterministic 2048-token recipient/donor construction.
Recipient JSON SHA256
`74d85f2d6a1780f30566831bbff7a5ea4ba2791ef941b895db7d59c22f60f36d`;
donor `84ba45ea66bb4ed9c287b2cd2d5e39052cf18084032d57fd66ea77d26270c2b8`;
input structure `5eac3dc92a466fda2db16b59fe6c568ca7eaef6f9125b2b5b55c7ffac5282f56`.
Original Text 26 GiB, Data≤3 GiB, Stack≤2 GiB, GPU 38 GiB/headroom 4 GiB,
worker/client host 64/4 GiB, private state 512 MiB and evidence 32 GiB per role
limits apply without retuning. Resource captures are in every report and guard;
original pilot HWM values remain in the first replay report. They are whole-run,
sampled/reset-sensitive observations, not an allocation-level attribution of
response buffering versus model loading.

Complete artifact root: **`/mnt/djinn-replay/runs/h100_profile_v1`**.

| Artifact | Content |
|---|---|
| `specs/{recompute,retained,djinn}.json` | Prospective light diagnostics bound to accepted qualification and native reference manifests |
| `specs/{retained,djinn}_kineto.json` | Explicit separate heavy diagnostics |
| `{recompute,retained,djinn}/` | Full outputs, report, scalar client/worker traces, source/checkpoint custody |
| `{retained,djinn}_kineto/` | Same complete evidence plus Chrome `kernel_trace.json` and `kernel_profile.json` |
| `recompute_audit_v2/`, `{retained,djinn,retained_kineto,djinn_kineto}_audit/` | Five accepted 46-check reductions |
| `recompute_audit/` | Preserved rejected reader audit |
| `components/`, `components_audit/` | CPU-only full-response probe and accepted 14-check audit |
| `*.command.json`, `*.guard.*`, `execute*.py`, `execution*.log` | Exact commands, serialized orchestration, timeout/exclusion and cleanup evidence |
| `analysis/analysis.json` | All 45 light response partitions, operation times, CPU times and CUDA event aggregates |
| `analysis/{breakdown,timeline}.{png,pdf}` | Standalone scientific figures |
| `analyze.py`, `analysis.log` | Saved-scalar analysis/plot program and output; partition sum/order and same-kernel-multiset assertions |
| `focused-tests-final.log`, `analysis-environment-freeze.txt` | Final 40 tests and isolated plotting dependencies |

The executed acquisition command shape is below; each concrete argv is preserved
in its `*.command.json`. Output paths must be fresh when reproducing.

```bash
/mnt/djinn-replay/venv/bin/python -B \
  OSDI_Evaluation/resubmission_pilot/run_guarded.py \
  --log /ABS/NAME.guard.log --lock-dir /tmp/djinn-resource-locks \
  --hf-hub-cache /mnt/djinn-replay/cache/huggingface/hub \
  --gpu-uuid GPU-5bc75ea5-1684-b170-75cc-24e62f75f293 \
  --exclusive-host --timeout 900 -- \
  /mnt/djinn-replay/venv/bin/python -B -m \
  OSDI_Evaluation.resubmission_replay.h100_profile.run \
  --spec /ABS/SPEC.json --out /ABS/NAME --i-have-gpu-approval

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /mnt/djinn-replay/venv/bin/python -B -m \
  OSDI_Evaluation.resubmission_replay.h100_profile.audit \
  --capture /ABS/NAME --guard /ABS/NAME.guard.status.json --out /ABS/NAME_audit

CUDA_VISIBLE_DEVICES='' /mnt/djinn-replay/venv/bin/python -B -m pytest -q \
  OSDI_Evaluation/resubmission_replay/h100_profile
```
