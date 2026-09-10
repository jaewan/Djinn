# H100 integrated runtime repair and complete owning result delivery

The output-copy bottleneck was real. The new production path retains the
completed server tensor while sending bounded views, allocates final client
tensor storage once, and receives directly into that storage. It preserves the
complete independent CPU endpoint and the existing numerical and state contracts.

The selected actual Llama-2-13B path passed H100 qualification at all five cuts.
One prospectively specified, ordered three-arm pilot then passed independent
reduction. At cut 39, complete episode latency was **1.221 s for Djinn, 1.101 s
for the improved retained worker, and 1.663 s for full recomputation**. Djinn was
10.84% slower than the retained specialist and had a 1.362 recompute/Djinn latency
ratio in this observation. The historical Djinn mean was 4.507 s; the new
observation is 72.9% lower, or about 3.69 times faster. That historical comparison
uses two older observations versus one new observation, not a new paired trial.

These are exploratory measurements, not statistically established speedups,
application-necessity evidence, or certification of every Djinn subsystem.
No full publication campaign was launched.

## Source and integrated design

Local branch: `h100-integrated-runtime-repair`. Original H100 assignment starting
commit: `655ecab8fe017347d7990b74edc53826d0bff534`. This repair began from the
audited `c288cd00c5ff3296a1569653269353a4f4ac181c`, whose runtime parent was
`858cc991ba03cc4298b9a27fe93af31cc2aa67d3`.

| Commit | Purpose |
|---|---|
| `ff948a98a3d0fbaf5b64b50e042e1ab69f3f5898` | Prospective integrated repair and validation plan |
| `d9d86217863d205ce72fc0e68ee6e998d30bca03` | Both baselines: completed pinned CPU outputs and direct owning receipt |
| `20290a960e6a60eff3724056a039cba6a2feda10` | Runtime repairs, segmented response path, direct receiver, CPU control |
| `c217de38e784db48319b715028b5bb059e4aa956` | Three-arm diagnostic acquisition, admission, independent reader and tests |

**All new GPU captures and the full CPU component experiment executed the clean,
frozen `c217de38e784db48319b715028b5bb059e4aa956` checkout** at
`/mnt/djinn-replay/worktrees/integrated-repair-candidate`. Documentation commits
afterward do not change that execution identity. Changes are local; nothing was
pushed. The unrelated untracked directory in the working repository was not
modified or included in captures.

The [plan](h100_integrated_repair/WORK_PLAN.md) assigned disjoint frontend,
state/identity and GPU/ownership reviews to subagents, with root ownership of
the production RPC integration and final acquisition. The shared rule is that
an operation owns its storage, worker, reservation and completion fence through
publication or cleanup. This applies at registration, state transitions and
result delivery, not only in the serializer.

| Area | Repair and boundary |
|---|---|
| Result codec and sender | Validate shape, dtype, structure and aggregate bounds before conversion; retain readonly tensor views through bounded transmission; no complete `tobytes()` payload or joined body on the admitted contiguous path. |
| Client receiver | Allocate fresh Torch-owned CPU storage once, fill with `sock_recv_into`, publish only after complete framing/geometry validation; one deadline, no partial result or execution retry. |
| RPC ownership | Bound ingress before body allocation; retain admission through dispatch and cleanup; join cancelled registration/CAS workers; shut down queued and active owners explicitly. Optional receipt correlation remains compatible. |
| Frontend and graph caches | Fresh invocation bindings, task-local capture and consistent cache locking; native dtype/error behavior; actual view-layout metadata. Unsafe mutation, autograd and unfinished compiler routes refuse explicitly. |
| Model identity | Full persistent parameters/buffers plus architecture identity; weak-owner/version caching for unchanged concrete models; placement cannot bypass content identity. Pinned ghost checkpoint loads bind an immutable verified revision. |
| Persistent state | Atomic lease/incarnation/epoch publication, borrower-safe replacement, coalesced initialization, export freeze and replay collision checks; explicit replay/export backing quotas. |
| GPU memory transitions | Cancellation joins copy/fence work; KV restore retains authoritative backing until commit; generation-bound ring views; aligned Text publication; swap accounting includes retained/pending backing; defensive snapshots have a separate bound. |
| Public and legacy routes | Ordinary forward defaults; configured remote models cannot silently fall back to plain local execution; incomplete raw TCP, detached registration and concrete Transformers reconstruction routes refuse before misleading effects. |
| Baselines | Preserve the capable retained and fixture-specific full-recompute algorithms; both use fresh pinned FP32 CPU output, a producer-stream completion event, and fresh final client storage. |

Implementation and compatibility details are in
[IMPLEMENTATION.md](h100_integrated_repair/IMPLEMENTATION.md). Main production
entry points are [segmented serialization](../../djinn/core/model_execution_serializer.py),
[dtype/storage helpers](../../djinn/core/dtype_registry.py),
[bounded framing](../../djinn/wire/response_framing.py),
[owning receipt](../../djinn/wire/owned_response.py), and
[coordinator integration](../../djinn/core/coordinator.py).

The wire remains compatible for the admitted response structures: one tensor,
flat string-to-tensor dictionary, tensor sequence, or None. Body size is bounded
at 1 GiB, metadata at 1 MiB, tensor count at 256 and rank at 32. The sender uses
1 MiB chunks, the existing bounded transport queue, a 60-second body deadline
and five-second close bound; model requests have one 300-second deadline.
Unsupported or malformed structures fail before publication. Noncontiguous
server tensors can require a bounded layout copy. CPU-origin results require
an independent snapshot. The selected contiguous CUDA-result path removes the
four explicit complete-payload copies; socket/kernel/internal transport copies
and required final output storage remain.

## Full-size CPU mechanism control

The [CPU protocol](h100_integrated_repair/CPU_PROBE.md) used one persistent
separate sender/client pair, warmup A then warmup B, followed by A/B/B/A.
Every episode retained five independent complete `[1,2048,32000]` FP32 CPU
outputs through close. A used the old codec, complete body assembly and owning
decoder; B used segments and direct final-storage receipt. Both used the same
bounded sender. Saving, exhaustive validation, ownership probes, hashing and
between-episode collection occurred outside the timers. CUDA was hidden,
agents/preparation were idle, and the recorded CPU censuses found no unexpected
process above the declared activity threshold. This is sampled evidence, not
continuous whole-host exclusion.

| Mean over two measured episodes per variant | Old A | New B |
|---|---:|---:|
| Five-output client episode | 4330.193 ms | 623.401 ms |
| Complete client call, ten calls per variant | 858.560 ms | 124.284 ms |
| Client minor faults per call | 192,640.1 | 64,001 |
| Server serialization/preparation, overlapping client wait | 305.832 ms | 0.186 ms |

The old client call partition was 307.771 ms waiting through the header,
321.889 ms assembling the body, 228.719 ms decoding into owning storage, and
0.181 ms closing. The new client partition was 0.793 ms for connection/header/
close, 0.129 ms allocating final storage, 123.262 ms receiving, and 0.100 ms for
metadata/parser work. Sender serialization overlaps the client interval and
must not be added to these partitions.

An independently written NumPy reducer verified every bit of all **30 full
outputs: 1,966,080,000 FP32 elements**, along with source identity, ordering,
retention records, capture seal and cleanup. The ~6.9-fold component improvement
supports the copy diagnosis; it is not a GPU or whole-application speedup.
The remaining receive interval includes first-touch page faults, socket work,
buffering and scheduling. Its exact causal subdivision is not established.
The unavoidable five-output client payload remains **1,250 MiB per episode**.

## H100 qualification and bounded acquisition history

All comparisons require exact equality (`atol=rtol=0`) against independent
native references, a nontrivial intervention, identity after intervention,
physical lifecycle observations, owner isolation, complete live client outputs,
source/checkpoint custody and cleanup. Baseline diagnostics additionally require
observed pinned output storage and completed producer-stream transfer; all arms
require complete paired socket-byte delivery. Nothing was replaced with sampled
logits, hashes or generated tokens.

| Accepted stage | Gate instances | Fresh full output files |
|---|---:|---:|
| Current native + current public cut-10 control | 32/32 | 10 native/retained + 5 public |
| Five-cut qualification, three arms | 222/222 (74 each) | 90, including positive controls |
| Light diagnostics, three arms | 138/138 (46 each) | 45, including warmups |
| Clean pilot, three arms | 222/222 (74 each) | 90, including warmups |
| Independent three-arm comparison | Accepted; no separate check-count field | Reuses accepted pilot files |

That is **614 accepted gate instances**, not 614 unique tests, and **240 fresh
H100 output files on accepted routes**. The independently checked CPU experiment
adds 30 separate outputs. Historical native matrix outputs are not counted as
fresh acquisitions.

Two refused audits and their captures are preserved. The initial public control
passed numerical/lifecycle checks, but its audit failed source custody because
the old native capture predated six new runtime modules. A prospective v2 work
order added a fresh native cut-10 capture. Its next audit again passed 31/32
checks but rejected the original public guard invocation: `.public run` was an
alternate executable entry point, while the reader requires `.run public`.
This was a work-order error, not a numerical failure. A prospective v3 work
order added exactly one public capture through the required entry point. The
new native/current public audit then passed 32/32 without changing a reader,
tolerance or runtime source. Independent reviewers checked all remaining
command vectors and bindings before further acquisition.

Thus there were **12 GPU acquisitions total**, within the final sealed bound,
and **245 fresh H100 tensor files including the five outputs in the first
custody-refused public capture**. The original ten-acquisition plan and both
amendments remain intact. These were two command/custody repairs, not
performance-based repeats. No historical receipt was rewritten.

The historical all-cut native capture remains a valid reference under the
timing/diagnostic readers' accepted-audit binding contract. It was independently
reverified before execution. Those readers do not apply the live short-control
source roster to an already qualified historical reference. The new short
control has a fresh native reference at the current build as described above.

## Clean three-arm pilot

Exactly one observation per arm/cut, after one cut-10 warmup per arm. GPU arm
order was recompute, retained, Djinn. All arms used the full CPU client endpoint
and the same episode: recipient capture, donor capture, park, restore, identity
resume, donor intervention, identity-after, close. Both captures are mandatory
full forwards. Persistence and independent reduction occur after episode timing.
No diagnostic wrappers remain in these pilot intervals.

| Cut | Djinn episode | Retained episode | Recompute episode | Recompute / Djinn | Djinn overhead vs retained |
|---|---:|---:|---:|---:|---:|
| 1 | 1.767918 s | 1.644876 s | 1.657826 s | 0.938 | 7.48% |
| 10 | 1.641126 s | 1.521849 s | 1.649254 s | 1.005 | 7.84% |
| 20 | 1.489206 s | 1.377058 s | 1.655714 s | 1.112 | 8.14% |
| 30 | 1.356469 s | 1.244766 s | 1.657376 s | 1.222 | 8.97% |
| 39 | 1.220623 s | 1.101282 s | 1.663006 s | 1.362 | 10.84% |

At cut 39, clean identity requests were 162.959 ms (Djinn), 142.837 ms
(retained), and 330.853 ms (recompute). Including restore through the first
complete identity output gives 168.469, 144.254 and 330.963 ms respectively.
Djinn's park/restore/close calls were 3.202/5.505/1.485 ms, versus
1.698/1.406/0.547 ms for retained. The remaining episode gap is mostly in the
five result-producing calls; these operation deltas alone do not causally
separate transport, scheduling, allocation and runtime administration.

The previous [response optimization report](RESULTS_H100_RESPONSE_OPT_20260910.md)
recorded cut-39 Djinn episode mean 4506.654118 ms and identity mean
832.7204075 ms over two observations. The current respective observations are
1220.622799 and 162.958740 ms. This is historical context, not a matched new
estimate of variability. Historical pageable-baseline timings are not used as
the new comparator: both capable baseline arms were improved and reacquired.

## Measured response breakdown and remaining cost

The separate instrumented Djinn cut-39 identity request took **177.518 ms**.
The following intervals are disjoint within that request; the residual is
arithmetic remainder, not a causal diagnosis.

| Interval | Time |
|---|---:|
| Executor through complete CPU output | 18.849 ms |
| Prepare response segments | 0.204 ms |
| Final client allocation | 0.150 ms |
| Receive complete tensor into final storage | 156.520 ms |
| Metadata reception/body-parser remainder | 0.265 ms |
| Other dispatch/header/return gaps | 1.530 ms |
| Complete application return | 177.518 ms |

Allocation and receipt use the receiver's own component clocks; the metadata
row is body receive/parse time minus allocation and tensor receipt, not a
directly timed publication phase. Later publication is in the residual. The
tracing-wrapper inclusive spans are recorded separately. The byte-view helper's
0.071 ms is nested within segment preparation. Summed writer
enqueue (31.797 ms) and drain/backpressure (116.817 ms) overlap the receiver and
are **not additional costs**. At the matching outer request boundary, the
instrumented call was 177.537 ms, or 14.578 ms slower than the separate clean
identity observation. Different execution occasions and
instrumentation can both contribute; it is not an isolated tracer-overhead
experiment. In particular, Djinn records hundreds of bounded writes/drains,
while the baseline uses a single full-payload `sendall` span. Baseline receive
loops also collect CPU counters; that baseline trace is instrumented too.

The corresponding retained diagnostic identity took 140.396 ms, with 1.354 ms
through model host return, 14.140 ms from host return through completed CPU
materialization, and 124.244 ms in tensor receipt. Recompute took 332.373 ms,
with 92.597 ms through host return, 111.956 ms through completed CPU
materialization, and 126.716 ms receiving. **Host return is not GPU completion**:
the materialization intervals include outstanding GPU computation and the
completion wait. The 111.956 ms is not an isolated pinned D2H or allocation
measurement. Retained full captures, whose helper already completes more work
before returning, have approximately 9.3 ms materialization intervals. All
baseline diagnostic outputs were observed pinned with the required completion policy.

The copy redesign removed the dominant serializer/decoder work. Socket delivery
and final-storage first touch now dominate a deep request. CPU minor-fault
counts fell toward the 64,000 pages in one 250 MiB payload. This supports less
allocation/copy traffic; it does not measure pure memcpy bandwidth. A finer
causal split of page faults, socket copying, bounded asyncio buffering and
scheduling remains unresolved. The clean Djinn/retained gap is approximately
20–27 ms per deep result, plus small lifecycle differences. The available
instrumented spans do not justify assigning that entire gap to one mechanism.

The earlier 1.3–1.4-second deep-episode target was a hypothesis. This 1.221-second
observation surpassed it, but the 0.8–1.0-second sensitivity cases remain
undemonstrated. Retained and Djinn execute the same suffix, so parity with some
Djinn administration cost remains the appropriate architectural expectation.
Two mandatory full forwards plus three resumes cap the ideal compute-only
episode advantage over five full forwards at 2.5 times; complete output delivery
reduces the available advantage. Shallow-cut results show the expected limit.

## Environment, hardware and input identities

Reused isolated interpreter: `/mnt/djinn-replay/venv/bin/python`.
Python 3.11.16, torch 2.8.0+cu128, torchvision 0.23.0+cu128,
Transformers 4.44.2, tokenizers 0.19.1, NumPy 2.4.6, safetensors 0.8.0.
The full resolved distribution inventory, CPU/OS information and exact preflight
commands are in `preflight_environment.json`. No broad historical
`requirements.txt` installation was performed for this repair.

GPU: NVIDIA H100 80GB HBM3, UUID
`GPU-5bc75ea5-1684-b170-75cc-24e62f75f293`, driver 580.178.04, MIG Disabled,
81,559 MiB total, 81,079 MiB free at recorded preflight. CPU: Intel Xeon Platinum
8481C, 26 logical CPUs; host RAM 247,000,240,128 bytes, available
241,799,745,536 bytes, no swap. Artifact disk initially had 190,919,254,016 bytes
free. Every acquisition kept the UUID/host exclusion locks, 900-second timeout
and owned-process cleanup. No foreign GPU samples or peer termination attempts
were recorded. Maximum sampled NVIDIA per-process GPU memory was 29,608 MiB;
sampled values are not continuous peaks or just Torch allocator statistics.

| Clean pilot arm | NVIDIA process census max | Saved Torch peak reserved | Worker VmHWM | Client VmHWM |
|---|---:|---:|---:|---:|
| Recompute | 27,144 MiB | 26,466 MiB | 10,167.54 MiB | 1,766.07 MiB |
| Retained | 27,786 MiB | 27,108 MiB | 10,167.75 MiB | 1,766.07 MiB |
| Djinn | 29,608 MiB | 28,860 MiB | 26,877.25 MiB | 1,809.53 MiB |

VmHWM is a saved process-lifetime high-water counter, including startup, not
steady-state RSS or whole-host RAM. The counters above measure different
quantities and are not additive. Djinn retains a larger GPU footprint and a
higher startup host-memory peak than the specialist; this repair does not
establish minimal memory use. At the final 06:24:49 UTC resource review,
118,329,561,088 artifact-disk bytes remained available (110.20 GiB).

The host-derived resource profile uses resident 26 GiB Text, Data/Stack ceilings
of 3/2 GiB, no ring, a 38 GiB device limit with 4 GiB free headroom, 64/4 GiB
worker/client RSS caps and a 32 GiB per-capture evidence cap. Exact VMU ratios,
environment overrides and observations are in `prepare/scope.json` and the
final resource review. All GPU timing ran with agents/test jobs idle, offline
checkpoint access and one math thread. Full hashing and evidence persistence
were outside the measured episodes. Guards observe GPU exclusion; the host lock
is cooperative, not an OS prohibition on arbitrary external CPU activity.

Checkpoint: `meta-llama/Llama-2-13b-hf`, revision
`5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1`. The verified snapshot is under
`/mnt/djinn-replay/cache/huggingface/hub/models--meta-llama--Llama-2-13b-hf/snapshots/5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1`.
Ten pinned files total 26,034,162,834 bytes. We reused the authorized verified
cache without downloads or credentials during this repair.

Inputs preserve BOS 1 plus repeated frozen paragraph tokens truncated to 2047;
the donor changes only the final token by +1 modulo 32000. Parameters are FP16,
eager attention, evaluation/no-grad, no KV return/cache; all client logits are
FP32 `[1,2048,32000]`.

| Identity | SHA256 fingerprint |
|---|---|
| Complete deterministic input object | `5eac3dc92a466fda2db16b59fe6c568ca7eaef6f9125b2b5b55c7ffac5282f56` |
| Checkpoint manifest | `ac986e3f03c73201af744525a686ada4bec2c29eb5923d5032cb80a0fd164ea0` |
| Current cut-10 control scope | `be14052b135e308c2ec6ccaed1a3603f02537ad9e97bbe80af323b1a7bd7ec2e` |
| Complete five-cut base scope | `964bca927f952da705e1ed9838b8dcf3d9da47d746ed921774c4de054293b703` |
| Three-arm qualification spec | `dbb1649c3036ea423f4faea030e56d4b3b6be74b7f39f865bacf8f7b724e2d5f` |
| Three-arm pilot spec | `27952d4ac856ab4f5f18b4a3431ca43ea5f9dc797dc1da60b7aa64d74ca7782e` |

## Focused tests and limits

The documented checkout selection passed **96 tests plus 33 subtests**.
The affected runtime selection passed **698 tests plus 107 subtests**, with
14 deliberately deselected cases: GPU-marked tests and two capability-receipt
cases that construct CUDA objects. It was run in the main working tree before
the source freeze. Subsequent focused checks of the final receipt-correlation
change passed **132 tests**, and the new diagnostic adapter passed **51 tests**.
These overlapping selections must not be summed as unique tests. The full-size
CPU harness's clean-checkout tests passed eight cases. The final clean-checkout
smoke bound `c217de3`, resolved 15 entry points and 169 source imports, and did
not initialize CUDA. The full suite was not run.

Controls cover malformed/truncated framing, ownership and lifetime, cancellation
and partial sends, aggregate admission, receipt compatibility, parameter/buffer
identity changes, generation/epoch/borrower transitions, CPU frontend semantics,
GPU-transition fakes and deliberate refusal of unsafe legacy routes. Actual
H100 continuation qualification does not turn the skipped CUDA tests into
passes or qualify Tensor Process defensive snapshots, optional KV offload or
ring switching.

Remaining limits include simultaneous forwards sharing one logical KV session,
raw external aliases into movable ring storage, broader optional legacy model
switching, optional TensorRT and PinnedMemoryPool/BatchMaterializer routes,
arbitrary overlapping layouts, training/autograd and catastrophic
CUDA fence-failure recovery. Unsafe `.data` mutation bypasses ordinary Torch
version counters and remains outside immutable registration. Pool quotas do
not account for allocator-private cached pinned pages; process/GPU resource
observations are still required. Several formerly misleading capabilities now
refuse explicitly, so this is not a claim of arbitrary-model or legacy-API
compatibility. These limits require separate scoped work, not another timing
run of the already qualified selected path.

## Commands and artifact custody

Primary root: `/mnt/djinn-replay/runs/h100_integrated_repair_v1`.
CPU capture: `/mnt/djinn-replay/runs/h100_integrated_repair_cpu_v1`.
Independent CPU audit: `/mnt/djinn-replay/runs/h100_integrated_repair_cpu_audit_v1`.
Final index: `/mnt/djinn-replay/runs/h100_integrated_repair_closure_v1`.
All raw full outputs, failed audits, logs, exact command vectors and executed
source copies remain on this machine.

Independent final reviews: [performance arithmetic and interpretation](/mnt/djinn-replay/runs/h100_integrated_repair_v1/final_review/frontend/PERFORMANCE_REVIEW.md),
[resources and cleanup](/mnt/djinn-replay/runs/h100_integrated_repair_v1/final_review/resources/REPORT.md),
and [correctness and coverage](/mnt/djinn-replay/runs/h100_integrated_repair_v1/final_review/correctness/REPORT.md).

`work_order/commands.json`, `work_order_v2/commands.json`, and
`work_order_v3/commands.json` are prospectively sealed command lists.
Each executed step has a fresh `<step>.command.json`, `.driver.log`, `.exit.json`,
and, for GPU steps, `.guard.log`, `.guard.status.json`, `.guard.census.jsonl`.
The launcher checked clean HEAD and accepted prerequisites before each step.
It set offline access, hidden CUDA before the guard, one math thread and disabled
traffic receipts, and removed credential variables without printing them.

The CPU measurement command was:

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
 /mnt/djinn-replay/venv/bin/python -B -m \
 OSDI_Evaluation.resubmission_replay.h100_integrated_repair.cpu_probe \
 run --full-size --out /mnt/djinn-replay/runs/h100_integrated_repair_cpu_v1
```

The final steps were executed from the frozen worktree with:

```sh
/mnt/djinn-replay/venv/bin/python -B \
 /mnt/djinn-replay/runs/h100_integrated_repair_v1/work_order_v3/launch_step.py STEP
```

In order, `STEP` was `control_public_current`, `control_audit_bound`, then
`qualify_recompute`, `qualify_recompute_audit`, `qualify_retained`,
`qualify_retained_audit`, `qualify_djinn`, `qualify_djinn_audit`; each arm's
`trace_ARM_prepare`, `trace_ARM`, `trace_ARM_audit`; each arm's `pilot_ARM`,
`pilot_ARM_audit`; finally `compare`. The two earlier control acquisitions and
refused audits are recorded by the original/v2 work orders. These are executed
commands with occupied output paths, not commands to overwrite captures.

| Root-relative artifact | Contents |
|---|---|
| `prepare/`, `allcuts_scope.json`, `timing_specs/`, `trace_specs/` | Fresh host preparation, scopes and frozen acquisition specs |
| `preflight_environment.json`, `hardware_profile.json`, `reference_revalidation.json` | Resolved environment, hardware and verified historical reference bindings |
| `integration/` | Exact focused test commands, XML/logs, smoke and CPU measurement driver |
| `control_public/`, `control_audit/`, `control_audit_current/` | Preserved first capture and both custody refusals |
| `control_native_current/`, `control_public_current/`, `control_audit_bound/` | Accepted current native/public control |
| `qualify_ARM/`, `qualify_ARM_audit/` | Full five-cut captures, independent reductions and pilot admission |
| `trace_ARM/`, `trace_ARM_audit/` | Full outputs, original/wrapper provenance, spans and accepted response breakdowns |
| `pilot_ARM/`, `pilot_ARM_audit/`, `comparison/` | Clean single-observation pilot and accepted common-endpoint comparison |
| `frontend/`, `state_identity/`, `gpu_ownership/`, `final_review/` | Implementation, adversarial and independent final review receipts |

The final closure index records hashes of capture/audit/work-order manifests,
guards, commands and final review evidence. Full payload validation was already
performed by the independent readers; the closure inventory does not pretend
that hashing a manifest alone validates its tensors. The historical matrix
reference is `/mnt/djinn-replay/runs/h100_first_v2/allcuts_native`, manifest
`9ecdab56f820c0dbab71a8eb665654b89638c00a1e4161f01222213321a397c7`, bound to
accepted `allcuts_audit` manifest
`a08a27d678aab8c0b346a9f70b926f1d74a03694c623ece8ddd849dfd3acb72a`.

All prerequisites for this bounded pilot passed and the pilot is complete.
A publication campaign still needs a prospective sampling and claim scope;
this single observation does not supply one. No publication campaign command
or additional optimization/GPU campaign is issued by this result record.
