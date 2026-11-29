# Improved Djinn: measured breakdown versus the earlier thought experiment

The conservative prediction was surpassed: the earlier 1.3–1.4 s deep-cut
episode target compares with **1.220623 s measured**. The optimistic
approximately 0.8–1.0 s scenarios were not reached. Their main unfulfilled
assumption was a 50–100 ms complete response budget, shared across all arms.
The clean pilot's broader outside-executor residual is approximately **147 ms
per Djinn output**, versus **128 ms for the improved retained worker**.

This is a new analysis of saved accepted captures, not a new experiment.
Execution remains `c217de38e784db48319b715028b5bb059e4aa956`; no runtime change,
GPU launch, tensor-payload revalidation or historical-receipt edit was made.
The [qualified result report](RESULTS_H100_INTEGRATED_REPAIR_20260910.md)
contains the scientific contracts, gate results and limitations.

![Measured episode accounting and original sensitivity model](/mnt/djinn-replay/runs/h100_projection_reconciliation_v1/breakdown_and_projection.png)

## The clean improved episode

These values come from the clean cut-39 pilot, with five independent 250 MiB
FP32 CPU-client outputs retained through close. Warmup is excluded. The server
column ends after the completed CPU output; it includes runtime work and GPU
completion waiting, not just GPU kernels. The remaining request interval
includes ingress, serialization, result delivery, client work and return.

| Output-producing call | Complete client request | Reported server interval | Outside-server residual |
|---|---:|---:|---:|
| Recipient capture, full forward | 356.155 ms | 209.382 ms | 146.773 ms |
| Donor capture, full forward | 353.682 ms | 209.656 ms | 144.026 ms |
| Identity resume | 162.959 ms | 18.759 ms | 144.200 ms |
| Intervention resume | 168.037 ms | 19.120 ms | 148.918 ms |
| Identity after intervention | 169.345 ms | 19.493 ms | 149.852 ms |
| **Five requests** | **1210.178 ms** | **476.410 ms** | **733.768 ms** |

The complete episode can be accounted for as follows:

| Disjoint accounting term | Time | Share |
|---|---:|---:|
| Server intervals for the two full captures | 419.038 ms | 34.33% |
| Server intervals for the three resumes | 57.372 ms | 4.70% |
| Outside-server portions of the five requests | 733.768 ms | 60.11% |
| Park, restore, close | 10.191 ms | 0.83% |
| Between-call gaps | 0.253 ms | 0.02% |
| **Complete episode** | **1220.623 ms** | **100%** |

This is accounting from ordinary saved telemetry. Djinn's `executor_time_ms`
uses `time.time()` in `server.py`, while client durations use `monotonic_ns()`.
Subtracting durations does not align absolute clock origins, and these records
do not independently establish immunity to wall-clock adjustment. All selected
durations are positive and fit inside their complete requests. The narrower
HybridExecutor `perf_counter()` durations total 472.193 ms, giving a 737.985 ms
outside-Hybrid residual; the conclusion is unchanged. Neither residual is an
isolated network measurement.

The outer server timer starts before session/model/admission work, includes the
HybridExecutor's completed output and activity tracking, then stops before
result sanitation, descriptors, serialization and delivery. Hybrid's duration
includes output materialization, its completion event and stack cleanup. Its
subclocks labeled `execution` and `skeletonization` are host intervals and omit
some completion waiting; adding them does not produce a GPU kernel/D2H profile.

## What actually improved

For matching logical boundaries in the separate old and new cut-39 diagnostic
episodes, the wrapper surrounds the same
`HybridExecutor.execute_with_lazy_outputs` method:

| Five-output diagnostic accounting | Previous Djinn | Improved Djinn |
|---|---:|---:|
| Completed executor intervals | 471.184 ms | 472.860 ms |
| Ingress before the executor | 7.124 ms | 7.034 ms |
| Completed executor return through application return | 4032.149 ms | 799.697 ms |
| Complete episode, including lifecycle/gaps | 4520.628 ms | 1289.643 ms |

The completed execution intervals changed by only 1.675 ms in these observations.
The post-execution intervals fell by 3232.453 ms. The improvement is therefore
localized overwhelmingly after execution, as the copy diagnosis predicted.
These are differently instrumented acquisitions across multiple repairs,
not an isolated ablation or a clean-pilot estimate of observer overhead.

The improved **instrumented identity request** has this chronological partition:

| Interval | Time |
|---|---:|
| Ingress before executor | 0.884 ms |
| Executor through complete CPU output | 18.849 ms |
| Response bookkeeping | 0.373 ms |
| Prepare response segments | 0.204 ms |
| Header and metadata before final allocation | 0.401 ms |
| Allocate final client tensor | 0.142 ms |
| Before payload receive | 0.017 ms |
| Receive the complete tensor | 156.495 ms |
| Publication/return | 0.153 ms |
| **Application return** | **177.518 ms** |

Serializer preparation is now about 0.2 ms, versus 282.3 ms in the former
identity trace. There is no separate 216 ms owning decoder: receipt fills the
final tensor directly. The 156.495 ms receive span is approximately 88% of this
instrumented request. Nested byte-view preparation and overlapping writer/drain
spans must not be added again.

The clean identity request was 162.959 ms. At the matching outer request
boundary the diagnostic was 177.537 ms. Those are separate observations;
their 14.578 ms difference cannot be assigned entirely to tracing. Djinn records
hundreds of per-chunk write/drain events, and the baseline also has instrumented
receive loops. Use the clean pilot for the comparison and the diagnostics for
the internal boundaries.

## Reconstructing the earlier model

The old thought experiment was not a prediction of 0.8 s under the existing
transport. It was a sensitivity calculation in which a chosen `L` replaced
serialization, first-write-to-complete-body delivery and owning decoding for
each of five outputs. Its constant reconstructs exactly from the accepted old
trace:

```text
old diagnostic episode                       4520.628197 ms
minus five selected response paths           3997.416182 ms
retained fixed term                           523.212015 ms

T_projected = 523.212015 + 5 L  (milliseconds)
```

The fixed term contains 471.184204 ms of completed execution and 52.027811 ms
of other dispatch, return, lifecycle and between-call work. In particular, the
old body-read wait alone is not the intended delivery boundary; it starts after
the first server write. Substituting it would reconstruct a different constant.

| Assumed replacement response budget | Earlier prediction | Observed new episode minus prediction |
|---|---:|---:|
| `L = 170 ms`, historical baseline response scale | 1.373212 s | **−152.589 ms**, better than predicted |
| `L = 100 ms`, further response improvement | 1.023212 s | **+197.411 ms** |
| `L = 50 ms`, optimistic sensitivity case | 0.773212 s | **+447.411 ms** |

Keeping that old fixed term and fitting the new total gives
`L = (1220.622799 − 523.212015) / 5 = 139.482157 ms`. That is a fitted effective
budget, not an independently measured response component.

The clean accounting above instead gives
`1220.622799 = 486.855047 + 5 × 146.753550 ms`. Its residual includes request
work that the old model kept in the fixed term. **The two constants and two
definitions of `L` are not interchangeable.** The difference between 523 and
487 ms must not be claimed as a directly measured fixed-cost improvement.
The matching diagnostic executor boundaries show that execution itself stayed
essentially unchanged.

## Why the optimistic budgets were not reached

First, removing owning copies did not remove the cost of bringing fresh final
client pages into use. The CPU A/B experiment measured 124.284 ms per complete
new-path call, including 123.262 ms receiving the tensor, despite a 0.129 ms
allocation timer. It recorded approximately 64,001 minor faults per output;
250 MiB contains 64,000 4 KiB pages. Allocation timing alone therefore does not
measure all physical-memory work. First-touch page costs during receipt are
consistent with these observations, but the exact split among faults, socket
copying, buffering and scheduling remains unmeasured.

The earlier baseline used a zero-initialized `bytearray` before `recv_into`;
the improved baseline allocates final storage with `torch.empty`. Thus it is
unsafe to subtract the former approximately 118 ms pre-receive interval and
assume its approximately 52 ms receive time remains unchanged. Some memory
work can move between those intervals. The new retained trace measures
approximately 124 ms of payload receipt. This is a plausible mechanism for
the boundary shift, not a measured attribution of a particular number of
milliseconds to page faults. A 50 ms complete response remained an ambitious
conditional assumption throughout the original analysis.

Second, the equal-response-cost assumption across arms did not hold:

| Clean cut-39 accounting | Djinn | Retained | Recompute |
|---|---:|---:|---:|
| Server intervals through completed CPU outputs, sum | 476.410 ms | 456.622 ms | 1025.145 ms |
| Outside-server portions of five output requests, sum | 733.768 ms | 640.858 ms | 636.785 ms |
| Mean outside-server portion per output | **146.754 ms** | **128.172 ms** | **127.357 ms** |
| Lifecycle and between-call gaps | 10.445 ms | 3.802 ms | 1.076 ms |
| Complete episode | **1220.623 ms** | **1101.282 ms** | **1663.006 ms** |

Baseline server intervals come from the original monotonic worker start and
CPU-materialized timestamps. Server scopes differ across implementations, so
this is broad accounting, not a like-for-like GPU-kernel comparison. Both
baselines had efficient pinned, completion-fenced output transfer and complete
owning receipt. Equal endpoint semantics did not make their transport costs
identical to Djinn's bounded asynchronous sender/receiver.

Of the 119.341 ms clean episode gap to retained, 92.909 ms (about 78%) lies in
the outside-server residual, 19.788 ms in the reported server intervals, and
6.643 ms in lifecycle/gaps. The clean identity gap is 20.122 ms; the traced
application gap is 37.121 ms. This prevents assigning the entire clean gap to
the traced write/drain overhead, asyncio, GPU work or any one mechanism.

Conditionally replacing Djinn's broad outside-server total with retained's,
while holding everything else fixed, gives **1.127713 s**, only about 2.4%
above retained. This explains why the original common-`L` thought experiment
suggested closer parity. It is an opportunity calculation, not a measured
result or a promise that one change will attain it.

## What the remaining targets require

At the current clean execution/lifecycle cost, the accounting identity gives:

| Target complete episode | Required mean outside-server budget | Reduction from current 146.754 ms |
|---|---:|---:|
| 1.0 s | at most **102.629 ms/output** | **30.1%** |
| 0.8 s | at most **62.629 ms/output** | **57.3%** |

These sensitivities hold the other costs fixed; they are not new benchmarks.
Even eliminating all three deep resume server intervals would save only
57.372 ms and leave approximately **1.163 s**. Removing small lifecycle calls
cannot close a 197–447 ms gap to the old optimistic scenarios. Two complete
capture forwards and five complete independent client outputs remain required.

The next diagnostic priority is a controlled CPU comparison of bounded sending
and final-storage first touch, using the same full payload and ownership
lifetime. It should separate page faults/process CPU, buffering copies,
send/receive work and scheduling, with all allocation/preparation charged to
the declared endpoint. That would test the remaining transport hypothesis;
moving preparation outside the timer would not establish the intended gain.
No such additional experiment or implementation change was run for this report.

## Reproducible analysis artifacts

Fresh artifact root: `/mnt/djinn-replay/runs/h100_projection_reconciliation_v1`.

- `analyze.py`, `analysis.json`, `analysis.log`: exact saved-input identities,
  per-call/episode arithmetic, historical model reconstruction and sensitivities.
- `clean_deep_calls.csv`: all 15 clean cut-39 result-producing calls across arms.
- `plot.py`, `breakdown_and_projection.{png,svg,pdf}`: standalone exports using
  matplotlib 3.11.1 in the separate analysis environment.
- `REPORT.md`, `manifest.json`: this report and the fresh analysis seal.

Commands used:

```sh
python3 -B /mnt/djinn-replay/runs/h100_projection_reconciliation_v1/analyze.py
/mnt/djinn-replay/analysis-venv/bin/python -B \
 /mnt/djinn-replay/runs/h100_projection_reconciliation_v1/plot.py
```

The original pilot/diagnostic/CPU audits remain authoritative for numerical,
ownership and capture qualification. This analysis hashes its JSON/source inputs
and exports; it does not claim a fresh full-tensor validation. An independent
reviewer reproduced the clean arithmetic, timer boundaries, exact 523.212015 ms
constant and matching old/new diagnostic intervals. One pilot observation per
arm does not establish a latency distribution or statistical speedup.
