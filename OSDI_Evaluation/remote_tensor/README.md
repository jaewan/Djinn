# Bounded remote tensor qualification

This is an opt-in research profile. Its implementation and limitations are in
`artifacts/remote_tensor_boundary_20260917/REVIEW.md` and `DESIGN.md`.

Start the ordinary worker/supervisor with:

```bash
DJINN_REMOTE_TENSOR=1 DJINN_REQUEST_LIFETIME_V1=1 \
DJINN_SERIALIZE_GPU_EXECUTION=1 \
python -m djinn.server.server_main --host 127.0.0.1 --port 5556 --gpu 0
```

A CPU client can then use ordinary tensor expressions after explicit placement:

```python
import torch
from djinn.frontend.core.remote_tensor_rpc import RemoteTensorSession

with RemoteTensorSession('127.0.0.1:5556') as remote:
    weights = remote.tensor(torch.ones(4, 2), immutable=True)
    inputs = remote.tensor(torch.arange(12.).reshape(3, 4))
    result = torch.relu(inputs @ weights)
    print(result.materialize())
```

A second independent client uploading the same immutable tensor shares backing
inside that worker. Private uploads and clones remain mutable. The worker enforces
immutability through views. Use `.materialize()` to return values; wrapper `.cpu()`
is not a transfer. This profile is no-grad float32 with an explicit operator list,
not a replacement for all native tensor/device behavior.

For the owned-process A40 qualification, use a **new** output directory:

```bash
flock -n -s /tmp/djinn-resource-locks/host-performance.lock \
flock -n -x /tmp/djinn-resource-locks/gpu0.lock \
python -B -m OSDI_Evaluation.remote_tensor.qualify \
  --output artifacts/remote_tensor_boundary_20260917/new_run
```

The harness starts/stops its own production server process group and two CPU-only
clients, freezes source, and records exactness, sharing, process identity and
cleanup. It is not a timing benchmark or a cross-machine measurement.

The residency extension reuses existing persistent-state transfer/host-budget
machinery. `remote.park()` declares this owner idle; shared immutable backing waits
for all owners. Inspect `failed_storages` and `blocked_shared` in its result.
`remote.restore()` restores explicitly; an ordinary operation or materialization
also restores automatically. Handles, versions and aliases survive movement.
Implicit restoration restores only backing referenced by the request. Explicit
`remote.restore()` restores the requesting owner's whole parked state.

Run the two-client alias/parking/allocation test by adding `--residency` to the
qualification command and selecting a fresh output directory. Its report counts
both extension backing and worker-wide live allocation; it does not equate
allocator reuse with pages returned to the driver. See
`artifacts/remote_tensor_residency_20260917/REVIEW.md` for results and limitations.

Bounded operator grouping is available through the same tensor handles:

```python
with remote.group():
    intermediate = inputs * 1.125
    result = torch.relu(intermediate @ weights)
# Materialization is a separate boundary after the successful group commit.
values = result.materialize()
```

Groups support at most 32 of the existing allowed operators. In-place and `out=`
writes remain private until the whole group commits. Capture errors, including
ones caught inside the block, abort the group. Uploads, materialization, phase
changes and other RPCs inside the block are refused; nested groups, cross-task
capture and scalar data-dependent control flow are unsupported. After ambiguous
delivery the session allows close only. This is ordered execution, not fusion,
CUDA graphs or a replacement for arbitrary PyTorch compilation.

Use `--groups` with the qualification harness to run a source-frozen paired
12-operation eager/group experiment. It includes capture and commit time, checks
exact outputs and runs a separate bare-native reference while the worker is idle.
That native reference is a compute lower bound, not an equal-feature service.
See `artifacts/remote_tensor_groups_20260917/REVIEW.md` for interpretation and the
separately qualified tensor-only Text-cap configuration.

The updated client requires identity-bound `djinn.remote-outcome/1`
acknowledgements. Missing/malformed or ambiguous mutation replies disable further
operations; close remains available for disposal. A known uncommitted refusal may
leave the session usable, but does not authorize automatic replay. Completed
placement restoration may survive a failed value operation. Older clients do not
gain these guarantees merely by connecting to an updated worker. See
`artifacts/consolidation_p1_20260917/REVIEW.md` for the matched-client/worker CPU and
A40 qualification and remaining renewal/admission limitations.

## Explicit handle retirement and P5 gates

Long-lived clients can retire a batch with `session.release(x, view, result)`.
The operation invalidates those handles after an acknowledged, ordered request;
other aliases and other clients' shared backing remain valid. Duplicate arguments
are deduplicated locally. Retirement during group capture is rejected. A lost
acknowledgement disables further dependent work rather than replaying retirement.
Session close remains the backstop; Python garbage collection does not send RPCs.
In-place and `out=` results reuse their target's permanent handle. Ordinary views
and independent clones still have independently releasable handles.

`qualify --retirement --output <fresh-directory>` runs independent CPU clients
against the production GPU worker, exercising more than 256 in-place updates and
create/release cycles, group alias/version behavior and parked shared retirement.
Run it under the same repository host/GPU locks as the other acquisitions.

For a separate diagnostic acquisition, set `DJINN_QUALIFY_COMPONENT_PROFILE` to an
absolute JSON output path. The evaluator then uses the optional `profile_worker`
launcher. It records nested host spans for metadata, budget/census, native/staging
launch, existing completion fences, publication, GPU admission, worker handoff
and serialization. No additional CUDA synchronization is introduced. Instrumented
latency is not the primary timing result; the spans overlap and must not be added
as though they were a disjoint GPU timeline. Application capture and whole RPC
latency remain in the ordinary group acquisition's client samples.
## Planner baseline measurement

The baseline-only runner uses the public `managed-tensor-v1` supervisor and GPU
worker, with a separate CPU-only client. It reuses the owned-process launcher
and cleanup in `tests/test_deployment_profile_public_gpu.py`. It changes no
production runtime behavior and does not apply the proposed planner patch.
The client and worker are on one host over loopback TCP; this is not a
cross-host network-performance qualification.

The fixture is eight `aten.add.Tensor` nodes over FP32 `arange(4096)` and
`ones(4096)`, returning the complete 16 KiB result. H2/H128 use the same two
physical backings; extra handles are distinct full-shape views. Both interpreted
node form (executor/cache off) and explicitly certified warm FX are measured.
Negotiated configuration, cache counters, exact outputs and bounded live state
are asserted. Ordinary cyclic GC and lease renewal remain enabled.

Each fresh worker gets 256 fixed warmup turns and 512 measured turns. There is
no adaptive warmup, trimming, favorable retry or extra GPU synchronization.
The timer includes completed observation, client receipt/decoding and exact CPU
output validation. Cold observation and required close are separate per-run
metrics. Raw warmup/measurement samples and means remain available; this screen
qualifies **recurring medians**, not tails, throughput or cold/close stability.

Four distinct physical cores receive controller, supervisor, worker and client
roles. The A40 host's default selection is CPUs 8, 9, 10 and 12, all on GPU-local
NUMA node 0. The worker's threads share one core; they cannot migrate across a
two-core mask. Affinity is not exclusive CPU isolation. Thread affinities are
checked. Version 3 temporarily requests the performance governor for these four
logical CPUs, with an explicit CLI flag and noninteractive sudo; it records and
restores their original governors on ordinary exit, exceptions and SIGTERM.
It first refuses busy benchmark cores/SMT siblings. GPU clocks, global turbo,
frequency limits, IRQs and scheduler policies stay unchanged. Hardware state is
sampled outside timing. The runner takes exclusive host-performance/GPU locks, checks
for existing GPU owners and uses a shared source coordination lock. It refuses
source drift, changed client/CPU identities and incomplete cleanup.

The decision rules live in `baseline_protocol.py` and precede calibration:

- Within a run, the range of four contiguous quarter-window medians must be
  at most `max(0.25 ms, 3% of the run median)`.
- Calibration uses four fresh workers per cell in a fixed rotating cell order.
  Its envelope is the larger of that practical floor and the range of the four
  run medians. An envelope exceeding `max(0.25 ms, 5% of the cell median)` refuses
  qualification instead of widening the allowable noise indefinitely.
- Four new held-out workers per cell must each pass the drift check and fall
  within the frozen calibration envelope. Holdout observations never refit it.
- Every failed, slower or incomplete acquisition remains in the output. Runs
  are the independent units; 512 calls are not 512 independent replications.

These are finite engineering screens, not confidence intervals or proof of
noninferiority. Stability is a prerequisite for a separately authorized G
comparison; it is not evidence that G improves endpoint performance. Cold,
close, mean and tail behavior still require appropriate assessment before
integration. Do not compare timings obtained with different affinity protocols.
Apply the same CPU allocation and governor policy to future comparison arms.
The performance governor requests the allowed maximum; it is not a claim of
fixed hardware frequency. See the [Linux CPUFreq contract](https://www.kernel.org/doc/html/latest/admin-guide/pm/cpufreq.html).

Run using the pinned CUDA interpreter and the CPU interpreter in REPRODUCING:

```bash
python -B -m OSDI_Evaluation.remote_tensor.planner_baseline \
  --phase calibration --performance-governor --output /absolute/new/calibration \
  --client-python /absolute/pinned/cpu/python
python -B -m OSDI_Evaluation.remote_tensor.planner_baseline \
  --phase holdout --performance-governor --calibration /absolute/new/calibration/result.json \
  --output /absolute/new/holdout --client-python /absolute/pinned/cpu/python
```

`--phase development` performs one fixed run per cell without qualification.
Each phase has a 30-minute wall ceiling, a 120-second client timeout per job and
no automatic reruns. The current study permits at most 76 fresh-worker jobs and
45 GPU minutes across development, calibration, holdout and cleanup. The original
two-core-worker version consumed 20 jobs and failed one calibration drift check;
its source/results remain preserved. The single-core version still observed a
level shift and aborted at its fifteenth calibration acquisition on a transient
helper PID. Its failed cohort is also preserved. A second prospective amendment
permits one final 36-job variant with controlled CPU governors and correct GPU
owner selection. Thresholds, fixture and sample counts are unchanged. There is
no fourth variant in this study. A failed
calibration blocks holdout. Calibration/holdout failure exits nonzero.

The protocol follows [pyperf's CPU-affinity and noise guidance](https://pyperf.readthedocs.io/en/stable/system.html)
and the distinction between repeated executions and within-process iterations
in [Kalibera and Jones](https://kar.kent.ac.uk/33611/). The normal GPU completion
boundary is already part of the observed RPC; a kernel timer's extra fence
would alter this service measurement. See [PyTorch benchmarking guidance](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html)
for the separate kernel-timing context.

The 2026-10-30 local A40 qualification passed all 16 calibration workers and all
16 independent held-out workers. Per-run median ranges across those eight runs
per cell were:

| Handles | Mode | Run medians | Frozen envelope |
|---|---|---|---|
| 2 | Interpreted | 7.065–7.168 ms | 0.250 ms |
| 128 | Interpreted | 9.769–9.924 ms | 0.295 ms |
| 2 | Warm FX | 3.004–3.032 ms | 0.250 ms |
| 128 | Warm FX | 3.970–4.024 ms | 0.250 ms |

The largest held-out deviation from its calibration center was 0.0643 ms. The
predeclared ondemand reversal for H2/FX measured 6.214 ms with the same V3 source
and CPU allocation. This supports a material CPU-policy effect; it does not
establish the cause of every earlier level shift. No production runtime changed.
All original governor settings and owned-worker cleanup were verified. Raw
results, failed variants and manifests are in
`/home/anna_yoon/Djinn_transactional_private/20261030_stable_baseline/RESULTS.json`.
