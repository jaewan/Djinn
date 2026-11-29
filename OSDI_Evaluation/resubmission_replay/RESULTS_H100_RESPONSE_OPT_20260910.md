# H100 response optimization: qualified 45–48% episode latency reduction

The first implementation milestone from the
[design review](REVIEW_H100_DESIGN_PANEL_20260910.md) is complete on local topic
branch `h100-response-optimization`. Skipping disabled receipt construction and
replacing full-size outer-frame reconstruction with bounded writes reduced
actual Llama-2-13B episode latency by **45.3–48.0%** across all five cuts.
The original/optimized ratio is **1.83–1.92** in this bounded change comparison.
Both builds pass fresh five-cut qualification with unchanged **atol=0, rtol=0**.

All **210 complete GPU-produced output tensors** remain `[1,2048,32000]` FP32
owning CPU-client values, held through close. All eight acquisitions and their
independent audits passed: **536/536 gates** in total. No failed GPU capture,
tolerance relaxation, output projection, decoder borrowing, kernel optimization,
baseline change or publication campaign was introduced.

![Clean episodes and separate diagnostic response partition](h100_response_optimization/figures/response_optimization.png)

## Frozen builds and implementation

| Identity | Exact commit |
|---|---|
| Clean task starting point / original runtime | `b1a408892643f2f86ca2f9c1b260a1c9588b4c26` |
| Disabled receipt guard | `c55973359e585702ad5f92254e10ec2d1908f72e` |
| Bounded framing and cleanup | `370a28c2207d1dd2150fffd259f9b92757f374c4` |
| Qualified and measured candidate build | `2498375ad19b454cf512cb7cf2d0562ad8e76ca1` |
| Qualified and measured original control, with identical new diagnostic package | `fc4048e4cf2400f69faf53257ef3a32a69616f02` |

The original control lives at `/mnt/djinn-replay/worktrees/response-original`
on local branch `h100-response-original-control`. Its runtime is unchanged from
the task starting point. Both builds were clean, committed and smoke-checked
before measurement. The independent comparator verifies all captured Python
sources: exactly two changed runtime files and one new helper, with identical
remaining runtime, producer, reader and captured library code.

- [coordinator.py](../../djinn/core/coordinator.py): test the same opt-in
  `DJINN_TRAFFIC_RECEIPTS_PATH` condition before constructing generic TCP receipt
  digests and records. Enabled receipts preserve the existing canonical digest
  and record; the condition is evaluated at each request/response boundary.
- [response_framing.py](../../djinn/wire/response_framing.py) and
  [server.py](../../djinn/server/server.py): retain the existing immutable
  serialized body, send the unchanged nine-byte header, then 1 MiB memoryviews.
  High/low watermarks are 1 MiB/256 KiB; drain before sending, after each write,
  and after restoring prior watermarks. Queue cap: 2 MiB+9 bytes. Total send
  deadline: 60 seconds. Connection cleanup has a separate five-second deadline.
  StreamWriter owns partial-send progress; the implementation never retries
  a partially sent frame or appends an ERROR after a response has begun.
- Small response framing and the legacy one-request connection policy remain.
  The tensor serializer and owning decoder are unchanged. The body still
  occupies about 250 MiB; the queue cap is not a bound on total output memory.

Independent CPU review found a timeout-cleanup bug and a weaker draft diagnostic
admission check before the builds were frozen. Cleanup was made linear within
one timeout, and diagnostic admission now delegates to the existing strict
`pilot_admission` gate. Regressions cover simultaneous stalled drain/close,
cancellation, switched references, changed seals and refused admission.

## Prospectively bounded experiment and validation

The committed [work order](h100_response_optimization/WORK_ORDER.md) fixed eight
serialized GPU acquisitions: original qualification, candidate qualification,
original diagnostic, candidate diagnostic, then clean blocks **A1 → B1 → B2 → A2**.
Each next launch followed acceptance of the preceding independent audit.

Each clean block has a cut-10 warmup followed by cuts **1/10/20/30/39**. Its
unchanged eight operations are recipient capture, donor capture, park, restore,
identity resume, donor intervention, identity-after resume and close. Five full
CPU outputs per episode remain live through close. Output persistence/hashing
follows the timed episode. The separate light diagnostics use the same warmup
and cuts 1/39. No heavy CUDA profiler ran in this milestone.

| Gate | Result |
|---|---|
| Documented focused tests plus selected actual/timing/runtime regressions | 331 tests +201 subtests passed |
| New diagnostic, admission, component and comparator tests | 113 tests passed |
| Clean checkout smoke: original and candidate | both passed |
| Three CPU loopback variants, one warmup +one observation each | six complete fixtures passed byte equality, numerical/ownership and cleanup checks |
| Original/candidate qualification | 74/74 each; 30 tensors each |
| Original/candidate light diagnostics | 46/46 each; 15 tensors each |
| Clean blocks A1/B1/B2/A2 | 74/74 each; 30 tensors each |
| Independent AB/BA comparison | accepted |

The total is **444 focused tests plus 201 subtests**; this was not the full suite.
Warnings were the existing pynvml deprecation and pytest's JUnit property-format
warning. CPU regression fixtures and the loopback fixture are distinct from
actual-model qualification. Physical state, ownership, donor intervention,
identity restoration, independent repeated native references, complete output
inventory, source/checkpoint custody and exclusive cleanup gates remain intact.

## Clean end-to-end measurements

Values are means of exactly **two observations per build and cut**, in seconds.
Warmups are excluded. No significance test or statistically established speedup
is claimed. The full observations, both paired ratios and all eight operation
metrics are in `comparison/comparison.json`; a compact raw-observation table is
`clean_episode_comparison.csv` under the artifact root below.

| Cut | Original mean | Optimized mean | Latency reduction | Original / optimized |
|---|---:|---:|---:|---:|
| 1 | 9.248 | 5.058 | 45.31% | 1.828 |
| 10 | 9.096 | 4.952 | 45.56% | 1.837 |
| 20 | 8.959 | 4.774 | 46.72% | 1.877 |
| 30 | 8.761 | 4.629 | 47.17% | 1.893 |
| 39 | 8.668 | 4.507 | 48.01% | 1.923 |

At cut 39, clean identity means are 1649.625→832.720 ms, donor resume
1653.336→824.883 ms, and identity-after 1657.812→830.841 ms. Recipient/donor
capture remain full forwards and take 1858.837→1001.293 and
1838.914→1006.595 ms. The small lifecycle calls are not uniformly faster:
park is 3.338→3.442 ms, restore 4.496→5.069 ms, close 1.678→1.539 ms.
This milestone's gain comes from five large response deliveries per episode.

## Measured mechanism and remaining costs

The following is a non-overlapping partition of the separate cut-39 identity
diagnostic. Times are milliseconds; these are single diagnostic observations,
not the clean two-block means above.

| Critical-path interval | Original | Optimized |
|---|---:|---:|
| Completed executor, including complete CPU output | 17.928 | 18.365 |
| Response serialization | 282.611 | 282.324 |
| Serialization end → first write | 278.983 | 0.125 |
| First write → complete body at client | 696.209 | 301.803 |
| Disabled-receipt response digest | 156.674 | 0 |
| Owning CPU decoder | 216.745 | 216.162 |
| Remaining dispatch/return gaps | 7.097 | 7.434 |
| **Complete application return** | **1656.246** | **826.214** |

Post-executor time is 1637.623→807.091 ms. At cut 1, complete executor time is
201.672→201.700 ms and the application response is 1839.550→1009.674 ms.
The retained-prefix computation benefit is preserved; fixed-size response work
is reduced. Serializer/decoder time is essentially unchanged in these observations.

Original responses use one write and one drain inside the response handler;
optimized full responses use 252 writes and 254 drains. Across the ten measured
diagnostic responses per build, observed post-write queues are
249.595–249.596 MiB original versus **1.877–1.999 MiB optimized**. All fifteen
optimized responses including warmup pass the fixed queue and write-order gates.
Cut-39 identity summed write time is 279.228→31.956 ms and summed drain time
263.051→112.426 ms. Those intervals overlap the client read wait and are **not**
additional terms in the table. The delivery interval includes buffering and
client-side assembly, so it is not a pure network-bandwidth measurement.

The CPU component control uses a deterministic full-size FP32 fixture and real
loopback, coordinator and codec. Its sender explicitly models historical outer
framing; the optimized variant calls the production bounded helper. The old
coordinator method is compiled separately after verifying that exactly the two
receipt guards distinguish it; production classes are never monkey-patched.

| CPU observed round, ms | Original | Receipt guard only | Both changes |
|---|---:|---:|---:|
| Complete loopback round trip | 1641.914 | 1476.369 | 789.678 |
| Response digest | 154.887 | 0 | 0 |
| Serialization | 283.861 | 285.870 | 281.702 |
| Outer framing +send | 841.780 | 829.226 | 143.957 |
| Decode | 218.097 | 215.337 | 213.871 |

These component observations support the two mechanisms; they are neither
model execution nor a three-variant GPU ablation. Full sender bodies and
decoded tensors are saved for every round. The independent decoder still owns
its output and survives the explicit mutation/restore probe.

The next substantial costs are the unchanged owning serializer/decoder and
remaining receive/assembly path. Any further copy removal needs its own
ownership and malformed-frame tests, full qualification and bounded timing.
Retained/recompute baselines were not changed or reacquired here. The
[earlier comparison](RESULTS_H100_PROFILE_20260910.md) remains historical evidence;
today's before/after ratios establish neither a win over improved baselines nor
the paper's application-level advantage.

## Environment, hardware, checkpoint and input identities

Runtime interpreter: `/mnt/djinn-replay/venv/bin/python`, Python **3.11.16**,
torch **2.8.0+cu128**, torchvision **0.23.0+cu128**, Transformers **4.44.2**,
NumPy **2.4.6**. The 65 resolved distributions and direct-pin reference are
recorded in `resolved_environment.json` and `environment-distributions.txt`.
This existing isolated environment was reused without dependency changes.
Plots use the separate `/mnt/djinn-replay/analysis-venv` environment.

GPU: **NVIDIA H100 80GB HBM3**, UUID
`GPU-5bc75ea5-1684-b170-75cc-24e62f75f293`, driver **580.178.04**, MIG disabled,
81,559 MiB total and 81,079 MiB free in both initial/final `nvidia-smi` queries.
CPU: Xeon Platinum 8481C, 26 logical CPUs. Host RAM: 247,000,240,128 bytes,
242,094,419,968 initially available, no swap. Initial/final artifact free disk:
249,535,090,688 /190,954,708,992 bytes, before the final small report files.

All GPU launches used the UUID-bound exclusive-host guard, common
`/tmp/djinn-resource-locks`, 900-second deadline, offline checkpoint access and
one OMP/MKL/OpenBLAS thread. The **934 guard census samples** have no foreign
GPU process; every owned process group cleaned up, with no peer termination.
GPU processes are empty after the final run. No driver/MIG setting was changed.

The inherited H100 budget is 26 GiB Text, 3 GiB Data, 2 GiB Stack, zero ring,
512 MiB host state, 38 GiB own device allocation, 4 GiB driver headroom,
64/4 GiB worker/client host memory and 32 GiB evidence per acquisition.
Across the eight runs the largest observed worker/client host peaks were
**26.248/2.286 GiB**, CUDA allocated/reserved peaks **27.467/28.186 GiB**.
The overall worker host peak is dominated by registration and did not fall
materially with the smaller transport queue. Final state entries and reserved
host state bytes are zero in every capture; clients remain GPU-free.

Checkpoint: `meta-llama/Llama-2-13b-hf`, revision
`5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1`, verified existing 10-file,
26,034,162,834-byte snapshot at
`/mnt/djinn-replay/cache/huggingface/hub/models--meta-llama--Llama-2-13b-hf/snapshots/5c31dfb671ce7cfe2d7bb7c04375e44c55e815b1`.
No download or credential access was needed. FP16 parameters, eager attention,
eval/no-grad, no KV cache, deterministic batch-one 2048-token construction are
unchanged; donor changes only the final recipient token by +1 modulo 32000.

Canonical JSON SHA256 identities:

| Input | SHA256 |
|---|---|
| Recipient IDs | `74d85f2d6a1780f30566831bbff7a5ea4ba2791ef941b895db7d59c22f60f36d` |
| Donor IDs | `84ba45ea66bb4ed9c287b2cd2d5e39052cf18084032d57fd66ea77d26270c2b8` |
| Full input object | `5eac3dc92a466fda2db16b59fe6c568ca7eaef6f9125b2b5b55c7ffac5282f56` |

Independent native references remain the sealed repeated H100 outputs at
`/mnt/djinn-replay/runs/h100_first_v2/allcuts_native`, manifest SHA256
`9ecdab56f820c0dbab71a8eb665654b89638c00a1e4161f01222213321a397c7`.
Their previously accepted `allcuts_audit` manifest is
`a08a27d678aab8c0b346a9f70b926f1d74a03694c623ece8ddd849dfd3acb72a`.
These historical captures were verified and read, never rewritten. Fresh
qualification on each frozen runtime, rather than the old admission, authorizes
the new diagnostics and clean blocks.

## Commands and evidence custody

Artifact root: **`/mnt/djinn-replay/runs/h100_response_opt_v1`**.
`commands.jsonl` contains the exact argv, cwd, start/end times and exit code of
every guarded acquisition, preparation, independent audit and comparison.
`orchestrate_gpu.py` is the completed one-shot work-order driver; it deliberately
refuses to rerun into this used artifact root. The recorded eight acquisitions
ran from 2026-09-10 02:50:48 UTC through 03:20:24 UTC; final comparison completed
at 03:22:03 UTC. No future campaign command is queued by that driver.

Each GPU command used this wrapper, with absolute paths recorded per build:

```text
/mnt/djinn-replay/venv/bin/python -B REPO/OSDI_Evaluation/resubmission_pilot/run_guarded.py
  --log ROOT/NAME.guard.log --lock-dir /tmp/djinn-resource-locks
  --hf-hub-cache /mnt/djinn-replay/cache/huggingface/hub
  --gpu-uuid GPU-5bc75ea5-1684-b170-75cc-24e62f75f293
  --exclusive-host --timeout 900 --
  /mnt/djinn-replay/venv/bin/python -B -m MODULE
  --spec ABSOLUTE_SPEC --out ROOT/NAME --i-have-gpu-approval
```

For qualifications and clean blocks, `MODULE` is
`OSDI_Evaluation.resubmission_replay.whitebox_13b_timing.run`, with `--arm djinn`;
pilot blocks additionally pass the matching fresh `_audit/admission.json` via
`--qualification`. Diagnostics use
`OSDI_Evaluation.resubmission_replay.h100_response_optimization.run` and the
explicit variant specification. Reduction uses the existing timing `audit single`
or the new diagnostic `audit`, with CUDA hidden, `-B`, exact capture/guard and a
fresh output directory. The final comparator command is recorded in
`commands.jsonl`; it consumes audits in A1/B1/B2/A2 order.

| Artifact | Contents |
|---|---|
| `frozen_builds.json` | Exact heads, branches, identical diagnostic-file hashes, complete cross-build diff |
| `preflight.json`, `postflight.json`, `resolved_environment.json` | Actual host/GPU/environment observations |
| `focused-final-command.json`, `focused-final.log`, `focused-final.xml` | Exact selected runtime/replay tests and outcomes |
| `diagnostic-tests-command.json`, `diagnostic-tests.log`, `diagnostic-tests.xml` | New diagnostic tests and outcomes |
| `smoke-original.log`, `smoke-candidate.log` | Clean committed checkout smoke results |
| `cpu_commands.jsonl`, `cpu_{original,digest_only,bounded_response}/` | Full component commands, six frames and decoded outputs, source/ownership/cleanup evidence |
| `qualify_{original,candidate}/`, matching `_audit/` | Fresh qualified source inventories, 60 complete tensors, physical histories and admissions |
| `trace_{original,candidate}/`, matching `_audit/` | Thirty complete tensors, aligned host traces and 46-gate reductions |
| `pilot_{A1,B1,B2,A2}/`, matching `_audit/` | 120 complete tensors and independently accepted clean histories |
| `NAME.guard.{log,status.json,census.jsonl}` | Exclusive launch, process history and cleanup |
| `comparison/` | Sealed independent four-block comparison and accepted input manifests |
| `resources_and_manifests.json` | All eight acquisition manifest hashes, resource peaks, census counts and cleanup |
| `analyze.py`, `descriptive_analysis.json`, `clean_episode_comparison.csv` | Metadata-only derivation; every diagnostic partition sums back to its complete application time |
| `plot_results.py`, `figures/` | Reproducible PNG/SVG exports; figures are also committed with this report |

The eight GPU acquisitions contain 55,050,240,000 tensor payload bytes. CPU
component frames and owning outputs add about 3 GiB. Source snapshots, logs,
manifests and reader outputs remain alongside their respective captures. Each
acquisition/audit/comparison is independently sealed; the outer closure manifest
and the [custody pointer](H100_RESPONSE_OPT_CUSTODY_20260910.json) identify the
entire new artifact root.
No manuscript, integration branch, historical receipt or remote ref was changed.
