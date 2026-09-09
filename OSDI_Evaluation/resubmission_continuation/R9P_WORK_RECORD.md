# R9-P — bounded validity repair and application-value decision

2026-09-08. **P0's scoped repairs are implemented and tested. P1/P2 close both
candidate cards with no consequential candidate selected. P3/P4 are NOT SELECTED;
P5 remains deferred. Overall research disposition: NARROW.**

The result is a safer artifact and a bounded negative research decision, not a
new strong resubmission core. We did not treat completion of engineering gates
as scientific acceptance or open another application/placement sweep.

## Scope, ownership, and evidence

Owner instruction: execute the current plan and use parallel agents where useful.
Worktree: `/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/Djinn_asplos`.
HEAD remains `3d4e6b7fb740779758253cd46df1bd323e3ab11d`; HEAD alone does not identify
this dirty build. No applicable `AGENTS.md` was found in the inspected ancestor
and affected source directories. Interpreter: `../.venv-a40-py311/bin/python`,
Python 3.11.0, torch 2.8.0+cu128. No installations, downloads, cloud use or commits.

Before edits, `20260908_r9p_head_before_v1` copied the actual selected runtime,
packet sources (including untracked files), plan, tracked patch and worktree
status, and ran the original head test file. All capture names here are under
`artifacts/resubmission/`. The two runtime edits are `head_continuation.py` and
`hybrid_executor.py`; unrelated code was not intentionally changed. Final
preservation checks and backup receipt are recorded by `close_r9p.py`.

Three parallel read-only assignments traced white-box applications/incumbents,
compiler-selective adaptation, and ordinary exception fencing. The main agent
checked the load-bearing source claims and relevant raw records, implemented the
repairs, and acquired/reduced the new tests. Reviewer agreement is not evidence
of experimental correctness or publication acceptance.

## P0 — repaired allocation-site coverage

The fixed head-patch hook cloned its actual `c_proj` input without the admission
check already used by the growing schedule. It now computes that input's byte
size and invokes `device_allocation_preflight(..., phase='continuation_head_patch')`
around the clone. It preserves the existing borrow, immutable original, hook
removal, execution-region and cleanup boundaries.

The new tests execute the actual hook, allow initial working copies, and then
either permit or refuse the patch allocation. A spy observes cloning of that
exact input inside the correctly sized guard. They check no clone on refusal,
removed hooks, released borrows, unchanged originals, valid subsequent reuse,
and final release. The observer deliberately retains a tensor: this is not a
physical reclamation measurement or total-workspace admission proof.

| Captured execution | Result |
|---|---|
| `head_before_v1` | Original file: 23 passed |
| `head_red_v1` | New fixed tests: 2 fail; existing guarded growing controls: 2 pass |
| `head_green_v1` | Repaired file: 27 passed |

These shorthand names have prefix `20260908_r9p_`. The red/green test source is
identical; the runtime delta is just the added size calculation and guard. This
is an executed missing-guard control, not proof of completeness over all possible
mutations. GPU overhead from this additional preflight is **unmeasured**.

## P0 — ordinary failure fence, including a physical CUDA witness

Ordinary forward/generation errors were not covered by the continuation-only
wait in `HybridExecutor.execute_with_lazy_outputs`. The outer public execution
guard releases a mutex; neither it nor reservation telemetry supplies a missing
CUDA fence. A Python error inside a streamed module skips its ordinary posthook,
so its slot's completion event can remain stale. The next request's prefetch
stream can overwrite weights while the old compute stream still reads them.

The repair moves the existing completion-event/compute-stream wait outside the
continuation-only condition. Capture rollback stays conditional and follows the
wait. The success path is unchanged. This is bounded blocking cleanup on errors,
not a speedup or general CUDA recovery mechanism.

`test_hybrid_failure_fence.py` drives the real executor, production generation
loop, GPU guard, module propagation and ring posthook with CPU stream/event
doubles. It covers forward/generation exceptions and cancellation, failed
materialization, failed event recording, cancellation at the recorded-event
wait, and a pre-execution refusal that must not drain an unused stream.

- `fence_red_v1`: preserved harness mistake—three posthook cases lacked a stub
  ring registration. Those three failures were not counted as defect evidence.
- `fence_red_v2`: corrected harness; all seven issued-work cases fail for the
  missing wait, and the pre-execution control passes.
- `fence_green_v1`: all eight pass on the repaired runtime.

The frozen [P0 qualification protocol](r9p_protocol.json) then selected one small
A40 test, not a P4 application pilot. A four-layer model uses distinct weights
1/2/3/4, a 524,288-byte ring, one resident block and one slot shared by three
streamed blocks. A fails at layer 2 after enqueuing a delayed weight read into a
preallocated witness, before its ring completion posthook. B then runs a normal
full pass through the actual ring/hooks/streamer/executor and execution guard.

| Predeclared arm order | Read pending after A releases guard | Witness after B (required value 3) |
|---|---|---:|
| Pre-fix method control | Yes | 2 — overwritten |
| Current method | No | 3 |
| Current method | No | 3 |
| Pre-fix method control | Yes | 2 — overwritten |

All four subsequent requests return the expected constant-sum smoke output.
That sum is not a general ring oracle; the failed-read witness is what
discriminates the lifetime defect. The changed read belongs to the failed
request, not an observed incorrect successful application response. The old method is compiled from the preserved
pre-fix source into the otherwise current environment: **negative-control
transplant, not historical-build replay**. No worktree mutation or reroll was
used. One exclusive monitored GPU launch completed with no foreign process and
an empty final GPU census.

Evidence: `20260908_r9p_gpu_fence_v1`, launch logs in
`20260908_r9p_gpu_launch_v1`. Independent `r9p_audit.py` re-loads all four saved
witness tensors and derives the expected values from the frozen fixture rather
than trusting producer PASS flags/expected tensors. Its five executed mutations
change the current witness, legacy witness, completion observation, arm presence,
or next output; all reject. Reduction: `20260908_r9p_gpu_audit_v1`.
The audit's stricter legacy-value check corroborates the observed next-slot
occupant (2); the prospective negative required a changed read, not that exact
universal failure value.

**Limits:** tiny in-process actual CUDA test with a stub VMU telemetry/reset
object, not real-client/public-server qualification. It does not establish that
an earlier successful paper/campaign run was corrupt. Failures during placement
before execution-stream selection, synchronization itself failing, arbitrary
external streams, and the separate unguarded batch endpoint are not qualified.
The fixed head allocation-site refusal is CPU-qualified, not a new GPU OOM
experiment. Affected public paths need requalification before new claim-bearing
measurements; no such measurement was selected here.

Final focused per-file checks: **144 passed, 2 explicitly skipped real-weight
EOS tests**—head 27, growing 17, runtime continuation 36, guard cancellation 10,
new failure fence 8, generation boundary 30, EOS 14, KV residency 2. The new fence
file followed by runtime/head/guard victims passes 81 tests; each victim also
passes alone. These are not summed as independent coverage. Only head and runtime
continuation have fresh pre-edit per-file baselines in this packet. No
whole-repository no-regression claim follows.

## P1 card A — existing adaptive white-box head analysis

**Proposed useful outcome:** select a small intervention restoring IOI behavior,
using the existing GPT-2 fp32/eager configuration and 0.05-nat resolution.
The static application has qualified held-out task value. The existing adaptive
variant is a concrete outcome-dependent change, but closes at its three-head cap
with 77.42% recovery, below its frozen 90% target. Do not lower that target or
reinterpret the static task's different success rule.

**Logic trace, both systems:** capture a clean donor and recipient; execute a
legal fixed/growing intervention batch; reduce scores; select the next head;
evaluate a new joint batch; deliver results and close. The complete controller
in `adaptive_probe.py` can run inside either worker. New joint scores are real
dependencies, but not mandatory client interaction or idleness. A genuinely
external new patch needs another request on both systems; both already support
retaining compatible immutable originals.

In the actual static service (`head_service.py`), each case closes **before**
the cross-case selection at 24 development cases. That barrier carries scores
and head indices, not activation handles. Parking occurs in the qualification
branch, not the timed application. `fused_probe.py` supplies the already qualified
development-only no-deep-persistence alternative; no complete fused-service
performance claim is inferred from it.

**Minimal-state alternatives:** selected prefixes/donors; fused development maps;
pruning; fixed/growing batching; token inputs plus charged recomputation;
authoritative CPU originals with selective restoration. Actual NN implementations
are in `head_nnsight_backend.py`, `wavefront_nnsight.py`, and
`residency_nnsight_backend.py`, with a composed local socket wrapper—not claims
about unmodified hosted NDIF.

The reviewer hash-checked and CPU-loaded 24 R9-K payload files: donors plus one
initial prefix total **1,880,064 B**; donors plus all prefixes **12,828,672 B**.
Those are sufficient payload strategies, not necessary lower bounds. Actual
recipient geometry is `[1,13/14,768]`. Twenty R9-L result records checked against
their manifests have maximum live allocation **702,419,968 B** under 4 GiB and
no timed parking. Existing growing Djinn/NN latency GM remains **1.229959**, not
a fresh measurement or a reliable Djinn advantage.

The separate R9-N cost cell has **229,826 B** of private donor/recipient state;
its three suffixes stream zero weight bytes, while its three full calls each
stream 18,499,676,160 B. It cannot be combined with another experiment into
useful oversized head-analysis capacity. The root rechecked these raw fields.

**Resource conflict / attainable benefit:** no concrete useful competitor and
task-required coexistence exceeds the selected budget. All necessary retain,
batch and region information is legal for both arms. More sessions/variable cuts
alone preserve the fixed-tail frequency argument under its declared assumptions.
Djinn currently drops clean host backing on restore and copies it again on park;
a CPU-shadow incumbent need not. Optimizing that is plausible and portable, but
these fixtures supply no consequential benefit prediction warranting a prototype.

**Losing condition met:** the later barrier reduces to scores/indices or the
small sufficient state fits comfortably and the capable worker can apply the
same policy. **NO_CONSEQUENTIAL_CANDIDATE / CLOSE_CANDIDATE**, scoped to this family
and these inspected instances—not an impossibility theorem.

## P1 card B — existing compiler-selective domain adaptation

**Proposed useful outcome:** independent per-domain BatchNorm statistics and
small-head updates over a shared frozen Wide-ResNet trunk. Later input batches
legitimately require later executions on both arms. The current B4 construction
uses random weights, synthetic shifted batches and train-mode BN. Its measured
endpoint is isolated-state agreement, not improved held-out classification.
In train mode current minibatch statistics normalize the output; a later eval
would make stored running statistics useful to predictions. The head can already
be load-bearing. Adding eval would not itself differentiate the private set.

**Actual Djinn trace:** export/decompose; derive mutated/trainable storage plus
alias closure; deploy shared R; adopt per-owner active/inactive D; copy active
to inactive; snapshot R; execute/update; byte-check R; publish and exchange D;
retain graph-owned state until release. Generic persistent-store `IO_WAIT` does
not migrate those graph buffers. See `compiler_selective_capsule.py`,
`tensor_process_runtime.py`, and `storage_graph_m0.py`.

**Actual competent alternative:** `experiments/tp/equal_information_explicit.py`
selects all `named_buffers()` plus trainable parameters, shares R, preserves
active/inactive D, runs native updates and exchanges the private images. Its
minimal partition does not consume Djinn's effect certificate.

| Quantity | Derived Djinn | All-buffer worker |
|---|---:|---:|
| Private names | 314 | 314 |
| D | 634,216 B | 634,216 B |
| R | 499,350,784 B | 499,350,784 B |
| D saving | **0 B** | — |

Raw census/isolation/capacity JSON under `artifacts/asplos/tp_ei_all_buffers_20260821`
agrees: at N=1/8/16 both unique-state curves are respectively 500,619,216 /
509,498,240 / 519,645,696 B. Root checked the raw partition/isolation fields;
reviewer independently checked all three curves. These are preserved **unsealed
development records**, not newly sealed historical paper results.

Djinn additionally clones shared R for live byte-integrity enforcement. At N=112,
`R+2ND` is 641,415,168 B; adding just that snapshot yields 1,140,765,952 B before
other execution allocations. This is a source-derived subtotal, not a measured
peak. The existing explicit worker does not implement every enforcement guarantee:
give both the byte-check contract, or compare the named trusted operation. Neither
choice changes the zero-byte D difference. Do not remove R validation casually.

**Losing condition met:** A pauses, B updates, A returns; both retain the same
sufficient state and share the same trunk. More tenants do not separate their
state curves. The admitted effect census supplies two equal-set rows and one
38,560-B difference, not a consequential replacement candidate; refusals are not
hidden positive cases. **NO_CONSEQUENTIAL_CANDIDATE / CLOSE_CANDIDATE.** Keep the
compiler path as bounded architecture/correctness coverage; no compiler-parking
integration, functional trust-contract change or model hunt is selected.

## P2 — scientific decision, not another engineering queue

Neither card identifies the new task-required conflict needed to select P3/P4.
P2 therefore closes the two candidates; there is no new timing threshold, SLO,
prototype, comparative pilot or H100/L4 campaign. The P0 JSON is explicitly a
validity qualification, not an application-selection protocol.

Baseline fairness remains crucial. Giving the incumbent ordinary workload facts,
selected regions and legal batching is fair. If a future **novel policy** is the
contribution, an incumbent enhanced with that policy is a portability/attribution
arm, not the sole evidence that the policy has no value. This screen found no
such consequential new policy; it did not require proof that no incumbent could
ever implement an idea.

Primary prior-art checks remain consistent with that decision: NNsight explicitly
demonstrates sessions, selected capture, batching and skipping for head patching
([official guide](https://nnsight.net/blog/2026/04/30/how-to-make-your-ndif-experiment-130x-faster/)).
Generic agent KV placement is already the subject of
[TokenCake](https://arxiv.org/abs/2510.18586) and
[MORI](https://arxiv.org/abs/2606.00866); these are not interchangeable with tensor
interventions or compiler-derived mutation state. No universal equivalence or
publication prediction follows from citing them.

**Next decision:** retain the qualified artifact and fixes, preserve negative
evidence, and pause expansion of these two bets. A stronger submission needs a
new explicitly selected consequential proposition or evidence of material
comparative abstraction value—not just more optimization, state counts, or a
cloud replay. A narrower descriptive objective is a separate scientific choice,
not a strong-paper acceptance silently inferred from this packet. If future
claim-bearing execution is selected, start with affected public-path qualification.
