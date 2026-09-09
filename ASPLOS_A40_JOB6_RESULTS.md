# A40 Job 6 evidence rebuild

Date: 2026-08-11 UTC.  Platform: one NVIDIA A40.  New Job 6 measurements use
the prospective protocol in `experiments/asplos_a40_job6_protocol_v1.md`.
Nothing in this report reuses A100 thresholds or the old crash-filtered sweep.

## Verdict

The narrow GPU-free tensor-runtime thesis has reproducible A40 evidence.  The
broader weight-streaming/resident-fraction thesis does not: its supposed
GPT-2-XL ring-buffer arm was not on the execution path.  Consequently there is
no A40 resident-fraction phase diagram and no reactive-paging system result.
Do not publish the old ring-buffer timing, nominal resident fraction, or
Discard-policy simulation as a system comparison.

The defensible paper is therefore the narrow one: CPU-only tensor clients,
below-serving-API applications, exact explicit-state parking, and a corrected
bounded fleet envelope.  Weight streaming, reactive paging, automatic
lifecycle, and Stack remain unsupported/inactive evidence gaps.

## 1. CPU-only client isolation, footprint, and cold start

The offline footprint artifact compares the actual restored A40 environments,
counting unique-inode logical bytes below each environment's site-packages:

| environment | bytes | GiB |
|---|---:|---:|
| CPU-only client | 1,047,279,528 | 0.975 |
| CUDA/server | 7,066,923,082 | 6.582 |

The measured server/client installed-footprint ratio is **6.748x**.  This is
not the old 21x claim and is not a wheel-download estimate.  The client used
PyTorch `2.8.0+cpu`, saw zero CUDA devices, and imported zero `djinn.server`
modules.  Artifact:
`artifacts/asplos/a40_job6_client_footprint_20260811_31ba3f0`.

For pinned `openai-community/gpt2-xl` revision
`15ea56dee5df4983c59b2538573817e1667135e2`, all 20 prospectively declared
fresh-process cold-start trials completed under the 120-second SLO:

| process-entry to first completed forward | result |
|---|---:|
| median | 1,220.454 ms |
| interpolated p95 | 1,236.559 ms |
| minimum / maximum | 1,201.437 / 1,257.106 ms |
| successes | 20/20 |
| exact 95% Clopper-Pearson interval | [0.8316, 1.0000] |

The median breakdown was 995.025 ms import, 149.970 ms connect, 3.689 ms ghost
creation, and 71.026 ms first operation.  Every process used the CPU-only wheel,
saw zero CUDA devices, created a ghost model, and imported no server modules.
The one-time warm-anchor registration was 8.2 seconds and is context only, not a
matched GPU-worker cold-start baseline.  Artifact:
`artifacts/asplos/a40_job6_coldstart_gpt2xl_t20_20260811_31ba3f0`.

## 2, 3, and 5. Corrected existing evidence

- Application equivalence and integration burden: Job 5 supports activation
  intervention and streaming explicit state, while CLIP fails closed.  See
  `ASPLOS_A40_JOB5_RESULTS.md` and its sealed artifacts.
- Explicit-state parking/restoration and failure cleanup: the corrected M0/Job 4
  gates and Job 5 state artifact cover the declared contract.
- Sustained trace-driven fleet: Job 2 v7 passed 20/20 fresh-worker N=34 trials,
  with 7,480/7,480 exact checkpoint signatures and zero cleanup failures.  See
  `ASPLOS_A40_JOB2_RESULTS.md`.  N=34 is supported, not claimed maximal.

## 4. Resident-fraction phase diagram: unsupported

The hardened one-token GPT-2-XL path audit rejected the old ring-buffer oracle:

| binding census | observed |
|---|---:|
| expected resident parameters | 104 |
| expected streamed parameters | 477 |
| resident parameters actually bound to ring | 0 |
| streamed parameters replaced by placeholders | 0 |
| missing tied alias | `lm_head.weight` |

The nominal 27.6% arm still matched the resident token and logits exactly, but
only because the ordinary full model remained resident.  Token equivalence is
therefore not evidence that streaming executed.  The artifact is intentionally
sealed failed:
`artifacts/asplos/a40_job6_ring_path_audit_gpt2xl_20260811_c3a651e`.

Because the frozen protocol permits a fraction only when enforcement and bytes
moved are verified on-path, the 100/75/50/25/0% cells are unsupported.  No
throughput, latency, or confidence interval is reported for them.

## 6. Strong explicit-state baselines

Five fresh-worker trials compared the same 64 MiB, five-round application in
three exact-output arms.  Every arm in every trial was correct and all artifacts
passed strict checksum verification and cleanup.

| arm | median of trial median restore | median of trial median resume | median wall | idle state resident | client-visible bytes |
|---|---:|---:|---:|---:|---:|
| resident | 0.003 ms | 459.648 ms | 15.232 s | 64 MiB | 64 MiB |
| Djinn explicit park | 12.739 ms | 450.420 ms | 14.797 s | 0 MiB | 64 MiB |
| explicit client offload/re-upload | 684.536 ms | 1,128.583 ms | 21.853 s | 0 MiB | 704 MiB |

The reliable comparison is the restore path and bytes, not the small noisy
resident-versus-Djinn total-resume difference.  Djinn reclaimed the same 64 MiB
as explicit client offload without the repeated application-level transfer.
Artifacts:
`artifacts/asplos/a40_job6_state_baselines_t00_20260811_c3a651e` through `t04`.

No reactive-paging runtime was verified on the same execution path.  The LRU
code reached by the ring-buffer subsystem cannot serve as a baseline because
that subsystem failed the binding audit.  A completion/application RPC is not
an equivalent baseline for activation intervention or lazy explicit-state
tensor operations.  Both gaps are reported as unsupported, not assigned
synthetic performance.

## 7. Causal ablation

The only admissible current ablation is phase-directed explicit-state parking.
Across the five paired application trials, toggling parking changed idle state
residency from 64 MiB to 0 MiB and introduced a 12.739 ms median restore.  This
proves the phase signal controls that measured state path.  It does not prove an
end-to-end throughput advantage; computation dominates this small application.

Lazy-output materialization and worker-resident Text reuse are exercised by
correctness workloads but have no prospective paired A40 ablation here.  Stack
and automatic lifecycle are inactive and receive no performance claim.

## Acceptance and reproducibility

After the ring-oracle hardening, the exact non-GPU suite passed **642 tests**
with 21 deselected in
`artifacts/asplos/a40_job6_cpu_acceptance_20260811_c3a651e`.  The primary Job 6
artifacts are exclusive-created, immutable, checksum-sealed, revision-pinned,
and record locks, environment, GPU/process census, timestamps, and cleanup.
The additional-worktrees transfer archive and sidecar independently verified,
its Git bundle verified complete, and both recovered worktrees match their
recorded branches and dirty-status manifests exactly.

## Stop/go decision

Go only for the narrowed submission centered on the GPU-free tensor boundary,
the two supported below-serving-API applications, explicit-state semantics, and
the conservative N=34 fleet envelope.  Stop all resident-fraction, reactive
paging, InferCept, and weight-streaming performance claims until a fresh
correctness gate proves complete parameter binding, exact outputs at every
checkpoint, measured transfer bytes, and clean repeated trials.
