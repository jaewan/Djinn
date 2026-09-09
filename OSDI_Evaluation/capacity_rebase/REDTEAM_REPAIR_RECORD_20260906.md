# Red-team repair packet — 2026-09-06

Status: bounded repair/verification packet completed. This is not a new C2
application selection, performance campaign, or claim of submission readiness.
The owner requested implementation following the read-only red-team assessment.
No commits or external correspondence are authorized by this packet.

## Scope and decisions made before implementation

1. Repair reproduced fail-open weight streaming; preserve normal numerical work.
2. Refuse unsafe streamed checkpoint exports and unsupported generation options.
3. Correct model-memory accounting without reusing potentially live views.
4. Refuse unsupported ring retirement before losing cache metadata.
5. Prevent parking from publishing a successful move while borrowers pin storage.
6. Recover unused allocator cache only under pressure, then inspect driver-free
   bytes again. Never add reserved-minus-allocated as guaranteed capacity.
7. Price explicit-state copies and activation capture/patch temporaries at their
   allocation sites. Do not describe this as a complete model-workspace bound.
8. Qualify CPU, focused GPU, and relevant public paths separately; no speedup
   follows from passing these checks.

Baseline: HEAD `3d4e6b7` plus the pre-existing dirty tree. Selected original files
were copied before editing to `/tmp/djinn_redteam_baseline_iK40cJKG/`. This is a
temporary recovery copy, not independent evidence backup. Final evidence is
under `artifacts/resubmission/20260906_redteam_repairs/`.

## Concrete changes and limits

| Finding | Repair | Remaining limit |
|---|---|---|
| Missing backing/fallback returned and ran stale parameters | Typed `RING_PREFETCH_FAILED`; validate host backing/slot bounds before mutation and check slot ownership before binding | Fault cases tested are not exhaustive; arbitrary concurrent forwards remain unsupported |
| `state_dict()` exposed overwritten staging slots | Permanent pre-export refusal on streamed model/submodules, including after execution-hook removal | Not a checkpoint reconstruction API; direct parameter inspection is still outside the supported contract |
| Transport accepted nucleus/beam settings that the loop ignored | Refuse non-default `top_p` / `num_beams` before forward | No nucleus/beam implementation; qualified greedy and existing temperature/top-k paths remain |
| Slab statistics called unretired storage free | `free_bytes` uses bump ownership plus reserved tail; expose `owned_bytes`, `bump_allocated_bytes`, `reserved_tail_bytes`, `reclamation_supported=False`; VMU aggregate uses ownership | Safe model turnover is still absent; no recycled slab regions |
| Cache unregister stranded shared ring registration | Refuse ring-backed unregister/clear before any cache mutation | Restart required to change the exclusive streamed checkpoint; not a multi-model lifecycle implementation |
| Park while borrowed reported moved bytes without reclaiming the borrowed allocation | Refuse active borrows/release; drain finished borrowers' specific CUDA events before copying; failed events preserve device state | Borrowers must obey the context lifetime; arbitrary escaped references and overlapping writes are not comprehensively accounted |
| Driver-free check ignored reclaimable cache | One pressure-triggered `empty_cache`, followed by actual driver-free recheck; no flush when sufficient headroom | Cached fragments/graph pools need not be releasable; this is not an allocation guarantee or a new concurrency policy |
| Implicit restore/capture/patch lacked local byte checks | Common allocation-site preflight, contiguous single-copy snapshots, capture slice+snapshot and patch clone+slice budgets | Unknown forward workspace, index/kernel temporaries and combined host quotas remain unbounded by this check |

## Verification discipline

The initial ring/option baseline run had a test import error, not a scientific
failure result. After making the test self-contained, an attempted in-memory
baseline overlay imported a new hook against an old streamer and also failed
before tests. The corrected overlay preloaded dependencies, then loaded the
preserved baseline modules without changing the shared tree: **14 failures,
2 passing controls, 8 CUDA skips**, discriminating the targeted old behavior.

The lifetime tests ran before their repairs: **6 failures**. Pressure tests ran
before their repair: **3 failures, 2 passes, 1 CUDA skip**. These are observed
before/after discrimination, not a claim that every invariant is mutation-tested.

First combined checks after repairs:

- CPU focused suite: **196 passed / 26 skipped**; skips include CUDA and gated
  real-weight cases. This is not a full-repository regression statement.
- Locked A40 focused suite: **69 passed**, including ring fault refusal, real
  allocator pressure recovery, 16-MiB live-allocation reclamation, and streamed
  activation composition against an independent resident GPU hook reference.
- No latency or useful-capacity claim is attached to these tests.

Additional GPU discovery: a store configured with `device="cuda"` could retain
the caller's storage because `cuda != cuda:0`, while `.to("cuda")` could be a
no-op. Both contiguous and transposed mutation tests failed before resolving
the destination index before the clone/copy decision; both now pass. This is
not a finding from the frozen OPT-30B timing campaign.

Final focused reruns: **196 CPU passes / 26 skips**, **71 GPU-visible focused
passes** (the latter includes CPU controls; it does not mean 71 GPU kernels).
The sets overlap and must not be added into a unique-test total.

The independent related-file CPU audit selected 44 files: 39 exited successfully,
four were entirely GPU-deselected, and one historical frozen-source probe file
had seven failures. All seven refused the same frozen hash gate before executing
their probes. Running that gate against the preserved starting bytes produced
the identical five mismatched paths. No frozen hash or test was changed to
make it green. This is not a full-repository no-regression certification.
The per-file logs contain 404 passing cases in total; these overlap the focused
sets above. Full stdout and file-level exit codes were retained, not just tails.

Public generation (`wire_generation/`): eight unsupported mask/position/option
requests were refused over the actual client/worker path, bracketed by two
successful greedy requests with equal IDs. The option cases include falsy
`top_p=0.0` and `num_beams=0`, so the wire cannot silently drop them and pass.

Public activation (`public_activation/`): pinned DistilGPT-2, GPU-free client,
real A40 worker. Capture and identity substitution had zero maximum logit delta;
nontrivial patch maximum error versus the independent fp32 reference was
0.071358, within the existing declared fp16 tolerance, with equal top-5 IDs.
The patch differed from unpatched output by 19.875. The foreign-session attempt
was refused and the handle closed. Caveats: no parking in this wire harness,
no oversized model, diagnostic activation readback is present (do not claim no
activation bytes ever leave this entire harness), and the foreign session was
non-live (not a qualification of every live-foreign-owner case).

The small GPU streamed composition and physical 16-MiB reclamation tests are
separate from that public activation run. Their successes cannot be combined
into a claim that an oversized public activation lifecycle was exercised.

Reproduction uses the pinned interpreter
`../.venv-a40-py311/bin/python`, `PYTHONDONTWRITEBYTECODE=1`, and
`pytest -q -p no:cacheprovider`. CPU invocations set `CUDA_VISIBLE_DEVICES=''`.
GPU invocations hold `/tmp/djinn-resource-locks/host-performance.lock` shared
and `/tmp/djinn-resource-locks/gpu0.lock` exclusive, with idle-device preflight.
The six new test files are `test_ring_failure_contract.py`,
`test_generation_option_refusal.py`, `test_redteam_memory_lifetimes.py`,
`test_redteam_admission.py`, `test_activation_allocation_preflight.py`, and
`test_redteam_gpu_state_lifecycle.py`. `related_per_file.log` enumerates all
44 independently invoked files and their return codes; its selection was `rg`
over direct references to the changed classes/functions, not the whole suite.
`final_source/` preserves the actual selected tests and changed production files.

Wire invocations (under the same locks, from the repository root):

```bash
python OSDI_Evaluation/capacity_rebase/generation_scope_wire_probe.py \
  --out artifacts/resubmission/20260906_redteam_repairs/wire_generation
python scripts/asplos_m0_activation_patching.py --server-cuda 0 \
  --report artifacts/resubmission/20260906_redteam_repairs/public_activation
python OSDI_Evaluation/capacity_rebase/ring_layout_pilot.py \
  --out artifacts/resubmission/20260906_redteam_repairs/opt30b_correctness \
  --slots 2 --sizing exact --warm-calls 1 --ring-gib 34 \
  --reference artifacts/resubmission/20260906_closure/mem30b_reuse/reference.json
```

Use new output directories when reproducing; do not overwrite these captures.

Final OPT-30B public correctness verification (`opt30b_correctness/`) passed on
the repaired build: full last-position logits exactly matched the preserved
independent offloaded reference; both eight-token calls matched all reference
IDs and closed their sessions. Actual transfer accounting was 27,853,557,760
weight bytes per pass, using two exact-sized slots in the VMU Text tail.
The capture completed at 2026-09-06T13:27:15Z with zero source-drift entries and
303 GPU-process observations; no contamination flag was set. Startup and copy
initialization are not decode timing. One warm call is not a new latency study;
no ratio against FlexGen is calculated from it.

Historical N-CAP/N-MEM captures remain evidence for their captured source, not
this build. All recorded GPU runs acquired the shared host-performance and
exclusive GPU locks. The GPU had no remaining compute contexts after the final
capture. No comparative performance campaign was rerun.

Custody: baseline copies, failed attempts, full test logs, final source files,
and public captures are retained together. The packet's `SHA256SUMS` inventories
its files and is verified after capture. This remains local, uncommitted evidence,
not independent-storage replication. No user files were deleted and no commits
were made. A repository-wide whitespace check found existing trailing whitespace
in `experiments/asplos_osdi_salvage_inventory_v1.md`; the targeted changed-file
check passed, and that unrelated document was left untouched.

## Research acceptance: unchanged, but more precise

The kernel-level intuition remains: useful state lifetime, device residency,
and execution-job lifetime need not coincide. Saving tensors or moving them to
CPU is not novel. The open question is whether a reusable boundary produces a
valuable outcome or materially reduces equivalent implementation obligations.

C1 is stronger only in the tested fault/operation envelope. C2 still has no
qualified application instance. C3 has real infrastructure reuse and composition,
but no equivalent-task integration-cost or service-outcome comparison.

The scientific owner has been asked for an actual workflow, trace, or script
showing useful state across requests and competing demand. No idle distribution,
task success rule, SLO, state size, or beneficial traffic pattern was invented.

If that input is supplied, compare only the required operation, allowing the
baseline CPU state, minimal retained slices, equivalent placement information,
and bundled execution when the task permits it. Record task quality, useful
completion rate under declared budgets, latency, and integration/maintenance
obligations. A shared actor's programmability is not a proof against novelty;
API syntax and two examples are not a proof for it.

Do not open another ring-optimization or generic-state-manager campaign to
replace that missing research decision. True model retirement requires an
explicit lease/view/device-event design; making metadata disappear is not it.
