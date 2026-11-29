# Reproduction and qualification

Start with [current status](docs/DJINN_CURRENT_STATUS.md), the [implementation plan](docs/DJINN_IMPLEMENTATION_PLAN.md) and [deployment contracts](docs/CONSOLIDATED_PROFILES_20260922.md). Only current user instructions select work. Historical experiment protocols and master plans are evidence, not an active queue.

## Bounded workflow source study

The [workflow packet](/home/anna_yoon/Djinn_transactional_private/20261102_workflow_decision/DECISION.json)
records a one-candidate source/control stop. `WORKFLOW_FREEZE.json` fixes the
published image-similarity recipe and separates optional guide examples from
the core workflow. `SOURCE_VALIDATION.json` binds the fetched files and source
references. FiftyOne `b91cc2c` requires Brain >=0.25.0,<0.26; the compatible source
is Brain v0.25.0 `dc50ec1`. An initially fetched incompatible Brain main remains
preserved and excluded as a supported pair. This checks declared package metadata,
not an installed environment.

`candidate_audit/APP_AND_GATE_CLARIFICATIONS.json` and
`control_audit/CROSS_EXAM_CLARIFICATION.json` are authoritative addenda to the
preserved original reports. `review/REDTEAM_FINAL_ADJUDICATION.json` accepts the
limited source stop. `native/NATIVE_TRACE_DECISION.json` explicitly records that
no native app, CPU probe or GPU trace was run. There are no new application
performance, physical occupancy or output-conformance results to reproduce;
source integrity checks are not CPU/CUDA qualification tests. No dependency
installation is needed to inspect these records. Existing runtime qualification
and frozen experiments remain separate.

## Startup resource repair qualification

The [repair packet](/home/anna_yoon/Djinn_transactional_private/20261101_startup_resource/REVIEW.md)
preserves the baseline export, candidate diff, source seals, raw output identities,
process receipts and independent reviews. `hardware_v2/PLAN.json` describes the
actual production supervisor/worker and two CPU-build client topology. The fixed
baseline/candidate/candidate/baseline A40 campaign passed all four cycles and 140
full 1-MiB outputs; its timing observations are descriptive only.

`SOURCE_SEAL_V2.json` binds both runtime trees, launchers and the exact process
monitor. `results/cpu_v2/RESULT.json` is the two-arm CPU rehearsal and
`results/a40_v2/RESULT.json` is the device result. `REDUCTION.json` retains every
measured lifecycle duration and allocator observation. The original `hardware/`,
`SOURCE_SEAL.json` and failed `results/cpu/` remain unchanged: its launcher rejected
the child's intended CPU because it inherited its parent's scheduling mask. The
v2 subprocess regression verifies that each role can select its fixed CPU through
the kernel. No GPU acquisition was retried.

For current CPU checks, use the pinned CPU interpreter with managed imports,
`CUDA_VISIBLE_DEVICES=''`, `PYTHONPATH` set to this checkout, and run
`python -B scripts/run_qualification.py server-cpu`. The roster includes the
19 startup/cleanup regression cases. Exact affected-suite arguments, including
explicit hardware deselections, are in `candidate/CPU_VALIDATION_FINAL.json`.
Use fresh output paths; frozen result directories must never be overwritten.

## Preserved bounded C2/C3 execution

The [decision packet](/home/anna_yoon/Djinn_transactional_private/20261101_c2_c3/DECISION.json) records the completed four-step sequence and its
prespecified stop. New source is in
`/home/anna_yoon/Djinn_transactional_private/20261101_c2_c3/`, source seal
`0618390f5d37eb705ed64fe00ea5b1775bbc067082514e6daa04a4c2ddd33f24`.
The private F7 runtime and qualified Cstar backend are unchanged; new clean
launchers remove conformance diagnostics from timing and retain the original
native CPU replay after t1. Source records preserve the new launchers separately
from the prior instrumented C1 harness.

Twenty-two CPU controls and two real CPU routes passed. Four actual A40 pilots
completed 1,536 exact episodes/3,072 full snapshots. No common W passed the
original fixed preparation rule; there were zero reference/paired acquisitions.
Do not compute the confirmatory ratio from pilot/survivor data, rerun the unused
32 cells, or change the failed thresholds. The complete raw arrays and post-stop
canonical reconstruction are preserved in `WARMUP_STOP_REDUCTION.json`.

A campaign `COMPLETE_PENDING_CLEAN_EXIT` record is provisional. Acceptance requires
its independent parent Popen exit receipt, exact command/result/source hashes,
returncode zero and launch-to-exit budget check. The actual GPU campaign exited 1
on the warmup stop and was correctly unaccepted. Source and operator seals remain
unchanged. The physical worker-footprint observation and credible startup path
are separately documented; no new allocation-attribution experiment was run.
Canonical runtime/test/helper promotion and C4 application qualification remain NO.

## Latest selected qualification

The isolated candidate in the new monitor/device packet passes selected two-arm
C1: all eight fresh A40 cells, eight fresh composed CPU cells, 133 private CPU
cases and the independent-client/nonreturning-call gates. Each composed stage
records 14 histories per arm and 51 full 1-MiB output identities. In the A40 stage, F0–F8 are selected device
histories; F9 is retained separately as shared CPU proof. The 859 server cases and
native positive/omission controls retain explicit source continuity. Do not infer
that the 334-file canonical baseline already contains the isolated repair.

Exact evaluator/monitor/runtime source selection, artifact paths and the final
root decision are in
[DECISION.json](/home/anna_yoon/Djinn_transactional_private/20261101_monitor_device/DECISION.json).
Use those selected source roots and seals; an editable install or canonical source
path is not a substitute. Successful cells require strict complete ownership
receipts, actual role/source identities, full output identities and cleanup/GPU
baseline evidence. Empty counters alone do not establish physical retirement.
Completed eight-cell protocols are not instructions to launch further GPU work.

F8 completed a safe native join of real pending CUDA work before injecting
completion uncertainty. It qualifies quarantine and process replacement, not
driver-hang or nonreturning-kernel recovery.

Performance closeout: **inconclusive; no canonical retention**. The final
screen completed four baseline-only 16-KiB jobs, each with 577 exact receipts and
512 measured intervals, then stopped at the declared stationarity gate. The
first job's 64-request window medians spanned 11.1595 microseconds, exceeding
the fixed 10.180455-microsecond envelope. Its four run medians were
0.506725–0.513510 ms. No 1-MiB calibration or candidate timing job started.
This supplies neither a candidate regression nor a no-regression result.

The first screen failed before timing because backend configuration removed its
injected private port. The next one-response smoke reached receipt but rejected
a fileless module during source recording. Both sources and failures remain
unchanged. A final separately frozen harness captures the port before sanitation
and validates genuine namespace packages against the selected source root;
it does not skip unknown modules. Six provenance controls, two actual import
censuses and all four fresh one-response smokes pass. These corrections alter
no runtime, workload, sampling, threshold, socket or affinity policy. The final
screen retained its original 24-job/300-second maximum and stopped without retry.

The failed stability gate is not a candidate regression measurement; no
candidate samples exist. Preserve all four baseline raw arrays and the declared
threshold. The old campaign and the earlier two failed harness sources remain
unchanged; their records cannot substitute for a successful clean screen. No
runtime/test/helper promotion or C2 qualification follows. Further acquisitions
require a new prospective measurement design, not reuse of the consumed allowance.

## Source identity

This workspace has pre-existing modified and untracked source. Git HEAD alone is not the qualified implementation. Preserve those files; never reset or run broad Git clean. Check the imported checkout before testing:

```bash
DJINN_IMPORT_MODE=managed PYTHONPATH="$PWD" python -B -c 'import pathlib, djinn; print(pathlib.Path(djinn.__file__).resolve()); print(pathlib.Path.cwd())'
```

The imported module must belong to the selected source. An editable installation can point elsewhere. Preserve source/configuration manifests for each acquisition; a source preview is not a Git commit or a runtime qualification.

```bash
python -B scripts/replay_source_packet.py inspect
# The output must be a NEW directory outside this worktree.
python -B scripts/replay_source_packet.py export --out /absolute/new/source-preview
python -B scripts/replay_source_packet.py verify --root /absolute/new/source-preview
python -B scripts/replay_source_packet.py smoke --root /absolute/new/source-preview
```

The smoke isolates imports, verifies their source and does not initialize CUDA or load model weights. For a real clean committed checkout, `smoke-checkout` is a separate gate; do not use it to label this dirty worktree clean.

## Environments

The last qualification used Python3.11, PyTorch `2.8.0+cpu` for clean CPU tests, and `2.8.0+cu128` for CUDA-visible tests/A40 execution. Relevant replay packages used Transformers `4.44.2`. Do not silently change dependencies to obtain a pass. Direct constraints are in `requirements/`; they are not complete wheel locks.

Existing local interpreters:

- CPU: `/home/anna_yoon/Djinn_transactional_private/20261028_repairs/C/server-venv/bin/python`.
- CUDA: `/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python`.

These paths describe this host, not portable installation instructions. A new host needs an isolated environment and independent pin/import verification. Managed-only clients set `DJINN_IMPORT_MODE=managed` before first import; compatibility mode has a different contract.

## CPU gates

Run targeted checks appropriate to the changed component, then the explicit source roster using the selected interpreter and a new report path:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B scripts/run_qualification.py server-cpu --junitxml /absolute/new/reports/cpu.xml
```

The runner rejects empty, failing or skipped qualification. Register new required selectors; a historical passing count does not prove an unlisted test ran. CPU tests and source-import smoke do not qualify CUDA behavior. Evidence/citation checks are independently runnable:

```bash
python -B -m pytest -q -p no:cacheprovider tests/test_claim_ledger_gate.py tests/test_memo_citations_resolve.py
```

The historical citation checks require the historical evidence paths named in
the ledger and memos. The October 31 check of this workspace reported 37 failures
from absent evidence paths and 104 passes; it is separate from the passing server
CPU source gate. Preserve missing-evidence failures rather than weakening the
checks or presenting a source-only checkout as a complete historical packet.

## A40 and real remote execution

Inspect occupancy and coordinate `/tmp/djinn-resource-locks/host-performance.lock` and `gpu0.lock` before device work. Never disturb foreign jobs. Use owned workers, verified source and a new report directory. The pinned CUDA interpreter and installed Compute Sanitizer are required:

```bash
DJINN_CI_PYTHON=/absolute/pinned/cuda/python \
COMPUTE_SANITIZER=/usr/local/cuda-12.9/bin/compute-sanitizer \
DJINN_CI_REPORT_DIR=/absolute/new/reports \
  bash scripts/run_gpu_ci.sh
```

Ordinary GPU tests remain combined. The script explicitly instruments sanitizer tests in separate file processes, including descendants. This narrower coverage does **not** resolve the preserved combined-process memcheck lifetime failure. The default `run_qualification.py --sanitizer` remains combined unless `--isolate-sanitizer-files` is requested. Isolated reports reject duplicates, skips, stale outputs and incomplete children.

`ssh na1` can supply a GPU-free driver for a local A40 worker. Use the existing `OSDI_Evaluation/remote_tensor/cross_host_demo.py` and `OSDI_Evaluation/shared_tensor/` harnesses with frozen source/configuration identities on both hosts. Record SSH-forwarded endpoints separately from physical hosts; loopback endpoints over a tunnel are not raw-LAN measurements. Check actual owned GPU PID/UUID, exact outputs, clients' CUDA initialization status and cleanup. Do not replay uncertain mutations.

Run only the bounded acquisition selected by the implementation plan. Keep clean timings separate from diagnostics; no different-host clock subtraction or pooled-request significance. Slow delivery, control responsiveness, worker crash and durable recovery are separate outcomes.

Zero supervisor admission counters do not establish physical frame retirement.
The October 31 D3 CPU disconnect cut retained four large frame allocations in its
immediate instrumented cleanup sample. Separate accounting, worker-owner and
process-cleanup results from supervisor heap observations; do not force GC to
erase that evidence. The subsequent qualified repair retires only the native
terminal handler's payload aliases; it preserves admission and GPU policies.
Its real-bytearray replay and intentional real-exception-root regression have
different observer contracts. The passing longer-window receipt benchmark does
not convert the preserved short-window calibration failure into a pass. See the
current plan; that older diagnostic did not select additional acquisitions.

The earlier November 1 F7 packet remains a historical isolated source, not a
canonical runtime update:
`/home/anna_yoon/Djinn_transactional_private/20261101_f7_repair/`.
Its original device campaign stopped after two accepted cells on an unreadable
descendant environment; the third failed and five cells were never started.
Preserve the exact failure and source seals. PID1679424's identity/cause remain
unknown; tracked-child cleanup and later qualification do not identify it.

The subsequent CPU-qualified monitor packet is
`/home/anna_yoon/Djinn_transactional_private/20261101_monitor_repair/`.
It retains 20 pure-fake tests, five real controls and two CPU group-3 integrations.
Its failed fixture revision is preserved separately from the accepted wait-first
five-control source. The new monitor/device evaluator binds that exact monitor
without editing either historical packet and independently passes the fresh gates
listed above. Those completed acquisitions do not authorize retries or broader
claims. Keep physical retirement, process ownership, census completeness and
successful workload outcomes distinct in every reproduction record.

## Historical experiments and evidence

`artifacts/` contains raw acquisitions, failures and frozen source; these remain in place. `OSDI_Evaluation/`, `experiments/` and evidence-regression memos retain source-specific contracts. Old performance does not transfer to the current source, and compatibility routes do not inherit managed guarantees.

The nested paper repository and model assets are separate dependencies. A source-only clone does not include private evidence, large checkpoints, virtual environments or the independent `OSDI_Paper/` repository. Do not stage credentials, model caches or undocumented gitlinks. `requirements/replay-py311-cu128.txt`, [H100 environment](docs/H100_ENVIRONMENT.md) and [bounded H100 replay](docs/H100_FIRST_REPLAY.md) describe the separate optional replay scope; they do not authorize acquisition or qualify H100 from A40 results.

Historical source-release instructions and removed narratives are recoverable through [cleanup and recovery](docs/REPOSITORY_CLEANUP_20261003.md#2026-10-30-consolidation). Backups are not permission to overwrite source or raw evidence.
