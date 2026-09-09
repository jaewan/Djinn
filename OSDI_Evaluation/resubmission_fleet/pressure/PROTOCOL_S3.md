# R9-S S3 implementation binding (prepared before pressure results)

This implements the matrix already selected in PROTOCOL_R9S.md. It does not
authorize a launch until `stage_gate_workload_v1` (or an explicitly selected
successor) independently re-reduces as passed. Historical R9-R failures remain.
The separately prepared pressure helpers do not run in or change S1/S2.

Run all36 cells: three rotated-arm blocks × two contexts512/8192 × N8/80 ×
resident Djinn / parked Djinn / compiled vLLM+LMCache. N8 is the fixed first
eight original cases, not successful-case selection. Use the current unchanged
public pilot and R9-S incumbent's `timed` mode; never the old eager adapter.
All arms have the same A40 and declared host-cache allowance. Preserve actual
resident/parked memory, responses and capable-baseline configuration, rather
than assuming an equal amount of useful KV residency from a budget setting.

Fresh worker per cell. Warmup/setup excluded. Cohort wall time includes its
declared barrier observations, durable receipts and returned tensor saves.
Baseline gets each ready round together, may batch/recompute/evict/reuse,
and performs no deliberate reset or diagnostic logprob request. It may keep
reusable prefixes after the logical session ends. Djinn closes each session
after its final response and physically observes the first-round placement.
This instrumented fixed-work endpoint is not an optimized production SLO.

## Delivered-output audit, including partial sessions

Djinn must still exactly match the independently acquired cached-HF IDs and
finite full returned vocabulary tensor on **every response**, even if a later
park, restore or close fails. Each delivered token and causal-prefix hash is
bound to the sealed workload-native FP32 score at that exact token/prefix.
The reference scores are independently acquired, reused values—not fresh FP32
runs or additional independent observations. This avoids fabricating a future
continuation merely to fit a partial session into a four-token scorer. A token
or prefix mismatch stops the matrix, even if there is also a resource error.

The capable incumbent may choose different permitted tokens. Extract its actual
complete histories from engine-returned prompts and outputs. Before any pressure
results, select the same safe score-reuse rule: first revalidate the qualification
score source against its original histories, then require an identical actual
causal-prefix hash and chosen token for every delivered position. Keep all source
witnesses and their maximum regret, not a favorable duplicate. If any position
lacks that exact score, run the unchanged full-projection FP32 oracle on the
actual complete histories outside cohort timing. Record reused versus newly
acquired scores explicitly. Neither case changes the0.05-nat rule or counts
reused scores as independent reference runs. Baseline worker/transport interruption is an invalid
acquisition retained with its offered denominator, not a silent exemption from
checking any delivered rows or evidence that Djinn wins. Do not continue a
matrix after invalid evidence merely to collect the remaining favorable cells.

## Reduction and stopping

Record each attempted cell before worker launch. Preserve failed/partial captures
and journals; no automatic retries. Foreign GPU use, safety fuse, changed
qualified source, malformed timing/lineage, or output mismatch stops acquisition.
Per-request refusals observed through an otherwise valid Djinn capture remain
offered work and are reported verbatim; they are not automatically labeled OOM
or a capacity limit without diagnosis. Later lifecycle failures are separate from
output correctness and can invalidate a capture even if its outputs were right.

Report offered sessions, complete/correct sessions, cohort seconds, actual
placement and errors for every cell. Compare latency only on matched fully
completed cells; never compare a partly failed cohort's shorter time as a speedup.
Three blocks provide repetitions, not proof of significance. Do not infer a
service SLO, sustainable arrival rate, maximum density, application-quality win
or unique C2/C3 contribution. If both offloaders serve80, there is no unique
80-session capacity edge. Runtime changes, manuscript and cloud remain outside
this packet.

The offline `summarize.py` re-reads raw output, timing, safety receipts and
numerical sources rather than trusting recorded cell pass flags. A stopped
matrix reports attempted work without selected-subset ratios. In a complete
matrix, report three block-matched Djinn/incumbent cohort-time ratios and their
geometric mean separately for each context/population/Djinn-arm profile; no
pooled headline. If either arm is unfinished in any block, withhold that entire
profile's latency ratio and report its completion deficit. A ratio above one
means Djinn is slower. Three repetitions do not establish statistical significance.
The public timing breakdown is disjoint serial host-wall accounting: request,
park/restore/close calls, residual visit work, round barriers, and residual cohort
work. It does not isolate GPU kernels or pure DMA and is not an extrapolated
compute floor. These labels are selected before any pressure timing is acquired.

## Explicit successor after measurement-monitor failure (September9)

`pressure_v1` stopped after10 revalidated cells, during the11th (parked Djinn,
N80,8192). The launcher's `nvidia-smi` census query exceeded its frozen5-second
timeout. It terminated the driver; client and worker had already reported exit0.
The original unsealed child remains unmodified inside the sealed parent capture.
`cpu_pressure_stop_audit_v1` independently checks all160 delivered vectors and
all80 histories/lifecycles, but does not upgrade the failed timing capture.
The partial-matrix reducer emits no comparisons. No ratio is selected from v1.

Before further acquisition, select **one fresh whole `pressure_v2`** using the
identical36-cell matrix, Python sources, monitor timeout, safety fuses and
numerical rule. This is a disclosed repeat after a monitoring failure, not an
automatic retry, a new blind sample, or selective replacement of one cell.
Do not suppress another failure or automatically start a third matrix.

The resident long-context v1 cell is separately valid but incomplete:39 first
visits and23 completed sessions. Refusals cite the admission controller's
8,002,798,080-byte workspace plus2,684,354,560-byte safety margin, not CUDA OOM.
This is not a measured physical-capacity ceiling. Code inspection shows a
phase-wide workspace high-water and full-prefix vocabulary projection in pinned
Qwen; their causal performance/availability effects require separate isolation.
No runtime/admission change is made inside this matrix.

## V2 disposition (September9; no successor selected)

The explicitly selected whole repeat also stopped on a5-second census timeout,
after21 validated cells at `b1_c8192_n80_djinn_park` (22nd attempt;14 unattempted).
Preserve its failed monitoring status and missing process-exit record. CPU
recovery of all saved outputs/lifecycles does not make its timing admissible.
The partial-matrix reducer must emit zero comparisons. Do not start a third
matrix automatically. Before selecting another campaign, qualify diagnostic
timing and teardown observability without weakening resource-safety obligations;
master §14.31 records the separate workspace/admission follow-up.
