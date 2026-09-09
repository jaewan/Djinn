# R2 operator-evidence reopening results v2

Status: **`PASS_O_PHASE`; proceed to semantic gate S and stop before R3**

Date: 2026-08-20

Protocol SHA-256:
`208568cd1ab42d549d95a4445cd84a4f2a3f6e446a75e9477b7f6962b434e67b`

Machine records:

- coding: `experiments/asplos_r2_operator_evidence_reopening_coding_v2.json`
- result: `experiments/asplos_r2_operator_evidence_reopening_result_v2.json`
- reducer: `scripts/asplos_r2_operator_reopening_gate.py`
- plants: `tests/test_asplos_r2_operator_reopening_gate.py`

## 1. Correction to the current research decision

The v1 result remains valid for its frozen 12-source corpus: that corpus returned
`DEFER_O`. It did not establish that no qualifying public trace existed. The late
search found one that directly satisfies the frozen alternative branch, plus an
independent phase-relevant operator report.

The mechanical v2 result is:

- 2 independent qualifying units;
- 1 qualifying public production trace;
- 2 phase-relevant units across 2 operating organizations; and
- `PASS_O_PHASE`.

This authorizes freezing and running semantic gate S only. It does not establish
prevalence, PyTorch compatibility, a Djinn advantage, safe residency, performance,
or permission to implement R3.

## 2. Qualifying public trace: Alibaba GenTD26

[Alibaba's GenTD26 release](https://github.com/alibaba/clusterdata/tree/0d0f3f1efdbf1add6a7bcc63676eafbd1eb11f71/cluster-trace-v2026-GenAI)
contains natural diffusion-request timestamps, anonymized base-model identity and
LoRA count; separate timestamped base-model, LoRA and ControlNet loading records;
per-container GPU memory and utilization; queueing; and end-to-end latency. The
release describes a real commercial production environment, and the associated
[SoCC 2025 paper](https://doi.org/10.1145/3772052.3772206) connects component
loading, GPU-memory competition and cache replacement to cold-start and latency
outcomes.

Direct inspection of the pinned release found 26,823 released request rows with 87
base-model IDs, 7,531 base-model load events, 27,415 LoRA load events, 29,221
ControlNet load events, 161,413 GPU-memory samples across 144 container IDs and
34,421 end-to-end latency samples. These are descriptive integrity checks, not new
causal estimates. The request CSV lacks `container_ip`, so it cannot be joined
request-by-request to pod telemetry; the paper and service-level records provide
the causal interpretation.

The unit is phase relevant because base model, LoRA and ControlNet have explicit
component-specific loading and residency outcomes. This also means an explicit
component controller is a strong baseline.

## 3. Second organization: Roboflow production workflows

[Roboflow inference issue 2448](https://github.com/roboflow/inference/issues/2448)
is authored by a publicly identified Roboflow infrastructure engineer and reports a
computer-vision production fleet. Approximately six workflow variants chain 3--5
model blocks over a 12-model/version working set on L4 GPUs. Memory-pressure cache
churn causes 3--19 second loads roughly 200--700 times/hour fleet-wide; workflow
latency rises from roughly 0.8 seconds to 4--8 seconds and requests shed while GPU
duty cycle remains at or below 13%.

The report localizes the mechanism to synchronous cold loads and cache-lock holding
inside model-block workers. It asks for asynchronous loading, explicit prewarming
and pinning, hysteresis/active-use protection and observability. Model blocks are
stable workflow components and only requests needing a cold model should block, so
the unit satisfies the frozen phase condition. It is an operator report, not a
released trace.

## 4. Conservative deduplication and incumbent threat

[SwiftDiffusion](https://arxiv.org/abs/2407.02031) independently corroborates a
large commercial text-to-image workload, component-load overhead and phase-aware
ControlNet/LoRA actions. Because its authors and cluster-management lineage overlap
Alibaba and its promised trace could not be shown independent of GenTD26, it is
deduplicated into the Alibaba unit.

SwiftDiffusion and the SoCC system are not merely motivation; they are strongest
specialized incumbents. They already use explicit component identity, caching,
asynchronous loading, prefetch and component-specific execution structure. The
semantic gate must compare against these capabilities, not bare Ray or LRU.

## 5. Next gate

Freeze S before inspecting comparative outcomes. S asks whether exact PyTorch
artifact/storage/alias/guard identity changes a safe, physical residency/loading
decision beyond what explicit component IDs, versions, sizes, traces and runtime
telemetry already provide.

If every decision is reproducible from explicit component observations, or the
public traces cannot bind the extra PyTorch evidence to an operator outcome, return
`DEFER_S` or `INDETERMINATE_S`; do not build R3. Only a prospective causal semantic
differential may select the immutable-residency action.
