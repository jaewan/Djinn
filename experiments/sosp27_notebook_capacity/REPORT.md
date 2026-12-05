# Fixed-budget notebook capacity: development pilot

**Decision: stop at the development gate and defer the full submission under
the selected bar.** At the prespecified primary load, the retained-state arm
did not show the required improvement over the same-build release control.
The four-block pilot is development evidence, not a confirmation experiment or
a general comparison of all notebooks. The six confirmation A40 hours were not
used. The January 22, 2027 author readiness decision remains an internal
milestone; official SOSP 2027 submission deadlines remain unset until the call
appears.

## Study and qualification

Development and pilot acquisition took place December 4–5, 2026. The runtime
repair branch started from `02485ef6e87235ff29114d823935a4d76dbf421d`.
The twelve pilot workers used collection commit
`ccd2ff81683831d3a30a9ce896d2a301a605d3f6`; their saved source manifests are
identical. [Protocol](PROTOCOL.md) and [frozen schedules](pilot-development/pilot-schedules.json)
record the study choices made before collection. The schedule SHA-256 is
`94a7f3b4428d93f739ea005879cf8b4eab26bb7b7e2062c6ca470763276efd87`.

Independent CPU-only IPython kernels ran on a401; one FP32 GPT-2/GPT-2-medium
worker ran on the A40 on a402. The scientific operations were three published
Patchscopes grids with a later full-result inspection. Each offer registered a
notebook cell, a varied independent peer 25 ms later, and an inspection at one
second before dispatch or dependency waits. The 2 s cell and 250 ms peer
deadlines and the Poisson arrivals are study choices, not measurements of human
demand. After warming, nine complete solo native cycles measured 3.89694
workflows/s, including preparation, display, inspection, close, and frontend
communication. Four fresh paired worker/schedule blocks used loads of 0.5,
1.0, and 1.25 times that rate, with 1.0 designated primary.

The arms were retained Djinn, the same Djinn build discarding the prepared
recipient after display, and the optimized remote PyTorch specialist. The
Djinn arms had the same three timed model RPCs through display plus one for
inspection: `keep` versus `discard` occupied the same lifecycle slot. Both
preserved donor versions; inspection recorded the intended retained path or
exact recomputation path. Native had the same inputs, hints and 4 GiB allocator
limit and could exploit its specialized reuse. Each retained and release
worker also ran twelve separately scheduled resident-chat guard operations
against isolated A40 references.

The [analysis](pilot-development/pilot-summary.json) and an
[independent receipt audit](pilot-development/independent-audit.json) checked
all 1,803 registered offers across the twelve workers. Every returned display,
peer and full inspection matched its reference; all offer close receipts and
96 resident-chat controls matched, and no client-pool refusal occurred. Some
inspections had unavailable dependencies after upstream delays: 49 in
retained and 43 in release. These are failures in the offered-work denominator,
not excluded samples. All observed donor versions, lifecycle receipts, RPC
counts and inspection paths matched their contracts. Resource and application
wire counters were present, and no pilot worker left a GPU owner after
teardown. The independent audit is a second calculation over the same raw
receipts, not an independent replication.

## Observed completion and cost

The table pools the four blocks; each cell is on-time exact joint completions
over offers. A completion requires the display, peer and later inspection to
meet their respective deadlines and close successfully.

| Offered load | Retained Djinn | Release control | Native specialist |
| --- | ---: | ---: | ---: |
| 0.5× | 123/124 | 123/124 | 124/124 |
| **1.0× primary** | **213/223** | **219/223** | **223/223** |
| 1.25× | 202/254 | 206/254 | 254/254 |

The paired primary-load block results were:

| Worker/schedule block | Retained | Release | Native |
| --- | ---: | ---: | ---: |
| 1 | 52/59 | 59/59 | 59/59 |
| 2 | 52/52 | 52/52 | 52/52 |
| 3 | 63/66 | 62/66 | 66/66 |
| 4 | 46/46 | 46/46 | 46/46 |

Giving each paired block equal weight, retained minus release was **−2.59
percentage points**; retained minus native was **−4.10 points**. Exploratory
one-sided 95% block-bootstrap lower bounds were −8.52 and −8.90 points,
respectively. Four blocks give limited precision; the samples do not establish
the corresponding confirmation claims. Native completed all pilot offers,
so this development pilot also supplies no evidence of the proposed Djinn
performance lead over native.

At the primary load, pooled peer p95 was 105.8 ms retained, 103.0 ms release,
and 51.8 ms native. The retained/release pooled p95 ratio was 1.027, with an
exploratory one-sided 95% block-bootstrap upper bound of 1.125. Thus this
pilot does not establish the 1.10 peer protection bound. Separately, pooled
resident-chat p95 was 60.6 ms retained and 60.7 ms release; the ratio was
0.998 and its exploratory upper bound was 1.039. The latency bounds use the
same four independent worker/schedule blocks, not individual requests as
independent experiments.

For a fully charged development view, the following offered/completed
workflows per A40-hour allocate one third of each worker reservation to each
equal-duration load phase. They also allocate the shared witness, oracle,
solo measurement, diagnostics, failed starts and other development overhead
equally across the three arms and three loads. That shared-cost allocation is
a **retrospective pilot convention**, not a prespecified confirmation
estimator. It charges the entire development ledger exactly once. The saved
summary also contains per-worker reservation rates without shared study-wide
overhead. Native workers did not run the Djinn-only resident-chat control, so
their reservation includes different control costs.

| Load | Retained offered/completed per GPU-hour | Release offered/completed per GPU-hour | Native offered/completed per GPU-hour |
| --- | ---: | ---: | ---: |
| 0.5× | 1,088 / 1,079 | 1,089 / 1,080 | 1,348 / 1,348 |
| 1.0× | 1,956 / 1,869 | 1,959 / 1,923 | 2,424 / 2,424 |
| 1.25× | 2,228 / 1,772 | 2,231 / 1,809 | 2,761 / 2,761 |

Across the four workers per arm, peak PyTorch allocated GPU memory was
2.067 GiB retained, 2.063 GiB release, and 1.874 GiB native; peak sampled
process GPU usage was 2.430, 2.428, and 2.230 GiB respectively. Peak worker
RSS was 2.347, 2.346, and 1.556 GiB. Peak summed client-kernel RSS was 26.170,
26.180, and 21.911 GiB; shared pages may be counted more than once. Aggregate
application-wire traffic to/from the worker was 8.639/3,609.492 MiB retained,
8.600/3,628.291 MiB release, and 0.795/3,522.818 MiB native. These are proxy
application bytes, not link-layer traffic. Per-worker resources, transfers,
peer p95 and reservation rates are in the machine-readable summary.

## Gate, accounting, and limitations

The preregistered framework claim needs a one-sided lower bound above +5
percentage points against release and above −5 points against native, plus
both peer protection guards. Its development point estimate against release
was below +5 points, the protocol's stop rule for a mechanism that does not
move completed work enough. The analyzer therefore **did not simulate a
numerical power estimate**; the required at-least-80% projected joint power
was not established and confirmation remains closed. The analysis-only
post-collection correction represents this as `null`, rather than an
uncomputed zero, and applies the mechanism-specific stop only to the framework
claim. The native comparison does not support the alternative performance-lead
claim in this pilot. Do not interpret the exploratory intervals as a
confirmation or a final claim about deployment.

The two [development](pilot-development/gpu-time.jsonl) and
[qualification-witness](qualification-witness/gpu-time.jsonl) ledgers charge
**3,454.403 A40 seconds** (57.57 minutes) of the 7,200-second development cap,
including startup, controls, failures, drain and teardown. The paired workers
accounted for 2,500.955 seconds; 953.448 seconds were shared development
overhead. The first small frontend screen was diagnostic only because its
16-kernel pools refused offers. The first larger-pool startup exceeded the CPU
controller's file-descriptor soft limit (218.827 s); a later parallel kernel
port bind collided before offers (29.165 s). Both failed attempts are charged.
The repaired 64/32-kernel startup and the unchanged frozen pilot schedules
then completed. No confirmation allocation was consumed.

The same qualification work restored the caller's queue timeout for exact
reads, made the handoff comparative scorer require both native and Djinn, and
rescored the archives. The separately charged [new A40 witness](qualification-witness/witness-score.json)
observed five idle owners append **three** tokens each, with actual KV lengths
2,048 → 2,051 and outputs matching isolation; the separate active writer used
256 tokens. The historical witness had not recorded actual sequence lengths.
The archived document-handoff development replay improved 1/12 → 11/12 for
both Djinn and native, not a native-superiority result. The existing sealed
document and video holdouts were not opened for this study.

The raw pilot receipts, worker/client logs, source manifests and ledgers are
preserved in [the checksummed evidence archive](pilot-development-evidence.tar.gz).
From the runtime worktree, rerun `independent_audit.py` and `analyze.py` using
the paths in this report; both also require the referenced existing workload
oracles in the parent handoff workspace:

```sh
tar -xzf experiments/sosp27_notebook_capacity/pilot-development-evidence.tar.gz \
  -C experiments/sosp27_notebook_capacity/pilot-development
python experiments/sosp27_notebook_capacity/independent_audit.py > /tmp/notebook-independent-audit.json
python experiments/sosp27_notebook_capacity/analyze.py \
  --plan experiments/sosp27_notebook_capacity/pilot-development/pilot-schedules.json \
  --results experiments/sosp27_notebook_capacity/pilot-development \
  --chat-oracle experiments/sosp27_notebook_capacity/pilot-development/20261204T233605128616-oracle/chat-oracle.json \
  --output /tmp/notebook-pilot-summary.json
```

The CPU regression roster passed
1,693 tests with 44 skipped; the focused post-instrumentation checks passed
45 tests. The manuscript is still a working draft: the old evaluation sections
need a full revision, a clean artifact review has not occurred, and no TeX
engine was available here to build the PDF.
