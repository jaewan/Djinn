# N-SCOPE follow-up: task content exists; a performance instance is not selected

Date: 2026-09-06 UTC. Authority: master plan section 13.6 and the owner's
subsequent instruction to proceed. Scope: one public conversational
document-analysis dataset, source inspection of a candidate incumbent, and CPU
diagnostics. No new application family, model execution, GPU experiment,
dependency installation, external outreach or runtime edit.

## Decision

**Do not launch a C2 performance pilot yet.** There is an established public
task-content candidate, ConvFinQA, but neither its annotations nor the inspected
benchmark generators supply the missing residency opportunity and service
requirement. This is insufficient evidence, not a finding that the candidate
or Djinn cannot work.

The appropriate proposed performance alternative is a shared vLLM service with
LMCache CPU-tier prefix reuse, not independent model instances or a service that
deliberately throws away every conversation's context. A same-information
retained-model worker remains the separate abstraction-cost control. These are
source-qualified proposals, not owner-selected versions or executed baselines.

The existing five-local-document candidate stays closed. The August external
workload audit also remains closed: its operator-access problem and failed
V4-specific criteria are not silently reopened or imported as new C2 criteria.
No issue crawl, new operator cohort or speculative application catalogue was run.

## Acquisition and observed results

`application_source_probe.py` acquired ten files from immutable source revisions:

| Source | Inspected revision | Purpose |
|---|---|---|
| ConvFinQA | `cf3eed2d5984960bf06bb8145bcea5e80b0222a6` | README, license, dataset archive; inspect the entire development conversation split |
| LMCache | `16df1bbb35c958e8353ddeeac66b4e6f89c64800` | Actual multi-round workload generator, preprocessing, utilities and build metadata |
| vLLM | `6865e67f0be02d53694517f6f71d7fb96492792d` | Completion token-ID protocol and LMCache connector |

The revisions were resolved through the repositories' commit APIs bounded by
2026-09-06; they are source-inspection identities, **not a validated deployment
pair**. Raw sources, URLs, hashes, the selected archive member and result are in
`artifacts/resubmission/20260906_application_source_probe/`. No downloaded
upstream training/benchmark CLI was executed. Only three inspected scheduler
methods were later exercised with synthetic completion events in CPU tests.

ConvFinQA development split:

- 421 unique conversation IDs, 1,490 question turns, median four turns.
- All 421 have aligned program/answer-list lengths; this checks annotation
  structure, not answer correctness or Qwen's ability to perform the task.
- Turn-count histogram: 2:116, 3:94, 4:103, 5:88, 6:17, 7:2, 8:1.
- Its schema contains document text/tables, conversational questions and
  reasoning/answer annotations. It does not record request arrival/completion,
  tool duration, live/reclaimable KV bytes, competing GPU demand or a service SLO.
- The first three source-order examples were inspected, not selected for memory
  size or an anticipated speedup. Follow-ups refer to prior quantities, but this
  does **not** replace a controlled model/task-quality evaluation.

The dataset's conversations are constructed from financial QA problems, not
logs of a deployed analyst service. It is suitable to consider for task-quality
calibration; it is not a trace of observed human/tool waiting behavior. The
released test set lacks public target programs/answers, so the development split
must not be called held-out test performance.
[Pinned dataset documentation](https://github.com/czyssrs/ConvFinQA/blob/cf3eed2d5984960bf06bb8145bcea5e80b0222a6/README.md).

LMCache's paper separately reports a production multi-round trace from an
anonymized company under an NDA. That supports the existence of context reuse
in an operator setting, not our possession of an executable public trace. The
inspected source packet did not establish access to that trace, its response
requirement, or a document-analysis-specific deployment.
[LMCache paper, section 7.5](https://arxiv.org/html/2510.09665v1#S7.SS5).

## The benchmark's request gap is not an idle interval

At the pinned LMCache source, `UserConfig.new_user_config` derives each user's
gap from user count divided by target QPS. `_launch_new_request` records the
launch time. `UserSession.step` waits until that launch-relative gap has elapsed
and the previous request is no longer unfinished. Finishing a request does not
restart the gap clock. This holds in the inspected generator when ShareGPT
content is used too; conversation text does not supply its scheduling times.
[Pinned generator](https://github.com/LMCache/LMCache/blob/16df1bbb35c958e8353ddeeac66b4e6f89c64800/benchmarks/multi_round_qa/multi-round-qa.py).

The CPU tests execute those actual three methods, with network calls replaced
by a stub and explicit synthetic completion events:

| Configured launch gap | Injected completion time for request launched at t=0 | Next tested launch | Post-completion idle in this control |
|---|---:|---:|---:|
| 10 s | t=2 s | t=10.001 s | 8.001 s |
| 10 s | t=12 s | t=12.001 s | 0.001 s |

The millisecond offsets are test-clock choices that exercise the source's strict
greater-than comparison, not measured scheduler overhead. These are neither
LMCache latency numbers nor practitioner observations. Reusing this generator's
gap as ten seconds of post-completion parking opportunity would be incorrect.
With a source-selected user count/target QPS, it is a synthetic load experiment.
That can be legitimate if explicitly approved and labelled; it is not a measured
application idle distribution.

## Baseline feasibility and fairness

The pinned vLLM completion schema accepts integer token-ID prompts and provides
an option to return generated token IDs. The connector has load/store and
load-completion hooks for KV reuse. This establishes a plausible token-faithful
comparison path without decode/retokenize, not that the path has executed here.
[Completion schema](https://github.com/vllm-project/vllm/blob/6865e67f0be02d53694517f6f71d7fb96492792d/vllm/entrypoints/openai/completion/protocol.py),
[LMCache connector](https://github.com/vllm-project/vllm/blob/6865e67f0be02d53694517f6f71d7fb96492792d/vllm/distributed/kv_transfer/kv_connector/v1/lmcache_connector.py).

| Obligation | Djinn path | Proposed incumbent path / qualification needed |
|---|---|---|
| Same numerical input | Session KV plus client-owned pending token and new suffix | Submit the same complete canonical token transcript; prefix cache may reuse the covered prefix. Never send only Djinn's suffix to a stateless completion endpoint |
| Output identity | `metrics.generation.generated_ids` includes Djinn's boundary metadata | Request token IDs; qualify EOS/stop-token inclusion and prompt/generated separation over the actual endpoint before assuming identical conventions |
| End event | Completed generation response | Non-streaming completed response. TTFT can be an auxiliary incumbent metric, not Djinn's visit-completion denominator |
| State alternative | Explicit session KV parking/restoration | Keep reusable KV in CPU storage; allow normal prefix reuse and legitimate cross-request sharing. Prefix hit/miss/load accounting must be observed, not inferred from lower latency |
| Semantics versus optimization | KV carries a representation of history | The competitor receives the same history even when it recomputes. Removing history from its input is a task ablation, not a fair serving baseline |
| Deployment throughput | Djinn serializes guarded whole requests and placement work | Allow the incumbent's supported continuous batching/overlap. A batch-one matched-engine cost test is separate from the useful-service outcome |
| Resources | Worker plus client, host pool, weights/state/workspace | Equal applicable GPU/host budgets and all participating processes; do not compare a Djinn ring reservation with a baseline's total process peak |
| Quality and load | No application acceptance threshold has been selected | Predeclare the task scorer, response objective and workload/load policy. Count all attempts/errors; do not choose thresholds after seeing a favorable arm |

Neither vLLM nor LMCache is installed in the pinned Djinn interpreter. The
inspected LMCache build metadata pins torch 2.13.0, while Djinn is currently
torch 2.8.0+cu128 / transformers 4.44.2. This is an **environment qualification
requirement**, not a claim that the A40 cannot run an incumbent. Select a
supported release pair and isolate it rather than upgrading Djinn in place.
Installing an old pair merely to match Djinn's Python stack would also need a
justified baseline-scope decision; it is not automatically the current strongest
alternative.

## Verification and the next decision

Command:

```bash
python OSDI_Evaluation/resubmission_replay/application_source_probe.py --out <fresh-output-directory>
python -m unittest discover -s OSDI_Evaluation/resubmission_replay -p test_application_source_probe.py -v
```

Seven CPU tests passed: five characterization/error controls and two tests of
the pinned upstream clock logic. No skipped source controls in this acquisition.
The related fleet-classification file passed 3/3 alone; the seven new checks,
13 earlier reducer checks and those three related tests passed 23/23 together.
These are overlapping counts, not a full-suite no-regression certification.
This is not a numerical model oracle, public service qualification or performance
test. A later source revision requires a new source audit rather than silently
changing the test's pinned hash.

**What is needed now is an input/choice, not broader coding permission:**

1. An actual document-analysis operation to instrument, or a usable trace,
   including what persists, when the next useful request becomes ready and what
   competes for resources; and its response requirement.
2. Alternatively, an explicit owner decision to use a **controlled benchmark**
   with deliberately chosen load and response targets. This must be labelled
   benchmark/sensitivity evidence, not operator prevalence. Task quality would
   be qualified first; constructed financial QA alone does not authorize that
   performance route or prove a need for a tool interval.

The plan permits either an application requirement or an explicitly owner-chosen
engineering target. A proprietary production trace is not a universal prerequisite
for systems research. The missing approval cannot, however, be replaced with
arbitrary slow tools, long waits or an SLO adjusted to Djinn's measured latency.

Until that decision, no performance pilot, new comparator installation or
conditional legacy suffix repair is started. C2 and affordable C3 remain open;
the content candidate does not demonstrate non-KV reuse or differentiation.
