# ASPLOS natural-idle application screen — results

Protocol: `experiments/asplos_application_selection_protocol_v1.md`,
SHA-256 `d8595ee5c916c0f15a904cc46ffb14a53f7b2d16088caa69393e5adf6948a9ef`,
frozen 2026-08-18 before any candidate was scored.

Status: `evidence_only`. Authoritative on what was screened and why; not a
strategy document. **No Djinn measurement was used as a selection input.**

## 0. CORRECTION, 2026-08-18 — the NNsight finding was not new

This section's first version reported NNsight/NDIF as "absent from every Djinn
document read so far". **That was wrong**, and the original sentence is preserved
here rather than edited out:

> ~~a system that was absent from every Djinn document read so far~~
> — *reported first, withdrawn as false.*

`DJINN_TRANSACTIONAL_TENSOR_CONTINUATIONS_SCIENTIFIC_REVIEW_20260813.md` — a
canonical document — analysed NNsight/NDIF five days earlier and reached the same
conclusion with more force. Its §4.4 is titled *"Activation intervention is not a
unique application claim"* and records that NNsight "officially documents remote
execution without a local GPU, selective result transfer, remote sessions,
multi-step traces, and the exact cross-prompt activation-capture/patch pattern",
citing the ICLR 2025 paper. Its §5.2 already names NNsight "the direct
activation/intervention baseline" and already froze the demotion rule. Its §4.4
already specified the required comparison — identical model, prompts, layers,
positions and oracle; client and server footprint; code and trusted code; traffic
and latency; persistence, quota, failure and cleanup — which is substantially the
comparison now being run. The same review's claim table lists "novelty over
NNsight/NDIF" as a forbidden claim for the sealed activation artifact.

The error was mine: I read that document's §0 and §2.2 and did not read §4.4 or
§5.2 before asserting a negative about the whole corpus. The screen's conclusion
is unchanged and was independently rederived; the credit is not mine, and the
prior work is authoritative where it is more specific. What this screen adds is
the current-source refresh, an isolated self-hosted deployment so latency is
comparable on matched hardware, and the frozen substitution protocol.

## 0a. The incumbent

Primary-source review confirms a direct incumbent for the paper's thesis:

**nnsight + NDIF** (Fiotto-Kaufman et al., *NNsight and NDIF: Democratizing
Access to Open-Weight Foundation Model Internals*, arXiv:2407.14561; repo
`ndif-team/nnsight`). It provides remote execution of user-authored
**interventions on model internals** against large models **already resident on
shared remote GPU infrastructure**, selected with a `remote=True` flag.

That is close to Djinn's submission thesis restated for the interpretability
domain. It must appear as related work and as a baseline, and it constrains what
Djinn may claim as novel. It does **not** subsume Djinn, and the difference is
precise and testable:

- nnsight requires the user to rewrite the experiment inside
  `with model.trace(...)`, to `.save()` any value they want to survive the
  context, and to express interventions in an API that is lazily compiled into an
  **intervention graph** serialized to JSON and shipped to the server.
- Djinn's claim is that the application writes **ordinary PyTorch** and the
  boundary is transparent within a measured compatibility set.

So Djinn's contribution cannot be "you can inspect model internals on a shared
remote GPU" — that exists and is deployed. It has to be the programming model
plus the sharing/lifetime mechanism, and the comparison axis is adapter cost and
sharing behaviour, not capability. **This is a warning as much as an opening:**
`DJINN_G4_RAY_SUBSTITUTION_RESULTS.md` measured Djinn needing *more*
workload-specific trusted code than a competent Ray actor on both tested
workloads. The adapter-cost axis has already gone against Djinn once.

## 1. Candidates screened

Fifteen candidates across the five required classes. Rejected rows are preserved
in full, per protocol §5.

### C1 — interactive model inspection / activation intervention

| # | candidate | idle source | below serving API? | verdict |
|---|---|---|---|---|
| 1 | **Activation-patching / causal-tracing workflow** (TransformerLens `TransformerLensOrg/TransformerLens`, or equivalent hook-based intervention on a pinned HF causal LM) | human analysis between interventions in an interactive session; externally evidenced by NotebookOS (arXiv:2503.20591), which reports interactive DL notebook sessions spending the majority of their lifetime not using reserved GPUs | **yes, demonstrated** — requires reading and writing named internal activations; no completion API exposes them | **ELIGIBLE — PRIMARY** |
| 2 | nnsight/NDIF intervention workflow | same | yes | **REJECTED R5-variant**: this *is* the specialized incumbent. Screened as a baseline and related work, not as Djinn's application. |
| 3 | SAELens sparse-autoencoder analysis | human analysis | yes | REJECTED **R7**: the consequential artifacts are large trained SAE sets not present locally; feasibility on one A40 under pinned revisions unverified within this screen. Revisit if C1 primary fails. |
| 4 | Neuronpedia-style feature dashboards | batch/offline | yes | REJECTED **R2**: the workflow is offline batch generation; idle is not an application property. |

### C2 — tool-using / workflow-driven ML with real external I/O

| # | candidate | idle source | below serving API? | verdict |
|---|---|---|---|---|
| 5 | SWE-agent / OpenHands coding agent | real shell, test-run, and editor tool calls; seconds to minutes; public SWE-bench trajectories give a defensible distribution | **no** | REJECTED **R1**: the entire application is expressed by chat completions plus tool calls. This is the vLLM/SGLang boundary and Djinn's own kill criterion. |
| 6 | LangGraph/LangChain tool workflow | tool calls | no | REJECTED **R1** and **R4**. |
| 7 | Retrieval-augmented pipeline with external vector store | network/storage | no | REJECTED **R1**: embedding + completion endpoints express it. |

### C3 — streaming / recurrent inference with real arrival gaps

| # | candidate | idle source | below serving API? | verdict |
|---|---|---|---|---|
| 8 | **torchaudio Emformer RNN-T online ASR** (`EMFORMER_RNNT_BASE_LIBRISPEECH`) | real-time audio arrival; the pipeline is externally paced and carries right-context plus decoder state across chunks | **doubtful** | REJECTED **R1/R8**: streaming transcription services express this application end to end, and the recurrent state is an implementation detail behind that API. Djinn already measured a Ray arm needing *less* workload-specific code here (12 vs 33 SLOC). |
| 9 | Whisper streaming transcription | audio arrival | no | REJECTED **R1**. |
| 10 | Sensor/telemetry anomaly detection with recurrent state | sensor cadence | no | REJECTED **R3**: retained state is a small hidden vector; operationally negligible. |

### C4 — online RL / simulation with CPU environment phases

| # | candidate | idle source | below serving API? | verdict |
|---|---|---|---|---|
| 11 | CleanRL / SB3 policy rollout against a Gym or MuJoCo env | genuine CPU simulator stepping between GPU forwards; a real and well-documented cause of GPU underutilisation | **no** | REJECTED **R1**: an `predict(obs) -> action` RPC expresses the rollout entirely. |
| 12 | Online RL *training* loop | simulator | yes (backward, optimizer state) | REJECTED **R7/scope**: training is outside Djinn's declared surface and fails closed today; selecting it would require building training support first. |
| 13 | DQN replay-buffer agent | simulator | yes | REJECTED **prior finding**: `DJINN_THESIS_EVALUATION_20260817.md` §0a records DQN as *ineligible* under the frozen contract because it consumes randomness and RNG is not carried. |

### C5 — interactive scientific / multimodal / generative

| # | candidate | idle source | below serving API? | verdict |
|---|---|---|---|---|
| 14 | **Interactive latent-space diffusion editing** (`stable-diffusion-v1-5` + `sd-vae-ft-mse`, both present locally) — human-in-the-loop editing that intervenes on latents *mid-denoising* | human decision between edits | **yes** — mid-denoising latent read/write and custom guidance are not expressible through a text-to-image endpoint | **ELIGIBLE — FALLBACK** |
| 15 | Batch text-to-image generation | none | no | REJECTED **R1/R2**. |

## 2. Selection

Applying the frozen selection order (§3), not Djinn advantage:

**Primary: interactive activation-intervention workflow on a pinned causal LM
(C1 #1).** It is first on criterion 1 (published external idle evidence rather
than assertion), first on criterion 2 (the below-serving-API requirement is
demonstrable rather than argued — the workflow's outputs *are* internal
activations), and first on criterion 3 (an exact oracle exists: captured
activations and patched logits compare against a native run bitwise or within a
stated fp tolerance).

**Fallback: interactive latent-space diffusion editing (C5 #14).** Different
lineage, different modality, different state shape, locally cached weights.

### The R5 question, answered explicitly

R5 rejects a candidate when a competent live actor already solves the problem
without losing a required semantic. For the primary this is genuinely close, and
the argument is recorded rather than waved through.

A Ray actor holding the model resident and exposing capture/patch methods does
solve *fixed, pre-agreed* interventions. What it cannot do without either
shipping user code into the actor or defining a restricted DSL is run
**arbitrary user-authored intervention code** against internals. That is a
required semantic of interpretability research, not a convenience: the
intervention *is* the experiment, and it is not known in advance.

nnsight resolves the same tension by defining the DSL and the intervention
graph. Djinn's proposed resolution is transparency. So the three-way comparison
is sharp and the axis is programming model plus sharing behaviour:

| arm | how arbitrary interventions reach a shared remote GPU |
|---|---|
| Ray/PyTorch actor | ship code into the actor, or restrict to a fixed method surface |
| nnsight + NDIF | rewrite into `trace()`, `.save()`, intervention graph |
| Djinn | ordinary PyTorch within a measured compatibility set |

## 3. Route classification (after selection, per protocol §8)

Classified only after the selection above was fixed; it did not influence it.

| consequential operation | Djinn route |
|---|---|
| load and pin the model; ordinary forward | `EXECUTE_MODEL` |
| capture a named module's output | activation intervention |
| patch a captured activation into a later run | activation intervention |
| hold captured activations across idle | persistent-state lifecycle |
| arbitrary tensor arithmetic *on* captured activations in user code | subgraph/materialization |
| tokenisation, file and notebook I/O, human decisions | external effect outside Djinn's guarantee |

**The load-bearing consequence for the ASPLOS critical path:** the primary
application's consequential operations sit on `EXECUTE_MODEL`, activation
intervention, and persistent state — the three routes the sealed A40 evidence
already exercises. The subgraph/materialization route appears only for
user-authored arithmetic on captured activations, and whether that is *material*
is an empirical question for Phase 4's closure trace, not an assumption.

Per the frozen protocol §8 and the standing instruction, **no
`__torch_dispatch__` capture redesign is started on the strength of this
screen.** If Phase 4's trace shows the subgraph route is material, a bounded
design and risk analysis is produced as a decision checkpoint and presented
before any implementation.

## 4. Honest weaknesses of the selection

1. **Idle evidence is class-level, not application-level.** NotebookOS
   establishes that interactive DL notebook sessions idle heavily. It is not a
   trace of *this* workflow. Phase 4 must record real boundary and idle events
   from an actual reproduction, and the paper may not present class-level
   evidence as a measured distribution for this application.
2. **R5 was answered by argument, not measurement.** The claim that arbitrary
   user-authored interventions are a required semantic is defensible but must be
   demonstrated in the native reproduction, by exhibiting interventions that a
   fixed method surface could not have anticipated.
3. **nnsight is a strong incumbent and may be strictly better on its own axis.**
   If the comparison shows nnsight expresses the workload with less
   workload-specific code and equivalent guarantees, that is a `NARROW`/`DEFER`
   signal, exactly as G4 was.
4. **Application availability is breadth evidence, not prevalence.** One eligible
   primary and one eligible fallback out of fifteen screened is a narrow
   population and must be reported as such.

## 5. Phase 4 — native reference and the state-ratio finding

Native reproduction: `scripts/asplos_native_activation_intervention.py`,
artifact `artifacts/asplos/native_activation_intervention_20260818`. No Djinn code
ran; no comparative performance was computed.

**The workflow is real and the oracle is exact.** Capturing `transformer.h.3`'s
output on a clean prompt and substituting it at the final position of a corrupted
prompt changes the model's last-token logits by a maximum absolute delta of
**1.139** against the corrupted baseline, while remaining **9.421** away from the
clean run. The intervention has a measurable causal effect, the outputs are
deterministic under a pinned revision and seed, and the oracle is a direct
comparison of captured activations and top-k logits against a native run.

### The finding that must shape the endpoint

Private state carried across the idle boundary is **one to two orders of
magnitude smaller than the shared immutable artifact**, measured on the
consequential models in fp16:

| model | seq len | weights | full 48-site activation cache | cache / weights |
|---|---:|---:|---:|---:|
| distilgpt2 | 128 | 156.2 MiB | 1.125 MiB | 0.72% |
| gpt2-xl | 128 | 2,970.9 MiB | 18.75 MiB | 0.63% |
| gpt2-xl | 1024 | 2,970.9 MiB | 150.0 MiB | 5.05% |

The single-site capture in the native reference is smaller still: 33,792 bytes
against 327,650,304 bytes of weights.

The consequence is direct and unfavourable to one candidate framing. **The
dominant resource in this application is the shared immutable model, not private
session state.** Djinn's phase-directed parking reclaims the private term, which
is 0.6–5% of the resident footprint here. A competent Ray/PyTorch actor holding
one model instance and serving many sessions already shares the dominant term.
So a *density* endpoint for this application is bounded, before any measurement,
by a small fraction of the footprint — and `DJINN_PARKING_VALUE_SCREEN.md` §9's
criterion `T_eff ≥ 2·ΣS_i/(u·B)` becomes easy to satisfy for trivial reasons
rather than valuable ones, because `S` is small.

This is recorded now, before A1.3 is frozen, precisely so the primary endpoint is
not chosen to flatter a mechanism. Three endpoint families survive this finding
and one does not:

- **Ruled out for this application:** a density or HBM-reclaim endpoint resting on
  parked private state.
- **Still open:** (a) supported concurrent sessions under crash-inclusive SLO with
  shared weights and many simultaneous caches, where the private term is summed
  over sessions rather than compared to one model; (b) the arbitrary-intervention
  programming-model axis against nnsight and against a fixed-surface actor, which
  is where the below-serving-API thesis actually lives; (c) failure, isolation,
  and cleanup behaviour under concurrency.

Endpoint selection is deferred to A1.3 and must be justified against this table.

### Remaining Phase 4 work before A1.3

1. Record real boundary and idle events from an actual interactive reproduction,
   not the class-level NotebookOS evidence, and state the statistical unit.
2. Exhibit interventions a fixed method surface could not have anticipated, to
   convert the R5 answer from argument to demonstration.
3. Trace the exact overload closure in broad mode, and determine empirically
   whether the subgraph route is material for user-authored arithmetic on captured
   activations.
4. Install the independent artifact (TransformerLens or nnsight) in its **own**
   environment. The compliant `.venv-a40-py311` must not be mutated: its
   `pip-freeze` is provenance for sealed artifacts.
