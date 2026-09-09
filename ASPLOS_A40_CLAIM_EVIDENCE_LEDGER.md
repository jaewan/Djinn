# ASPLOS A40 claim-to-evidence ledger

Status: authoritative paper claim firewall, 2026-08-13.

Generated aggregates and exact source-manifest hashes are in
`docs/asplos/a40_paper_assets_20260813/aggregates.json`. All source artifacts
passed strict content and file-set verification before derivation.

## Proposed claims

| ID | proposed claim | supported program class | exact A40 artifact | trial unit and repetitions | confidence procedure | failure treatment | mechanism-on-path proof |
|---|---|---|---|---|---|---|---|
| C1a | The restored client environment is CPU-only and 6.748x smaller than the CUDA/server environment by installed site-packages bytes. | Client initialization and supported intercepted/lazy operations. | `artifacts/asplos/a40_job6_client_footprint_20260811_31ba3f0/` | One offline filesystem census of each restored environment; unique-inode logical bytes. | Descriptive measurement; no population interval. | Any CUDA device/build mismatch, server import, missing file, extra file, or hash mismatch invalidates the claim. | CPU torch `2.8.0+cpu`, zero CUDA devices, zero `djinn.server` imports; 1,047,279,528 vs 7,066,923,082 bytes. |
| C1b | A fresh CPU-only process joins a warm GPT-2-XL worker and completes a real forward in 1,220.454 ms median and 1,236.559 ms p95. | Pinned GPT-2-XL causal-model ghost creation and one finalized forward. | `artifacts/asplos/a40_job6_coldstart_gpt2xl_t20_20260811_31ba3f0/` | One fresh CPU process; 20 sequential processes in one fresh-worker warm-fleet experiment. | Interpolated p95 over all 20 values; exact 95% Clopper–Pearson success interval `[0.8316, 1.0]`. | Every process must finish under 120 s with zero CUDA devices and zero server imports; all failures remain in the denominator. | Every process creates a ghost and completes a remote first operation. Anchor registration is context, not a GPU cold-start baseline. |
| C2a | Djinn supports DistilGPT-2 activation capture and cross-run patching below a completion API. | One named output module in a pinned causal LM, declared position and dtype constraints. | `artifacts/asplos/a40_job5_activation_intervention_20260811_b9509b0/` | One frozen application trial. | Numerical oracle only; no population interval. | Any capture/identity perturbation, tolerance/top-5 failure, missing patch effect, ownership failure, handle leak, or artifact failure rejects the cell. | Capture and identity errors 0.0; cross-prompt max error 0.071358 with identical top-5; patch effect 19.875; foreign session refused; handle closed. |
| C2b | Djinn supports a five-round 64 MiB explicit-state transform with worker-side lazy consumption. | Explicit float32 persistent tensor and supported lazy tensor transform. | `artifacts/asplos/a40_job5_streaming_state_64mib_20260811_b9509b0/` | One frozen application trial, five rounds in each of three remote arms; 15 results. | Exact/application oracle; no population interval. | Any incorrect result, state/phase failure, timeout, cleanup failure, or artifact failure rejects the cell. | `persist`, phase barriers, `as_lazy`, and close are exercised; all 15 results are correct and idle state reaches zero in the park arm. |
| C2c | Generic intercepted `AutoModel`/CLIP is unsupported and fails closed before registration. | CLIP retrieval is outside the declared remote surface. | `artifacts/asplos/a40_job5_clip_failclosed_retry1_20260811_b9509b0/` | One local fp32 reference plus one CPU-only client refusal trial. | Boundary assertion; no population interval. | A local non-finite oracle, client weight load, registration/execution, or non-typed refusal fails the cell. | Finite local CLIP output; remote path raises `ModelInterceptionError` before registration. This is not a Djinn value result. |
| C3 | Phase-directed Djinn parking changes a 64 MiB state’s idle HBM residency from 64 MiB to zero with 12.739 ms restore, while client offload restores in 684.536 ms and accounts for 704 MiB. | Same explicit-state transform as C2b. | `artifacts/asplos/a40_job6_state_baselines_t{00..04}_20260811_c3a651e/` | One fresh worker with paired resident/Djinn/client-offload arms; five trials. | Report median of the five trial medians. No bootstrap interval was preregistered for this derived comparison. | All arms and rounds must be correct; all trials and cleanup outcomes remain included. | Toggling phase-directed parking changes measured idle residency. Djinn crosses the client boundary once (64 MiB); client offload reports 738,197,504 bytes total. |
| C4a | N=34 is a supported A40 operating point for the frozen v7 workload. | Pinned GPT-2-XL, 768-token prompt, three tool/decode turns, 34 CPU-only clients. | `artifacts/asplos/a40_job2v7_sustained_n034_t{00..19}_seed*_83d844b/` | One fresh worker generation and 34-client cohort; 20 independent non-overlapping seed blocks. | Exact trial-success 95% Clopper–Pearson interval `[0.8315665, 1.0]`; latency/resource distributions across trials. | Crash, typed/untyped error, mismatch, missing checkpoint, topology/cleanup failure, fence, worker loss, or SLO miss fails the whole trial. | 20/20 trials, 680/680 clients, 7,480/7,480 checkpoints; unique worker generations; reservations, queue, parking, close, and zero final resources recorded. |
| C4b | N=55 produces bounded typed overload in the observed trial. | Same frozen v7 workload at offered load 55. | `artifacts/asplos/a40_job2v7_overload_n055_seed2026081099_83d844b/` | One fresh-worker 55-client cohort. | Descriptive single observation; no confidence interval. | Every rejection must be typed; any crash, worker loss, untyped error, or cleanup failure invalidates the bounded-overload claim. | 55/55 `RESOURCE_EXHAUSTED`, reason `physical_hbm_reservation`; worker alive; quiescent cleanup. |

## Bounded automatic-lifecycle falsification addendum

The prospective study in
`experiments/asplos_a40_automatic_lifecycle_protocol_v1.md` ended in outcome C,
not a new paper claim.  A prototype was visibly on-path for its synthetic graph:
five of five rejected-diagnostic receipts reclaimed 536,936,448 bytes and reused
268,435,456 bytes with exact outputs.  Subsequent adversarial review showed that
strict export cannot prove the absence of Python-side tensor retention or opaque
Python effects, so that diagnostic does not establish a sound program boundary.
The final public managed path is disabled before export with
`python_effects_unprovable`, direct construction with a plan is refused, and the
authoritative `a2ce67d` mechanism gate reclaims zero bytes.

The selected realistic DistilGPT-2 MLP also failed static coverage at
`aten.view.default`.  Runtime storage accounting found 452,984,832 bytes
(432 MiB) of graph-local candidates after excluding the output escape root:
zero proven and all Unknown; eager fallback was bitwise exact.  Therefore this
is a proof-boundary **and** coverage failure, not even a scoped
automatic-management result.  It authorizes no performance bar,
production-path claim, or generalization.  The complete decision ledger and
final `a2ce67d` artifact paths are in
`ASPLOS_A40_AUTOMATIC_LIFECYCLE_RESULTS.md`.

## Scope language required in the paper

- Say “supported point N=34,” never “capacity,” “maximum,” or “density.”
- Say “one N=55 bounded-overload observation,” not a reliable rejection
  boundary. N=38 is schedule-sensitive and omitted from figures.
- Say “two supported applications and one fail-closed boundary cell,” not
  general framework transparency.
- State that Job 5 application cells have one frozen trial each; their role is
  compatibility/correctness, not a population performance estimate.
- State that sessions do not survive a CUDA worker restart.

## Forbidden claims and disposition

| claim | disposition |
|---|---|
| 21x client footprint | Replaced by measured 6.748x A40-host environment ratio. |
| A100/high-N density or goodput | Historical only; excluded from submission figures. |
| Weight streaming or resident-fraction performance | Forbidden. The sealed `a40_job6_ring_path_audit_gpt2xl_20260811_c3a651e` bound zero parameters to the ring and installed zero placeholders. |
| Reactive paging or InferCept comparison | Unsupported. The old Discard simulation is not an InferCept result. |
| General automatic lifecycle or Stack effects | Unsupported; no performance bar. Stack remains inactive for production activations. The automatic prototype is disabled because Python effects are unprovable, and the realistic MLP is 0/432 MiB of graph-local candidate storage supported. |
| General PyTorch, arbitrary modules/effects, generic `AutoModel`, `generate()`, or training | Outside the negotiated surface. |
| Maximum density, GPU-hours, or economic advantage | No supporting comparative evidence. |
| Session survival across worker restart | Explicitly false for current authoritative process-local state. |

## 2026-08-21 effects-kill addendum

Not new A40 performance claims. Record of investment-gate outcomes that this
firewall must not reverse:

- AdaBN writable-set density is falsified (`ALL_BUFFERS_TIE`).
- Compiler-derived writable sets did not produce a material opportunity in
  the frozen full-model torchvision transaction frame (`KILL_EFFECTS_NOVELTY`).
  That is not a theorem about every future PyTorch application.
- Do not report 13/16 unsupported as a torchvision support rate.
- Automatic compiler effects are not an ASPLOS contribution.
- Salvage decision: `NO_DEFENSIBLE_ASPLOS_CORE`
  (`experiments/asplos_osdi_salvage_inventory_v1.md`).

