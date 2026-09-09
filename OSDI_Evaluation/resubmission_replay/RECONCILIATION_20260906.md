# R6: original OSDI / UT reconciliation and replay readiness

Date: 2026-09-06 UTC. Planning authority: `DJINN_RESUBMISSION_MASTER_PLAN.md`
section 13.6. This is an executed evidence packet, not another project charter.
UT means the historical machine campaign, not unit tests.

## Outcome

The original experimental story is **partly covered, partly withdrawn, and
partly unqualified**. It is neither wholly unexplored nor ready to republish.

- The August A40 fleet has substantial bounded correctness evidence. Independent
  re-reduction of its **saved reports** matches 680 clients / 7,480 last-position
  logit-vector signatures to the separately saved native reference. All 20
  cohorts meet their original synthetic-workload p95 objective. This is not a
  new GPU run, a useful-application result, or a current-build fleet guarantee.
- The UT pressure-region execution-success advantage is **not** the SLO-qualified
  goodput advantage its later plot label implies. The plot ignores the deadline.
- The static explicit-state fixture has already been compared against a
  competent server-local actor. Re-reduction confirms the descriptive result:
  no differentiated advantage for Djinn on that fixture.
- A new CPU diagnostic reaches the **actual legacy breakpoint suffix executor**.
  GPT-2 passes; Llama fails. Two local controls isolate missing final
  normalization and missing keyword-passed causal masks in this tested case.
  No white-box timing should proceed on that path.
- N-CAP remains the separate, already qualified capacity-cost point. It is not
  all of the original UT matrix and not an application win.

No runtime files were edited, no GPU experiments were launched, no dependencies
were installed, and no commits or external communications were made. The only
pre-existing executable edited here is the historical plotting script's
misleading labels/docstring; its old source is preserved. Existing artifacts
were read, checked and copied, never repaired or overwritten.

## Capture and reproducible commands

Capture root:
`artifacts/resubmission/20260906_r6_reconciliation.6UKsfn/`.
Source baseline: HEAD `3d4e6b7fb740779758253cd46df1bd323e3ab11d` plus
pre-existing dirty/untracked material. `MASTER_PLAN.before.md` and
`goodput_plot.before.py` preserve the files before this packet edited them.
`historical_final/inputs/` copies every JSON input used for numerical
re-reduction, including raw client reports, summaries and the native reference,
plus source files and original seals. Seal verification hashed the full original
archives in place; this packet does not duplicate all their logs/environment
files. Repeating that verification needs the preserved original archives.
Its result also records a tracked patch and worktree status. CPU probes copy
their source and the production suffix/collector files they exercise.

Use **fresh** output paths for every invocation:

```bash
python -m unittest discover -s OSDI_Evaluation/resubmission_replay -p test_reconcile.py -v
python OSDI_Evaluation/resubmission_replay/reconcile.py --out <fresh-output-directory>
/home/anna_yoon/Djinn_asplos_A40_handoff_20260810/.venv-a40-py311/bin/python OSDI_Evaluation/resubmission_replay/whitebox_probe.py --out <fresh-output-directory>
```

The last command deliberately exits **2** when the current legacy suffix fails
qualification; do not treat command completion or the GPT-2 control as a pass.
It uses tiny randomly initialized CPU models, no checkpoint downloads or CUDA
contexts. Its tested environment is Python 3.11.0, torch 2.8.0+cu128,
transformers 4.44.2, eager attention, float32, one CPU thread.

Validation: 13 stdlib reducer tests pass. Per-file pollution check: the existing
fleet-classification file passes 3/3 alone, and the new reducer tests followed by
that file pass 16/16. These are overlapping counts, not 32 unique tests or a
repository-wide no-regression result. Five mutations of a **copied real Job 2
cohort** each reduce the appropriate count from 34 to 33: late turn, wrong output
digest, missing output checkpoint, missing client, and crashed client. This
demonstrates discrimination for those cases, not verifier completeness.

## Original-to-current disposition

| Experiment and source | What the old comparison actually answers | Later/current evidence | Disposition and next dependency |
|---|---|---|---|
| Original multi-model switching, `OSDI_Paper/Texts/Sec6_Evaluation.tex`, 3 models / 25-GB ring / 200 sequential Zipf requests | Djinn caching versus baselines that repeatedly reload/recreate. Does not isolate semantic signaling | UT Exp A already attributes the switching benefit to LRU. Current fractional ring is exclusive to one checkpoint; safe ring-backed retirement/turnover remains unsupported in R5 | **Withdrawn comparative interpretation; unsupported original current-path configuration.** Do not rebuild model turnover to recover this table. Reopen only for an application requiring turnover, with equal caching/information |
| Original Llama-70B/L4 capacity headline and A3 | Oversized execution / comparison against synchronous offload; original oracle was on a different model | Historical withdrawal stands. R4 N-CAP qualifies public OPT-30B versus FlexGen under its own resources/oracle | **Covered only within N-CAP bounds; old headline remains withdrawn.** No automatic 70B replay or historical speedup reuse |
| UT OPT-30B/66B capacity rebase, `OSDI_Evaluation/capacity_rebase/RESULTS_SUMMARY.md` | Prompt-512 in-process generation, native/capped placement; separate A100 and A40 environments, incomplete 66B baselines | N-CAP is prompt-48, batch-one, public service on A40; geometric-mean Djinn/FlexGen request ratio 1.133944 on its recorded build | **Bounded capacity question covered, full historical matrix not reproduced.** Add prompt-512/HF/capped/66B cells only for a named scaling or application claim, after matching endpoints/resources; these are not prerequisites for selecting C2 |
| Original white-box resume versus prefix recompute and manual H2D | Three different end events: recomputed cut activation, transferred activation, and restored suffix's final output. A layer-depth crossover is not a matched speedup | New CPU production-suffix diagnostic fails Llama; current capture/patch path and Job 5 are different operations | **Harness/comparator repair first; current Llama suffix unqualified.** No timing replay until a required operation, common endpoint, correct continuation context and independent output oracle exist |
| Original OS-tax/model-size sweep and plan-cache ablation | Fixed source/shape/environment timings; cannot establish a universal per-call tax or current cache reachability | R4 separates public request/worker intervals; R5 correctness is not a fresh overhead sweep | **Deferred targeted replay**, once a selected supported workload makes overhead a decision. No old 2–3-ms constant or generic model-size extrapolation; do not substitute V4 dense-window ratios |
| UT Exp B and September allocated-image density sweeps | State-image admission under declared geometry; not sustained correct useful work | Real-KV August Job 2 and September public mechanics cover different, stronger but bounded obligations | **No further synthetic image-count replay for C2.** Keep as memory geometry/sensitivity, not an agent-density headline |
| UT Run F/G/K real-KV fleet, `ASPLOS_HERO_RESULTS.md`, `artifacts/asplos/RESULTS_INDEX.md` | Synthetic idle / fixed token work. Initial success counts, resource-budget changes and adverse later attempts do not establish useful goodput | Re-reduced 37 source cohorts without dropping the earlier overlapping observations. August Job 2 repairs continuation/oracle/overload at a narrowed operating point | **Historical qualification covered; current application comparison open.** Do not replay the failed UT sweep wholesale. Use Job 2's oracle/cleanup approach only after a current workload/trace and competent comparator are selected |
| GPU-free client footprint / startup, UT brief and Runs H/I | Package-install choice and startup/RSS observations, not a unique runtime contribution; under-load startup is a different endpoint | Current public ghost clients and R4/R5 source-pinned executions establish the bounded GPU-free path | **Mechanics covered; deployment-value measurement deferred.** Re-measure installation/cold/warm startup only if that endpoint is claimed; do not reuse CPU-wheel-versus-CUDA-wheel ratio as Djinn-specific novelty |
| August Job 5 activation intervention and explicit state; v3 state evidence repair | Output intervention is genuine. Static `state * 2` is not recurrent state or suffix continuation | Saved v3 result hashes/traffic reconcile; actor descriptive complete-resume median 366.327 ms vs Djinn 411.134 ms. R5 adds current small GPU composition separately | **Bounded mechanism covered; static-fixture differentiated advantage defeated.** C3 needs a useful operation and equal-semantics reuse/cost comparison, not another static 64-MiB replay |

The capacity source above is historical prose, not a fresh validation of its raw
UT latency cells. The 41 manifest checks in this packet apply only to the Job 2
reference + 20 Job 2 trials + 20 state-v3 trials. Do not imply this packet has
verified every artifact mentioned in the table.

## Fleet reduction: what changed and what did not

`scripts/asplos_goodput_vs_load_plot.py` computes its lower curve from
`n - n_failed`. `_run_cohort` counts `completed` reports independently of its
separate `sustained_under_slo` test. The plotting command's `--slo-ms` formerly
changed only a horizontal line, not the curve labelled "agents completing under
SLO". The revised script calls these **reported completed clients**, explicitly
without SLO/correctness qualification. Its historical filename is retained.
Rendering was attempted but the pinned environment lacks `matplotlib`; no
package was installed and no replacement PNG is claimed. The stdlib numerical
reduction does not need matplotlib and executed successfully.

Selected rows re-derived from individual reports:

| Historical cohort | Reported valid completions | Clients whose every recorded turn is within 30 s | Recomputed p95 turn latency | Meets original cohort criterion? |
|---|---:|---:|---:|---|
| v2 Djinn N=24 | 24 | 24 | 16.645 s | yes |
| v2 Djinn N=32 | 32 | 4 | 41.663 s | no |
| crossover v5 Djinn N=64 | 63 | 0 | 174.425 s | no |
| crossover v5 pinned N=64 | 51 | 0 | 69.418 s | no |
| crossover v5 Djinn N=128 | 64 | 0 | 124.147 s | no |
| crossover v5 pinned N=128 | 39 | 2 | 37.261 s | no |

All Djinn pressure-region N=64/80/96/112/128 cohorts fail the recorded p95 SLO.
The per-client every-turn threshold and cohort p95 criterion are **different**;
both are reported, not substituted for one another. Correct useful application
goodput remains null because those reports have no task-quality oracle.
N is cohort size, not an arrival rate; count divided by its recorded window is
only an observed cohort completion rate, not stationary system goodput.

The historical plot gives later v3 observations precedence over v2 at N=40/48
for both arms. The new reduction keeps all four pairs of source observations
with their paths. They are not pooled as exchangeable replicates. Synthetic
discard is not a measured InferCept installation; changed host budgets and
failed/crashed later UT attempts remain relevant limitations.

Across the two August packets, all **41 selected original seals** verify exact
SHA-256 and file-set equality. Job 2 has 20 distinct recorded worker generations. Its 20
N=34 trials use gpt2-xl, 768-token initial context, three short turns, 2–4-second
synthetic waits and a 120-second p95 objective. Saved native signatures and
final zero-session/zero-host-byte fields agree. These 40–45-second cohorts do
not establish arbitrary-duration steady state, application quality, advantage
over an interruption-aware incumbent, or performance of today's changed build.

## White-box readiness and controlled localization

The current route is `coordinator.resume_from_checkpoint` →
`server._handle_resume_from_checkpoint` →
`BreakpointExecutor.resume_from_modified_activation` → `_continue_from_layer`.
The CPU probe calls the last component with activations collected from a native
forward using the production collector. It does not exercise the wire,
checkpointer placement, GPU guard, session lifecycle or an oversized model.

Two seeds, two cut depths (0 and final block 2), each on GPT-2 and Llama:

| Check | Result |
|---|---|
| Independent full-forward oracle repeated identically | 8/8 exact |
| GPT-2 production suffix versus full native output | 4/4 exact |
| Llama production suffix versus full native output | 0/4 within fixed tolerance; max absolute errors 0.489–0.497 |
| Perturb one hidden coordinate, production output changes | 8/8 |
| Last-cut native final-norm + LM-head control | 4/4 exact |

The tolerance was fixed before the initial run (`atol=1e-6`, `rtol=1e-5`, finite
float32 tensors); no widening was made. Full logits matter: both final-cut Llama
cases retain identical argmax despite incorrect logits. Earlier-cut cases also
change argmax.

Follow-up localization, **added after the initial failure** and preserved as a
separate capture: adding only the missing Llama normalization in a disposable
diagnostic hook repairs the two final-cut cases exactly. It leaves earlier-cut
errors of 0.347217 / 0.343717. Also supplying the causal mask observed in the
native layer's keyword arguments repairs those two cases exactly. The production
collector receives positional arguments only; its attempt to recover
`attention_mask` from `input_1` does not capture these keyword arguments.
No diagnostic hook was installed in the actual service or committed to runtime.

This isolates two defects for **this CPU eager-attention configuration**; it is
not a complete repair specification for cache offsets, other architectures,
padding, concurrent resumes, model streaming or all attention backends. Before
production use of legacy Llama resume, fix or explicitly refuse the affected
path and qualify its full public lifecycle. Do not conflate this result with
the independently tested modern activation-output patching path.

## What should execute next

1. **Scientific selection, not another replay sweep.** Supply one actual
   practitioner document-analysis operation/trace: state needed at each return,
   why it cannot be cheaply reconstructed, competing demand, and the intended
   client-visible response objective. Engineering may extract joint distributions
   and source-check a candidate baseline; it may not invent long waits or select
   quality/SLO thresholds after a favorable measurement. If no such instance
   exists, the owner must close/change the performance route explicitly.
2. **Conditional C3 comparison.** Use the modern capture/park/restore/patch path
   only if a real operation needs its lifetime. Compare an equally informed
   retained-model worker/actor and an appropriate intervention system at the
   same endpoint, with integration and maintenance obligations counted fairly.
   A separate C3 density win is not required. Static-state v3 already shows why
   explicit client re-upload is not the strongest baseline.
3. **Conditional original white-box repair.** If suffix continuation is needed
   for the selected operation or a retained paper claim, pin a narrow repair
   packet: complete continuation context, correct model tail, typed refusal
   outside support, independent full-output and public lifecycle tests, then
   common resume-to-result timing versus server-local restore and recompute.
   Otherwise leave that claim out. Fixing it alone is not new research credit.
4. **Manuscript scope and eligibility.** Use the disposition table to keep only
   supported claims. The owner resolves publication/withdrawal status and venue
   eligibility; no historical acceptance or this packet supplies that answer.

This advances resubmission by settling what evidence is reusable and which
replays cannot support a claim. It does **not** establish C2 or affordable C3,
authorize S6, or make the manuscript submission-ready.
